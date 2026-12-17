"""The step 1 merge job: one stateless APPFL merge per round, the ``appfl`` engine.

It runs as the platform's batch merge job, for example on AWS Batch, with these inputs::

    python -m appfl_bio_suite.browserfl.merge \\
        --manifest s3://BUCKET/fed/rounds/r000012/round.json \\
        --result   s3://BUCKET/fed/rounds/r000012/result.json --region REGION

``MANIFEST_URI``, ``RESULT_URI`` and ``AWS_REGION`` are read from the environment when the
flags are absent, which is how a batch job definition usually passes them.

Steps:

1. Read ``round.json``, version N and every site's update.
2. Decode each update with the model-format codec.
3. Reject updates that do not match the round, with a reason per site. An update whose
   ``base_version`` is not N is stale and is rejected.
4. Aggregate with APPFL, starting from version N.
5. Encode version N+1.
6. Write the model and any APPFL state, then ``result.json`` last.

Exit status is 0 when merged, 1 when the round failed and ``result.json`` says why, and 2
when not even ``result.json`` could be written (the daemon then sees a failed Batch job).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from . import layout
from .aggregation import aggregate_round, check_settings
from .formats import (
    FormatError,
    FormatUnavailable,
    decode_safetensors,
    encode_safetensors,
    get_codec,
)
from .schema import (
    AcceptedUpdate,
    ErrorInfo,
    MergeResult,
    OutputRef,
    RejectedUpdate,
    RoundManifest,
    UpdateMeta,
    dumps,
    loads,
    utc_now,
)
from .storage import ObjectStore, open_store, sha256_hex

STATE_FORMAT = "safetensors"


class MergeFailure(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class _Site:
    meta: UpdateMeta
    model: dict[str, torch.Tensor]
    norm: float


class _Timer:
    def __init__(self):
        self.ms: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round(self.ms.get(name, 0.0) + (time.perf_counter() - start) * 1e3, 3)


def _versions() -> dict[str, str]:
    versions = {"torch": torch.__version__.split("+")[0]}
    for package in ("appfl", "appfl-bio-suite"):
        try:
            versions[package.replace("-", "_")] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package.replace("-", "_")] = "unknown"
    return versions


def _key_under(root_uri: str, uri: str) -> str:
    if not uri.startswith(root_uri.rstrip("/") + "/"):
        raise ValueError(f"{uri!r} is not inside the federation root {root_uri!r}")
    return uri[len(root_uri.rstrip("/")) + 1 :]


def _floating(tensor: torch.Tensor) -> bool:
    return tensor.is_floating_point()


def _check_update(
    store: ObjectStore,
    manifest: RoundManifest,
    codec,
    base: Mapping[str, torch.Tensor],
    site: str,
) -> _Site | RejectedUpdate:
    def reject(reason: str, detail: str = "") -> RejectedUpdate:
        return RejectedUpdate(site_id=site, reason=reason, detail=detail[:2000])

    if site not in manifest.sites:
        return reject("site_not_selected", "this site was not selected for the round")
    meta_key = layout.meta_key(manifest.round, site)
    update_key = layout.update_key(manifest.round, site)
    if not store.exists(meta_key):
        return reject("missing_meta", "update.bin has no meta.json next to it")
    try:
        meta = loads(UpdateMeta, store.read(meta_key))
    except ValueError as error:
        return reject("invalid_meta", str(error))
    expected = {
        "wrong_federation": (meta.federation_id, manifest.federation_id),
        "wrong_round": (meta.round, manifest.round),
        "wrong_site": (meta.site_id, site),
        "stale_base_version": (meta.base_version, manifest.base_version),
        "wrong_update_kind": (meta.update_kind, manifest.appfl.update_kind),
        "wrong_format": (meta.format, manifest.model.format),
    }
    for reason, (found, wanted) in expected.items():
        if found != wanted:
            return reject(reason, f"meta.json says {found!r}, the round expects {wanted!r}")
    if meta.bytes > manifest.appfl.max_update_bytes:
        return reject("too_large", f"{meta.bytes} bytes exceeds {manifest.appfl.max_update_bytes}")
    if not store.exists(update_key):
        return reject("missing_meta", "meta.json has no update.bin next to it")
    size = store.size(update_key)
    if size != meta.bytes:
        return reject("size_mismatch", f"update.bin is {size} bytes, meta.json says {meta.bytes}")
    data = store.read(update_key)
    if sha256_hex(data) != meta.sha256:
        return reject("sha256_mismatch", "update.bin does not match the sha256 in meta.json")
    try:
        tensors = codec.decode(data)
    except FormatError as error:
        return reject("undecodable", str(error))
    if set(tensors) != set(base):
        missing, extra = sorted(set(base) - set(tensors)), sorted(set(tensors) - set(base))
        return reject("tensor_mismatch", f"missing {missing[:5]}, unexpected {extra[:5]}")
    model = {}
    for name, reference in base.items():
        tensor = tensors[name]
        if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
            return reject(
                "tensor_mismatch",
                f"{name} is {tuple(tensor.shape)} {tensor.dtype}, "
                f"expected {tuple(reference.shape)} {reference.dtype}",
            )
        if meta.update_kind == "delta":
            if reference.dtype == torch.bool:
                return reject("tensor_mismatch", f"{name}: a boolean tensor cannot be a delta")
            tensor = reference + tensor
        if _floating(tensor) and not torch.isfinite(tensor).all():
            return reject("nonfinite_values", f"{name} contains NaN or infinity")
        model[name] = tensor
    squared = sum(
        float(torch.sum((model[n].double() - base[n].double()) ** 2))
        for n in base
        if _floating(base[n])
    )
    return _Site(meta, model, math.sqrt(squared))


def run_merge(
    manifest_uri: str,
    result_uri: str | None = None,
    *,
    region: str | None = None,
    store: ObjectStore | None = None,
) -> MergeResult:
    """Merge one round and write ``result.json``. Never raises for a failed round."""
    started = utc_now()
    timer = _Timer()
    root_uri, round_from_path = layout.split_manifest_uri(manifest_uri)
    store = store or open_store(root_uri, region=region)
    manifest_key = _key_under(root_uri, manifest_uri)
    result_key = (
        layout.result_key(round_from_path)
        if result_uri is None
        else (_key_under(root_uri, result_uri))
    )
    known: dict = {"federation_id": None, "round": round_from_path, "base_version": None}
    fields: dict = {}
    try:
        # A cold container pays for importing APPFL once; keep it out of "aggregate".
        with timer("import_appfl"):
            import appfl.algorithm.aggregator  # noqa: F401
        with timer("read_manifest"):
            try:
                manifest = loads(RoundManifest, store.read(manifest_key))
            except KeyError:
                raise MergeFailure("missing_manifest", f"{manifest_key} does not exist") from None
            except ValueError as error:
                raise MergeFailure("invalid_manifest", str(error)) from None
        if manifest.round != round_from_path:
            raise MergeFailure("invalid_manifest", "round in round.json disagrees with its path")
        known.update(federation_id=manifest.federation_id, base_version=manifest.base_version)
        fields.update(aggregator=manifest.appfl.aggregator, min_sites=manifest.appfl.min_sites)
        try:
            check_settings(manifest.appfl)
        except ValueError as error:
            raise MergeFailure("invalid_settings", str(error)) from None
        try:
            codec = get_codec(manifest.model.format)
        except FormatUnavailable as error:
            raise MergeFailure("format_unavailable", str(error)) from None
        with timer("read_base"):
            base_bytes = store.read(manifest.model.key)
        if sha256_hex(base_bytes) != manifest.model.sha256:
            raise MergeFailure("base_model_mismatch", "version N does not match round.json")
        with timer("decode"):
            try:
                base = codec.decode(base_bytes)
            except FormatUnavailable as error:
                raise MergeFailure("format_unavailable", str(error)) from None
            except FormatError as error:
                raise MergeFailure("invalid_base_model", str(error)) from None
        optimizer_state = {}
        if manifest.appfl.state_in:
            try:
                optimizer_state = decode_safetensors(store.read(manifest.appfl.state_in))[0]
            except (KeyError, FormatError) as error:
                raise MergeFailure("invalid_state", f"state_in: {error}") from None
        sites: dict[str, _Site] = {}
        rejected: list[RejectedUpdate] = []
        with timer("read_updates"):
            folders = {
                layout.site_of_update(key, manifest.round)
                for key in store.list(layout.updates_prefix(manifest.round))
            }
            for site in sorted(folders - {None}):
                outcome = _check_update(store, manifest, codec, base, site)
                if isinstance(outcome, RejectedUpdate):
                    rejected.append(outcome)
                else:
                    sites[site] = outcome
        fields["rejected"] = rejected
        if len(sites) < manifest.appfl.min_sites:
            raise MergeFailure(
                "too_few_sites",
                f"{len(sites)} update(s) accepted, the round needs {manifest.appfl.min_sites}",
            )
        with timer("aggregate"):
            try:
                aggregation = aggregate_round(
                    manifest.appfl,
                    base,
                    {site: s.model for site, s in sites.items()},
                    {site: s.meta.sample_count for site, s in sites.items()},
                    optimizer_state,
                )
            except ValueError as error:
                raise MergeFailure("aggregation_failed", str(error)) from None
        for name, tensor in aggregation.state.items():
            if _floating(tensor) and not torch.isfinite(tensor).all():
                raise MergeFailure("nonfinite_result", f"merged {name} contains NaN or infinity")
        new_version = manifest.base_version + 1
        provenance = {
            "federation_id": manifest.federation_id,
            "version": str(new_version),
            "base_version": str(manifest.base_version),
            "round": str(manifest.round),
            "engine": "appfl",
            "aggregator": manifest.appfl.aggregator,
        }
        with timer("encode"):
            model_bytes = codec.encode(aggregation.state, provenance)
            state_bytes = (
                encode_safetensors(aggregation.optimizer_state, provenance)
                if aggregation.optimizer_state
                else None
            )
        outputs = {}
        with timer("write_outputs"):
            model_key = layout.output_model_key(manifest.round)
            store.write(model_key, model_bytes)
            outputs["model"] = OutputRef(
                key=model_key,
                format=manifest.model.format,
                sha256=sha256_hex(model_bytes),
                bytes=len(model_bytes),
            )
            if state_bytes is not None:
                state_key = layout.output_state_key(manifest.round)
                store.write(state_key, state_bytes)
                outputs["state"] = OutputRef(
                    key=state_key,
                    format=STATE_FORMAT,
                    sha256=sha256_hex(state_bytes),
                    bytes=len(state_bytes),
                )
        result = MergeResult(
            **known,
            status="merged",
            new_version=new_version,
            versions=_versions(),
            weights_mode=aggregation.weights_mode,
            weights_note=aggregation.weights_note,
            accepted=[
                AcceptedUpdate(
                    site_id=site,
                    sha256=s.meta.sha256,
                    sample_count=s.meta.sample_count,
                    weight=aggregation.weights[site],
                    update_norm=s.norm,
                )
                for site, s in sites.items()
            ],
            outputs=outputs,
            timings_ms=timer.ms,
            started_at=started,
            finished_at=utc_now(),
            **fields,
        )
    except MergeFailure as failure:
        result = _failed(known, fields, failure.code, str(failure), timer, started)
    except Exception as error:  # noqa: BLE001 - every failure must still produce result.json
        result = _failed(
            known, fields, "internal_error", f"{type(error).__name__}: {error}", timer, started
        )
    store.write(result_key, dumps(result))
    return result


def _failed(known, fields, code, message, timer, started) -> MergeResult:
    return MergeResult(
        **known,
        status="failed",
        versions=_versions(),
        error=ErrorInfo(code=code, message=message[:4000]),
        timings_ms=timer.ms,
        started_at=started,
        finished_at=utc_now(),
        **{k: v for k, v in fields.items() if k in ("aggregator", "min_sites", "rejected")},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m appfl_bio_suite.browserfl.merge",
        description="Merge one federation round with APPFL and write result.json last.",
    )
    parser.add_argument("--manifest", default=os.environ.get("MANIFEST_URI"))
    parser.add_argument("--result", default=os.environ.get("RESULT_URI"))
    parser.add_argument("--region", default=os.environ.get("AWS_REGION"))
    args = parser.parse_args(argv)
    if not args.manifest:
        parser.error("give --manifest or set MANIFEST_URI")
    try:
        result = run_merge(args.manifest, args.result, region=args.region)
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"status": "error", "message": f"{type(error).__name__}: {error}"}))
        return 2
    summary = {
        "status": result.status,
        "round": result.round,
        "new_version": result.new_version,
        "accepted": [a.site_id for a in result.accepted],
        "rejected": {r.site_id: r.reason for r in result.rejected},
        "error": result.error.model_dump() if result.error else None,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if result.status == "merged" else 1


if __name__ == "__main__":
    sys.exit(main())
