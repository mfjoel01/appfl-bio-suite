"""A local stand-in for the platform's daemon, the platform's round scheduler.

It does the platform work the design leaves with the daemon in step 1:

* open a round by writing ``round.json``,
* decide the round is ready (every selected site uploaded, or the round timer ran out with
  at least ``min_sites``),
* submit the merge job and watch for ``result.json``: a job that fails, finishes without a
  result for the grace period, or runs past the timeout fails the round,
* run the automated checks on the result, then publish version N+1 and delete the sites'
  update files, or fail the round and pause the federation.

On the platform the daemon is the platform's own code. Here it ticks on a thread against an
``ObjectStore``, and submitting the merge job starts
``python -m appfl_bio_suite.browserfl.merge`` in a subprocess, the same command a batch
job would run. ``merge_runner="inline"`` calls the job in-process for tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Literal

import torch

from . import layout
from .formats import FormatError, get_codec
from .merge import run_merge
from .schema import (
    AppflSettings,
    MergeResult,
    ModelRef,
    RoundManifest,
    RoundStatus,
    SiteConfiguration,
    TrainingSettings,
    UpdateMeta,
    dumps,
    loads,
    utc_now,
)
from .storage import ObjectStore, sha256_hex


class UploadRejected(Exception):
    """A site's ``complete`` call was refused. ``code`` becomes the API error code."""

    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass
class DaemonSettings:
    federation_id: str
    sites: list[str]
    rounds: int
    appfl: AppflSettings = field(default_factory=AppflSettings)
    model_format: str = "safetensors"
    round_seconds: float | None = None
    """Round timer. None waits for every selected site, as the prototype does today."""
    job_timeout_seconds: float = 12 * 3600
    missing_result_grace_seconds: float = 600
    merge_runner: Literal["subprocess", "inline"] = "subprocess"


@dataclass
class _Round:
    manifest: RoundManifest
    state: Literal["open", "merging", "merged", "failed"] = "open"
    uploaded: dict[str, float] = field(default_factory=dict)
    submitted_at: float | None = None
    job_done_at: float | None = None
    job_returncode: int | None = None
    job_output: str = ""
    result: MergeResult | None = None
    failure: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


class LocalDaemon:
    def __init__(
        self,
        store: ObjectStore,
        settings: DaemonSettings,
        training_for_round: Callable[[int], TrainingSettings],
    ):
        if settings.appfl.min_sites > len(settings.sites):
            raise ValueError("min_sites is larger than the number of sites")
        self.store = store
        self.settings = settings
        self.training_for_round = training_for_round
        self.codec = get_codec(settings.model_format)
        self.lock = threading.RLock()
        self.state: Literal["running", "paused", "finished"] = "running"
        self.current_version = -1
        self.rounds: list[_Round] = []
        self.events: list[dict] = []
        self._state_in: str | None = None

    # ---------------------------------------------------------------- lifecycle

    def initialize(self, model_bytes: bytes) -> None:
        """Publish version 0 and open round 1."""
        with self.lock:
            if self.current_version >= 0:
                raise RuntimeError("federation already initialized")
            self.codec.decode(model_bytes)
            self._publish(0, model_bytes, provenance={"source": "initial model"})
            self._open_round()

    def _publish(self, version: int, model_bytes: bytes, provenance: dict) -> None:
        self.store.write(layout.model_key(version), model_bytes)
        ref = self._model_ref(version, model_bytes)
        info = {"model": ref.model_dump(mode="json"), "version": version, **provenance}
        self.store.write(
            layout.model_info_key(version), (json.dumps(info, indent=2) + "\n").encode()
        )
        self.current_version = version
        self._event("published", version=version)

    def _model_ref(self, version: int, model_bytes: bytes) -> ModelRef:
        return ModelRef(
            key=layout.model_key(version),
            format=self.settings.model_format,
            sha256=sha256_hex(model_bytes),
            bytes=len(model_bytes),
        )

    def _open_round(self) -> None:
        number = len(self.rounds) + 1
        model_bytes = self.store.read(layout.model_key(self.current_version))
        now = utc_now()
        deadline = (
            now + timedelta(seconds=self.settings.round_seconds)
            if self.settings.round_seconds
            else None
        )
        appfl = self.settings.appfl.model_copy(update={"state_in": self._state_in})
        manifest = RoundManifest(
            federation_id=self.settings.federation_id,
            round=number,
            base_version=self.current_version,
            sites=list(self.settings.sites),
            model=self._model_ref(self.current_version, model_bytes),
            training=self.training_for_round(number),
            appfl=appfl,
            output_prefix=layout.output_prefix(number),
            created_at=now,
            deadline=deadline,
        )
        self.store.write(layout.manifest_key(number), dumps(manifest))
        self.rounds.append(_Round(manifest))
        self._event("round_opened", round=number, base_version=self.current_version)
        self._save()

    # ---------------------------------------------------------------- sites

    def current_round(self) -> _Round | None:
        return self.rounds[-1] if self.rounds else None

    def round(self, number: int) -> _Round:
        if not 1 <= number <= len(self.rounds):
            raise KeyError(number)
        return self.rounds[number - 1]

    def mark_uploaded(self, site: str, number: int) -> RoundStatus:
        """A site says its update and meta.json are in place. Check them, then record it."""
        with self.lock:
            try:
                record = self.round(number)
            except KeyError:
                raise UploadRejected(
                    "unknown_round", f"round {number} does not exist", 404
                ) from None
            manifest = record.manifest
            if site not in manifest.sites:
                raise UploadRejected("not_selected", f"{site} is not in round {number}", 403)
            if record.state != "open" or self.state != "running":
                raise UploadRejected("round_closed", f"round {number} is not accepting updates")
            if site in record.uploaded:
                raise UploadRejected("already_uploaded", f"{site} already completed round {number}")
            meta_key = layout.meta_key(number, site)
            update_key = layout.update_key(number, site)
            if not (self.store.exists(meta_key) and self.store.exists(update_key)):
                raise UploadRejected("upload_missing", "upload update.bin and meta.json first")
            try:
                meta = loads(UpdateMeta, self.store.read(meta_key))
            except ValueError as error:
                raise UploadRejected("invalid_meta", str(error), 400) from None
            checks = (
                (meta.federation_id, manifest.federation_id, "federation_id"),
                (meta.site_id, site, "site_id"),
                (meta.round, number, "round"),
                (meta.base_version, manifest.base_version, "base_version"),
                (meta.update_kind, manifest.appfl.update_kind, "update_kind"),
                (meta.format, manifest.model.format, "format"),
            )
            for found, wanted, name in checks:
                if found != wanted:
                    raise UploadRejected(
                        "invalid_meta", f"meta.json {name} is {found!r}, expected {wanted!r}", 400
                    )
            if (
                self.store.size(update_key) != meta.bytes
                or sha256_hex(self.store.read(update_key)) != meta.sha256
            ):
                raise UploadRejected(
                    "checksum_mismatch", "update.bin does not match meta.json", 400
                )
            record.uploaded[site] = time.time()
            self._event("site_uploaded", round=number, site=site)
            self._save()
            return self.status_for(site, number)

    def configuration_for(self, site: str) -> SiteConfiguration:
        with self.lock:
            record = self.current_round()
            base = {
                "federation_id": self.settings.federation_id,
                "site_id": site,
                "federation_state": self.state,
                "selected": False,
            }
            if record is None:
                return SiteConfiguration(**base)
            m = record.manifest
            base.update(round=m.round, round_state=record.state, base_version=m.base_version)
            if site not in m.sites:
                return SiteConfiguration(**base)
            return SiteConfiguration(
                **{**base, "selected": True},
                uploaded=site in record.uploaded,
                update_kind=m.appfl.update_kind,
                model=m.model,
                training=m.training,
                deadline=m.deadline,
                max_update_bytes=m.appfl.max_update_bytes,
            )

    def status_for(self, site: str, number: int) -> RoundStatus:
        with self.lock:
            record = self.round(number)
            merged = record.state == "merged"
            later = number < len(self.rounds)
            return RoundStatus(
                federation_id=self.settings.federation_id,
                site_id=site,
                round=number,
                round_state=record.state,
                federation_state=self.state,
                uploaded=site in record.uploaded,
                uploaded_sites=len(record.uploaded),
                selected_sites=len(record.manifest.sites),
                new_version=record.result.new_version if merged and record.result else None,
                next_round=number + 1 if later else None,
            )

    # ---------------------------------------------------------------- the tick

    def tick(self) -> None:
        """One pass of the watch loop. Safe to call as often as you like."""
        with self.lock:
            record = self.current_round()
            if self.state != "running" or record is None:
                return
            if record.state == "open":
                self._maybe_submit(record)
            elif record.state == "merging":
                self._watch(record)

    def _maybe_submit(self, record: _Round) -> None:
        m = record.manifest
        everyone = len(record.uploaded) == len(m.sites)
        expired = m.deadline is not None and utc_now() >= m.deadline
        if not everyone and not expired:
            return
        if len(record.uploaded) < m.appfl.min_sites:
            self._fail(
                record,
                f"round timer ran out with {len(record.uploaded)} of "
                f"{m.appfl.min_sites} required sites",
            )
            return
        record.state = "merging"
        record.submitted_at = time.time()
        self._event("merge_submitted", round=m.round, sites=sorted(record.uploaded))
        self._save()
        threading.Thread(target=self._run_job, args=(record,), daemon=True).start()

    def _run_job(self, record: _Round) -> None:
        number = record.manifest.round
        manifest_uri = self.store.uri(layout.manifest_key(number))
        result_uri = self.store.uri(layout.result_key(number))
        if self.settings.merge_runner == "inline":
            try:
                run_merge(manifest_uri, result_uri, store=self.store)
                code, output = 0, ""
            except Exception as error:  # noqa: BLE001
                code, output = 2, repr(error)
        else:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "appfl_bio_suite.browserfl.merge",
                    "--manifest",
                    manifest_uri,
                    "--result",
                    result_uri,
                ],
                capture_output=True,
                text=True,
                env={**os.environ},
                check=False,
            )
            code, output = completed.returncode, (completed.stdout + completed.stderr)[-4000:]
        with self.lock:
            record.job_done_at = time.time()
            record.job_returncode = code
            record.job_output = output

    def _watch(self, record: _Round) -> None:
        number = record.manifest.round
        now = time.time()
        if self.store.exists(layout.result_key(number)):
            self._check_and_publish(record)
            return
        if record.job_done_at is not None:
            if record.job_returncode not in (0, 1):
                self._fail(
                    record,
                    f"merge job failed (exit {record.job_returncode}): {record.job_output[-500:]}",
                )
            elif now - record.job_done_at > self.settings.missing_result_grace_seconds:
                self._fail(record, "merge job finished but wrote no result.json")
        elif now - record.submitted_at > self.settings.job_timeout_seconds:
            self._fail(record, "merge job timed out")

    def _check_and_publish(self, record: _Round) -> None:
        m = record.manifest
        try:
            result = loads(MergeResult, self.store.read(layout.result_key(m.round)))
        except ValueError as error:
            self._fail(record, f"unreadable result.json: {error}")
            return
        record.result = result
        record.timings_ms = {
            "merge_wall": round(
                ((record.job_done_at or time.time()) - record.submitted_at) * 1e3, 3
            ),
            **{f"job_{k}": v for k, v in result.timings_ms.items()},
        }
        problem = self._automated_checks(record, result)
        if problem:
            self._fail(record, problem)
            return
        model_bytes = self.store.read(result.outputs["model"].key)
        self._publish(
            result.new_version,
            model_bytes,
            provenance={
                "round": m.round,
                "accepted_sites": [a.site_id for a in result.accepted],
                "aggregator": result.aggregator,
                "weights_mode": result.weights_mode,
                "result_sha256": sha256_hex(self.store.read(layout.result_key(m.round))),
            },
        )
        state = result.outputs.get("state")
        self._state_in = state.key if state else None
        for key in self.store.list(layout.updates_prefix(m.round)):
            self.store.delete(key)
        record.state = "merged"
        self._event("round_merged", round=m.round, version=result.new_version)
        if m.round < self.settings.rounds:
            self._open_round()
        else:
            self.state = "finished"
            self._event("finished", version=self.current_version)
            self._save()

    def _automated_checks(self, record: _Round, result: MergeResult) -> str | None:
        m = record.manifest
        if result.status != "merged":
            return f"merge failed: {result.error.code}: {result.error.message}"
        if (result.federation_id, result.round, result.base_version) != (
            m.federation_id,
            m.round,
            m.base_version,
        ):
            return "result.json is for a different federation, round or base version"
        if len(result.accepted) < m.appfl.min_sites:
            return f"only {len(result.accepted)} sites accepted, {m.appfl.min_sites} required"
        output = result.outputs["model"]
        if not self.store.exists(output.key):
            return f"output model {output.key} is missing"
        data = self.store.read(output.key)
        if sha256_hex(data) != output.sha256 or len(data) != output.bytes:
            return "output model does not match result.json"
        try:
            merged = self.codec.decode(data)
            base = self.codec.decode(self.store.read(m.model.key))
        except FormatError as error:
            return f"output model is unreadable: {error}"
        if set(merged) != set(base) or any(merged[k].shape != base[k].shape for k in base):
            return "output model's tensors do not match version N"
        if any(t.is_floating_point() and not torch.isfinite(t).all() for t in merged.values()):
            return "output model contains NaN or infinity"
        return None

    def _fail(self, record: _Round, reason: str) -> None:
        record.state = "failed"
        record.failure = reason
        self.state = "paused"
        self._event("round_failed", round=record.manifest.round, reason=reason)
        self._save()

    # ---------------------------------------------------------------- bookkeeping

    def _event(self, name: str, **details) -> None:
        self.events.append({"at": utc_now().isoformat(), "event": name, **details})

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "kind": "browserfl.federation-state",
                "federation_id": self.settings.federation_id,
                "state": self.state,
                "current_version": self.current_version,
                "rounds": [
                    {
                        "round": r.manifest.round,
                        "base_version": r.manifest.base_version,
                        "state": r.state,
                        "uploaded": sorted(r.uploaded),
                        "new_version": r.result.new_version if r.result else None,
                        "failure": r.failure,
                        "timings_ms": r.timings_ms,
                    }
                    for r in self.rounds
                ],
                "events": self.events,
            }

    def _save(self) -> None:
        self.store.write(
            layout.FEDERATION_KEY, (json.dumps(self.snapshot(), indent=2) + "\n").encode()
        )

    def run(self, stop: threading.Event, interval: float = 60.0) -> None:
        """Tick until stopped or the federation is no longer running."""
        while not stop.is_set():
            self.tick()
            with self.lock:
                if self.state != "running":
                    return
            stop.wait(interval)
