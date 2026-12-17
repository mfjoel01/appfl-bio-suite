"""Milestone 0, the hello world: the methylation MLP trained through every federation file.

One machine plays every part. The coordinator simulation builds the synthetic cohort and
four sites. A local daemon opens rounds and runs the real merge job as a subprocess. A
mock platform FL API hands out signed links. Four site clients, one thread each, take part
over HTTP exactly as the JS SDK will. The run records how long every step takes and scores
each published version on validation patients.

``parity=True`` also runs the in-process experiment with the same configuration and checks
that its federated model is bit-for-bit the one published through the federation files.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import layout
from .api import MockPlatformApi, serve
from .client import SiteClient, run_site
from .daemon import DaemonSettings, LocalDaemon
from .formats import get_codec
from .methylation import MethylationFederation, SiteShard, site_ids, train_site
from .schema import AppflSettings, SiteConfiguration
from .storage import LocalStore

FEDERATION_ID = "methylation-hello-world"


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1e3, 3)


def make_trainer(shard: SiteShard, lock: threading.Lock, codec_name: str = "safetensors"):
    """The site-side work the Wasm module does in the browser, timed the same way."""
    codec = get_codec(codec_name)

    def trainer(model: bytes, configuration: SiteConfiguration):
        timings = {}
        start = time.perf_counter()
        base = codec.decode(model)
        timings["copy_in"] = _ms(start)
        # torch's global RNG drives dropout, so one site trains at a time.
        with lock:
            start = time.perf_counter()
            result = train_site(base, shard, configuration.training)
            timings["train"] = _ms(start)
        start = time.perf_counter()
        update = codec.encode(result.state)
        timings["copy_out"] = _ms(start)
        return update, result.sample_count, result.local_steps, timings

    return trainer


def run_hello_world(
    out: Path,
    *,
    config: str = "ci-tiny",
    rounds: int | None = None,
    aggregator: str = "FedAvgAggregator",
    aggregator_kwargs: dict | None = None,
    merge_runner: str = "subprocess",
    parity: bool = False,
    tick_seconds: float = 0.2,
) -> dict:
    from ..experiments.methylation.pipeline import load_config

    if out.exists():
        raise FileExistsError(f"output directory already exists: {out}")
    run_config = load_config(config)
    rounds = rounds or run_config.rounds
    federation = MethylationFederation.build(run_config)
    out.mkdir(parents=True)
    store = LocalStore(out / "bucket" / FEDERATION_ID)
    for site, shard in federation.shards.items():
        (out / "sites" / site).mkdir(parents=True)
        shard.save(out / "sites" / site / "shard.safetensors")
    kwargs = {"client_weights_mode": "sample_size", **(aggregator_kwargs or {})}
    daemon = LocalDaemon(
        store,
        DaemonSettings(
            federation_id=FEDERATION_ID,
            sites=site_ids(),
            rounds=rounds,
            appfl=AppflSettings(
                aggregator=aggregator, aggregator_kwargs=kwargs, min_sites=len(site_ids())
            ),
            merge_runner=merge_runner,
        ),
        federation.training,
    )
    codec = get_codec("safetensors")
    daemon.initialize(codec.encode(federation.initial_state))
    tokens = {secrets.token_urlsafe(24): site for site in site_ids()}
    api = MockPlatformApi(daemon, tokens)
    server = serve(api)
    stop = threading.Event()
    ticker = threading.Thread(target=daemon.run, args=(stop, tick_seconds), daemon=True)
    started = time.perf_counter()
    ticker.start()
    lock = threading.Lock()
    runs, errors = {}, {}

    def site_main(token: str, site: str) -> None:
        client = SiteClient(api.base_url, FEDERATION_ID, token)
        try:
            runs[site] = run_site(
                client,
                make_trainer(SiteShard.load(out / "sites" / site / "shard.safetensors"), lock),
                poll_seconds=tick_seconds,
            )
        except Exception as error:  # noqa: BLE001
            errors[site] = f"{type(error).__name__}: {error}"

    threads = [
        threading.Thread(target=site_main, args=(token, site), name=f"site-{site}")
        for token, site in tokens.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stop.set()
    ticker.join(timeout=10)
    server.shutdown()
    wall_ms = _ms(started)

    snapshot = daemon.snapshot()
    scores = {}
    for version in range(daemon.current_version + 1):
        state = codec.decode(store.read(layout.model_key(version)))
        scores[version] = federation.evaluate(state)
    report = {
        "federation_id": FEDERATION_ID,
        "config": config,
        "rounds_planned": rounds,
        "federation_state": snapshot["state"],
        "current_version": snapshot["current_version"],
        "aggregator": aggregator,
        "merge_runner": merge_runner,
        "wall_ms": wall_ms,
        "site_errors": errors,
        "sites": {site: asdict(run) for site, run in sorted(runs.items())},
        "daemon_rounds": snapshot["rounds"],
        "validation_balanced_accuracy": scores,
        "api_requests": len(api.requests),
        "model_bytes": store.size(layout.model_key(0)),
    }
    if parity:
        report["parity"] = check_parity(
            out,
            run_config,
            codec.decode(store.read(layout.model_key(daemon.current_version))),
            rounds,
        )
    (out / "report").mkdir()
    (out / "report" / "hello-world.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )
    (out / "report" / "REPORT.md").write_text(render_report(report))
    return report


def check_parity(out: Path, run_config, published: dict[str, torch.Tensor], rounds: int) -> dict:
    """Compare the published model with the in-process experiment's federated model."""
    from dataclasses import replace

    from ..experiments.methylation.pipeline import run_experiment

    reference_dir = out / "in-process"
    run_experiment(reference_dir, replace(run_config, rounds=rounds), validation_only=True)
    reference = torch.load(reference_dir / "checkpoint.pt", weights_only=True)["federated"]
    differences = {
        name: float((published[name].double() - reference[name].double()).abs().max())
        for name in reference
    }
    return {
        "identical": all(torch.equal(published[n], reference[n]) for n in reference)
        and set(published) == set(reference),
        "max_abs_difference": max(differences.values()),
        "reference": str(reference_dir),
    }


def _percentiles(values: list[float]) -> str:
    if not values:
        return "–"
    array = np.asarray(values)
    return f"{np.median(array):.1f} ({array.min():.1f}–{array.max():.1f})"


def render_report(report: dict) -> str:
    site_steps = ["download", "copy_in", "train", "copy_out", "upload", "wait_for_merge"]
    rows = []
    for step in site_steps:
        values = [
            r["timings_ms"][step]
            for run in report["sites"].values()
            for r in run["rounds"]
            if step in r["timings_ms"]
        ]
        rows.append(f"| {step} | {_percentiles(values)} |")
    job_steps = sorted(
        {k for r in report["daemon_rounds"] for k in r["timings_ms"]},
        key=lambda k: (k != "merge_wall", k),
    )
    job_rows = []
    for step in job_steps:
        values = [r["timings_ms"][step] for r in report["daemon_rounds"] if step in r["timings_ms"]]
        job_rows.append(f"| {step} | {_percentiles(values)} |")
    score_rows = [
        f"| v{version} | " + " | ".join(f"{s:.3f}" for s in by_k.values()) + " |"
        for version, by_k in report["validation_balanced_accuracy"].items()
    ]
    coverage = list(next(iter(report["validation_balanced_accuracy"].values())))
    lines = [
        "# Browser federation hello world",
        "",
        f"Configuration `{report['config']}`, {report['rounds_planned']} rounds, "
        f"{report['aggregator']}, merge job run as `{report['merge_runner']}`. "
        f"Federation ended `{report['federation_state']}` at version "
        f"{report['current_version']} after {report['wall_ms'] / 1e3:.1f} s.",
        "",
        "Synthetic data. Every site, the API and the daemon ran on one machine, so these "
        "timings measure the protocol's overhead, not a hospital network.",
        "",
        "## Site steps, per site and round (ms, median and range)",
        "",
        "| Step | ms |",
        "| --- | --- |",
        *rows,
        "",
        "`copy_in` and `copy_out` are model decoding and encoding in Python. In the browser "
        "they are the copies between JavaScript and Wasm memory.",
        "",
        "## Daemon and merge job, per round (ms)",
        "",
        "| Step | ms |",
        "| --- | --- |",
        *job_rows,
        "",
        "## Validation balanced accuracy by version",
        "",
        "| Version | " + " | ".join(f"{k} CpGs" for k in coverage) + " |",
        "| --- | " + " | ".join("---" for _ in coverage) + " |",
        *score_rows,
        "",
    ]
    if "parity" in report:
        parity = report["parity"]
        verdict = (
            "identical"
            if parity["identical"]
            else (f"different (max abs difference {parity['max_abs_difference']:.3g})")
        )
        lines += [
            "## Parity with the in-process experiment",
            "",
            f"The final published model and the in-process federated model are {verdict}.",
            "",
        ]
    if report["site_errors"]:
        lines += [
            "## Site errors",
            "",
            *[f"- {s}: {e}" for s, e in report["site_errors"].items()],
            "",
        ]
    return "\n".join(lines)
