"""The run's timing record: what the drivers keep, and what the summary makes of it.

The deployment report is filled from this file and nothing else, after the run. A field
that is missing, mislabeled or computed across the wrong clocks cannot be recovered by
rerunning: the queue wait and the transfer of that run are gone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from appfl_bio_suite.core.telemetry import (
    FILENAME,
    RunTelemetry,
    classify_failure,
    main,
    payload_bytes,
    summarize,
)

# Real error texts, as the site loader, trainer and fetch raise them.
CONSENT = (
    "PermissionError: site-a: this site's data use terms do not permit this study.\n\n"
    "No data was read."
)
NO_REQUEST = (
    "PermissionError: site-a: this bundle declares data use terms in DATA_USE.json, but the "
    "run that dispatched this task declared no data use request."
)
DRS = (
    "ValueError: site-a: this directory is not the DRS object the coordinator expects "
    "(drs://example/abc)."
)
TRANSFER = (
    "RuntimeError: site-a: reassembled result does not match the sha-256 the site reported; "
    "refusing to aggregate it"
)
MASK = "ValueError: secure aggregation peer keys do not match the fixed roster"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (CONSENT, "consent_refusal"),
        (NO_REQUEST, "consent_refusal"),
        (DRS, "bundle_mismatch"),
        (TRANSFER, "transfer_integrity"),
        (MASK, "secure_aggregation_abort"),
        ("TimeoutError: ", "timeout"),
        ("TaskExecutionFailed: worker lost", "other"),
    ],
)
def test_failures_are_classified_by_what_the_code_raises(text, expected):
    assert classify_failure(text) == expected


def _report(base: float, **overrides) -> dict:
    """A site's report, its clock offset from the coordinator's by nothing."""
    report = {
        "clock": "site",
        "worker_started_at": base + 30.0,
        "pool_started_at": base + 29.0,
        "checks_started_at": base + 40.0,
        "checks_finished_at": base + 41.0,
        "train_started_at": base + 42.0,
        "moments_finished_at": base + 142.0,
        "payload_ready_at": base + 143.0,
        "returned_at": base + 150.0,
        "uplink_bytes": 64 * 2**20,
        "spooled": True,
        "spool_bytes": 64 * 2**20 + 512,
        "geno_blocks": 4,
        "pheno_blocks": 600,
        "loci": 2,
        "masked": False,
        "cpus": 8,
        "peak_rss_mib": 900.0,
    }
    report.update(overrides)
    return report


def _record(tmp_path, report: dict, base: float, *, fetch_seconds=8.0):
    """Dispatch at ``base``, receipt at ``base + 152``, the run closed at ``base + 300``."""
    telemetry = RunTelemetry(tmp_path / FILENAME, driver="globus_compute", sites=["site-a"])
    telemetry.record["started_at"] = base
    telemetry.sent("site-a", "train")
    telemetry.record["tasks"][0]["submitted_at"] = base
    rest = telemetry.received("site-a", "train", {"telemetry": report, "round": 1})
    telemetry.record["tasks"][0]["received_at"] = base + 152.0
    telemetry.fetched(
        "site-a",
        {
            "bytes": 64 * 2**20 + 512,
            "chunks": 11,
            "seconds": fetch_seconds,
            "started_at": base + 152.0,
            "finished_at": base + 152.0 + fetch_seconds,
            "verified": True,
            "retries": [{"offset": 0, "attempt": 1, "error": "TimeoutError: ", "retried": True}],
            "chunk_round_trip_s": [1.0, 2.0, 3.0],
        },
        removal_round_trip_s=0.4,
    )
    telemetry.payload("site-a", 64 * 2**20)
    telemetry.coordinator_timings(
        {
            "elapsed_s": torch.tensor([90.0], dtype=torch.float64),
            "fit_s": torch.tensor([70.0], dtype=torch.float64),
            "num_loci": torch.tensor([2], dtype=torch.int64),
            "power_any_causal": torch.tensor([0.5]),
        }
    )
    path = telemetry.finish("completed")
    record = json.loads(path.read_text())
    record["finished_at"] = base + 300.0
    path.write_text(json.dumps(record))
    return rest, path


def test_the_site_report_is_kept_and_the_rest_passed_on(tmp_path):
    rest, path = _record(tmp_path, _report(1000.0), 1000.0)
    assert rest == {"round": 1}, "the site's report must not reach the map or the aggregator"
    record = json.loads(path.read_text())
    (task,) = record["tasks"]
    assert task["site_report"]["uplink_bytes"] == 64 * 2**20
    assert task["fetch"]["removal_round_trip_s"] == 0.4
    assert record["coordinator"] == {"elapsed_s": 90.0, "fit_s": 70.0}
    assert record["status"] == "completed"


def test_the_summary_splits_a_cold_start(tmp_path):
    """Dispatch at t=0, the scheduler job (pool) at 29, the task's code at 40."""
    _, path = _record(tmp_path, _report(1000.0), 1000.0)
    summary = summarize(json.loads(path.read_text()))
    (row,) = summary["sites"]
    assert row["queue_wait_s"] == pytest.approx(29.0)
    assert row["startup_s"] == pytest.approx(11.0)
    assert row["checks_s"] == pytest.approx(1.0)
    assert row["compute_s"] == pytest.approx(100.0)
    assert row["package_s"] == pytest.approx(8.0)
    assert row["return_s"] == pytest.approx(2.0)
    assert row["upload_s"] == pytest.approx(10.0)
    assert row["site_total_s"] == pytest.approx(160.0)
    assert row["throughput_mib_s"] == pytest.approx((64 * 2**20 + 512) / 8.0 / 2**20)
    assert row["latency_s"] == pytest.approx(0.4)
    assert row["chunk_round_trip_median_s"] == pytest.approx(2.0)
    assert row["fetch_retries"] == 1
    assert row["clock_offset_bound_s"] == 0.0
    assert summary["run"]["end_to_end_s"] == pytest.approx(300.0)
    assert summary["run"]["fit_s"] == 70.0
    assert summary["run"]["fetch_retries"] == 1


def test_a_warm_pool_has_no_queue_wait(tmp_path):
    report = _report(1000.0, pool_started_at=500.0, worker_started_at=501.0)
    _, path = _record(tmp_path, report, 1000.0)
    (row,) = summarize(json.loads(path.read_text()))["sites"]
    assert row["queue_wait_s"] == 0.0
    assert row["startup_s"] == pytest.approx(40.0)


def test_clocks_that_disagree_are_flagged(tmp_path):
    """A site clock 60 s behind puts its checks before the dispatch."""
    report = _report(1000.0 - 60.0)
    _, path = _record(tmp_path, report, 1000.0)
    (row,) = summarize(json.loads(path.read_text()))["sites"]
    assert row["clock_offset_bound_s"] == pytest.approx(20.0)


def test_a_failed_task_is_recorded_with_its_cause(tmp_path):
    telemetry = RunTelemetry(tmp_path / FILENAME, driver="globus_compute", sites=["a", "b"])
    telemetry.sent("a", "train")
    telemetry.sent("b", "train")
    error = PermissionError(CONSENT.split(": ", 1)[1])
    telemetry.failed("b", "train", error)
    telemetry.failed("b", "train", error)  # the same exception, seen again further up
    assert telemetry.recorded(error)
    record = json.loads(telemetry.finish("failed", error).read_text())
    assert record["status"] == "failed" and record["error"].startswith("PermissionError")
    assert [f["class"] for f in record["failures"]] == ["consent_refusal"]
    statuses = {t["site"]: t["status"] for t in record["tasks"]}
    assert statuses == {"a": "running", "b": "failed"}
    summary = summarize(record)
    assert summary["run"]["failures_by_class"] == {"consent_refusal": 1}
    assert {row["site"]: row["status"] for row in summary["sites"]} == {
        "a": "running",
        "b": "failed",
    }


def test_an_unwritable_record_does_not_raise(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    telemetry = RunTelemetry(blocker / "logs" / FILENAME, driver="serial")
    assert telemetry.finish("completed") is None


def test_payload_bytes_counts_tensor_storage():
    model = {"a": torch.zeros(10, dtype=torch.float64), "b": torch.zeros(4, dtype=torch.uint8)}
    assert payload_bytes(model) == 84
    assert payload_bytes((model, {})) == 84
    assert payload_bytes(None) is None


def test_the_command_prints_and_writes_the_site_table(tmp_path, capsys):
    _, path = _record(tmp_path, _report(1000.0), 1000.0)
    out = tmp_path / "sites.tsv"
    assert main([str(path), "--tsv", str(out)]) == 0
    header, row = out.read_text().splitlines()
    assert header.split("\t")[:3] == ["site", "status", "queue_wait_s"]
    assert row.startswith("site-a\tok\t29.000")
    assert "end_to_end_s=300.000" in capsys.readouterr().out


# -- the Globus Compute driver's part ------------------------------------------------


class _LocalExecutor:
    """Runs each submitted function here; what a reachable endpoint would return."""

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:  # noqa: BLE001 - surfaced through the future, as the SDK does
            future.set_exception(exc)
        return future


def _spooled_handle(tmp_path):
    payload = {"manifest": torch.arange(10, dtype=torch.uint8), "G": torch.ones(50, 50)}
    spool = tmp_path / "site" / "spool"
    spool.mkdir(parents=True)
    path = spool / "site-a-0123456789abcdef.pt"
    torch.save(payload, path)
    info = {
        "format": "torch-save-v1",
        "path": str(path),
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "client_id": "site-a",
    }
    blob = json.dumps(info, sort_keys=True).encode()
    return {"result_spool": torch.frombuffer(bytearray(blob), dtype=torch.uint8)}, payload, path


def test_the_driver_records_a_spooled_fetch(tmp_path):
    from appfl_bio_suite.core.drivers.globus_compute_driver import _fetch_if_spooled

    handle, payload, path = _spooled_handle(tmp_path)
    size = path.stat().st_size
    telemetry = RunTelemetry(None, driver="globus_compute", sites=["site-a"])
    telemetry.sent("site-a", "train")
    telemetry.received("site-a", "train", {})
    fetched = _fetch_if_spooled(
        handle,
        "endpoint-a",
        "site-a",
        None,
        {"endpoint-a": _LocalExecutor()},
        tmp_path / "coordinator",
        logging.getLogger("telemetry-test"),
        telemetry,
    )
    assert torch.equal(fetched["G"], payload["G"])
    assert not path.exists(), "the site's copy is removed once verified"
    fetch = telemetry.record["tasks"][0]["fetch"]
    assert fetch["verified"] is True
    assert fetch["bytes"] == size
    assert fetch["chunks"] == 1 and fetch["retries"] == []
    assert len(fetch["chunk_round_trip_s"]) == 1
    assert fetch["removal_round_trip_s"] is not None


def test_a_failed_task_is_traced_to_its_site(tmp_path):
    """APPFL re-raises a task's error without naming the site; its bookkeeping does."""
    from appfl_bio_suite.core.drivers.globus_compute_driver import _record_task_failures

    error = PermissionError("site-b: this site's data use terms do not permit this study.")
    failed, running = Future(), Future()
    failed.set_exception(error)
    communicator = SimpleNamespace(
        executing_task_futs={failed: "task-1", running: "task-2"},
        executing_tasks={
            "task-1": SimpleNamespace(client_id="b", task_name="train"),
            "task-2": SimpleNamespace(client_id="a", task_name="train"),
        },
    )
    telemetry = RunTelemetry(None, driver="globus_compute", sites=["a", "b"])
    telemetry.sent("a", "train")
    telemetry.sent("b", "train")
    _record_task_failures(telemetry, communicator, lambda client: f"site-{client}", error)
    assert [(f["site"], f["class"]) for f in telemetry.record["failures"]] == [
        ("site-b", "consent_refusal")
    ]

    other = RuntimeError("the aggregator ran out of memory")
    _record_task_failures(telemetry, SimpleNamespace(), str, other)
    assert telemetry.record["failures"][-1]["site"] is None
    assert telemetry.record["failures"][-1]["task"] == "run"


def test_process_start_times_come_from_proc():
    from appfl_bio_suite.experiments.fine_mapping.trainer import process_started_at

    if not os.path.exists("/proc/self/stat"):
        assert process_started_at() is None
        return
    me, parent = process_started_at(), process_started_at(os.getppid())
    now = time.time()
    assert me is not None and parent is not None
    assert parent <= me + 1.0 <= now + 1.0
    assert process_started_at(2**31 - 1) is None
