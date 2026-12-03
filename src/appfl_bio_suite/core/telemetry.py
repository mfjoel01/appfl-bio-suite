"""Where a federated run's time and bytes went. Coordinator side only.

A deployment report needs, per site, the queue wait, the moment computation, the upload
and the bytes sent; per run, the aggregation, fit and end-to-end times; and every failed
or retried task with its cause. A log written for people cannot be mined for that
reliably afterwards, so the drivers record it as it happens and write it to
``run_telemetry.json`` in the run's log directory. They write it when a run fails too,
which is when it is most needed.

Two clocks are involved. Dispatch, receipt and fetch times are the coordinator's. The
stage times a site reports (``trainer.py``, ``telemetry`` in the client config) are the
site's. Durations measured on one clock are exact. The two intervals that cross clocks,
dispatch to the site's worker pool start and the site's return to the coordinator's
receipt, also carry any offset between the two clocks. :func:`summarize` checks the
order of events it can check and reports the smallest offset that would explain a
violation.

``python -m appfl_bio_suite.core.telemetry run_telemetry.json`` prints the per-site
summary; ``--tsv`` writes it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

FILENAME = "run_telemetry.json"
SCHEMA = 1

# Matched against the error text, first match wins. The phrases are the ones the site
# loader and trainer raise (experiments/fine_mapping/dataset.py, trainer.py) and the ones
# the result-spool fetch raises (core/result_spool.py).
_FAILURE_CLASSES = (
    ("consent_refusal", ("data use terms", "data use request")),
    ("bundle_mismatch", ("not the drs object",)),
    (
        "transfer_integrity",
        ("reassembled result does not match", "spool file changed", "not a result-spool file"),
    ),
    ("secure_aggregation_abort", ("secure aggregation",)),
    ("timeout", ("timeouterror", "timed out", "timeout")),
)


def classify_failure(text: str) -> str:
    """The robustness category a failure's error text belongs to."""
    lowered = str(text).lower()
    for name, phrases in _FAILURE_CLASSES:
        if any(phrase in lowered for phrase in phrases):
            return name
    return "other"


def _jsonable(value: Any) -> Any:
    """Plain JSON types, from whatever a site or an aggregator reported."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        number = float(value.item() if hasattr(value, "item") else value)
    except (TypeError, ValueError, RuntimeError):
        return str(value)
    return number if math.isfinite(number) else None


def payload_bytes(model: Any) -> int | None:
    """Tensor bytes in a returned model, as the coordinator received it."""
    if isinstance(model, tuple):
        model = model[0]
    if not isinstance(model, dict):
        return None
    total = 0
    for value in model.values():
        if hasattr(value, "numel") and hasattr(value, "element_size"):
            total += int(value.numel()) * int(value.element_size())
    return total


class RunTelemetry:
    """The record one driver keeps of one run. No method raises into the run.

    A record that cannot be written is a lost report, not a lost run, so a failure here
    is logged by the caller from :meth:`finish`'s return value and the run carries on.
    """

    def __init__(self, path: Path | str | None, *, driver: str, sites=()) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._recorded: set[int] = set()
        self.record: dict[str, Any] = {
            "schema": SCHEMA,
            "driver": driver,
            "clock": "coordinator",
            "started_at": time.time(),
            "finished_at": None,
            "status": "running",
            "error": None,
            "sites": [str(site) for site in sites],
            "tasks": [],
            "failures": [],
            "coordinator": {},
        }

    # -- tasks -----------------------------------------------------------------

    def sent(self, site: str, task: str) -> None:
        """A task was dispatched to ``site``."""
        with self._lock:
            self.record["tasks"].append(
                {
                    "site": str(site),
                    "task": task,
                    "submitted_at": time.time(),
                    "received_at": None,
                    "status": "running",
                }
            )

    def _open(self, site: str, task: str) -> dict | None:
        for entry in self.record["tasks"]:
            if (entry["site"], entry["task"], entry["status"]) == (str(site), task, "running"):
                return entry
        return None

    def _latest(self, site: str, task: str = "train") -> dict | None:
        for entry in reversed(self.record["tasks"]):
            if entry["site"] == str(site) and entry["task"] == task:
                return entry
        return None

    def received(self, site: str, task: str, metadata: Any = None) -> dict:
        """Close the oldest open ``task`` at ``site``.

        Returns ``metadata`` without the site's own report, which is kept here: the
        rest goes on to the map and the aggregator exactly as before.
        """
        now = time.time()
        try:
            rest = dict(metadata or {})
        except (TypeError, ValueError):
            rest = {}
        reported = rest.pop("telemetry", None)
        with self._lock:
            entry = self._open(site, task)
            if entry is None:
                entry = {"site": str(site), "task": task, "submitted_at": None}
                self.record["tasks"].append(entry)
            entry["received_at"] = now
            entry["status"] = "ok"
            if isinstance(reported, dict):
                entry["site_report"] = _jsonable(reported)
        return rest

    def payload(self, site: str, nbytes: int | None) -> None:
        """Bytes of the result the coordinator ended up holding for ``site``."""
        with self._lock:
            entry = self._latest(site)
            if entry is not None and nbytes is not None:
                entry["received_bytes"] = int(nbytes)

    def fetched(self, site: str, stats: dict, removal_round_trip_s: float | None = None) -> None:
        """A spooled result's transfer (``result_spool.fetch_spooled(stats=...)``)."""
        with self._lock:
            entry = self._latest(site)
            if entry is None:
                entry = {"site": str(site), "task": "train", "submitted_at": None}
                self.record["tasks"].append(entry)
            record = _jsonable(dict(stats))
            record["removal_round_trip_s"] = removal_round_trip_s
            entry["fetch"] = record

    def failed(self, site: str | None, task: str, error: Any) -> None:
        """A task, a fetch or the aggregation raised ``error``."""
        if isinstance(error, BaseException):
            if id(error) in self._recorded:
                return
            self._recorded.add(id(error))
            text = f"{type(error).__name__}: {error}"
        else:
            text = str(error)
        now = time.time()
        with self._lock:
            entry = self._open(site, task) if site is not None else None
            if entry is not None:
                entry.update(status="failed", failed_at=now, error=text[:2000])
            self.record["failures"].append(
                {
                    "site": None if site is None else str(site),
                    "task": task,
                    "at": now,
                    "class": classify_failure(text),
                    "error": text[:2000],
                }
            )

    def recorded(self, error: BaseException) -> bool:
        return id(error) in self._recorded

    def coordinator_timings(self, model: Any) -> None:
        """Scalar ``*_s`` entries of a global model: the aggregator's stage timings."""
        if isinstance(model, tuple):
            model = model[0]
        if not isinstance(model, dict):
            return
        timings = {}
        for key, value in model.items():
            if not str(key).endswith("_s"):
                continue
            try:
                number = float(value.item() if hasattr(value, "item") else value)
            except (TypeError, ValueError, RuntimeError):
                continue
            if math.isfinite(number):
                timings[str(key)] = number
        with self._lock:
            self.record["coordinator"].update(timings)

    # -- output ----------------------------------------------------------------

    def finish(self, status: str, error: Any = None) -> Path | None:
        """Close the record and write it. Returns the path, or None if it was not written."""
        with self._lock:
            self.record["finished_at"] = time.time()
            self.record["status"] = status
            if error is not None:
                self.record["error"] = (
                    f"{type(error).__name__}: {error}"
                    if isinstance(error, BaseException)
                    else str(error)
                )[:2000]
            text = json.dumps(_jsonable(self.record), indent=2) + "\n"
        if self.path is None:
            return None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".json.part")
            partial.write_text(text, encoding="utf-8")
            partial.replace(self.path)
        except OSError:
            return None
        return self.path


# -- the report ------------------------------------------------------------------


def _span(start: Any, end: Any) -> float | None:
    if start is None or end is None:
        return None
    return float(end) - float(start)


def _site_row(site: str, entry: dict | None) -> dict[str, Any]:
    row: dict[str, Any] = {"site": site, "status": "not-dispatched"}
    if entry is None:
        return row
    report = entry.get("site_report") or {}
    fetch = entry.get("fetch") or {}
    submitted = entry.get("submitted_at")
    received = entry.get("received_at")
    pool = report.get("pool_started_at")
    checks = report.get("checks_started_at")
    returned = report.get("returned_at")

    # Dispatch until the endpoint's worker pool was running: endpoint start-up and the
    # scheduler queue. Zero when a pool was already up when the task arrived.
    queue_wait = None
    startup = None
    if submitted is not None and pool is not None:
        queue_wait = max(0.0, float(pool) - float(submitted))
        startup = _span(max(float(pool), float(submitted)), checks)
    elif submitted is not None:
        startup = _span(submitted, checks)

    return_s = _span(returned, received)
    fetch_s = fetch.get("seconds")
    upload = None
    if return_s is not None:
        upload = return_s + (fetch_s or 0.0)

    done = fetch.get("finished_at") if fetch else received
    round_trips = fetch.get("chunk_round_trip_s") or []
    if fetch_s and fetch.get("bytes") and fetch.get("verified"):
        throughput = fetch["bytes"] / fetch_s / 2**20
        throughput_basis = "fetch"
    elif return_s and return_s > 0 and entry.get("received_bytes"):
        throughput = entry["received_bytes"] / return_s / 2**20
        throughput_basis = "inline (cross-clock)"
    else:
        throughput, throughput_basis = None, None

    # Events the site timed must fall between dispatch and receipt. When they do not,
    # the clocks disagree by at least the amount of the violation.
    offset_bound = 0.0
    if submitted is not None and checks is not None:
        offset_bound = max(offset_bound, float(submitted) - float(checks))
    if received is not None and returned is not None:
        offset_bound = max(offset_bound, float(returned) - float(received))

    row.update(
        {
            "status": entry.get("status"),
            "queue_wait_s": queue_wait,
            "startup_s": startup,
            "checks_s": _span(checks, report.get("checks_finished_at")),
            "compute_s": _span(report.get("train_started_at"), report.get("moments_finished_at")),
            "package_s": _span(report.get("moments_finished_at"), returned),
            "return_s": return_s,
            "fetch_s": fetch_s,
            "upload_s": upload,
            "site_total_s": _span(submitted, done),
            "uplink_bytes": report.get("uplink_bytes"),
            "received_bytes": entry.get("received_bytes"),
            "spooled": report.get("spooled"),
            "geno_blocks": report.get("geno_blocks"),
            "pheno_blocks": report.get("pheno_blocks"),
            "throughput_mib_s": throughput,
            "throughput_basis": throughput_basis,
            "latency_s": fetch.get("removal_round_trip_s"),
            "chunk_round_trip_median_s": statistics.median(round_trips) if round_trips else None,
            "fetch_retries": len(fetch.get("retries") or []),
            "cpus": report.get("cpus"),
            "peak_rss_mib": report.get("peak_rss_mib"),
            "clock_offset_bound_s": offset_bound,
            "error": entry.get("error"),
        }
    )
    return row


def summarize(record: dict) -> dict[str, Any]:
    """Per-site stage times and the run's totals, from a ``run_telemetry.json`` record."""
    sites = list(record.get("sites") or [])
    for entry in record.get("tasks", []):
        if entry.get("site") not in sites:
            sites.append(entry.get("site"))
    rows = []
    for site in sites:
        trains = [
            e for e in record.get("tasks", []) if e.get("site") == site and e["task"] == "train"
        ]
        rows.append(_site_row(site, trains[-1] if trains else None))

    failures = record.get("failures") or []
    by_class: dict[str, int] = {}
    for failure in failures:
        by_class[failure.get("class", "other")] = by_class.get(failure.get("class", "other"), 0) + 1
    run = {
        "driver": record.get("driver"),
        "status": record.get("status"),
        "end_to_end_s": _span(record.get("started_at"), record.get("finished_at")),
        **{key: value for key, value in (record.get("coordinator") or {}).items()},
        "failed_tasks": len(failures),
        "failures_by_class": by_class,
        "fetch_retries": sum(row.get("fetch_retries") or 0 for row in rows),
    }
    return {"run": run, "sites": rows}


_COLUMNS = (
    "site",
    "status",
    "queue_wait_s",
    "startup_s",
    "checks_s",
    "compute_s",
    "package_s",
    "upload_s",
    "site_total_s",
    "uplink_bytes",
    "received_bytes",
    "throughput_mib_s",
    "latency_s",
    "fetch_retries",
    "clock_offset_bound_s",
)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize a run's telemetry: per-site stage times, bytes and failures."
    )
    parser.add_argument("telemetry", type=Path, help=f"a {FILENAME} written by a driver")
    parser.add_argument("--tsv", type=Path, default=None, help="also write the site table here")
    args = parser.parse_args(argv)

    summary = summarize(json.loads(args.telemetry.read_text(encoding="utf-8")))
    lines = ["\t".join(_COLUMNS)]
    for row in summary["sites"]:
        lines.append("\t".join(_cell(row.get(column)) for column in _COLUMNS))
    table = "\n".join(lines) + "\n"
    sys.stdout.write(table)
    run = summary["run"]
    sys.stdout.write(
        "\nrun: " + ", ".join(f"{key}={_cell(value)}" for key, value in run.items()) + "\n"
    )
    if args.tsv is not None:
        args.tsv.write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
