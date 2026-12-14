"""The TES path for real: a TES 1.1 server that runs commands, and the run that uses it.

Until this file, the TES path had never run a command. The driver's tests use a stub that
returns canned states, and that is how ``run fine-mapping --driver tes`` came to stop at
"no TES service URL" whatever ``federation.yaml`` said: nothing wrote the settings the
driver reads. Three groups here:

* the local server speaks TES 1.1 -- service-info, the three views, list filters,
  cancel, bearer tokens, and staging inputs (file://, drs://, inline) and outputs;
* ``run --driver tes`` carries each site's service, bundle, outputs and token through to
  the driver, and refuses an incomplete site before anything is written;
* slow: the fine-mapping site stage runs as TES tasks against the local server and the
  result equals the serial run's, statistic for statistic.
"""

from __future__ import annotations

import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

from appfl_bio_suite.core.config import load_federation
from appfl_bio_suite.core.experiments import repo_root
from appfl_bio_suite.core.ga4gh.tes import (
    TesClient,
    TesError,
    TesTask,
    check_service,
    execution_record,
    storage_covers,
)
from appfl_bio_suite.core.ga4gh.tes_server import LocalTesService, serve

EXAMPLE = repo_root() / "federation.yaml.example"


def _start(service: LocalTesService, token: str | None = None):
    httpd = serve(service, port=0, token=token)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


@pytest.fixture
def local_tes(tmp_path):
    service = LocalTesService(tmp_path / "work", storage_roots=[tmp_path])
    httpd, url = _start(service)
    yield TesClient(url), tmp_path
    httpd.shutdown()
    httpd.server_close()


def _python(code: str, *args: str) -> dict:
    return {"image": "example.org/image:1", "command": [sys.executable, "-c", code, *args]}


def _task(executors, inputs=(), outputs=(), **extra) -> TesTask:
    return TesTask.model_validate(
        {"executors": list(executors), "inputs": list(inputs), "outputs": list(outputs), **extra}
    )


def _run(client: TesClient, task: TesTask, timeout: float = 60) -> TesTask:
    return client.wait(client.create_task(task), poll_seconds=0.05, timeout_seconds=timeout)


# -- the server speaks TES 1.1 ---------------------------------------------------


def test_service_info_says_tes_1_1_and_names_its_storage(local_tes):
    client, root = local_tes
    info = client.service_info()
    assert info["type"] == {"group": "org.ga4gh", "artifact": "tes", "version": "1.1.0"}
    assert info["storage"] == [root.resolve().as_uri()]
    assert check_service(info) == ([], [])


def test_a_task_stages_its_inputs_runs_and_stages_its_outputs(local_tes):
    client, root = local_tes
    (root / "in" / "dir").mkdir(parents=True)
    (root / "in" / "a.txt").write_text("alpha")
    (root / "in" / "dir" / "b.txt").write_text("beta")
    code = (
        "import pathlib, sys\n"
        "a, d, c, out = map(pathlib.Path, sys.argv[1:])\n"
        "(out / 'nested').mkdir(parents=True, exist_ok=True)\n"
        "(out / 'nested' / 'result.txt').write_text("
        "a.read_text() + (d / 'b.txt').read_text() + c.read_text())\n"
        "print('done')\n"
    )
    task = _task(
        # Container paths as arguments: the server rewrites them to where it staged things.
        [_python(code, "/data/a.txt", "/data/dir", "/config/c.json", "/out")],
        inputs=[
            {"path": "/data/a.txt", "url": (root / "in" / "a.txt").as_uri()},
            {"path": "/data/dir", "url": (root / "in" / "dir").as_uri(), "type": "DIRECTORY"},
            {"path": "/config/c.json", "content": "gamma"},
        ],
        outputs=[{"path": "/out", "url": (root / "results").as_uri(), "type": "DIRECTORY"}],
    )
    finished = _run(client, task)

    assert finished.state == "COMPLETE", finished.logs
    assert (root / "results" / "nested" / "result.txt").read_text() == "alphabetagamma"
    attempt = finished.logs[0]
    assert attempt["logs"][0]["exit_code"] == 0
    assert attempt["logs"][0]["stdout"].strip() == "done"
    assert [entry["path"] for entry in attempt["outputs"]] == ["/out/nested/result.txt"]
    assert attempt["outputs"][0]["size_bytes"] == str(len("alphabetagamma"))


def test_the_views_leave_out_what_the_specification_says_they_leave_out(local_tes):
    client, _ = local_tes
    task = _task(
        [_python("print('hello')")], inputs=[{"path": "/config/c.json", "content": "inline"}]
    )
    task_id = client.create_task(task)
    client.wait(task_id, poll_seconds=0.05, timeout_seconds=60)
    path = f"/ga4gh/tes/v1/tasks/{task_id}"

    assert set(client._request("GET", f"{path}?view=MINIMAL")) == {"id", "state"}
    basic = client._request("GET", f"{path}?view=BASIC")
    assert "content" not in basic["inputs"][0]
    assert "system_logs" not in basic["logs"][0]
    assert "stdout" not in basic["logs"][0]["logs"][0]
    full = client._request("GET", f"{path}?view=FULL")
    assert full["inputs"][0]["content"] == "inline"
    assert full["logs"][0]["logs"][0]["stdout"].strip() == "hello"
    with pytest.raises(TesError, match="400"):
        client._request("GET", f"{path}?view=EVERYTHING")


def test_a_poll_reads_the_minimal_view_which_carries_only_id_and_state(local_tes):
    """The client used to require `executors` in every task it read, so its first poll of
    a conformant server failed: TES 1.1's MINIMAL view, which `wait` asks for, has none."""
    client, _ = local_tes
    task_id = client.create_task(_task([_python("pass")]))
    polled = client.get_task(task_id, view="MINIMAL")
    assert polled.id == task_id and polled.state and polled.executors == []


def test_a_failing_command_is_an_executor_error_unless_its_error_is_ignored(local_tes):
    client, _ = local_tes
    failing = _python("import sys; sys.exit(3)")
    after = _python("print('second')")

    stopped = _run(client, _task([failing, after]))
    assert stopped.state == "EXECUTOR_ERROR"
    assert [entry["exit_code"] for entry in stopped.logs[0]["logs"]] == [3]

    carried_on = _run(client, _task([{**failing, "ignore_error": True}, after]))
    assert carried_on.state == "COMPLETE"
    assert [entry["exit_code"] for entry in carried_on.logs[0]["logs"]] == [3, 0]


def test_a_cancelled_task_stops_running(local_tes):
    client, _ = local_tes
    task_id = client.create_task(_task([_python("import time; time.sleep(300)")]))
    deadline = time.time() + 30
    while client.get_task(task_id).state != "RUNNING" and time.time() < deadline:
        time.sleep(0.05)

    started = time.time()
    client.cancel_task(task_id)
    finished = client.wait(task_id, poll_seconds=0.05, timeout_seconds=30)
    assert finished.state == "CANCELED"
    assert time.time() - started < 20, "the process was waited out rather than stopped"


def test_an_input_outside_the_servers_storage_is_refused(local_tes, tmp_path_factory):
    client, _ = local_tes
    outside = tmp_path_factory.mktemp("outside") / "x.txt"
    outside.write_text("not yours")
    task = _task([_python("pass")], inputs=[{"path": "/data/x", "url": outside.as_uri()}])
    finished = _run(client, task)
    assert finished.state == "SYSTEM_ERROR"
    assert "outside this server's storage" in finished.logs[0]["system_logs"][0]


def test_a_drs_input_is_staged_only_when_the_server_can_resolve_it(tmp_path):
    """TES leaves drs:// inputs undefined. Without a registry the failure says so."""
    from appfl_bio_suite.core.ga4gh.drs import build_registry

    data = tmp_path / "sim" / "site-a" / "data"
    data.mkdir(parents=True)
    (data / "site_manifest.tsv").write_text("IID\nperson-1\n")
    registry = build_registry(tmp_path / "sim", hostname="drs.test.org")
    uri = registry.by_name("site-a").self_uri
    code = "import pathlib, sys; print(pathlib.Path(sys.argv[1], 'site_manifest.tsv').read_text())"
    task = _task(
        [_python(code, "/data/bundle")],
        inputs=[{"path": "/data/bundle", "url": uri, "type": "DIRECTORY"}],
    )

    blind = LocalTesService(tmp_path / "blind", storage_roots=[tmp_path])
    resolving = LocalTesService(tmp_path / "drs", storage_roots=[tmp_path], drs_registry=registry)
    for service, expected in ((blind, "SYSTEM_ERROR"), (resolving, "COMPLETE")):
        httpd, url = _start(service)
        try:
            finished = _run(TesClient(url), task)
        finally:
            httpd.shutdown()
            httpd.server_close()
        assert finished.state == expected
        if expected == "SYSTEM_ERROR":
            assert "tes_bundle_url" in finished.logs[0]["system_logs"][0]
        else:
            assert "person-1" in finished.logs[0]["logs"][0]["stdout"]


def test_a_token_is_required_when_the_server_sets_one(tmp_path, monkeypatch):
    service = LocalTesService(tmp_path / "work", storage_roots=[tmp_path])
    httpd, url = _start(service, token="per-site-secret")
    try:
        monkeypatch.delenv("SITE_A_TES_TOKEN", raising=False)
        with pytest.raises(TesError, match=r"401[\s\S]*\$SITE_A_TES_TOKEN"):
            TesClient(url, token_env="SITE_A_TES_TOKEN").service_info()
        monkeypatch.setenv("SITE_A_TES_TOKEN", "per-site-secret")
        info = TesClient(url, token_env="SITE_A_TES_TOKEN").service_info()
        assert info["type"]["artifact"] == "tes"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_listing_filters_by_name_state_and_tag_and_pages(local_tes):
    client, _ = local_tes
    for name, tags in (("fm-a", {"site": "a"}), ("fm-b", {"site": "b"}), ("other", {})):
        _run(client, _task([_python("pass")], name=name, tags=tags))

    def names(query: str) -> list[str]:
        payload = client._request("GET", f"/ga4gh/tes/v1/tasks?view=BASIC&{query}")
        return sorted(task["name"] for task in payload["tasks"])

    assert names("name_prefix=fm-") == ["fm-a", "fm-b"]
    assert names("tag_key=site&tag_value=b") == ["fm-b"]
    assert names("tag_key=site") == ["fm-a", "fm-b"]
    assert names("state=COMPLETE") == ["fm-a", "fm-b", "other"]
    first = client._request("GET", "/ga4gh/tes/v1/tasks?page_size=2")
    assert len(first["tasks"]) == 2
    rest = client._request("GET", f"/ga4gh/tes/v1/tasks?page_token={first['next_page_token']}")
    assert len(rest["tasks"]) == 1 and "next_page_token" not in rest


# -- what the client checks and records -------------------------------------------


def test_a_service_that_is_not_tes_1_is_refused_and_an_old_one_noted():
    drs = {"type": {"group": "org.ga4gh", "artifact": "drs", "version": "1.5.0"}}
    assert check_service(drs)[0]
    assert check_service({"type": {"group": "org.ga4gh", "artifact": "tes", "version": "2.0"}})[0]
    errors, warnings = check_service({"name": "a TES 1.0 server", "storage": []})
    assert not errors and warnings


def test_storage_covers_a_path_beneath_it_and_nothing_that_merely_shares_its_prefix():
    assert storage_covers(None, "file:///data/fm") is None
    assert storage_covers(["file:///data/fm"], "file:///data/fm/site-a") is True
    assert storage_covers(["file:///data/fm/"], "file:///data/fm") is True
    assert storage_covers(["file:///data/fm"], "file:///data/fm-old/site-a") is False
    assert storage_covers(["s3://"], "s3://bucket/key") is True


def test_an_execution_record_names_the_service_the_task_and_its_exit_codes():
    task = TesTask.model_validate(
        {
            "id": "t-1",
            "state": "COMPLETE",
            "executors": [{"image": "x", "command": ["true"]}],
            "logs": [
                {
                    "start_time": "2026-12-14T10:00:00Z",
                    "end_time": "2026-12-14T10:05:00Z",
                    "logs": [{"exit_code": 0}],
                    "outputs": [{"url": "file:///o/x", "path": "/out/x", "size_bytes": "3"}],
                }
            ],
        }
    )
    info = {"name": "Funnel", "version": "0.11", "doc": "not recorded"}
    record = execution_record("http://tes.test", info, task)
    assert record["service"] == {"name": "Funnel", "version": "0.11"}
    assert (record["task_id"], record["state"], record["exit_codes"]) == ("t-1", "COMPLETE", [0])
    assert record["end_time"] == "2026-12-14T10:05:00Z" and record["attempts"] == 1


# -- run --driver tes carries federation.yaml through to the driver --------------------


def _tes_federation(tmp_path):
    fed = load_federation(EXAMPLE)
    exp = fed.experiment("fine-mapping")
    fed.ga4gh.tes.url = "http://tes.test:8000"
    for entry in exp.sites:
        # A TES site needs no Globus Compute endpoint; that is the point of the path.
        entry.endpoint_uuid = None
        entry.tes_bundle_url = f"file:///shared/bundles/{entry.client_id}"
        entry.tes_outputs_url = f"file:///shared/out/{entry.client_id}"
    return fed, exp


def test_a_tes_run_carries_each_sites_service_bundle_outputs_and_token(tmp_path):
    from appfl_bio_suite.core.launch import apply_tes, resolve_run

    fed, exp = _tes_federation(tmp_path)
    first, last = exp.sites[0], exp.sites[-1]
    first.tes_token_env = "FIRST_SITE_TES_TOKEN"
    last.tes_url = "http://another-tes.test"

    run = resolve_run(fed, "fine-mapping", allow_unregistered=True)
    apply_tes(fed, "fine-mapping", run.server_config)
    tes = run.server_config["server_configs"]["aggregator_kwargs"]["ga4gh"]["tes"]

    assert set(tes["sites"]) == {entry.client_id for entry in exp.sites}
    assert tes["sites"][first.client_id]["token_env"] == "FIRST_SITE_TES_TOKEN"
    assert tes["sites"][last.client_id]["url"] == "http://another-tes.test"
    for entry in exp.sites:
        site = tes["sites"][entry.client_id]
        assert site["bundle_url"] == entry.tes_bundle_url
        assert site["outputs_url"] == entry.tes_outputs_url
    assert tes["timeout_seconds"] == fed.ga4gh.tes.timeout_seconds
    # Names of variables only; a token value in a config file would end up in provenance.
    assert "per-site-secret" not in str(tes)


def test_a_tes_run_with_an_incomplete_site_is_refused_before_anything_is_written(tmp_path):
    from appfl_bio_suite.core.launch import apply_tes, resolve_run

    fed, exp = _tes_federation(tmp_path)
    exp.sites[0].tes_outputs_url = None
    run = resolve_run(fed, "fine-mapping", allow_unregistered=True)
    with pytest.raises(ValueError, match=rf"{exp.sites[0].client_id}: needs an outputs URL"):
        apply_tes(fed, "fine-mapping", run.server_config)


# -- slow: fine-mapping over TES equals the serial run ------------------------------

# Statistics only: runtime_s is wall clock, and `error` is empty on one path and NaN on
# the other while carrying no result.
_EXCLUDED_COLUMNS = {"runtime_s", "error", "backend"}


def _binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    vendored = Path("vendor") / "bin" / name
    return str(vendored.resolve()) if vendored.is_file() else None


@pytest.mark.slow
def test_fine_mapping_over_tes_equals_the_serial_run(tmp_path):
    """The site stage as TES tasks, staged by DRS URI, aggregated by the TES driver."""
    import json

    import numpy as np
    import pandas as pd

    from appfl_bio_suite.core.config import TesService
    from appfl_bio_suite.core.drivers import serial_driver, tes_driver
    from appfl_bio_suite.core.ga4gh.drs import DrsRegistry
    from appfl_bio_suite.core.ga4gh.trs import write_registry
    from appfl_bio_suite.core.launch import apply_tes, resolve_run, write_run_configs
    from appfl_bio_suite.core.loopback import loopback_federation
    from appfl_bio_suite.experiments.fine_mapping.simulation import load_scenario, run_simulation

    binaries = {name: _binary(name) for name in ("SuSiEx", "plink")}
    if None in binaries.values():
        pytest.skip(f"fine-mapping binaries unavailable: {binaries}")

    data = tmp_path / "sim"
    run_simulation(load_scenario("ci-tiny"), data)
    fed = loopback_federation("fine-mapping", data_root=data, out_root=tmp_path / "loopback")
    exp = fed.experiment("fine-mapping")
    _, pin = write_registry(tmp_path / "trs", image="localhost/appfl-bio-suite:test")
    exp.ga4gh.tool = pin

    service = LocalTesService(
        tmp_path / "tes-work",
        storage_roots=[data, tmp_path / "tes-out"],
        drs_registry=DrsRegistry.load(data / "drs_registry.json"),
    )
    httpd, url = _start(service)
    fed.ga4gh.tes = TesService(url=url, poll_seconds=0.2, timeout_seconds=900)
    for entry in exp.sites:
        assert entry.drs_uri, "the simulation registers every site's bundle"
        entry.tes_outputs_url = (tmp_path / "tes-out" / entry.client_id).as_uri()

    def configs(name: str, driver: str):
        run = resolve_run(fed, "fine-mapping", allow_unregistered=True)
        if driver == "tes":
            apply_tes(fed, "fine-mapping", run.server_config)
        aggregator = run.server_config["server_configs"]["aggregator_kwargs"]
        aggregator.update(
            output_dir=str(tmp_path / name),
            susiex_binary=binaries["SuSiEx"],
            plink_binary=binaries["plink"],
            make_figures=False,
        )
        server, clients = write_run_configs(run, tmp_path / f"configs-{name}")
        return ["--server-config", str(server), "--client-config", str(clients)]

    try:
        assert tes_driver.main(configs("over-tes", "tes")) == 0
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert serial_driver.main(configs("serial", "serial")) == 0

    def results(name: str) -> pd.DataFrame:
        table = pd.read_csv(tmp_path / name / "data" / "fed_fm_results.tsv", sep="\t")
        key = ["locus_id", "architecture_id", "replicate"]
        return table.sort_values(key).reset_index(drop=True)

    over_tes, serial = results("over-tes"), results("serial")
    assert len(over_tes) == len(serial) > 0
    compared = [c for c in over_tes.columns if c in serial.columns and c not in _EXCLUDED_COLUMNS]
    mismatched = []
    for column in compared:
        left, right = over_tes[column], serial[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            same = np.array_equal(
                left.to_numpy(dtype=float), right.to_numpy(dtype=float), equal_nan=True
            )
        else:
            same = left.astype(str).equals(right.astype(str))
        if not same:
            mismatched.append(column)
    assert not mismatched, f"the TES path and the serial path disagree on {mismatched}"

    provenance = json.loads(
        (tmp_path / "over-tes" / "data" / "ga4gh_provenance.json").read_text(encoding="utf-8")
    )
    executed = provenance["executed"]
    assert set(executed) == {entry.client_id for entry in exp.sites}
    for entry in exp.sites:
        record = executed[entry.client_id]
        assert record["state"] == "COMPLETE" and record["exit_codes"] == [0]
        assert record["outputs_verified"] is True
        assert record["service"]["type"]["artifact"] == "tes"
        # The site computed over the object the coordinator dispatched, by DRS identity.
        assert provenance["dispatched"]["tes"]["sites"][entry.client_id]["drs_uri"] == entry.drs_uri
    assert "executions" not in provenance["dispatched"]
