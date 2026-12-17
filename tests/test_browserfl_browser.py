"""The JS SDK in a real browser: four Chromium pages run the methylation federation.

Each page loads the built SDK and a small Wasm module that stands in for the platform's trainer.
The SDK makes the calls, the weights go into Wasm memory and back, and the APPFL merge job
merges the four updates. The run records the JS<->Wasm copy times the hello world asks for.

Skipped unless PLAYWRIGHT_MODULE (a playwright-core folder) and CHROMIUM_EXECUTABLE are set,
as for tests/browser/. Set BROWSERFL_BROWSER_REPORT to a path to keep the timings as JSON.
"""

import functools
import json
import os
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
from test_browserfl_sdk import NODE, SDK

from appfl_bio_suite.browserfl import layout
from appfl_bio_suite.browserfl.api import MockPlatformApi, serve
from appfl_bio_suite.browserfl.daemon import DaemonSettings, LocalDaemon
from appfl_bio_suite.browserfl.formats import get_codec
from appfl_bio_suite.browserfl.schema import AppflSettings
from appfl_bio_suite.browserfl.storage import LocalStore

PLAYWRIGHT = os.environ.get("PLAYWRIGHT_MODULE")
CHROMIUM = os.environ.get("CHROMIUM_EXECUTABLE")
pytestmark = pytest.mark.skipif(
    NODE is None or not PLAYWRIGHT or not CHROMIUM,
    reason="needs Node >= 22.13, PLAYWRIGHT_MODULE and CHROMIUM_EXECUTABLE",
)


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return


def test_browser_sites_train_in_wasm_and_complete_the_methylation_federation(tmp_path):
    from appfl_bio_suite.browserfl.methylation import MethylationFederation, site_ids
    from appfl_bio_suite.experiments.methylation.pipeline import load_config

    subprocess.run([*NODE, "scripts/build.mjs"], cwd=SDK, check=True, capture_output=True)
    federation = MethylationFederation.build(load_config("ci-tiny"))
    counts = federation.sample_counts()
    nudges = {site: 0.001 * (i + 1) for i, site in enumerate(site_ids())}
    store = LocalStore(tmp_path / "bucket")
    daemon = LocalDaemon(
        store,
        DaemonSettings(
            federation_id="methylation-browser",
            sites=site_ids(),
            rounds=2,
            appfl=AppflSettings(
                aggregator_kwargs={"client_weights_mode": "sample_size"}, min_sites=4
            ),
            merge_runner="inline",
        ),
        federation.training,
    )
    codec = get_codec("safetensors")
    daemon.initialize(codec.encode(federation.initial_state))
    api = MockPlatformApi(daemon, {f"token-{site}": site for site in site_ids()})
    api_server = serve(api)
    pages = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(SDK)))
    threading.Thread(target=pages.serve_forever, daemon=True).start()
    stop = threading.Event()
    threading.Thread(target=daemon.run, args=(stop, 0.05), daemon=True).start()
    sites = {
        site: {"token": f"token-{site}", "nudge": nudges[site], "samples": counts[site]}
        for site in site_ids()
    }
    try:
        completed = subprocess.run(
            [
                *NODE,
                "test/browser/run.mjs",
                "--page",
                f"http://127.0.0.1:{pages.server_address[1]}/examples/browser/site.html",
                "--api",
                api.base_url,
                "--federation",
                "methylation-browser",
                "--sites",
                json.dumps(sites),
                "--benchmark",
                "1,16,64",
            ],
            cwd=SDK,
            capture_output=True,
            text=True,
            timeout=600,
            env={**os.environ},
        )
    finally:
        stop.set()
        api_server.shutdown()
        pages.shutdown()
    assert completed.returncode == 0, completed.stderr[-3000:]
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    if os.environ.get("BROWSERFL_BROWSER_REPORT"):
        Path(os.environ["BROWSERFL_BROWSER_REPORT"]).write_text(json.dumps(report, indent=2) + "\n")

    assert report["consoleErrors"] == {site: [] for site in site_ids()}
    for site, page in report["sites"].items():
        assert page["error"] is None, page["error"]
        run = page["result"]
        assert run["siteId"] == site and run["federationState"] == "finished"
        assert [r["newVersion"] for r in run["rounds"]] == [1, 2]
        assert {"copy_in", "train", "copy_out", "download", "upload_update"} <= set(
            run["rounds"][0]["timingsMs"]
        )
    assert daemon.state == "finished" and daemon.current_version == 2
    total = sum(counts.values())
    step = sum(counts[s] * nudges[s] for s in site_ids()) / total
    published = codec.decode(store.read(layout.model_key(2)))
    for name, initial in federation.initial_state.items():
        assert torch.allclose(published[name], initial + 2 * step, atol=1e-5), name
    assert [row["mb"] for row in report["benchmark"]] == [1, 16, 64]
