"""The JS SDK against the Python side: its own tests, schema drift, and JS sites in a federation.

Needs a Node that runs TypeScript files directly (>= 22.18, or 22.6 with a flag). Set
BROWSERFL_NODE to pick one; the Node tests are skipped when none is found. The schema-drift
test needs no Node.
"""

import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
import torch

from appfl_bio_suite.browserfl import layout
from appfl_bio_suite.browserfl.api import MockPlatformApi, serve
from appfl_bio_suite.browserfl.daemon import DaemonSettings, LocalDaemon
from appfl_bio_suite.browserfl.formats import decode_safetensors, encode_safetensors, get_codec
from appfl_bio_suite.browserfl.schema import (
    AppflSettings,
    MergeResult,
    TrainingSettings,
    json_schemas,
    loads,
)
from appfl_bio_suite.browserfl.storage import LocalStore

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk" / "browserfl-js"


def _node() -> list[str] | None:
    candidate = os.environ.get("BROWSERFL_NODE") or shutil.which("node")
    if not candidate:
        return None
    try:
        version = subprocess.run(
            [candidate, "--version"], capture_output=True, text=True, timeout=60, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    major, minor = (int(part) for part in version.lstrip("v").split(".")[:2])
    if (major, minor) >= (23, 6) or (major == 22 and minor >= 18):
        return [candidate]
    if (major, minor) >= (22, 13):
        return [candidate, "--experimental-strip-types"]
    return None


NODE = _node()
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node >= 22.13; set BROWSERFL_NODE")


def node(*args, cwd=SDK, timeout=300, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*NODE, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, check=check
    )


# ------------------------------------------------------------------ no Node needed


def _interfaces(source: str) -> dict[str, set[str]]:
    blocks = re.findall(r"export interface (\w+) \{\n(.*?)\n\}", source, re.S)
    return {name: set(re.findall(r"^  (\w+)\??:", body, re.M)) for name, body in blocks}


def test_typescript_types_match_the_json_schemas():
    interfaces = _interfaces((SDK / "src" / "types.ts").read_text())
    schemas = json_schemas()
    documents = {
        "SiteConfiguration": "configuration",
        "RoundStatus": "status",
        "Link": "link",
        "UploadLinks": "upload-links",
        "ActionResult": "action",
        "ApiError": "error",
        "UpdateMeta": "update",
    }
    for interface, name in documents.items():
        assert interfaces[interface] == set(schemas[name]["properties"]), interface
    definitions = schemas["configuration"]["$defs"]
    for nested in ("ModelRef", "TrainingSettings"):
        assert interfaces[nested] == set(definitions[nested]["properties"]), nested


# ------------------------------------------------------------------ with Node


@needs_node
def test_sdk_unit_tests_pass():
    result = node(
        "--test",
        *sorted(str(p.relative_to(SDK)) for p in (SDK / "test").glob("*.test.ts")),
        check=False,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


@needs_node
def test_safetensors_files_cross_between_python_and_js(tmp_path):
    state = {
        "w": torch.randn(3, 2),
        "half": torch.randn(4, dtype=torch.float16),
        "counts": torch.tensor([5, -6, 7]),
        "mask": torch.tensor([True, False, True]),
        "scalar": torch.tensor(1.5),
    }
    python_file = tmp_path / "python.safetensors"
    python_file.write_bytes(encode_safetensors(state, {"from": "python"}))
    index = json.dumps((SDK / "src" / "index.ts").as_uri())
    script = (
        f"import {{ decodeSafetensors, encodeSafetensors, fromFloat32 }} from {index};\n"
        "import { readFileSync, writeFileSync } from 'node:fs';\n"
        "const [input, again, fresh] = process.argv.slice(1);\n"
        "const { tensors, metadata } = decodeSafetensors(new Uint8Array(readFileSync(input)));\n"
        "writeFileSync(again, encodeSafetensors(tensors, metadata));\n"
        "const v = fromFloat32([2], new Float32Array([0.5, -2]));\n"
        "writeFileSync(fresh, encodeSafetensors({ v }, { from: 'js' }));\n"
    )
    again, fresh = tmp_path / "again.safetensors", tmp_path / "fresh.safetensors"
    node("--input-type=module", "-e", script, str(python_file), str(again), str(fresh))
    assert again.read_bytes() == python_file.read_bytes()
    tensors, metadata = decode_safetensors(fresh.read_bytes())
    assert metadata == {"from": "js"} and tensors["v"].tolist() == [0.5, -2.0]


@needs_node
def test_js_sites_complete_a_federation_through_the_merge_job(tmp_path):
    sites = {"site-a": (0.01, 10), "site-b": (0.02, 20), "site-c": (0.03, 30)}
    store = LocalStore(tmp_path / "bucket")
    daemon = LocalDaemon(
        store,
        DaemonSettings(
            federation_id="fed",
            sites=list(sites),
            rounds=2,
            appfl=AppflSettings(
                aggregator_kwargs={"client_weights_mode": "sample_size"}, min_sites=3
            ),
            merge_runner="inline",
        ),
        lambda number: TrainingSettings(local_epochs=1, batch_size=8, learning_rate=0.1),
    )
    codec = get_codec("safetensors")
    daemon.initialize(
        codec.encode({"w": torch.zeros(4, 3), "b": torch.zeros(3), "steps": torch.tensor([7])})
    )
    api = MockPlatformApi(daemon, {f"token-{site}": site for site in sites})
    server = serve(api)
    stop = threading.Event()
    threading.Thread(target=daemon.run, args=(stop, 0.05), daemon=True).start()
    try:
        processes = {
            site: subprocess.Popen(
                [
                    *NODE,
                    "examples/node-site.ts",
                    "--base-url",
                    api.base_url,
                    "--federation",
                    "fed",
                    "--token",
                    f"token-{site}",
                    "--nudge",
                    str(nudge),
                    "--sample-count",
                    str(count),
                    "--poll-ms",
                    "50",
                ],
                cwd=SDK,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for site, (nudge, count) in sites.items()
        }
        runs = {}
        for site, process in processes.items():
            out, err = process.communicate(timeout=300)
            assert process.returncode == 0, err[-2000:]
            runs[site] = json.loads(out.strip().splitlines()[-1])
    finally:
        stop.set()
        server.shutdown()
    assert daemon.state == "finished" and daemon.current_version == 2
    for site, run in runs.items():
        assert run["siteId"] == site and run["federationState"] == "finished"
        assert [r["round"] for r in run["rounds"]] == [1, 2]
        assert [r["newVersion"] for r in run["rounds"]] == [1, 2]
        assert {
            "download",
            "verify",
            "copy_in",
            "train",
            "copy_out",
            "upload_update",
            "complete",
        } <= set(run["rounds"][0]["timingsMs"])
    # Sample-count FedAvg of the nudges, twice: 2 * (10*0.01 + 20*0.02 + 30*0.03) / 60.
    published = codec.decode(store.read(layout.model_key(2)))
    assert torch.allclose(published["w"], torch.full((4, 3), 2 * 1.4 / 60), atol=1e-6)
    assert published["steps"].tolist() == [7]
    result = loads(MergeResult, store.read(layout.result_key(1)))
    assert result.weights_mode == "sample_size" and len(result.accepted) == 3
