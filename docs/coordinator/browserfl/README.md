# Browser federation

Running APPFL on a hosted platform where each site trains in the browser. Sites run a
WebAssembly (Wasm) trainer on their own files, and only the model update leaves the browser.
The platform hands out short-lived links to its object storage. A platform scheduler, called
the daemon here, opens rounds and starts a batch job that merges the updates.

APPFL plugs in at the merge first (step 1), and later at the decision of when to merge
(step 2). Milestone 0 (hello world) runs end to end on one machine: Python sites, Node sites
using the JavaScript SDK ([`sdk/browserfl-js/`](../../../sdk/browserfl-js/)), and Chromium
pages that hold the weights in Wasm memory. Nothing has run on a real platform yet.

## From a fresh clone

This needs Python 3.12, and Node 22.18 or later for the JavaScript SDK. Until it is merged,
the code is on the `feat/browser-federation` branch.

```bash
git clone -b feat/browser-federation https://github.com/mfjoel01/appfl-bio-suite.git
cd appfl-bio-suite
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[methylation,dev]" -c constraints.txt

python -m appfl_bio_suite.browserfl hello-world --out local/browserfl-hello --parity
pytest tests/test_browserfl_*.py
cd sdk/browserfl-js && node --test test/*.test.ts
```

Everything here runs on CPU. On Linux, pip installs the CUDA build of torch, so the
environment comes to about 8 GB; in a test on 2026-12-14 the clone and install took 7
minutes. The hello world then took 41 s and ended by reporting that the published model and
the in-process federated model are identical. Its full report is in
`local/browserfl-hello/report/REPORT.md` (`local/` is ignored by git). `pytest` passed 64 tests
and skipped the Chromium one, which needs Playwright (see
[`sdk/browserfl-js/README.md`](../../../sdk/browserfl-js/README.md)), and the SDK's 15 unit
tests passed under Node 24.

## What is built

All Python code is in [`src/appfl_bio_suite/browserfl/`](../../../src/appfl_bio_suite/browserfl/).

| Module | Role | On a platform it is |
| --- | --- | --- |
| `schema.py` | The wire schema: `round.json`, `meta.json`, `result.json` and the API responses. Unknown fields are refused. | The contract both sides code against |
| `layout.py` | Where every file lives in the federation's bucket | The S3 key layout |
| `merge.py` | The step 1 merge job, engine `appfl` | The platform's batch merge job |
| `aggregation.py` | APPFL aggregation for a job that lives one round | Part of the merge job |
| `formats.py` | Model codecs: safetensors, plus any format a platform registers | Part of the merge job |
| `storage.py` | Local folder or S3 prefix | Part of the merge job |
| `methylation.py` | The methylation experiment wired to the schema, coordinator side and site side | The site side is what the Wasm trainer must do |
| `daemon.py`, `api.py`, `client.py` | Local stand-ins for the platform's daemon, its FL API and a site browser | Platform code; these only let a round run locally |
| `hello.py` | Milestone 0 runner and timing report | Not deployed |

JSON Schema versions of every document are in
[`sdk/browserfl-js/schemas/`](../../../sdk/browserfl-js/schemas/). A test fails if they drift
from `schema.py`. Regenerate them with
`python -m appfl_bio_suite.browserfl export-schemas sdk/browserfl-js/schemas`.

### Run the hello world

```bash
python -m appfl_bio_suite.browserfl hello-world --out local/browserfl-hello --parity
```

This builds the `ci-tiny` methylation scenario (240 synthetic patients, 512 CpGs, 3 classes,
four sites). It then runs three rounds through every federation file. The merge job runs as
a subprocess, the same command a batch job would run. `--parity` also runs the in-process
methylation experiment and checks that both produce the same federated model. The report is
written to `report/REPORT.md` and `report/hello-world.json`.

Result on 2026-12-07: the published model is bit-for-bit identical to the in-process
experiment's federated model. Validation balanced accuracy at 512 CpGs rose from 0.33
(version 0) to 0.94 (version 3). The sites were Python threads on one machine, so the
timings show protocol overhead, not browser or network cost.

The JS↔Wasm copies were measured in headless Chromium with the methylation model (159 KB):
0.1 ms in and 0.2 ms out, against 21 ms to upload the same update on localhost. At 64 MB
the copies take 6 ms in and 68 ms out. Details are in the SDK README. The Wasm kernel in
those pages stands in for a trainer and does not train.

A merge job started as a fresh process spent about 4 s importing APPFL and 5 s importing
torch from a shared cluster file system. A container on local disk should start much
faster; the job reports `import_appfl` separately so this can be checked on a real platform.

To join the mock federation from other clients, such as the SDK examples, run
`python -m appfl_bio_suite.browserfl serve-mock --out local/browserfl-mock`. It prints the
API's address and one token per site.

### Run the merge job

```bash
python -m appfl_bio_suite.browserfl.merge \
    --manifest s3://BUCKET/FEDERATION/rounds/r000012/round.json \
    --result   s3://BUCKET/FEDERATION/rounds/r000012/result.json --region REGION
```

Without flags, the job reads `MANIFEST_URI`, `RESULT_URI` and `AWS_REGION` from the
environment, which is how a batch job definition usually passes them. It exits 0 when the
round merged and 1 when it failed with `result.json` explaining why. It exits 2 only when it
could not write `result.json`.

### Bucket layout

```
federation.json                         daemon state (local stand-in only)
models/v000011/model.bin                published version 11, and model.json beside it
rounds/r000012/round.json               written by the daemon when the round opens
rounds/r000012/updates/site-a/update.bin
rounds/r000012/updates/site-a/meta.json
rounds/r000012/output/model.bin         candidate version 12
rounds/r000012/output/appfl-state.bin   FedAdam, FedYogi, FedAdagrad or FedAvgM state
rounds/r000012/result.json              written last; the daemon watches for it
```

Keys inside documents are relative to the federation root, so a federation folder can move
between buckets without rewriting its records.

### Platform FL API, as proposed

The platform owns the real API. `api.py` serves this proposal so the SDK can be built and
tested without one. Every call carries the site's platform session as a bearer token.

| Route | Returns | SDK call |
| --- | --- | --- |
| `GET  /api/fl/v1/federations/{fid}/configuration` | `browserfl.configuration` | `getConfiguration()` |
| `POST /api/fl/v1/federations/{fid}/rounds/{r}/model-link` | signed GET link | `getGlobalModel()` |
| `POST /api/fl/v1/federations/{fid}/rounds/{r}/upload-links` | two signed PUT links | `updateGlobalModel()` |
| `POST /api/fl/v1/federations/{fid}/rounds/{r}/complete` | `browserfl.status` | `updateGlobalModel()` |
| `GET  /api/fl/v1/federations/{fid}/rounds/{r}/status` | `browserfl.status` | `getStatus()` |
| `POST /api/fl/v1/federations/{fid}/actions/{name}` | `browserfl.action` | `invokeCustomAction()` |

Upload links are issued only for the caller's own two files in a round that is open, the way
S3 presigned URLs would be scoped. The daemon checks `meta.json` against the round and the
update's sha256 when a site calls `complete`.

## Diagrams

Both parse in Mermaid 11. Renders are in [diagrams/rendered/](diagrams/rendered/).

| File | What it shows |
| --- | --- |
| [full_round_with_js_sdk.mmd](diagrams/full_round_with_js_sdk.mmd) | A whole round in step 1, including the browser and the JS SDK |
| [long_running_appfl_server.mmd](diagrams/long_running_appfl_server.mmd) | Step 2: a long-running APPFL server decides when to merge |

![Full round with the JS SDK](diagrams/rendered/full_round_with_js_sdk.svg)

## Design

**Step 1: one stateless merge per round.** The merge job already holds every update, so it
builds an APPFL aggregator and calls `aggregate()` once, with no ServerAgent or scheduler.
It does three things a long-lived APPFL server would get for free:

- **Starts from version N.** Given no model, APPFL 1.10's aggregators seed their global
  state from the first site's upload. FedAvg comes out the same either way, but FedAdam and
  the other server optimizers would step from the wrong point. A test shows the difference.
- **Carries server-optimizer state.** FedAdam, FedYogi, FedAdagrad and FedAvgM state is
  saved after each round and restored from `appfl.state_in` before the next. Three one-shot
  jobs give exactly the result of one long-lived FedAdam aggregator.
- **Weights by sample count only when every site sent one.** Otherwise every site counts
  equally, and `result.json` says why. APPFL would mix the two schemes.

Each update must name its `base_version`; a stale update is rejected, not merged. Other
rejection reasons cover a wrong site, round, update kind or format, a sha256 or size
mismatch, a tensor mismatch, and NaN values. The round fails when fewer than
`appfl.min_sites` updates remain. Rolling back means switching the batch job back to the
platform's own merge engine.

**Step 2.** A long-running APPFL coordinator takes over the "is the round ready?" decision.
It runs FedBuff, making a new version after every K updates, and versions replace rounds.
FedCompass comes after FedBuff, because it assumes sites are always online.

## Open questions

- **A platform's own model format.** It is added as a codec with `register_codec`. Whether
  the platform's current merge averages parameters or sums counts decides between APPFL's
  built-in aggregators and `SumAggregator` (in `aggregation.py`). Until a codec is
  registered, a round that names the format fails with `format_unavailable`.
- **Gradients or weights?** Both are supported (`update_kind: weights` or `delta`); a
  federation has to pick one.
- **Sample counts:** can sites share a per-round sample count? FedAvg uses them as weights.
  The hello world's class weights come from pooled counts, which a real federation could
  not compute without sharing per-site class counts. The round file says so.
- **Login:** how the SDK authenticates depends on the platform's session.
- **Minimum sites:** APPFL's `SyncScheduler` has no minimum-sites option. Step 1 uses the
  daemon's check; step 2 uses FedBuff.

## To build

- [x] Wire schema, bucket layout and JSON Schema files
- [x] Step 1 merge job: FedAvg, FedAdam, FedYogi, FedAdagrad, FedAvgM, Sum; state between
      rounds; `result.json` last; local folder or S3
- [x] Hello world with Python sites: methylation MLP on synthetic data, timed, with parity
- [x] JS SDK in TypeScript, with the five calls above, tested against the mock API and the
      merge job from Node and from Chromium
- [x] JS↔Wasm copy timings in Chromium, with a stand-in Wasm kernel
- [ ] The same run with a platform's own Wasm trainer, on its staging system
- [ ] A codec for the platform's own model format
- [ ] Merge job container image and batch job definition
- [ ] Step 2: long-running coordinator with FedBuff, and a daemon that watches versions

## Re-rendering the diagrams

```bash
curl -sSfLo /tmp/mermaid.min.js https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js
BROWSER_TOOLS=<playwright-core + browsers folder> \
  node tools/render_mermaid.js /tmp/mermaid.min.js diagrams/rendered diagrams/*.mmd
```

Mermaid 11 doesn't accept `rgba()` in a `box` header, so use `box transparent`. `rect`
blocks accept `rgba()`.
