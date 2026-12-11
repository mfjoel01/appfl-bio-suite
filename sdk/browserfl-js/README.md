# @appfl/browserfl-sdk

APPFL's JavaScript SDK for browser-based federated learning platforms. It is the site's side of a federation: it
makes every network call a site makes, through the platform's FL API and short-lived signed
object-store links. The site's Wasm module does the training. The SDK never reads a model
file, and the browser never talks to APPFL.

Status: version 0.1.0, milestone 0. It is tested against a local stand-in of the platform FL
API, `python -m appfl_bio_suite.browserfl serve-mock`, not against a real platform.

## The five calls

The names follow APPFL's client calls, so page code stays the same when the coordinator
moves from one merge job per round (step 1) to a long-running APPFL server (step 2).

| Call | APPFL equivalent | What it does |
| --- | --- | --- |
| `getConfiguration()` | `GetConfiguration` | Round, base version, training settings, whether this site is selected |
| `getGlobalModel(configuration)` | `GetGlobalModel` | Gets a signed link, downloads version N, checks its sha256 |
| `updateGlobalModel(configuration, update, info)` | `UpdateGlobalModel` | Gets two upload links, uploads the update and then `meta.json`, marks the site done |
| `getStatus(round)` / `waitForRound(round)` | client-driven polling | Where the round stands; poll until merged or failed |
| `invokeCustomAction(name, body)` | `InvokeCustomAction` | Extras, such as a data readiness report or leaving the federation |

`participate(trainer)` runs the whole loop: wait for a round this site is selected for,
download, train, upload, wait for the merge, repeat.

## Use in a page

```ts
import { SiteClient } from "@appfl/browserfl-sdk";

const client = SiteClient.http({
  baseUrl: "https://browserfl.example.org",
  federationId: "methylation-pilot",
  getToken: () => platformSession.token(),   // the user's platform login
});

// The trainer is the page's own code around the Wasm module. It receives version N as
// bytes and returns the update as bytes, in the federation's model format.
async function trainer(model: Uint8Array, configuration) {
  const t0 = performance.now();
  wasm.loadModel(model);                    // copy JS -> Wasm memory
  const t1 = performance.now();
  const sampleCount = wasm.train(configuration.training);
  const t2 = performance.now();
  const update = wasm.saveModel();          // copy Wasm memory -> JS
  const t3 = performance.now();
  return {
    update,
    sampleCount,                            // or null if the site cannot share a count
    localSteps: wasm.steps(),
    timingsMs: { copy_in: t1 - t0, train: t2 - t1, copy_out: t3 - t2 },
  };
}

const run = await client.participate(trainer, { pollMs: 5000 });
```

Sites that do not join the federation run the pipeline offline and never load the SDK.

## What it guarantees

- **Model files are checked.** A downloaded model whose size or sha256 differs from the
  round's `model` reference is refused before the trainer sees it.
- **Uploads follow the protocol.** The SDK writes the update, then `meta.json`, then calls
  `complete`. `meta.json` names the base version, so the merge job can reject stale updates.
- **Failures are typed.** Every error is a `SiteError` with `status`, `code` (the API's
  error code where there is one) and `retryable`. Network errors, 408, 429, 5xx and
  retryable API errors are retried with exponential backoff (3 retries by default).
- **Timings are recorded.** Each round records `model_link`, `download`, `verify`, the
  trainer's own steps, `hash`, `upload_links`, `upload_update`, `upload_meta`, `complete`
  and `wait_for_merge`. The trainer's steps also go to the coordinator in `meta.json`, for
  the hello world's benchmark and later for compute-aware scheduling.

## If the platform's real API differs

`HttpTransport` speaks the routes proposed in `docs/coordinator/browserfl/README.md`. If
the platform's API differs, implement the `Transport` interface (eight methods) for it and pass
it to `new SiteClient(transport)`. Nothing else changes.

## Wire documents

`src/types.ts` mirrors the JSON Schema files in `schemas/`, which are generated from the
Python definitions in `appfl_bio_suite.browserfl.schema`. The Python test suite fails if the
two drift.

## Model files

`decodeSafetensors` and `encodeSafetensors` read and write the hello world's model format
for trainers that want them. They apply the same checks as the Python codec, and files cross
between the two byte for byte (tested). A platform with its own model format reads it in its
trainer and adds a matching codec to the merge job.

## In a browser

`examples/browser/site.html` is a site page. It loads the built SDK and a 97-byte Wasm
module (`nudge-wasm.js`, assembled by hand so the demo needs no toolchain) that stands in
for the platform's trainer. The page copies the weights into Wasm memory, the module changes
every float32 in place, and the page copies them back out. The kernel is not training; the
copies are what the page measures. `window.benchmarkCopies([1, 16, 64])` times the same
copies at larger sizes.

`tests/test_browserfl_browser.py` opens four such pages in headless Chromium, on a different
origin from the API, and runs two rounds of the methylation federation through the APPFL
merge job.

Measured on 2026-12-07 in headless Chromium 140 on a cluster login node (median of the
rounds; browser timers are coarse below 1 ms):

| Step | Methylation MLP, 159 KB |
| --- | --- |
| download (localhost) | 6.3 ms |
| copy into Wasm | 0.1 ms |
| kernel pass | 0.4 ms |
| copy out of Wasm | 0.2 ms |
| upload update (localhost) | 21.0 ms |

| Size | Copy in | One kernel pass | Copy out |
| --- | --- | --- | --- |
| 1 MB | 0.1 ms | 0.3 ms | 1.0 ms |
| 16 MB | 1.8 ms | 3.6 ms | 17.5 ms |
| 64 MB | 6.1 ms | 14.8 ms | 68.0 ms |

Copying in runs at about 10 GB/s, and copying out (`slice`, which allocates) at about
1 GB/s. A 64 MB model's copies cost about as much as a few passes over its weights, and far
less than uploading 64 MB from a site. These are server-CPU numbers, not a hospital laptop.

## Develop

Node 22.18 or later runs the TypeScript sources directly.

```bash
node --test test/*.test.ts          # unit tests
node scripts/build.mjs              # dist/*.js for browsers, by stripping types
npx -p typescript@5.8.3 tsc -p .    # type-check (needs npm)
```

From the repository root, `pytest tests/test_browserfl_sdk.py` also runs the SDK against the
Python merge job: three Node sites complete a two-round federation over HTTP. The browser
run needs a Chromium and Playwright:

```bash
PLAYWRIGHT_MODULE=/path/to/playwright-core CHROMIUM_EXECUTABLE=/path/to/chrome \
BROWSERFL_BROWSER_REPORT=browser.json pytest tests/test_browserfl_browser.py
```

To try a page by hand, run the mock federation, build, serve this folder, and open
`examples/browser/site.html?api=...&federation=...&token=...` with a token it prints:

```bash
python -m appfl_bio_suite.browserfl serve-mock --out local/browserfl-mock --port 8765
node scripts/build.mjs && python -m http.server 8000
```
