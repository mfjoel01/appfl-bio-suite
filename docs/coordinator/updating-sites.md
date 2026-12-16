# Updating sites

A site sets up its endpoint once. After that, a new experiment or a fix reaches it as a
new release of the suite, installed in place with one command. The endpoint, its UUID,
the service account and the identity mapping do not change.

## Why an update is enough

Nothing a task runs at a site comes from the site's own copy of the suite. APPFL reads
each experiment's shipped modules (`dataset.py`, `trainer.py`, `model.py`) on the
coordinator and sends their source with every task, and the suite's probes travel as
source too. `tests/test_shipped_modules.py` keeps it that way: shipped code may not import
`appfl_bio_suite`.

So a site's install supplies libraries and nothing else:

- the Globus Compute stack, `appfl`, `torch`, `numpy` and `dill`, which must match the
  coordinator's exactly or payloads stop deserializing; and
- the libraries the shipped code imports.

Every site installs the `[site]` extra, the union of every experiment's site libraries,
so a site set up for one experiment can already run the others. A new experiment whose
code needs a library no site has fails
`tests/test_site_runtime.py::test_the_site_extra_provides_everything_shipped_code_imports`
until the library is added to its partner extra, and so to `[site]`.

## Two kinds of release

**Additive.** No package already installed at a site changes version: the release adds
packages, or changes only the suite. Sites install it whenever they like, with no
restart and no coordination, and a site that has not updated keeps running every
experiment whose libraries it already has.

**Core.** An installed package changes version: in practice, an existing line in
`constraints.txt` moved. Every site moves together with the coordinator, following
[the pin upgrade procedure](releasing.md#upgrading-a-pin), and each endpoint restarts.

`site update` tells the two apart from pip's own dry-run of the install, so a site
cannot install a core release by accident: without `--core` it lists what would change
and stops with nothing changed. To classify a release before announcing it, compare
`constraints.txt` with the previous tag, or run `site update --dry-run` against a
runtime of the previous release.

## Rolling out a release

1. Publish it ([releasing.md](releasing.md)).
2. Ask each site to run, as the account that ran setup and between runs:

   ```bash
   <state>/runtime/bin/appfl-bio-suite site update X.Y.Z --state <state>
   ```

   A site set up by hand from Part 1 runs `appfl-bio-suite site update X.Y.Z --python
   "$(which python)"` with its environment active instead. For a core release, both add
   `--core` and then restart the endpoint as the command prints.
3. Check where every site stands:

   ```bash
   appfl-bio-suite endpoint smoke --experiment <name>
   ```

   Each site reports its suite and library versions, and fails if it lacks a pinned
   version, a module the experiment's code imports, or read access to its `data_dir`.

`run` repeats that check before dispatching anything (below), so a site that has not
updated stops the launch by name rather than failing a round.

### Sites on 0.3.3 or earlier

Those releases have no `site update`. A site gets it once by installing the new release
into any Python 3.12 environment other than its runtime, such as the bootstrap
environment from onboarding, and running that copy against the runtime:

```bash
bootstrap/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  "appfl-bio-suite==X.Y.Z"
bootstrap/bin/appfl-bio-suite site update X.Y.Z --state <state>
```

From then on the runtime's own copy does it.

## Adding an experiment at a site that is already onboarded

A site that already runs an endpoint for one experiment needs no new bundle, endpoint or
account for the next. In `federation.yaml`, list the site under the new experiment with:

- `endpoint_uuid`: its existing endpoint;
- `service_account`: the account that endpoint maps to, when it is not the new
  experiment's default (otherwise smoke tests warn that identity mapping is not working);
- `data_dir` and `output_dir`: where the new experiment's data and outputs go.

Then send the site the experiment's data guide (`1-<experiment>.md` from
`experiment package`) and its data. The site skips `join`. If it is on an older release
than the one the experiment needs, it runs `site update`. Confirm with
`endpoint smoke --experiment <new>` and launch.

The same account then reads both experiments' data. That is the boundary the
[endpoint-sharing evaluation](endpoint-sharing-evaluation.md) recommends, one per site
per federation, but it is the partner's decision. Agree it with them first. Where the
two experiments have different data permissions, onboard the new one as its own
endpoint and account instead.

## The check before every run

For the Globus Compute driver, `run` probes every site of the experiment at once,
before dispatching anything, and holds each to:

| Check | On failure |
| --- | --- |
| Python minor version equals the coordinator's | stops the launch |
| `globus-compute-sdk`, `globus-compute-endpoint`, `globus-sdk`, `dill`, `appfl`, `torch`, `numpy` match the coordinator's pins | stops the launch |
| the other runtime pins (`parsl`, `click`, ...) match | warning |
| every module the experiment's shipped code imports resolves | stops the launch |
| those modules' versions match the pins | warning |
| `data_dir` exists and the worker can read it | stops the launch |
| the worker runs as the site's service account | warning |

The site's suite version is reported, never required. The probes go out together and
start each site's worker job. An idle job stays up for two minutes, so when every site
answers promptly the run's first tasks reuse it; a site that answered long before the
slowest one may queue again for the run. A site that has not answered within
`--site-check-timeout` (600 s) is waiting in its scheduler queue, and the run launches
anyway, since its tasks would wait in the same queue. `--skip-site-check` launches
without the check.

What each site ran is written as `site_runtime.json` beside the run's
`run_telemetry.json`.

## Giving an updated site something to run

A site that has the experiment's code still needs its data. To run without distributing
any, give the experiment a `synthetic` block: before the run each site generates its own
bundle from the federation's seed, and sites differ by as much as you choose. See
[synthetic sites](synthetic-sites.md).

## What an update does not do

- **Change Python.** A different minor version needs a new runtime: package a new bundle.
- **Install FLamby.** It is installed by hand, as its guide describes; `[site]` brings
  only what it imports.
- **Stage data.** Each experiment's data is still placed by the site.
- **Re-register the site.** A site registers with the release its bundle names. If it
  updated before registering, `experiment register` refuses the version: package a new
  bundle at the current release.

## Validation boundary

`tests/test_site_update.py` and `tests/test_site_runtime.py` fake pip and the endpoints.
Beyond them, `site update` was run with real pip against a runtime that `site setup` had
built from the published 0.3.3 release with only the fine-mapping extra:

- an additive test release added 22 packages, changed none, and installed in under a
  minute with no restart; the runtime's own CLI then verified, and the older CLI refused
  the updated installation and named the right executable;
- a test release that moved one pin was refused with nothing changed, then installed
  with `--core`, printing that site's restart command;
- the probe, run in that runtime, found everything the fine-mapping and GWAS site code
  imports, and reported FLamby as missing.

No live endpoint was involved. The check `run` makes has not yet been exercised against
real partner endpoints.
