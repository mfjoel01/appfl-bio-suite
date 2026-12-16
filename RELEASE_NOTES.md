# Unreleased

A site now sets up its endpoint once. New experiments and fixes reach it as releases
installed in place, and every run checks first that each site has what the experiment
needs. A site can also generate its own synthetic data from the federation's seed, so a
new endpoint can run an experiment with nothing handed to it. Additive: no pin in
`constraints.txt` moves.

## Synthetic sites

- **An experiment can declare a `synthetic` block** in `federation.yaml`
  (`seed`, `profile`, `heterogeneity`). Before each run every site generates its own
  bundle from the federation's seed and its own id, so nothing is handed to a site and a
  site that joins later gets its data the same way. Supported for fine-mapping, GWAS and
  heart disease. See [synthetic sites](docs/coordinator/synthetic-sites.md).
- The seed fixes the shared truth (causal variants, effect sizes, the true classifier).
  Each site draws its own individuals, and its site-level random effects (size, ancestry
  mix, prevalence, covariate shift, noise) scale with `heterogeneity`. Any of them can be
  pinned per site. Adding a site changes no other site's data.
- The coordinator builds its own copy from the same specs. That copy holds the answer
  key and DRS registry, and it is checked against every site's checksums before APPFL
  starts. A mismatch stops the run, and `synthetic_sites.json` records the outcome.
- A site writes only into a missing, empty, or previously generated `data_dir`
  (default `<output_dir>/synthetic_data`), never over other files.
- **`appfl-bio-suite synthetic plan | build`** shows each site's spec, and builds the
  coordinator's copy for inspection or a pooled baseline.
- Heart disease on synthetic data is no longer capped at FLamby's four centers.

## Bundled sample data

- **`run <experiment> --sample-data`** runs any of the four experiments on small
  synthetic inputs shipped in the wheel, with no download and no federation file.
- The heart-disease, GWAS and fine-mapping samples are the synthetic-site generators'
  output at seed 42. `scripts/build_sample_data.py` rebuilds them byte for byte, and the
  release check holds both archives to `scripts/sample-data.sha256`. The fine-mapping
  sample's sites are `site-a` to `site-c`.

## Updating sites

- **`appfl-bio-suite site update [VERSION]`** installs a release into an existing
  runtime, in place: `--state` for one made by `join` or `site setup`, `--python` for an
  environment built by hand. The endpoint, its UUID, the service account and the bundle
  are untouched; the update is recorded in the state directory's `runtime.json`.
- It asks pip what the release would install before installing it. A release that only
  adds packages installs at once, with no restart. One that changes an installed
  package's version is a coordinated upgrade: it is refused, with nothing changed, unless
  `--core` is given, and the command then prints how this site restarts its endpoint.
  `--dry-run` shows the plan alone.
- The release's own `constraints.txt` is read from its wheel, so an update needs only the
  package index, or a wheel passed with `--wheel`.
- **Every site installs the new `[site]` extra**, the union of every experiment's site
  libraries, so a runtime set up for one experiment runs the others. A test fails when an
  experiment's shipped code imports something `[site]` does not provide.
- A site already onboarded can join another experiment with its existing endpoint:
  [updating sites](docs/coordinator/updating-sites.md) describes the `federation.yaml`
  entry and what to agree with the partner first.
- **Sites on 0.3.3 get `site update` once** by installing this release in their bootstrap
  environment and running `bootstrap/bin/appfl-bio-suite site update X.Y.Z --state
  <state>`; from then on the runtime's own copy does it.

## Checking sites before a run

- **`run` probes every site at once before dispatching** and stops the launch if one
  has a different Python minor version, a skewed serialization-critical pin, a missing
  module that the experiment's shipped code imports, or an unreadable `data_dir`. Other
  differences are warnings. A site still waiting in its scheduler queue does not stop
  the launch. `--skip-site-check` and `--site-check-timeout` control it.
- What a site must provide is read from the experiment's shipped modules, so a new
  experiment needs no list kept by hand. The site's suite version is reported, never
  required: shipped code does not use it.
- What each site ran is saved as `site_runtime.json` beside the run's telemetry.
- **`endpoint smoke` reports each site's versions** and fails on the same problems.

## Fine-mapping over GA4GH TES

- **`run fine-mapping --driver tes` runs.** It used to stop at "no TES service URL"
  however complete `federation.yaml` was, because nothing wrote the TES settings the
  driver reads. They now reach it, a TES site no longer needs a Globus Compute endpoint,
  and a site missing its service, bundle or outputs URL is refused before anything is
  written.
- **The TES client reads a conformant server's poll.** It required `executors` in every
  task it read, and TES 1.1's MINIMAL view, which a poll asks for, carries only `id` and
  `state`. Against Funnel or TESK the first poll would have failed.
- **`tes_bundle_url`** per site, for a service that cannot stage `drs://` inputs (TES
  leaves them undefined; Funnel and TESK resolve none). The bundle's DRS identity still
  travels in the task's tags and is re-checked by the site stage.
- **`tes_token_env`** per site, since each partner's service issues its own token.
- The driver asks each service for its service-info before submitting and refuses one
  that is not TES 1.x. After the tasks finish it re-hashes each payload against the
  checksums the site stage now records, since TES reports none.
- `ga4gh_provenance.json` gains `executed`: which service ran each site's task, its task
  id, times and exit code. The same record is written to `tes/executions.json`.
- **`ga4gh tes serve`** runs a local TES 1.1 server that executes tasks as processes, for
  testing and demonstrating the TES path. Given a DRS registry it resolves `drs://`
  inputs. It is not a sandbox. A new test runs the fine-mapping site stage as TES tasks
  through it and checks that the result equals the serial run's.

# appfl-bio-suite 0.3.3

Fixes from the first live single-user site, a cloud VM running Ubuntu 24.04, each of
which stopped or misled the onboarding as written in 0.3.2. And a record of where a
fine-mapping run's time and bytes go, which a deployment report needs and which cannot
be reconstructed after the run.

## Onboarding

- **Activation no longer reports a dead endpoint as started.** Globus Compute launches
  its interchange as bare `globus-compute-endpoint`, so an endpoint started by absolute
  path, without the runtime on `PATH`, registered and then died. `site activate` printed
  its UUID anyway. Activation now puts the runtime first on `PATH`, waits to see the
  endpoint stay up, and fails with the log's location if it does not.
- **The generated systemd unit keeps the endpoint running.** It sets `PATH`, and the
  single-user configuration now sets `detach_endpoint: false`. Before, the endpoint
  daemonized under `Type=simple`, systemd saw a clean exit, and the service went
  inactive with nothing to restart. **Re-run `site activate` and reinstall the unit on a
  0.3.2 single-user site.**
- The printed systemd hand-off stops the background copy as the service account, not
  as root, which could not see the endpoint.
- **Credentials are checked before anything is configured.** Activation asks Globus
  Auth whether the client ID and secret belong together and says which field is the
  client ID (the Client UUID, not the project UUID or a secret's ID). A value still
  wrapped in the guide's `<...>` is refused by name. The guide shows bare values, and
  `join` names the credentials file it expects.
- **`appfl-bio-suite site check-data BUNDLE`** loads the staged data with the task's own
  arguments. The command the GWAS and fine-mapping guides printed passed only a
  directory, so a cohort that declares data-use terms was refused as if the data were
  wrong.
- `site setup` and `join` name the remedy when `python3.12` cannot create an environment
  (Ubuntu 24.04 without `python3.12-venv`), and the guide checks for it first.
- **`texttable` is pinned to 1.7.1.** `globus-compute-endpoint list` crashes with any
  later release. `torchvision`, `wandb` and `contourpy` are pinned so pip stops
  backtracking through them on every install.
- The partner guide's commands use the bundle's real filename, the fine-mapping guide
  covers a `.zip` delivery and states the space needed, and a link to a guide that is
  not in the bundle is gone.
- **The onboarding ZIP carries one setup path.** `experiment package` no longer ships
  Part 1's manual endpoint guide, worker template, identity mapping, validator or
  config block. Part 1's template activated a hand-made conda environment under the same
  filename `site setup` writes for its own runtime, so a partner copying it ran workers
  in an environment nothing had verified. The experiment guide is now `1-<experiment>.md`
  and describes the `join` setup; FLamby is installed into the prepared runtime.
  `partner-bundle` still writes the manual bundle.
- **Sites can be added to an experiment at any time.** A bundle's experiment digest
  covers the shared settings and its own site entry, not the other sites or
  `secure_aggregation` (which lists them). Adding, removing or registering another site
  no longer stops a partner who has not registered yet from registering.
- `bundle_manifest.json` records each file's SHA-256 and the bundle digest a receipt
  carries, so a ZIP can be matched to a fresh packaging and to a partner's
  `registration.json`.
- `experiment register` accepts a site that names its own `service_account`. It
  compared the receipt with the experiment's default account, which the bundle had
  never recorded for that site, so every such site was refused.
- **A batch-scheduled site's job length is configurable.** Every generated Slurm or PBS
  endpoint asked for 30 minutes, and a full fine-mapping sweep at 50,000 individuals
  takes longer: the task was killed with the job. A site entry's `walltime: "HH:MM:SS"`
  is now the bundle's suggestion, and the partner can change it in `site.yaml`; 30
  minutes remains the default. A local site takes none.

## Run telemetry

- **Run telemetry.** The serial and Globus Compute drivers write `run_telemetry.json`
  beside the run's logs, also when a run fails: each task's dispatch and receipt, each
  site's own stage times (worker pool start, data checks, moments, packaging), the
  spooled-result fetch with its throughput, round trips and retries, the coordinator's
  decode, aggregation, fit and output times, and every failure with its cause and class.
  `python -m appfl_bio_suite.core.telemetry` summarizes it per site. Sites send their
  timings as task metadata only when the coordinator asks (`telemetry` in the client
  config, set by `run`), beside the payload rather than in it: the aggregated moments are
  byte-for-byte unchanged. `fed_fm_site_summary.csv` gains `UPLINK_BYTES`. **This changes
  the shipped trainer and loader.**
- `fine_mapping_workers` in the fine-mapping experiment sets how many processes the
  coordinator fits instances with (one by default). It is the coordinator's own
  resource, so it is left out of the bundle digest and can change without new bundles.

## Upgrading from 0.3.2

Every site in a federation runs the same release, and the shipped trainer and loader
changed. Upgrade partners first and the coordinator last
(`docs/coordinator/releasing.md`), then regenerate partner bundles with 0.3.3: a partner
installs the version its bundle names. A single-user site set up with 0.3.2 must re-run
`site activate` and reinstall the systemd unit. Federation files need no change.

## Installation

Python 3.12 is required:

```bash
python -m pip install "appfl-bio-suite[all]==0.3.3" \
    -c https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.3/constraints.txt
```

Coordinator scripts, example configurations and `federation.yaml.example` are not in the
wheel. Take them from the `v0.3.3` tag. The MultiSuSiE backend is installed as described
for 0.3.2, from the `v0.3.3` tag's `requirements-multisusie.txt`.

# appfl-bio-suite 0.3.2

Cross-site fine-mapping over Globus Compute, and onboarding for sites with no root and
no batch scheduler. Found while preparing a cloud-VM site; none of it had been exercised
end to end before.

- **Fine-mapping results now come back.** Globus Compute endpoints refuse task results
  over 10 MiB, and one fine-mapping locus already exceeds that, so 0.3.1 could not
  complete a cross-site run. A site whose payload is over 6 MiB now keeps it in
  `output_dir/spool/` and returns a small handle. The Globus Compute driver reads it back
  through the same endpoint and credentials in 6 MiB chunks, verifies the sha-256 the
  site reported, deletes the site's copy, and aggregates the payload unchanged. `run`
  enables this for the Globus Compute driver only; serial and TES runs keep the inline
  payload. **This changes the shipped trainer.**
- **Single-user endpoints through the bundle.** A site entry may declare
  `endpoint_mode: single-user`. Its bundle tells `join` so, and `site activate` then runs
  as the service account (never root). It takes the site's Globus service-account client
  from a 0600 file, starts a single-user endpoint, prints its UUID, and writes a systemd
  unit. `experiment register --site-credentials` probes it as that client.
- **`scheduler: local`** runs workers on the endpoint host itself, for cloud VMs and
  workstations. No account or queue is asked for.
- **Mixed credential routes.** A routing manifest entry may say
  `"coordinator_login": true` for one endpoint, so a site you reach with your own login
  can share a run with service-account sites. An endpoint with no route is still refused.
- Bundles whose specification exceeds 1 MB (any DRS-verified fine-mapping cohort of
  realistic size) are read from their ZIP; the limit is now 64 MB.
- `site setup` no longer requires the data to be staged first; activation and
  verification still check it.
- A missing scheduler setting is named, rather than reported as a pattern mismatch.
- `bundle_manifest.json` no longer records an unrelated repository's commit when the
  suite is installed from PyPI into a virtual environment inside one.

## Upgrading from 0.3.1

Every site in a federation runs the same release, and the shipped trainer changed.
Upgrade partners first and the coordinator last (`docs/coordinator/releasing.md`), then
regenerate partner bundles: a bundle cut with 0.3.1 refuses to set up under 0.3.2. The
experiment digest now includes each site's `endpoint_mode`, so registrations must use
bundles generated by 0.3.2. Federation files need no change: `endpoint_mode` defaults to
`multi-user` and `scheduler` to `slurm`, as before.

## Installation

Python 3.12 is required:

```bash
python -m pip install "appfl-bio-suite[all]==0.3.2" \
    -c https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.2/constraints.txt
```

Coordinator scripts, example configurations and `federation.yaml.example` are not in the
wheel. Take them from the `v0.3.2` tag.

The MultiSuSiE backend is pinned to a validated upstream revision, which PyPI metadata
cannot carry, so it is installed alongside the extra:

```bash
python -m pip install "appfl-bio-suite[multisusie]==0.3.2" \
    -r https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.2/requirements-multisusie.txt \
    -c https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.2/constraints.txt
```

FLamby and the PLINK/SuSiEx binaries keep their documented separate installation
procedures.

# appfl-bio-suite 0.3.1

A packaging and documentation release. The modules shipped to partner workers and all
dependency pins are unchanged from 0.3.0.

- Partner bundles install the suite from PyPI at this exact version,
  `appfl-bio-suite[<extras>]==0.3.1`, instead of from the Git tag. A bundle built with
  `--wheel` still installs the wheel it carries.
- `preflight --check pins` works from any directory. With no `constraints.txt` in the
  working directory or a checkout, it checks against the copy packaged in the wheel.
- When the MultiSuSiE or network-map extra is missing, the error gives the PyPI install
  command with this release's constraints.
- The README, coordinator guides, experiment runbooks and website install from PyPI. A
  test fails if a documented install command names any other release.

## Upgrading from 0.3.0

Every site in a federation runs the same release. Upgrade partners first and the
coordinator last (`docs/coordinator/releasing.md`), then regenerate partner bundles: a
bundle cut with 0.3.0 refuses to set up under 0.3.1.

## Installation

Python 3.12 is required:

```bash
python -m pip install "appfl-bio-suite[all]==0.3.1" \
    -c https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.1/constraints.txt
```

Coordinator scripts, example configurations and `federation.yaml.example` are not in the
wheel. Take them from the `v0.3.1` tag.

The MultiSuSiE backend is pinned to a validated upstream revision, which PyPI metadata
cannot carry, so it is installed alongside the extra:

```bash
python -m pip install "appfl-bio-suite[multisusie]==0.3.1" \
    -r https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.1/requirements-multisusie.txt \
    -c https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.1/constraints.txt
```

FLamby and the PLINK/SuSiEx binaries keep their documented separate installation
procedures.

# appfl-bio-suite 0.3.0

This release adds portable partner onboarding, a MultiSuSiE inference backend, and
fixed-roster secure aggregation for fine-mapping. It is also the suite's first release
on [PyPI](https://pypi.org/project/appfl-bio-suite/0.3.0/), with the same version as
the Git release.

- Generate portable partner bundles and use guided setup and readiness checks.
- Configure service-account endpoints for independently administered sites, with per-site service account overrides.
- Select SuSiEx or MultiSuSiE inference over the same APPFL fine-mapping payloads.
- Use fixed-roster secure pooling with both fine-mapping backends.
- Verify GA4GH DRS nested bundle checksums and handle resilient TES execution with concurrent site cancellation.
- Reproduce GWAS polygenic scores independently of the host's BLAS reduction order.
- Install versioned wheels with packaged partner guides, templates, and consent data.

DNA methylation remains a single-machine experimental workflow. Local and CI tests
do not establish live cross-site endpoint readiness; run the documented partner
readiness checks before a federation.
