# appfl-bio-suite

[![PyPI](https://img.shields.io/pypi/v/appfl-bio-suite)](https://pypi.org/project/appfl-bio-suite/)

Cross-silo **federated learning experiments in computational biology**, built on
[APPFL](https://github.com/APPFL/APPFL),
[hivewatch](https://github.com/APPFL/hivewatch) and
[Globus Compute](https://www.globus.org/compute).

Institutions train on their own data, on their own hardware, and return only results.
The standard multi-user deployment uses individual identities, with no shared credential,
VPN, or inbound network access.

> **Experimental: single-user service-account onboarding.** An opt-in prototype uses one service
> identity per site, with credentials held by that site and the coordinator. It is not
> yet the default or a production-ready replacement for multi-user endpoints.
> See the [trial guide](docs/coordinator/service-account-trial.md) and
> [design evaluation](docs/coordinator/endpoint-sharing-evaluation.md).

**→ [mfjoel01.github.io/appfl-bio-suite](https://mfjoel01.github.io/appfl-bio-suite/)** —
the project site, with a live preview of the [federation network
map](https://mfjoel01.github.io/appfl-bio-suite/network.html).

```
    YOU (coordinator)                          PARTNER SITES
    ┌──────────────┐
    │   driver     │ ──── task ────►    their cluster, their data
    │  aggregator  │ ◄─── result ───    (weights, or summary statistics)
    └──────────────┘
```

---

## The experiments

Fine-mapping also has a completed optional
[MultiSuSiE coordinator pipeline](docs/experiments/fine-mapping/MULTISUSIE.md) and
[matched-filter comparison against SuSiEx](docs/experiments/fine-mapping/MATCHED_RESULTS.md).
Use `run fine-mapping --backend susiex` or `--backend multisusie` with either the
local or remote driver; `--results-dir` keeps their outputs separate.
The [comparison report and figures](docs/experiments/fine-mapping/COMPARISON_FIGURES.md)
cover both methods across cohorts and filter policies.


Four experiments, one toolchain. The first three dispatch to partner sites; the fourth is
in development.

| | What it is | Data |
| --- | --- | --- |
| **[FLamby Fed-Heart-Disease](docs/experiments/flamby-heart-disease/ABOUT.md)** | Multi-round FedAvg on a public tabular benchmark with natural hospital splits | Partners download it; ~40 KB, CC BY 4.0 |
| **[Federated GWAS](docs/experiments/gwas/ABOUT.md)** | Single-round summary-statistic meta-analysis with polygenic-score evaluation | Simulated and distributed by the coordinator |
| **[Federated fine-mapping](docs/experiments/fine-mapping/ABOUT.md)** | Single-round cross-ancestry credible-set construction from per-site second moments — provably equal to a pooled fit, not an approximation of one. Governed by [GA4GH DUO, DRS, TRS and TES](docs/coordinator/ga4gh.md) | Simulated and distributed by the coordinator |
| **[Federated methylation](docs/experiments/methylation/ABOUT.md)** · *work in progress* | Multi-round FedAvg for methylation-based subtype classification on sparse, nanopore-like input, against pooled and local-only training. Currently a single-machine simulation | Synthetic, or open TCGA-LAML methylation data from the NCI GDC |

**Federated methylation is a work in progress.** All of its sites are simulated in one
process today, so there is no partner bundle or endpoint for it yet. Its results so far,
including one real-data run, are recorded as measured in its
[record of runs](docs/experiments/methylation/ABOUT.md#record-of-runs).

## Quickstart

Python 3.12 is required. Install the release from
[PyPI](https://pypi.org/project/appfl-bio-suite/0.3.3/), with the release's pinned
constraints:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install "appfl-bio-suite[all]==0.3.3" \
    -c https://raw.githubusercontent.com/mfjoel01/appfl-bio-suite/v0.3.3/constraints.txt
```

Always pin the exact version. Every site in a federation must run the same release, and
`-c` pins the rest of the dependency tree to the versions that release was tested with.

Prove the install works — a complete federation on one machine, no partners, no network,
and nothing to fill in first:

```bash
appfl-bio-suite simulate gwas --scenario ci-tiny --out /tmp/gwas-ci
appfl-bio-suite run gwas --config loopback --driver serial --data-root /tmp/gwas-ci
```

Results land in `local/output/gwas-loopback/` under the current directory. This is the
same pair of commands CI runs.

Then stand up a real federation. The example federation file, the fine-mapping binary
installers under `scripts/`, and the example configurations are not part of the wheel,
so take them from the matching release tag:

```bash
git clone --branch v0.3.3 https://github.com/mfjoel01/appfl-bio-suite.git
cd appfl-bio-suite
cp federation.yaml.example local/federation.yaml
$EDITOR local/federation.yaml
appfl-bio-suite preflight
```

To modify the suite, install from that checkout instead:
`pip install -e ".[all]" -c constraints.txt`. Fine-mapping with the SuSiEx backend also
needs two vendored binaries on `PATH`; the guide below covers both install routes.

**→ [docs/coordinator/new-federation.md](docs/coordinator/new-federation.md)** takes you
from here to a running experiment across institutions you recruit yourself.

### Run with bundled sample data

A build from this checkout includes small synthetic inputs for all four experiments in
the base wheel. After installing the checkout with `python -m pip install -e ".[all]" -c constraints.txt`,
run any of these commands from a writable directory. Each uses the local serial driver
and the packaged loopback configuration.

```bash
appfl-bio-suite run flamby-heart-disease --sample-data
appfl-bio-suite run gwas --sample-data
appfl-bio-suite run fine-mapping --sample-data
appfl-bio-suite run methylation --sample-data
```

| Experiment | Bundled inputs |
| --- | --- |
| Heart disease | Two sites, `Site1` and `Site2`, each with its own 13-feature records, binary labels and held-out set. Runs without the FLamby download. |
| GWAS | Two sites of 250 and 150 individuals, 600 variants, covariates and both phenotype replicates. |
| Fine-mapping | Three sites, `site-a` to `site-c`, of a few hundred individuals each with different ancestry mixes, 320 variants, three loci, illustrative data use terms and a coordinator answer key. The fit requires SuSiEx and PLINK on `PATH`. |
| Methylation | The `ci-tiny` cohort of 240 samples, 512 CpGs and three classes, with its checksum manifest. |

The heart-disease, GWAS and fine-mapping samples are the output of the same generators
that [synthetic sites](docs/coordinator/synthetic-sites.md) run, at seed 42, for the
plans in `core/synthetic.py`. `scripts/build_sample_data.py` rebuilds them byte for
byte, and a test fails if a generator stops reproducing them. Methylation uses
`synthetic_data` with seed 42. Every individual and measurement in these samples is
simulated.

The project MIT notice covers the original sample content. The fine-mapping
site profiles exercise consent checks using illustrative terms from the GA4GH
Data Use Ontology. Its vocabulary carries CC BY 4.0 attribution. [Distribution notices](LICENSE)

These samples exercise the loaders and local training or analysis pipelines.
The results go under `local/output/` in the working directory. For repeated methylation
runs, choose a fresh output directory with `--out-dir`. To inspect the inputs from a
base installation, use the Python API. The path points into the installed package.

```python
from appfl_bio_suite import sample_data_path

sample_dir = sample_data_path("gwas")
print(sorted(path.name for path in sample_dir.iterdir()))
```

### Synthetic sites

A federation's sites can also generate their own data. Give an experiment a `synthetic`
block in `federation.yaml`, and before each run every site writes its own bundle from the
federation's seed and its own id; the coordinator checks every file against its own copy
before anything trains. Sites hold different individuals and differ in size, ancestry
mix, prevalence and noise, by an amount the coordinator sets. A site that joins later
gets its data the same way, and the others' data does not change.

```yaml
experiments:
  fine-mapping:
    synthetic: {seed: 20261215, profile: small, heterogeneity: 0.5}
```

`appfl-bio-suite synthetic plan fine-mapping` shows what each site will hold.
[docs/coordinator/synthetic-sites.md](docs/coordinator/synthetic-sites.md) covers the
rest.

## The CLI

```
appfl-bio-suite preflight [--experiment X]          environment, pins, configs, endpoints
appfl-bio-suite endpoint status [SITE]              is it online
appfl-bio-suite endpoint smoke [SITE]               round-trip, and what the site runs
appfl-bio-suite identity validate <mapping.json>    catch mapping bugs offline, in a second
appfl-bio-suite simulate EXPERIMENT --scenario NAME  generate and split synthetic data
appfl-bio-suite run EXPERIMENT                      check every site, then run it
appfl-bio-suite experiment package EXPERIMENT ...   one onboarding ZIP per partner
appfl-bio-suite partner-bundle EXPERIMENT --site X  a partner's manual-setup bundle
appfl-bio-suite site update [VERSION] --state DIR   a partner moves to a new release, in place
appfl-bio-suite watch build | serve | export        the federation, on a map
appfl-bio-suite ga4gh duo | drs | trs | tes         data use, data objects, tools, tasks
```

---

## How it works

**One config file.** `federation.yaml` declares who you are, who your partners are, and
what each is doing. Every generator, config, document template and check reads from it.
Nothing in `src/` contains a coordinator identity, an endpoint UUID, or a site name, and
CI verifies that.

**Generated partner bundles, not templates.** `experiment package` emits a ZIP per
partner with their configuration fully resolved — their site ID, their data assignment,
*your* identity, their scheduler — plus their setup and data guides with no placeholders
left to interpret. `join` sets the site up from it. `partner-bundle` adds Part 1's files
for a partner building their endpoint by hand.

**A closed set for partner-facing content.** Bundles are built from `docs/partner/` and
nowhere else, enforced in code, so nothing outside that tree can reach a partner.

**Exact version pinning.** Every site runs byte-identical versions of the Globus Compute
stack. Skew does not fail at install time; it fails as a deserialization error several
rounds into a run on somebody else's cluster. `constraints.txt` pins it and
`preflight --check pins` verifies it.

**Failures that name the fix.** The
[troubleshooting registry](docs/coordinator/troubleshooting.md) is indexed by symptom and
gives the mechanism alongside the fix.

## GA4GH standards

The fine-mapping experiment is assembled out of four GA4GH specifications, each closing a
hole the design otherwise had.

| | | answers |
| --- | --- | --- |
| **DUO** | Data Use Ontology | May this site's data be used for this study? |
| **DRS** | Data Repository Service | Exactly which bytes did a site compute over? |
| **TRS** | Tool Registry Service | Exactly which tool version computed them? |
| **TES** | Task Execution Service | Run that tool, there, on those bytes. |

Together: *a named tool version, pinned by checksum, runs over content-addressed data
whose use terms permit the study that dispatched it.* Every clause of that sentence used
to be an assumption.

**A site enforces its own consent code.** Each bundle carries a `DATA_USE.json`, and the
site's worker matches it against the study the coordinator declared — refusing before it
opens a genotype file, on its own hardware, in the account it controls. The coordinator
runs the same check offline before dispatch, but that one only saves a queue wait.

**Bundles are content-addressed.** A sha-256 per file and a Merkle id over the set, so
"did this site run on the bundle I cut for it" is a string comparison. Without it, a site
running last month's bundle produces well-formed aggregates over the wrong individuals,
pools without complaint, and is wrong in no visible way.

**Results name the code that made them.** The tool pin covers the source of the two
modules APPFL ships to workers, is verified at launch, and is written into every run's
`ga4gh_provenance.json` alongside what each site attests to having actually done.

```bash
appfl-bio-suite ga4gh duo check --experiment fine-mapping   # will every site permit this?
appfl-bio-suite ga4gh drs register --data-root local/data/… # address the bundles
appfl-bio-suite ga4gh trs publish --out local/trs           # pin the tool
appfl-bio-suite ga4gh tes task --site X                     # what would run, as a document
```

All of it is opt-in per experiment: a `federation.yaml` with no `ga4gh` blocks produces
byte-identical configs to the ones it produced before any of this existed.

**→ [docs/coordinator/ga4gh.md](docs/coordinator/ga4gh.md)**

## The network map

Everyone in the federation — coordinator and partners alike — can open the same page:
every institution on a world map, which experiments each runs, what kind of data each
holds, how many samples they declared, and whether their endpoint is answering.

```bash
pip install "appfl-bio-suite[watch]==0.3.3" -c constraints.txt   # included in [all]

appfl-bio-suite watch build              # draw it from federation.yaml
appfl-bio-suite watch serve              # look at it locally
appfl-bio-suite watch export --out site/ # three static files anyone can host
appfl-bio-suite run gwas --watch         # a live run, on the same map
```

Built on [hivewatch](https://github.com/APPFL/hivewatch), APPFL's monitoring toolkit,
which supplies the event schema, the map format and the viewer.

**The map exists before any run does.** It is drawn from `federation.yaml` alone, so the
day the config names a partner, that partner is on the map — which is what makes it a
picture of the network rather than a dashboard for one job.

Site coordinates are declared in `federation.yaml`, never resolved from an IP address: a
partner's compute node has no outbound web access, and you already know where your
partners are. A site with no coordinates is reported as unplaced rather than drawn at a
guessed position. Service accounts, cluster paths, your Globus identity and (by default)
full endpoint UUIDs never reach the published page.

**→ [docs/coordinator/network-map.md](docs/coordinator/network-map.md)**

## Reproducibility

- **Every simulation run writes a manifest** recording the scenario, every seed, the suite
  commit, input and output checksums, and package versions.
  `simulate gwas --verify <manifest>` confirms a rerun mechanically.
- **The GWAS simulation is deterministic.** For a fixed seed, all 35 outputs are
  byte-identical, verified against recorded checksums.
- **Known limits are documented.**
  [docs/experiments/gwas/DATA.md](docs/experiments/gwas/DATA.md) states which input cohort
  is not regenerable, and what the shipped substitute does and does not reproduce.

## Documentation

Organized by audience.

| | |
| --- | --- |
| [docs/README.md](docs/README.md) | Index: which document, for whom, in what order |
| [docs/coordinator/](docs/coordinator/) | Running a federation |
| [docs/partner/](docs/partner/) | What a partner receives — a closed set |
| [docs/experiments/](docs/experiments/) | Per-experiment design, data, and runbooks |

## Requirements

Python 3.12. A Globus account. Partners willing to run a privileged process on their own
clusters.

Not required: a shared filesystem, a VPN, matching operating systems or schedulers, or
inbound network access.

## Licence

MIT. See [LICENSE](LICENSE) — and note the third-party terms recorded there for APPFL,
FLamby, and PGS Catalog data.

For automated partner setup, see [bundle-based onboarding](docs/coordinator/onboarding.md).
