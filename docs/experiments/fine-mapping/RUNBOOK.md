> Current protocol: [September scientific corrections and rerun](SCIENTIFIC_RERUN.md). Its validation gates have passed and the run is complete; the findings and limitations are in that document's [outcome section](SCIENTIFIC_RERUN.md#outcome--17-september-2026). Numerical results below that predate the rerun are historical.

# Fine-mapping — how to run it

Three things you can run, in increasing order of what they need.

| | needs | gives |
| --- | --- | --- |
| **Loopback** | nothing but the repo | the whole federation in one process, no network |
| **Centralized baseline** | a data package | the reference fit, all data in one place |
| **Federated** | a data package, or partners | the same fit, computed without pooling |

This runbook describes the default SuSiEx workflow. For the optional coordinator
backend, use the [MultiSuSiE guide](MULTISUSIE.md). Its full pipeline and
[matched-filter comparison](MATCHED_COMPARISON.md) are complete; see
[results](MATCHED_RESULTS.md) and [archived artifacts](MULTISUSIE_ARTIFACTS.md).
For either remote APPFL or local coordinator inference, set
`experiments.fine-mapping.fine_mapping_backend` to `susiex` (default) or `multisusie`.
The same choice can be overridden per run with `--backend susiex|multisusie`;
use `--results-dir` to keep the two runs separate.
See [MultiSuSiE configuration and outputs](MULTISUSIE.md#select-multisusie-for-an-appfl-federation).

For optional masking of site moments with either inference backend, see
[secure aggregation](SECURE_AGGREGATION.md). It requires a fixed roster, matching
ancestry/variant blocks, and worker-local pairwise keys.

## 1. Make a data package

```bash
appfl-bio-suite simulate fine-mapping --list-scenarios
appfl-bio-suite simulate fine-mapping --scenario ci-tiny --out /scratch/fm
```

`ci-tiny` runs in seconds and produces no meaningful genetics — it is for checking the
install. The published scenario needs a staged genotype pool and is not a single-process
job; see [DATA.md](DATA.md).

The package it writes is self-contained: per-site bundles, ground truth, selected loci,
and a run manifest. Record the **manifest hash alongside the commit** — the commit says
which code ran, the manifest says which data it ran on, and without both a run is not
reproducible.

## 2. Check before you launch

```bash
appfl-bio-suite preflight --experiment fine-mapping
```

Checks the environment and version pins, the generated configs, the endpoints, each
site's data where its `data_dir` exists on this machine, and the GA4GH settings: consent
terms, that every site's `drs_uri` resolves to a bundle in the registry, and the tool
pin. `--check data` or `--check ga4gh` runs one group. There is no `--data-root`: data
paths come from `federation.yaml`, and the loopback run below reads the package itself.

A `drs_uri` that does not resolve fails rather than warns: if a site computed over an
object other than the one the run's provenance claims, every number in the results table
is attributed to the wrong data.

## 3. Run it

```bash
# everything in one process — no network, no scheduler
appfl-bio-suite run fine-mapping --config loopback --driver serial --data-root /scratch/fm
```

For a real federation, point the config at your partners' endpoints and drop
`--driver serial`. Sharding is by locus; a run larger than one exchange can carry is split
with `locus_n_shards` / `locus_shard_index`.

The fits run in the driver process on the coordinator's machine, one process unless
`fine_mapping_workers` in the fine-mapping experiment says otherwise. The 79-locus
three-site design is 11,850 fits: about 20 minutes with 8 workers. The setting is the
coordinator's own and is not part of any bundle, so changing it needs no new bundles.

The coordinator-side stages that are **not** the federation — the centralized baseline,
the standalone federated driver, validation, QC, figures — go through:

```bash
scripts/fine-mapping/run_stage.py                       # list them
scripts/fine-mapping/run_stage.py centralized --config /scratch/fm/pipeline_config.yaml
scripts/fine-mapping/run_stage.py federated   --config /scratch/fm/pipeline_config.yaml \
    --n-shards 4 --shard-index 0
scripts/fine-mapping/run_stage.py federated   --config /scratch/fm/pipeline_config.yaml \
    --merge --n-shards 4
```

None of them contacts a partner. `scripts/fine-mapping/submit_polaris_*.pbs` wrap the
sharded versions for a scheduler; adapt the directive block to your own site.

## Participation arms

To ask what federating buys, run the same loci with different cohorts taking part:

```bash
python -m appfl_bio_suite.experiments.fine_mapping.arms \
    --base-config <pipeline_config.yaml> \
    --out-dir <arms/> \
    --arms anl,covenant,mbzuai,federation_50k,ld_borrowed \
    --federation-results <the all-sites fm_results.tsv>
```

It writes one config per arm, runs each through the **same** vendored driver, and merges
the results into `fm_results_by_arm.tsv` with an `arm` column. `--build-only` writes the
configs and stops, which is the cheap way to check what each arm's columns will be before
committing to a sweep.

Two arms are not plain site subsets and are worth knowing about:

- `federation_50k` down-samples every site to a third, stratified within site and
  ancestry, into a shadow `processed/` tree whose PLINK filesets are symlinks. It holds
  analyzed sample size at exactly 50,000 after ancestry exclusions. The corrected rerun
  uses three sampling seeds and five ancestry columns. Remaining differences are
  composition/participation effects, including differences in genetic signal and noise.
- `ld_borrowed` pairs one site's summary statistics with another's LD panel, restricted to
  the ancestries both hold. It is the shortcut the O(M²) uplink exists to avoid.

Then draw the comparison:

```bash
python -m appfl_bio_suite.experiments.fine_mapping.figures.render \
    --results <arms/>/fm_results_by_arm.tsv --by-arm <arms/>/fm_results_by_arm.tsv \
    --data-root <package> --out-dir <figures/>
```

## Reading the output

```
<out>/
├── data/
│   ├── fed_fm_results.tsv              one row per (locus, architecture, replicate)
│   ├── fed_fm_rollup_by_*.tsv
│   ├── fed_fm_site_summary.csv         what each site sent
│   ├── ga4gh_provenance.json           what was dispatched, what each site attests to
│   └── drs_outputs.json
├── graphs/                             figures, drawn in-process by the aggregator
└── logs/
```

Per instance, the columns that matter:

| Column | Meaning |
| --- | --- |
| `n_credible_sets` | how many credible sets SuSiEx returned |
| `cs_sizes_json` | their sizes — smaller is sharper resolution |
| `any_causal_captured` | did any credible set contain a true causal variant |
| `best_cs_size` | size of the smallest credible set that did |
| `causal_pip_max` | posterior inclusion probability of the true causal variant |
| `min_p_<ANCESTRY>` | best marginal p-value in that column — diagnose "no sets" here |
| `converged` | SuSiEx produced sets or PIPs at all |

`fed_fm_site_summary.csv` is the only place the per-site uplink and harmonization counts
survive a run. Its `UPLINK_BYTES` column is the tensor bytes the coordinator received
from each site.

### Where the time went

The serial and Globus Compute drivers write `run_telemetry.json` into the run's log
directory (`logging_output_dirname`), also when the run fails. It records every task's
dispatch and receipt by the coordinator's clock, the stage times each site reports by
its own clock (worker pool start, data checks, moment computation, packaging), the
chunked fetch of a spooled result (bytes, seconds, each read's round trip and every
retry with its cause), the coordinator's own stages (`decode_s`, `aggregation_s`,
`fit_s`, `outputs_s`), and each failure with its class: `consent_refusal`,
`bundle_mismatch`, `transfer_integrity`, `secure_aggregation_abort`, `timeout` or
`other`.

```bash
python -m appfl_bio_suite.core.telemetry <out>/logs/run_telemetry.json --tsv sites.tsv
```

prints one row per site:

| Column | Meaning |
| --- | --- |
| `queue_wait_s` | dispatch until the site's worker pool was running: endpoint start-up and scheduler queue. 0 when a pool was already up |
| `startup_s` | until the task's code began (worker start-up, or dispatch latency on a warm pool) |
| `checks_s`, `compute_s`, `package_s` | consent and bundle checks; the moments; masking and spooling |
| `upload_s` | the site's hand-back until the coordinator held the payload, including the chunked fetch |
| `site_total_s` | dispatch until the payload was held, on the coordinator's clock alone |
| `throughput_mib_s`, `latency_s` | fetch throughput, and the round trip of the smallest task (removing the spool file) |
| `clock_offset_bound_s` | nonzero when the site's events fall outside dispatch and receipt: the clocks differ by at least this |

`queue_wait_s`, `startup_s` and `upload_s` compare the two clocks and carry any offset
between them; the others are measured on one clock. Process start times come from
`/proc` and are good to about a second.

**An empty result is not a failure.** Where no signal is resolvable, returning no credible
set is the correct answer; it should concentrate at low heritability rather than spread
evenly across the design.

## Figures

The aggregator draws the paper-analogue set into `graphs/`. For everything —
exploratory figures over the package, and the federation-cost figures — use the batch
renderer:

```bash
python -m appfl_bio_suite.experiments.fine_mapping.figures.render \
    --results <out>/data/fed_fm_results.tsv \
    --data-root /scratch/fm \
    --out-dir <out>/figures
```

Only `--results` and `--out-dir` are required; each further input unlocks specific figures
and is skipped with a note when absent. Two are worth knowing about:

- `--detail-dir` — output of `figures.detail`, a sampled re-run that keeps SuSiEx's
  working directories. The results table summarises each fit to one row and deletes them,
  which discards the per-credible-set records **coverage needs**, the population-specific
  causal probabilities, and the per-variant PIPs.
- `--federated` + `--run-log` — a second results table over the same package, for the
  federated-vs-centralized parity figure.

Full index and the mapping onto the SuSiEx paper's own figures:
[figures/README.md](../../../src/appfl_bio_suite/experiments/fine_mapping/figures/README.md).

## When it is not healthy

| Symptom | Where to look |
| --- | --- |
| no credible sets anywhere | `min_p_*` — if nothing is near 5×10⁻⁸ there is no signal to fine-map |
| SuSiEx aborts on the LD panel | the panel is byte-exact or it is rejected; check `M² × 4` against the `_ref.bim` line count |
| federated ≠ centralized | first check the run log for variants dropped as *not fully observed* — Corollary 1 assumes both paths see the same variant list |
| a site's uplink is huge | it is O(M²) per ancestry; shard by locus |
| DRS mismatch | the site ran on a different bundle than the one cut for it — re-cut and re-dispatch |

## Render the completed estimator comparison

See [COMPARISON_FIGURES.md](COMPARISON_FIGURES.md) for the checked numerical inputs,
reproduction command, offline report and PNG/PDF/SVG exports in the primary checkout.

## Real-data validation (MAGE + 1000G NYGC 30x)

See [MAGE_VALIDATION.md](MAGE_VALIDATION.md). `scripts/fine-mapping/run_mage_validation.py
--replication` stages MAGE v1.0, slices the 1000 Genomes NYGC 30x genotypes, builds
raw-expression site bundles and runs the replication design (published analysis replicated,
single sites against pooled, federated against pooled), with sensitivity runs at the published
±1 Mb window and with covariates each site derives itself (`--no-wide-window`,
`--no-site-covariates` to skip them). `scripts/fine-mapping/mage_replication_diagnostics.py`
reproduces the covariate and SuSiEx diagnostics. `--all` also runs the first-version
control suite, the APPFL serial loopback check and its figures.

To adjust for covariates in a federation of your own, put a `covariates.tsv` (an `IID` column
plus one column per covariate, the same columns at every site) in each site bundle and set
`covariate_adjustment: fwl` in the fine-mapping experiment of `federation.yaml` (and
`covariates_file` if the file has another name). Sites then also send the covariate
cross-moments described in
[MAGE_VALIDATION.md](MAGE_VALIDATION.md#federated-covariate-adjustment-fwl).
