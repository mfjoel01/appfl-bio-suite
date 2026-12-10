# The NIST PPFL soybean benchmark, run through APPFL

The NIST NCCoE [Privacy-Preserving Federated Learning (PPFL) Testbed](https://github.com/usnistgov/PETs_ppfl)
was released in October 2026 with a curated soybean genomics benchmark
([doi:10.18434/mds2-4229](https://data.nist.gov/od/id/mds2-4229)): 18,348 USDA soybean
accessions, SoySNP50K genotypes and GRIN phenotypes, pre-split into train/test (`tt`),
holdout (`ho`) and simulated public (`pub`) sets.

This example runs that benchmark as federated experiments in APPFL. The testbed's
defaults are kept: the same files and splits, 5 clients, seed 673, 30% of records for
testing, and δ = 1e-5.

## The question

NIST's [2025 genomics PPFL red-teaming exercise](https://pages.nist.gov/genomics_ppfl/)
found that DP-SGD federated models on wide genotype data lost task utility before they
gained resistance to membership inference. It recommended putting genotypes in a
lower-dimensional representation before differentially private federated learning.
Two methods are compared here under identical conditions:

| | One-round DP summaries (`fedstats`) | DP-SGD FedAvg (`dpsgd`) |
| --- | --- | --- |
| Input at each site | 256 SNPs and 16 PCs, both chosen from the `pub` split only | All ~36k SNPs |
| Server sends first | The public feature definition | Public SNP means and zero weights |
| Each site sends | `Z'Z` and `Z'Y` once, with Gaussian noise (analytic Gaussian mechanism) | Linear-model weights after each of 5 rounds (2 local epochs, batch 64, clip 1.0) |
| Noise | Added at the site for its own (ε, δ) | Added at the site at every step; Opacus RDP accountant sets the multiplier for the whole 5-round plan |
| Without noise | Exactly the pooled ridge fit | Ordinary FedAvg |

In both methods each site's release is (ε, δ)-DP for that site's records. Each record
belongs to exactly one site, so the federation is (ε, δ)-DP per record by parallel
composition. Site sizes are treated as public. The `pub` split costs no privacy budget
under NIST's threat model, where it is available to developers and attackers alike.

Each global model is attacked with the loss-threshold membership-inference attack
(Yeom et al., 2018). Members are training records; non-members are NIST's holdout split,
which was set aside for this purpose.

## How it runs in APPFL

`run_appfl.py` runs each (method, ε, noise draw) as its own APPFL federation, using the
suite's serial driver. That driver runs APPFL's own `ServerAgent` and `ClientAgent`
objects, which the Globus Compute driver runs across institutions; here the five
clients are simulated in one process.

| File | Side | Role |
| --- | --- | --- |
| `appfl/dp_ridge_aggregator.py` | server | Builds the public basis and sends it as the initial global parameters; sums the site summaries, fits ridge, scores the model |
| `appfl/dpsgd_fedavg_aggregator.py` | server | Sends public statistics and zero weights; FedAvg each round; scores the final model |
| `appfl/site_trainer.py` | site | Projects the site's genotypes, adds noise for its own (ε, δ), releases one summary |
| `appfl/site_dpsgd_trainer.py` | site | DP-SGD on the site's data; refuses to train beyond the rounds its budget covers |
| `appfl/site_dataset.py` | site | Loads one site's shard |
| `run_appfl.py` | | Cuts the five shards, writes the APPFL configs, runs every federation |
| `prototype.py` | | Standalone implementation of both methods, used as an independent check |
| `compare_appfl.py` | | Compares every APPFL run with the standalone implementation |
| `plot.py` | | The figure below |

The site-side modules follow the suite's shipped-module rules: they import only the
standard library, NumPy, SciPy, PyTorch, APPFL and Opacus (an APPFL dependency), so their
source can be sent to a partner endpoint unchanged.

## Controls

* Both methods use the same five shards, the same test rows and the same membership
  samples, defined once in `prototype.evaluation_split`.
* Both start from statistics of the same `pub` split. Neither trains on holdout or
  test data.
* Every privacy level is repeated with three fixed noise draws. That includes DP-SGD
  without noise, which still varies with its random batches. The one-round method
  without noise is deterministic and runs once.
* Noise draws are seeded per site (and per round for DP-SGD), so every APPFL run can be
  checked against `prototype.py`. All 68 runs match: DP-SGD exactly, the one-round
  method to within 3.3e-16.
* DP-SGD's learning rate is the best of {1, 4, 16} on test accuracy at ε = 5 (16 for seed
  coat, 1 for yield), which favours DP-SGD. The one-round method keeps its default
  settings, with its ridge penalty chosen on the `pub` split plus a data-independent
  noise term.

## Results (APPFL, 5 sites, δ = 1e-5)

![Utility and membership-inference AUC against epsilon](results/nist_ppfl.png)

| ε | Yield r, one-round | Yield r, DP-SGD | Seed coat acc., one-round | Seed coat acc., DP-SGD |
| --- | --- | --- | --- | --- |
| 0.5 | **0.575** | 0.452 | **73.5%** | 67.7% |
| 1 | **0.584** | 0.554 | **73.8%** | 72.5% |
| 2 | 0.595 | **0.605** | 74.2% | **76.4%** |
| 5 | 0.610 | **0.628** | 74.9% | **78.0%** |
| 10 | 0.621 | **0.634** | 75.8% | **78.8%** |
| no noise | 0.669 (= pooled) | 0.640 | 83.2% (= pooled) | 78.4% |

Means over three noise draws. Seed coat majority-class accuracy is 67.5%.

* **ε ≤ 1.** The one-round method keeps most of its utility on both traits. DP-SGD
  drops to r = 0.45 on yield and to 67.7% on seed coat at ε = 0.5, barely above the
  majority class.
* **ε ≥ 2.** DP-SGD is ahead on both traits, by 0.01–0.02 in r and 2–3 points in
  accuracy. Seed coat colour is driven by a few loci with strong interactions, which
  ridge regression on a 273-dimensional public basis captures less well.
* **Membership inference.** AUC stays between 0.48 and 0.52 for every run, including
  without noise. Both models are low-capacity relative to about 2,000 records per site.
  This does not reproduce the 80% attack success the red team reported against small,
  overfit per-client CNNs.
* **Communication.** One-round: 301 KB (yield) or 343 KB (seed coat) per site, sent once.
  DP-SGD: 1.4 MB or 29 MB per site over five rounds.
* **Run time.** About 12 s per one-round federation and 1 min per DP-SGD federation on
  one node.

`results/SCC.json` and `results/YLD.json` hold every APPFL run. `results/standalone/`
holds the matching standalone runs.

## Run it

```bash
# Benchmark full_data for the tasks you want (SCC is 2.5 GB, YLD 2.0 GB)
B=https://data.nist.gov/od/ds/mds2-4229/processed_data%2Ffull_data
for t in SCC YLD; do mkdir -p data/$t; for s in tt_vcf tt_pheno ho_vcf ho_pheno pub_vcf pub_pheno; do
  curl -sfL -o data/$t/${t}_$s.dat "$B%2F$t%2F${t}_$s.dat"; done; done
curl -sfL -o data/SCC/SCC_pheno_label_encoder.dat "$B%2FSCC%2FSCC_pheno_label_encoder.dat"

# Both methods as APPFL federations (about 25 minutes per task on one node)
PYTHONPATH=src python examples/nist-ppfl/run_appfl.py --data-dir data --task SCC
PYTHONPATH=src python examples/nist-ppfl/run_appfl.py --data-dir data --task YLD

# Independent check and figure
python examples/nist-ppfl/prototype.py --data-dir data --task SCC --out local/output/nist-ppfl/standalone
python examples/nist-ppfl/prototype.py --data-dir data --task YLD --out local/output/nist-ppfl/standalone
python examples/nist-ppfl/compare_appfl.py local/output/nist-ppfl/standalone \
    local/output/nist-ppfl/appfl SCC YLD
python examples/nist-ppfl/plot.py local/output/nist-ppfl/appfl/{SCC,YLD}.json \
    --out local/output/nist-ppfl/nist_ppfl.png
```

The benchmark's `.dat` files are pickles. The loader only permits the classes a plain
NumPy array needs and refuses anything else. A `.npy` copy is cached next to each file.

## Scope

* The five APPFL clients run in one process. The same trainers can be dispatched to
  real endpoints with the suite's Globus Compute driver; that has not been done here.
* Both models are linear. The testbed's DP-CNN is not included.
* The attack is the standard loss-threshold attack. For the one-round method the
  released summary is itself an attack surface. The (ε, δ) guarantee covers it, but no
  attack on summaries released without noise has been run.
