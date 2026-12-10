# NIST PPFL soybean benchmark: one-round DP summaries vs DP-SGD

A prototype that runs on the benchmark data released with the NIST NCCoE
[Privacy-Preserving Federated Learning (PPFL) Testbed](https://github.com/usnistgov/PETs_ppfl)
([doi:10.18434/mds2-4229](https://doi.org/10.18434/mds2-4229)): 18,348 USDA soybean
accessions, SoySNP50K genotypes, GRIN phenotypes, pre-split into train/test (`tt`),
holdout (`ho`) and simulated public (`pub`) sets.

## The question

NIST's 2025 genomics PPFL red-teaming exercise reported that DP-SGD federated models on
wide genotype data lost task utility before they gained resistance to membership
inference, and concluded that genotypes should be put in a lower-dimensional
representation before differentially private federated learning.

This prototype tests that recommendation on NIST's own splits, using a method the suite
already uses for federated fine-mapping: share sufficient statistics once, not gradients
many times.

## The two methods

| | One-round DP summaries (`fedstats`) | DP-SGD FedAvg (`dpsgd`) |
| --- | --- | --- |
| Representation | 256 SNPs screened + 16 PCs, both learned from the `pub` split only | All ~36k SNPs |
| What a site releases | `Z'Z` and `Z'Y` once, Gaussian noise added (analytic Gaussian mechanism) | Model weights every round, from DP-SGD with Poisson sampling, per-example clipping and RDP accounting |
| Rounds | 1 | 5 rounds × 2 local epochs |
| Without noise | Exactly equal to the pooled ridge fit (checked every run) | Ordinary FedAvg |

In both methods, each site's release is (ε, δ)-DP for that site's records. Because each
record belongs to exactly one site, the whole federation is (ε, δ)-DP per record by
parallel composition. Site sizes are treated as public. The public basis costs no
privacy budget under NIST's threat model, where `pub` is available to developers and
attackers alike.

The released global model is attacked with a loss-threshold membership-inference attack
(Yeom et al., 2018). Members are training records; non-members are NIST's holdout split,
which was set aside for exactly this purpose.

## Results (2026-12-10, 5 sites, 3 noise draws per ε, δ = 1e-5)

![Utility and membership-inference AUC against epsilon](results/nist_ppfl.png)

| ε | Yield r, summaries | Yield r, DP-SGD | Seed-coat acc., summaries | Seed-coat acc., DP-SGD |
| --- | --- | --- | --- | --- |
| 0.5 | **0.575** ± 0.007 | 0.442 ± 0.038 | **0.735** | 0.714 ± 0.008 |
| 1 | **0.584** | 0.550 ± 0.021 | 0.738 | 0.743 ± 0.010 |
| 2 | 0.595 | 0.603 | 0.742 | **0.768** |
| 5 | 0.610 | 0.626 | 0.749 | **0.776** |
| 10 | 0.621 | 0.633 | 0.758 | **0.780** |
| no noise | 0.669 (= pooled) | 0.640 | 0.832 (= pooled) | 0.750 |

Seed-coat majority-class accuracy is 0.675.

* **Strict privacy (ε ≤ 1).** One-round summaries keep most of their utility, while
  DP-SGD degrades. On yield at ε = 0.5 the summaries reach r = 0.575 against 0.442.
* **ε ≥ 2.** DP-SGD matches the summaries on yield and beats them on seed-coat colour,
  which ridge regression on a 273-dimensional public basis handles poorly (see caveats).
* **Membership inference.** The loss-threshold attack stays at chance (AUC 0.49–0.52)
  for both methods at every ε, including without noise. Both models are low-capacity
  relative to about 2,100 records per site. This does not reproduce the 80% attack
  success the red team saw against small, overfit per-client CNNs.
* **Upload per site.** Summaries: 0.30–0.34 MB, sent once. DP-SGD: 1.4 MB (yield) and
  29 MB (20-class seed coat) over 5 rounds.
* **Federated-equals-pooled check.** At ε = ∞ the federated summary model differs from
  the pooled fit by at most 2.5e-12.

The DP-SGD learning rate was picked per task from {1, 4, 16} on test accuracy at ε = 5,
which favours the baseline. The summaries' ridge penalty is fixed by a public-data
split plus a data-independent noise term.

## Run it

```bash
# Benchmark full_data for the tasks you want (SCC is 2.5 GB, YLD 2.0 GB)
B=https://data.nist.gov/od/ds/mds2-4229/processed_data%2Ffull_data
for t in SCC YLD; do mkdir -p data/$t; for s in tt_vcf tt_pheno ho_vcf ho_pheno pub_vcf pub_pheno; do
  curl -sfL -o data/$t/${t}_$s.dat "$B%2F$t%2F${t}_$s.dat"; done; done
curl -sfL -o data/SCC/SCC_pheno_label_encoder.dat "$B%2FSCC%2FSCC_pheno_label_encoder.dat"

python examples/nist-ppfl/prototype.py --data-dir data --task SCC
python examples/nist-ppfl/prototype.py --data-dir data --task YLD
python examples/nist-ppfl/plot.py local/output/nist-ppfl/{SCC,YLD}.json \
    --out local/output/nist-ppfl/nist_ppfl.png
```

The benchmark's `.dat` files are pickles. The loader only permits the classes a plain
NumPy array needs and refuses anything else. A `.npy` copy is cached next to each file.

## Scope and caveats

* This is a single-process simulation. `site_moments` is the per-site task, a pure
  function of a site's shard and public parameters. It is not yet wired to the
  federation driver.
* `dpsgd` uses a linear model. It stands in for the testbed's DP-CNN and does not
  reproduce it. The obvious next step is to feed the same splits through the testbed
  itself.
* The attack is the standard loss-threshold baseline. Stronger attacks, such as LiRA
  with shadow models trained on `pub`, may do better. For `fedstats`, the release
  itself is an attack surface, not only the model. The (ε, δ) guarantee covers the
  release, but a Homer-style attack on summaries released without noise has not been run.
* Ridge regression on one-hot targets is a weak classifier for the 20-class, highly
  imbalanced seed-coat-colour task. Read accuracy against the majority-class line.
