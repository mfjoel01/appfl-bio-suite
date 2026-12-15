# Synthetic sites

A site that has set up its endpoint can run any experiment this suite ships. With
synthetic sites it also needs no data from you. Before each run, every site generates
its own bundle from the federation's seed and its own id, and the coordinator checks
every file against a copy it built itself. Nothing large moves, and a site that joins
next month gets its data the same way.

Use it to put new endpoints to work before a partner has real data, to compare methods
across many sites under controlled heterogeneity, and to rehearse a run end to end on
the machines that will do it. It does not replace real data. The genetics is a coarse
model, and results describe the federation and the methods, not biology.

Supported: `fine-mapping`, `gwas`, `flamby-heart-disease`. Methylation runs in one
process on the coordinator and has no sites to generate at.

## Declaring it

Add a `synthetic` block to the experiment in `federation.yaml`. A site's `data_dir`
becomes where it writes. It defaults to `<output_dir>/synthetic_data`, so most sites
need no change.

```yaml
experiments:
  fine-mapping:
    service_account: finemap_svc
    endpoint_name: finemap
    synthetic:
      seed: 20261215          # fixes the shared truth; record it with your results
      profile: small          # tiny | small | standard
      heterogeneity: 0.5      # 0 = sites differ only in which people they drew
      params: {n_loci: 20}    # optional: override any value in the profile
      data_use:               # fine-mapping only: illustrative DUO terms for every site
        permission: DUO:0000042
    sites:
      - site: site-a
        client_id: SiteA
        endpoint_uuid: 00000000-0000-0000-0000-000000000001
        output_dir: /home/finemap_svc/outputs
      - site: site-b
        client_id: SiteB
        endpoint_uuid: 00000000-0000-0000-0000-000000000002
        output_dir: /scratch/finemap_svc/outputs
        synthetic:            # optional: pin this site's random effects
          n_individuals: 4000
          ancestry: {AFR: 0.9, EUR: 0.1}
```

Then:

```bash
appfl-bio-suite synthetic plan fine-mapping     # what each site will hold
appfl-bio-suite run fine-mapping                # generate at every site, check, run
```

A fine-mapping site whose bundle declares data use terms is refused by a run that
declares no study, as it would be with real data. Set `ga4gh.data_use_request` on the
experiment when you give `data_use`.

## What is shared and what varies

The **seed** fixes what every site's data is drawn around. That is the truth the
federation is trying to recover. Each **site** draws its own individuals from a stream
mixed from the seed and its `site` id. It also gets site-level random effects, scaled by
`heterogeneity` (0 to 1).

| Experiment | Shared by every site | Varies by site (pin any in the site's `synthetic` block) |
| --- | --- | --- |
| fine-mapping | Allele frequencies and LD strength per ancestry, the loci, every instance's causal variants and per-ancestry effect sizes | `n_individuals`, `ancestry` mix, phenotype `intercept`, residual `noise_scale`, `missing_rate` |
| gwas | Variants, allele frequencies, LD blocks, causal variants and effects for BMI and T2D liability, covariate effects | `n_individuals`, `allele_drift` (a site-level Fst), `age_mean`, `male_fraction`, `bmi_mean`, `t2d_prevalence`, `noise_scale` |
| flamby-heart-disease | The true classifier (feature weights and intercept) | `n_train`, `n_test`, `prevalence_shift`, `covariate_shift`, `label_noise` |

At `heterogeneity: 0` every site has the profile's size and base mix, and sites differ
only in which individuals they drew. A federated fit should then match a pooled fit, a
useful check on its own. Higher values give sites that differ the way real cohorts do.

Profiles, per site, as measured on a login node:

| Profile | fine-mapping | gwas | heart disease |
| --- | --- | --- | --- |
| `tiny` | 500 people, 3 loci; 0.2 MB, under 1 s | 200 people, 600 variants; 0.1 MB | 24 + 16 records |
| `small` | 2,000 people, 10 loci, 3 architectures; 4 MB, 1 s | 2,000 people, 5,000 variants; 3 MB | 200 + 60 records |
| `standard` | 5,000 people, 30 loci, 8 architectures, 2 replicates; 113 MB, 7 s | 5,000 people, 20,000 variants; 26 MB, 4 s | 600 + 150 records |

Every value in a profile can be overridden in `params`. The generators list them:
`experiments/<experiment>/synthetic.py`, `PROFILES`.

## What `run` does

1. **Plans.** Each site's spec is resolved: the shared parameters, its random effects,
   and its seed. `synthetic plan` prints the same table.
2. **Builds the coordinator's copy** under `local/synthetic/<experiment>/<plan>/`, by
   running the same generator text on the same specs. A plan that was built before is
   reused. This copy holds what only the coordinator needs: the fine-mapping answer key
   (`ground_truth/causal_manifest.tsv`), the DRS registry naming every site's bundle,
   and every file's checksum.
3. **Checks the sites** (the pre-run site check), which also holds every site to the
   coordinator's numpy, since numpy's random streams can change between releases.
4. **Generates at every site.** Each endpoint receives the generator's source and its
   spec, writes its bundle, and returns its checksums. A site that differs from the
   coordinator's copy stops the run. The result is saved as `synthetic_sites.json`
   beside the run's logs. `--synthetic-timeout` (default 30 minutes) bounds the wait.
5. **Runs the experiment** as usual. The fine-mapping loader also re-checks its bundle
   against the DRS id and the data use terms.

`--dry-run` does steps 1 and 2 and stops. A serial run (`--driver serial`) reads the
coordinator's copy directly. The TES driver is not supported yet: it stages a bundle the
coordinator names, rather than one the site makes.

## Where sites write, and what they will not touch

A site writes only into a `data_dir` that is missing, empty, or one it wrote itself,
which it marks with a `SYNTHETIC.json` stamp. A directory holding anything else, such
as a real bundle, is refused with a message and left as it was. The bundle is built in
a sibling directory and swapped in, so an interrupted generation leaves no half-written
data. A later run with the same plan reuses the bundle after re-checksumming it. A
bundle edited since is regenerated once, and a new plan replaces the old bundle.

Tell partners before their endpoint first generates data. Say how much it writes (the
profile table above) and where: their `output_dir`, unless you set `data_dir`.

## Pooled baselines and inspecting the data

```bash
appfl-bio-suite synthetic build fine-mapping --out /scratch/fm-synthetic
```

writes every site's bundle in the layout `simulate` produces, with the answer key. That
is the data a pooled analysis compares against, for example `run_stage.py centralized`
for fine-mapping. It also works for a serial run with `--data-root`. The coordinator
built it from seeds, so no site's data was moved to make it.

## Growing the federation

A new site entry gets its own seed from its `site` id, so adding a site changes no
other site's data. Existing sites reuse their bundles, and only the newcomer generates.
Renaming a `client_id` does not change a site's data. Changing its `site` id does.

Changing `seed`, `profile`, `params` or `heterogeneity`, or upgrading to a release whose
generator writes different bytes, gives a new plan. The run then regenerates at every
site. A generator change that alters output on purpose bumps its `GENERATOR_VERSION`,
and `scripts/build_sample_data.py` rebuilds the bundled samples from it.

## Why the bytes match on different machines

The coordinator does not assume the sites reproduce its bytes; it checks. They do
because of how the generators are written:

- They use only numpy's seeded generator and elementwise arithmetic, which IEEE-754
  rounds the same way on every CPU.
- Sums that reach a file go through `math.fsum`, which rounds exactly.
- Nothing calls BLAS.
- Phenotypes are printed to six decimals.
- The npz archives carry fixed timestamps.

If a site still differs, the run stops and names the files. The usual cause is a numpy
version the site check would also report.

## How it relates to `simulate`

`simulate` remains the way to build the study's data: it can use HAPNEST, cuts sites
from one pool with PLINK, and chooses fine-mapping loci by scoring LD divergence across
the sites' genotypes. That needs every site's data in one place, so it runs only on the
coordinator. Synthetic sites trade that for data that never has to move. Their loci are
chosen from the shared population model, and the recorded `divergence_score` is that
model's spread of LD strength and allele frequency across ancestries.
