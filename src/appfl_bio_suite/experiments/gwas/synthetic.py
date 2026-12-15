"""GWAS site data generated from a federation seed, at the site that holds it.

THIS FILE'S SOURCE IS SENT TO A PARTNER'S ENDPOINT AND EXECUTED THERE. It follows the
shipped-module rule (standard library and numpy only) for the reason, and under the
determinism rules, given in ``experiments/fine_mapping/synthetic.py``. The coordinator
runs the same text on the same spec and compares checksums before the run starts.

FIXED EFFECTS AND RANDOM EFFECTS
--------------------------------
The federation seed fixes the shared truth: the variant set and its allele frequencies
and LD blocks, the causal variants and effect sizes for BMI and for T2D liability, and the
covariate effects. Each site's seed draws its individuals and noise.

The site's random effects, drawn on the coordinator by :func:`resolve_site` and scaled by
``heterogeneity``: sample size, allele-frequency drift away from the shared frequencies
(a site-level Fst), mean age, sex ratio, mean BMI, T2D prevalence and a residual-variance
factor. At ``heterogeneity`` 0 the sites differ only in which individuals they drew.

The bundle is the one the GWAS loader reads (``dataset.py::REQUIRED_FILES``): a PLINK1
triple, covariates, and two independent phenotype replicates over the same genotypes --
one for the association scan and one for evaluating the polygenic score.
"""

import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

EXPERIMENT = "gwas"
GENERATOR_VERSION = 1

PLINK_STEM = "EUR.synthetic.100k.ld.maf"

_TAG_POPULATION = 1
_TAG_EFFECTS_TRUE = 2
_TAG_GENOTYPES = 11
_TAG_COVARIATES = 12
_TAG_NOISE = 13
_TAG_EFFECTS = 21

_BASE = {
    "chrom": 1,
    "bp_start": 100_000,
    "bp_spacing": 1_500,
    "ld_block_size": 20,
    "ld_correlation": 0.6,
    "maf_beta_a": 0.8,
    "maf_beta_b": 2.4,
    "maf_min": 0.05,
    "maf_max": 0.5,
    "bmi_h2": 0.3,
    "bmi_causal": 20,
    "bmi_mean": 27.0,
    "bmi_sd": 4.5,
    "bmi_per_decade": 0.4,
    "bmi_male": 0.5,
    "t2d_h2": 0.4,
    "t2d_causal": 15,
    "t2d_prevalence": 0.12,
    "t2d_per_decade": 0.25,
    "t2d_male": 0.15,
    "age_mean": 52.0,
    "age_sd": 11.0,
    "male_fraction": 0.5,
}

PROFILES = {
    "tiny": {**_BASE, "n_individuals": 200, "n_variants": 600},
    "small": {**_BASE, "n_individuals": 2_000, "n_variants": 5_000},
    "standard": {**_BASE, "n_individuals": 5_000, "n_variants": 20_000},
}

SITE_FIELDS = (
    "n_individuals",
    "allele_drift",
    "age_mean",
    "male_fraction",
    "bmi_mean",
    "t2d_prevalence",
    "noise_scale",
)

_INT_PARAMS = (
    "chrom",
    "bp_start",
    "bp_spacing",
    "ld_block_size",
    "bmi_causal",
    "t2d_causal",
    "n_individuals",
    "n_variants",
)


def _rng(entropy, *tags):
    return np.random.default_rng(np.random.SeedSequence([int(e) for e in entropy] + list(tags)))


def _fmean(values):
    values = [float(v) for v in values]
    return math.fsum(values) / len(values) if values else 0.0


def _fvar(values):
    values = [float(v) for v in values]
    mean = math.fsum(values) / len(values)
    return math.fsum((v - mean) * (v - mean) for v in values) / len(values)


# ---------------------------------------------------------------------------
# Parameters (coordinator side)
# ---------------------------------------------------------------------------


def shared_params(profile, params=None):
    if profile not in PROFILES:
        raise ValueError(f"unknown GWAS profile '{profile}'; known: {', '.join(PROFILES)}")
    shared = dict(PROFILES[profile])
    for key, value in (params or {}).items():
        if key not in shared:
            raise ValueError(
                f"unknown GWAS synthetic parameter '{key}'; known: {', '.join(sorted(shared))}"
            )
        shared[key] = value
    for key in shared:
        shared[key] = int(shared[key]) if key in _INT_PARAMS else float(shared[key])
    if shared["n_individuals"] < 20 or shared["n_variants"] < 10:
        raise ValueError("a GWAS site needs at least 20 individuals and 10 variants")
    if shared["bmi_causal"] + shared["t2d_causal"] > shared["n_variants"]:
        raise ValueError("more causal variants than variants")
    for key in ("bmi_h2", "t2d_h2", "t2d_prevalence", "male_fraction"):
        if not 0 < shared[key] < 1:
            raise ValueError(f"{key} must be strictly between 0 and 1")
    return shared


def resolve_site(shared, heterogeneity, site_entropy, overrides=None):
    h = float(heterogeneity)
    z = _rng(site_entropy, _TAG_EFFECTS).standard_normal(7)
    base_n = shared["n_individuals"]
    n = int(round(base_n * math.exp(0.6 * h * float(z[0]))))
    logit = math.log(shared["t2d_prevalence"] / (1.0 - shared["t2d_prevalence"]))
    site = {
        "n_individuals": min(max(n, max(20, base_n // 5)), base_n * 5),
        "allele_drift": round(0.02 * h * abs(float(z[1])), 6),
        "age_mean": round(shared["age_mean"] + 8.0 * h * float(z[2]), 3),
        "male_fraction": round(
            min(max(shared["male_fraction"] + 0.12 * h * float(z[3]), 0.2), 0.8), 6
        ),
        "bmi_mean": round(shared["bmi_mean"] + 1.5 * h * float(z[4]), 3),
        "t2d_prevalence": round(1.0 / (1.0 + math.exp(-(logit + 0.6 * h * float(z[5])))), 6),
        "noise_scale": round(math.exp(0.3 * h * float(z[6])), 6),
    }
    for key, value in (overrides or {}).items():
        if key not in SITE_FIELDS:
            raise ValueError(f"unknown GWAS site setting '{key}'; known: {', '.join(SITE_FIELDS)}")
        site[key] = int(value) if key == "n_individuals" else float(value)
    if site["n_individuals"] < 20:
        raise ValueError("n_individuals must be at least 20")
    if not 0 < site["t2d_prevalence"] < 1 or not 0 < site["male_fraction"] < 1:
        raise ValueError("t2d_prevalence and male_fraction must be strictly between 0 and 1")
    if site["noise_scale"] <= 0 or not 0 <= site["allele_drift"] < 0.5:
        raise ValueError("noise_scale must be positive and allele_drift within [0, 0.5)")
    return site


# ---------------------------------------------------------------------------
# The shared truth
# ---------------------------------------------------------------------------


def population_model(seed, shared):
    rng = _rng([seed], _TAG_POPULATION)
    m = shared["n_variants"]
    freq = np.clip(
        rng.beta(shared["maf_beta_a"], shared["maf_beta_b"], m),
        shared["maf_min"],
        shared["maf_max"],
    )
    block = max(1, shared["ld_block_size"])
    n_blocks = (m + block - 1) // block
    rho = np.clip(shared["ld_correlation"] + rng.uniform(-0.15, 0.15, n_blocks), 0.05, 0.95)

    effects = _rng([seed], _TAG_EFFECTS_TRUE)
    picked = effects.choice(m, shared["bmi_causal"] + shared["t2d_causal"], replace=False)
    bmi_idx = np.sort(picked[: shared["bmi_causal"]])
    t2d_idx = np.sort(picked[shared["bmi_causal"] :])
    return {
        "freq": freq,
        "rho": rho,
        "block": block,
        "positions": shared["bp_start"] + np.arange(m, dtype=np.int64) * shared["bp_spacing"],
        "bmi_idx": bmi_idx,
        "bmi_beta": effects.standard_normal(bmi_idx.size),
        "t2d_idx": t2d_idx,
        "t2d_beta": effects.standard_normal(t2d_idx.size),
    }


# ---------------------------------------------------------------------------
# One site's data
# ---------------------------------------------------------------------------


def _site_frequencies(freq, drift, rng):
    if drift <= 0:
        return freq
    fst = min(max(drift, 1e-4), 0.5)
    a = freq * (1.0 - fst) / fst
    b = (1.0 - freq) * (1.0 - fst) / fst
    return np.clip(rng.beta(a, b), 0.01, 0.99)


def _genotypes(model, freq, n, rng):
    m, block = freq.size, model["block"]
    inv = NormalDist().inv_cdf
    thresholds = np.array([inv(1.0 - float(p)) for p in freq])
    genotypes = np.zeros((n, m), dtype=np.int8)
    for b in range(model["rho"].size):
        start, stop = b * block, min((b + 1) * block, m)
        shared_w = math.sqrt(float(model["rho"][b]))
        own_w = math.sqrt(1.0 - float(model["rho"][b]))
        for _ in range(2):
            factor = rng.standard_normal((n, 1))
            latent = shared_w * factor + own_w * rng.standard_normal((n, stop - start))
            genotypes[:, start:stop] += (latent > thresholds[start:stop]).astype(np.int8)
    return genotypes


def _write_plink1(prefix, genotypes, chrom, positions, fids, iids):
    """Variant-major PLINK1 triple. Codes: 00 hom A1, 01 missing, 10 het, 11 hom A2."""
    n, m = genotypes.shape
    with open(f"{prefix}.fam", "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(
            f"{fid}\t{iid}\t0\t0\t0\t-9\n" for fid, iid in zip(fids, iids, strict=True)
        )
    with open(f"{prefix}.bim", "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(f"{chrom}\trs{j + 1}\t0\t{int(positions[j])}\tA\tG\n" for j in range(m))
    code = np.array([0b11, 0b10, 0b00], dtype=np.uint8)
    padded = (n + 3) // 4 * 4
    codes = np.full((padded, m), 0b01, dtype=np.uint8)
    codes[:n] = np.where(genotypes < 0, np.uint8(0b01), code[np.clip(genotypes, 0, 2)])
    quads = codes.reshape(padded // 4, 4, m)
    packed = quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)
    with open(f"{prefix}.bed", "wb") as handle:
        handle.write(bytes([0x6C, 0x1B, 0x01]))
        handle.write(np.ascontiguousarray(packed.T).astype(np.uint8).tobytes())


def _genetic_value(genotypes, idx, beta):
    g = np.zeros(genotypes.shape[0])
    for j, variant in enumerate(idx):
        g = g + genotypes[:, variant].astype(np.float64) * float(beta[j])
    return g


def _with_heritability(g, h2, noise_scale, eps):
    """Noise sized so the genetic share of variance is ``h2`` at this site."""
    g_var = _fvar(g.tolist())
    sd = math.sqrt(g_var * (1.0 - h2) / h2 * noise_scale) if g_var > 0 else 1.0
    return g + sd * eps, sd


def _replicate(model, genotypes, age, male, site, shared, rng):
    """One phenotype replicate: BMI on its natural scale, T2D from a liability threshold."""
    n = age.size
    decades = (age - 50.0) / 10.0
    bmi_g = _genetic_value(genotypes, model["bmi_idx"], model["bmi_beta"])
    bmi_g, _ = _with_heritability(
        bmi_g, shared["bmi_h2"], site["noise_scale"], rng.standard_normal(n)
    )
    bmi_sd = math.sqrt(_fvar(bmi_g.tolist())) or 1.0
    bmi = (
        site["bmi_mean"]
        + shared["bmi_sd"] / bmi_sd * (bmi_g - _fmean(bmi_g.tolist()))
        + shared["bmi_per_decade"] * decades
        + shared["bmi_male"] * male
    )

    t2d_g = _genetic_value(genotypes, model["t2d_idx"], model["t2d_beta"])
    t2d_l, _ = _with_heritability(
        t2d_g, shared["t2d_h2"], site["noise_scale"], rng.standard_normal(n)
    )
    liability = (
        t2d_l / (math.sqrt(_fvar(t2d_l.tolist())) or 1.0)
        + shared["t2d_per_decade"] * decades
        + shared["t2d_male"] * male
    )
    cases = int(round(site["t2d_prevalence"] * n))
    t2d = np.zeros(n, dtype=np.int64)
    if cases:
        t2d[np.argsort(-liability, kind="stable")[:cases]] = 1
    return t2d, bmi


def build(spec, out_dir):
    """Write this site's bundle into ``out_dir`` (empty). Returns a short summary."""
    if spec.get("generator_version") != GENERATOR_VERSION:
        raise ValueError(
            f"this generator is version {GENERATOR_VERSION}; the spec was resolved for "
            f"version {spec.get('generator_version')}"
        )
    out = Path(out_dir)
    seed, shared, site = spec["seed"], spec["shared"], spec["site"]
    model = population_model(seed, shared)
    n = site["n_individuals"]

    rng = _rng(spec["site_entropy"], _TAG_GENOTYPES)
    freq = _site_frequencies(model["freq"], site["allele_drift"], rng)
    genotypes = _genotypes(model, freq, n, rng)

    cov = _rng(spec["site_entropy"], _TAG_COVARIATES)
    age = np.clip(np.rint(site["age_mean"] + shared["age_sd"] * cov.standard_normal(n)), 18, 90)
    male = (cov.random(n) < site["male_fraction"]).astype(np.int64)

    token = [f"{spec['id_prefix']}{i + 1:06d}" for i in range(n)]
    fids, iids = [f"FID{t}" for t in token], [f"IID{t}" for t in token]
    _write_plink1(str(out / PLINK_STEM), genotypes, shared["chrom"], model["positions"], fids, iids)

    with open(out / "covariates.csv", "w", encoding="utf-8", newline="\n") as handle:
        handle.write("FID,IID,age,sex\n")
        handle.writelines(
            f"{f},{i},{int(a)},{int(s)}\n"
            for f, i, a, s in zip(fids, iids, age.tolist(), male.tolist(), strict=True)
        )

    summary = {"n_individuals": n, "t2d_cases": {}}
    for rep, name in enumerate(("phenotypes_gwas.csv", "phenotypes_pgs_eval.csv")):
        noise = _rng(spec["site_entropy"], _TAG_NOISE, rep)
        t2d, bmi = _replicate(model, genotypes, age, male, site, shared, noise)
        with open(out / name, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("FID,IID,T2D,BMI\n")
            handle.writelines(
                f"{f},{i},{int(t)},{b:.6f}\n"
                for f, i, t, b in zip(fids, iids, t2d.tolist(), bmi.tolist(), strict=True)
            )
        summary["t2d_cases"][name] = int(t2d.sum())
    return summary
