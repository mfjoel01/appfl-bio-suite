"""Fine-mapping site data generated from a federation seed, at the site that holds it.

THIS FILE'S SOURCE IS SENT TO A PARTNER'S ENDPOINT AND EXECUTED THERE
---------------------------------------------------------------------
The coordinator reads this file as text and sends it, with one site's spec, to that
site's endpoint. The site runs :func:`build` and writes its own bundle. The coordinator
runs the same text on the same spec, so it knows which bytes to expect, and compares
checksums before the run starts (``core/synthetic.py``).

So this module follows the shipped-module rule: the standard library and numpy, nothing
from ``appfl_bio_suite``, no sibling imports. ``tests/test_shipped_modules.py`` holds it
to that. It is not one of APPFL's shipped modules; it runs before APPFL starts.

FIXED EFFECTS AND RANDOM EFFECTS
--------------------------------
Two seeds drive everything.

* The federation seed fixes what every site shares: the population model (allele
  frequencies and LD strength per ancestry), the loci, and each instance's causal variants
  and effect sizes. That is the truth the federation is trying to recover. Every site
  derives it from the same seed, so every site holds data about the same truth.
* Each site's seed is mixed by the coordinator from the federation seed and the site's
  id. It draws that site's individuals and phenotype noise.

The site-level random effects -- sample size, ancestry mix, a phenotype intercept, a
residual-variance factor and the missingness rate -- are drawn on the coordinator by
:func:`resolve_site` and arrive in the spec as plain numbers. ``heterogeneity`` scales
all of them: at 0 every site has the federation's base mix and size and differs only in
which individuals it drew; at 1 sites differ as much as real cohorts do.

WHY THE BYTES MATCH ACROSS MACHINES
-----------------------------------
Every value written to disk is an integer, a label, or a float printed to six decimals,
and every float behind it comes from numpy's seeded Generator (pinned numpy, checked by
the pre-run site check) followed by elementwise arithmetic. Sums that reach a file go
through ``math.fsum``, which is exactly rounded on every platform, rather than through a
vectorized reduction whose order can depend on the CPU. Nothing calls BLAS. The checksum
comparison is still what proves it; this is why it passes.

The genotype model is the one documented in ``simulation/cohort.py`` (Balding-Nichols
frequencies, ancestry-specific LD blocks, two thresholded haplotypes). Phenotypes follow
``fedfm/phenotype_sim.py``: per-ancestry effects with correlation ``rg``, each individual
taking their own ancestry's effect, and noise sized to the target heritability at the
site. Loci are chosen from the population model rather than by scoring LD divergence
across sites' genotypes, because no site sees another site's genotypes; the recorded
``divergence_score`` is the model's spread of LD strength and allele frequency across
ancestries.
"""

import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

EXPERIMENT = "fine-mapping"

# Bump when the bytes a spec produces change on purpose. It is part of every spec, so
# a site and the coordinator on different generator versions disagree visibly.
GENERATOR_VERSION = 1

SUPERPOPULATIONS = ("AFR", "AMR", "CSA", "EAS", "EUR", "MID")

# Stream tags. Federation streams are seeded from [seed, tag, ...]; site streams from the
# site's entropy plus a tag. Different lengths and tags keep every stream distinct.
_TAG_POPULATION = 1
_TAG_LOCI = 2
_TAG_INSTANCE = 3
_TAG_GENOTYPES = 11
_TAG_NOISE = 12
_TAG_EFFECTS = 21

_BASE = {
    "chrom": 1,
    "bp_start": 100_000,
    "ld_block_size": 20,
    "ld_correlation": 0.7,
    "ld_divergence": 0.35,
    "maf_beta_a": 0.8,
    "maf_beta_b": 2.4,
    "maf_min": 0.01,
    "maf_max": 0.5,
    "missing_rate": 0.0002,
    "ancestry": {"AFR": 0.30, "AMR": 0.10, "CSA": 0.14, "EAS": 0.08, "EUR": 0.30, "MID": 0.08},
    "min_ancestry_share": 0.02,
    "causal_maf_min": 0.05,
    "fit_maf": 0.001,
    "n_replicates": 1,
}

PROFILES = {
    # The bundled sample: a few seconds per site.
    "tiny": {
        **_BASE,
        "n_individuals": 500,
        "n_variants": 320,
        "bp_spacing": 25_000,
        "window_bp": 1_000_000,
        "n_loci": 3,
        "architectures": [{"ncsl": 1, "h2": 0.3, "rg": 1.0}],
    },
    # A real run on synthetic data: under a minute per site.
    "small": {
        **_BASE,
        "n_individuals": 2_000,
        "n_variants": 2_000,
        "bp_spacing": 10_000,
        "window_bp": 500_000,
        "n_loci": 10,
        "architectures": [
            {"ncsl": 1, "h2": 0.3, "rg": 1.0},
            {"ncsl": 2, "h2": 0.3, "rg": 1.0},
            {"ncsl": 2, "h2": 0.3, "rg": 0.7},
        ],
    },
    # Closer to the study design: a few minutes per site.
    "standard": {
        **_BASE,
        "n_individuals": 5_000,
        "n_variants": 10_000,
        "bp_spacing": 5_000,
        "window_bp": 500_000,
        "n_loci": 30,
        "architectures": [{"ncsl": n, "h2": h, "rg": 1.0} for n in (1, 2, 3) for h in (0.1, 0.3)]
        + [{"ncsl": 2, "h2": 0.1, "rg": r} for r in (0.5, 0.8)],
        "n_replicates": 2,
    },
}

# What a coordinator may set for one site in federation.yaml, overriding the draw.
SITE_FIELDS = ("n_individuals", "ancestry", "intercept", "noise_scale", "missing_rate")

_INT_PARAMS = (
    "chrom",
    "bp_start",
    "ld_block_size",
    "n_individuals",
    "n_variants",
    "bp_spacing",
    "window_bp",
    "n_loci",
    "n_replicates",
)


# ---------------------------------------------------------------------------
# Parameters (coordinator side)
# ---------------------------------------------------------------------------


def _ancestry(value, where):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{where} must map superpopulations to weights")
    unknown = sorted(set(value) - set(SUPERPOPULATIONS))
    if unknown:
        raise ValueError(
            f"{where} names unknown superpopulation(s) {unknown}; known: "
            f"{', '.join(SUPERPOPULATIONS)}"
        )
    weights = {pop: float(value.get(pop, 0.0)) for pop in SUPERPOPULATIONS}
    if any(w < 0 for w in weights.values()) or math.fsum(weights.values()) <= 0:
        raise ValueError(f"{where} needs non-negative weights with a positive total")
    total = math.fsum(weights.values())
    return {pop: round(w / total, 6) for pop, w in weights.items()}


def shared_params(profile, params=None):
    """The federation-wide parameters: a profile with the coordinator's overrides."""
    if profile not in PROFILES:
        raise ValueError(f"unknown fine-mapping profile '{profile}'; known: {', '.join(PROFILES)}")
    shared = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PROFILES[profile].items()}
    shared["architectures"] = [dict(a) for a in PROFILES[profile]["architectures"]]
    for key, value in (params or {}).items():
        if key not in shared:
            raise ValueError(
                f"unknown fine-mapping synthetic parameter '{key}'; known: "
                f"{', '.join(sorted(shared))}"
            )
        shared[key] = value
    for key in _INT_PARAMS:
        shared[key] = int(shared[key])
    for key in (
        "ld_correlation",
        "ld_divergence",
        "maf_beta_a",
        "maf_beta_b",
        "maf_min",
        "maf_max",
        "missing_rate",
        "min_ancestry_share",
        "causal_maf_min",
        "fit_maf",
    ):
        shared[key] = float(shared[key])
    shared["ancestry"] = _ancestry(shared["ancestry"], "ancestry")
    archs = []
    for arch in shared["architectures"]:
        ncsl, h2, rg = int(arch["ncsl"]), float(arch["h2"]), float(arch["rg"])
        if ncsl < 1 or not 0 < h2 < 1 or not 0 <= rg <= 1:
            raise ValueError(f"architecture {arch} needs ncsl >= 1, 0 < h2 < 1, 0 <= rg <= 1")
        archs.append({"ncsl": ncsl, "h2": h2, "rg": rg})
    shared["architectures"] = archs
    if shared["n_individuals"] < 20 or shared["n_variants"] < 10:
        raise ValueError("a fine-mapping site needs at least 20 individuals and 10 variants")
    n_windows = shared["n_variants"] * shared["bp_spacing"] // shared["window_bp"]
    if shared["n_loci"] > n_windows:
        raise ValueError(
            f"{shared['n_loci']} loci do not fit in {n_windows} windows of {shared['window_bp']} bp"
        )
    return shared


def resolve_site(shared, heterogeneity, site_entropy, overrides=None):
    """Draw one site's random effects, then apply the coordinator's overrides."""
    h = float(heterogeneity)
    rng = _rng(site_entropy, _TAG_EFFECTS)
    z = rng.standard_normal(4)
    mix = rng.dirichlet([0.5] * len(SUPERPOPULATIONS))

    base_n = shared["n_individuals"]
    n = int(round(base_n * math.exp(0.6 * h * float(z[0]))))
    base = [shared["ancestry"][p] for p in SUPERPOPULATIONS]
    weights = [(1.0 - h) * b + h * float(m) for b, m in zip(base, mix, strict=True)]
    site = {
        "n_individuals": min(max(n, max(20, base_n // 5)), base_n * 5),
        "ancestry": _min_share(
            dict(zip(SUPERPOPULATIONS, weights, strict=True)), shared["min_ancestry_share"]
        ),
        "intercept": round(0.5 * h * float(z[1]), 6),
        "noise_scale": round(math.exp(0.4 * h * float(z[2])), 6),
        "missing_rate": round(
            min(shared["missing_rate"] * math.exp(0.5 * h * float(z[3])), 0.05), 8
        ),
    }
    for key, value in (overrides or {}).items():
        if key not in SITE_FIELDS:
            raise ValueError(
                f"unknown fine-mapping site setting '{key}'; known: {', '.join(SITE_FIELDS)}"
            )
        if key == "ancestry":
            site[key] = _min_share(_ancestry(value, "site ancestry"), shared["min_ancestry_share"])
        elif key == "n_individuals":
            site[key] = int(value)
            if site[key] < 20:
                raise ValueError("n_individuals must be at least 20")
        else:
            site[key] = float(value)
    if site["noise_scale"] <= 0 or not 0 <= site["missing_rate"] <= 0.1:
        raise ValueError("noise_scale must be positive and missing_rate within [0, 0.1]")
    return site


def _min_share(weights, floor):
    """Drop ancestries below ``floor`` and renormalize, so no group is a handful of people."""
    kept = {p: w for p, w in weights.items() if w >= floor}
    if not kept:
        kept = {max(weights, key=weights.get): 1.0}
    total = math.fsum(kept.values())
    return {p: round(kept.get(p, 0.0) / total, 6) for p in SUPERPOPULATIONS}


# ---------------------------------------------------------------------------
# The shared truth (identical at every site)
# ---------------------------------------------------------------------------


def _rng(entropy, *tags):
    return np.random.default_rng(np.random.SeedSequence([int(e) for e in entropy] + list(tags)))


def _architecture_id(arch):
    return f"ncsl{arch['ncsl']}_h2-{arch['h2']:g}_rg{arch['rg']:g}"


def _balding_nichols(ancestral, fst, rng):
    fst = min(max(fst, 1e-4), 0.5)
    a = ancestral * (1.0 - fst) / fst
    b = (1.0 - ancestral) * (1.0 - fst) / fst
    return np.clip(rng.beta(a, b), 0.005, 0.995)


def population_model(seed, shared):
    """Allele frequencies, LD strength and liability thresholds for every ancestry."""
    rng = _rng([seed], _TAG_POPULATION)
    m = shared["n_variants"]
    ancestral = np.clip(
        rng.beta(shared["maf_beta_a"], shared["maf_beta_b"], m),
        shared["maf_min"],
        shared["maf_max"],
    )
    freq = np.empty((len(SUPERPOPULATIONS), m))
    for k in range(len(SUPERPOPULATIONS)):
        freq[k] = _balding_nichols(ancestral, shared["ld_divergence"], rng)
    block = max(1, shared["ld_block_size"])
    n_blocks = (m + block - 1) // block
    base_rho = min(max(shared["ld_correlation"], 0.0), 0.99)
    spread = min(max(shared["ld_divergence"], 0.0), 1.0) * 0.5
    rho = np.empty((len(SUPERPOPULATIONS), n_blocks))
    for k in range(len(SUPERPOPULATIONS)):
        rho[k] = np.clip(base_rho + rng.uniform(-spread, spread, n_blocks), 0.05, 0.98)
    inv = NormalDist().inv_cdf
    thresholds = np.array([[inv(1.0 - float(p)) for p in row] for row in freq])
    pooled = np.zeros(m)
    for k, pop in enumerate(SUPERPOPULATIONS):
        pooled = pooled + shared["ancestry"][pop] * freq[k]
    positions = shared["bp_start"] + np.arange(m, dtype=np.int64) * shared["bp_spacing"]
    return {
        "freq": freq,
        "rho": rho,
        "block": block,
        "thresholds": thresholds,
        "pooled_maf": np.minimum(pooled, 1.0 - pooled),
        "positions": positions,
    }


def _fmean(values):
    values = [float(v) for v in values]
    return math.fsum(values) / len(values) if values else 0.0


def _fstd(values):
    values = [float(v) for v in values]
    if not values:
        return 0.0
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - mean) * (v - mean) for v in values) / len(values))


def select_loci(seed, shared, model):
    """The federation's loci: windows with enough common variants, drawn from the seed."""
    rng = _rng([seed], _TAG_LOCI)
    positions = model["positions"]
    window = shared["window_bp"]
    n_windows = shared["n_variants"] * shared["bp_spacing"] // window
    need = max(a["ncsl"] for a in shared["architectures"]) + 1
    windows = []
    for w in range(n_windows):
        start = shared["bp_start"] + w * window
        idx = np.flatnonzero((positions >= start) & (positions < start + window))
        candidates = idx[model["pooled_maf"][idx] >= shared["causal_maf_min"]]
        if candidates.size >= need:
            windows.append((w, start, idx, candidates))
    if len(windows) < shared["n_loci"]:
        raise ValueError(
            f"only {len(windows)} windows hold {need} common variants; "
            f"{shared['n_loci']} loci were asked for"
        )
    picks = sorted(int(i) for i in rng.choice(len(windows), shared["n_loci"], replace=False))
    loci = []
    for i, pick in enumerate(picks):
        w, start, idx, candidates = windows[pick]
        blocks = sorted({int(j) // model["block"] for j in idx})
        ld_spread = _fmean(_fstd(model["rho"][:, b]) for b in blocks)
        freq_spread = _fmean(_fstd(model["freq"][:, j]) for j in idx)
        loci.append(
            {
                "locus_id": f"L{i:04d}",
                "window_id": f"chr{shared['chrom']}_w{w:05d}",
                "start_bp": start,
                "end_bp": start + window - 1,
                "divergence_score": round(ld_spread + freq_spread, 6),
                "variants": idx,
                "candidates": candidates,
            }
        )
    order = sorted(range(len(loci)), key=lambda i: (loci[i]["divergence_score"], i))
    for rank, i in enumerate(order):
        loci[i]["stratum"] = ("low", "medium", "high")[min(2, rank * 3 // len(loci))]
    return loci


def instances(seed, shared, loci):
    """Every (locus, architecture, replicate): its causal variants and effect sizes."""
    out = []
    for li, locus in enumerate(loci):
        for ai, arch in enumerate(shared["architectures"]):
            for rep in range(shared["n_replicates"]):
                rng = _rng([seed], _TAG_INSTANCE, li, ai, rep)
                causal = np.sort(rng.choice(locus["candidates"], arch["ncsl"], replace=False))
                shared_z = rng.standard_normal(arch["ncsl"])
                own_z = rng.standard_normal((arch["ncsl"], len(SUPERPOPULATIONS)))
                beta = (
                    math.sqrt(arch["rg"]) * shared_z[:, None] + math.sqrt(1.0 - arch["rg"]) * own_z
                )
                out.append(
                    {
                        "index": (li, ai, rep),
                        "locus": locus,
                        "arch": arch,
                        "replicate": rep,
                        "name": f"{locus['locus_id']}_{_architecture_id(arch)}_rep{rep}",
                        "causal": causal,
                        "beta": beta,
                    }
                )
    return out


# ---------------------------------------------------------------------------
# One site's data
# ---------------------------------------------------------------------------


def _labels(ancestry, n, rng):
    """Exact counts by largest remainder, then shuffled, so a mix asked for is a mix held."""
    weights = [ancestry[p] for p in SUPERPOPULATIONS]
    total = math.fsum(weights)
    raw = [w / total * n for w in weights]
    counts = [int(math.floor(r)) for r in raw]
    order = sorted(range(len(raw)), key=lambda k: (-(raw[k] - counts[k]), k))
    for k in order[: n - sum(counts)]:
        counts[k] += 1
    labels = np.repeat(np.arange(len(SUPERPOPULATIONS), dtype=np.int64), counts)
    return labels[rng.permutation(n)]


def _genotypes(model, labels, rng):
    n, m = labels.size, model["freq"].shape[1]
    block = model["block"]
    genotypes = np.zeros((n, m), dtype=np.int8)
    for k in range(len(SUPERPOPULATIONS)):
        rows = np.flatnonzero(labels == k)
        if rows.size == 0:
            continue
        for b in range(model["rho"].shape[1]):
            start, stop = b * block, min((b + 1) * block, m)
            shared_w = math.sqrt(float(model["rho"][k, b]))
            own_w = math.sqrt(1.0 - float(model["rho"][k, b]))
            counts = np.zeros((rows.size, stop - start), dtype=np.int8)
            for _ in range(2):
                factor = rng.standard_normal((rows.size, 1))
                latent = shared_w * factor + own_w * rng.standard_normal((rows.size, stop - start))
                counts += (latent > model["thresholds"][k, start:stop]).astype(np.int8)
            genotypes[rows, start:stop] = counts
    return genotypes


def _write_plink1(prefix, genotypes, chrom, positions, sample_ids):
    """Variant-major PLINK1 triple. Codes: 00 hom A1, 01 missing, 10 het, 11 hom A2."""
    n, m = genotypes.shape
    with open(f"{prefix}.fam", "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(f"{iid} {iid} 0 0 0 -9\n" for iid in sample_ids)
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


def _write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(header) + "\n")
        handle.writelines("\t".join(str(v) for v in row) + "\n" for row in rows)


def _phenotype(genotypes, labels, instance, site, rng):
    """y for one instance, with the heritability hit at this site. Returns (y, h2, mafs)."""
    n = labels.size
    h2 = instance["arch"]["h2"]
    g = np.zeros(n)
    mafs = []
    for j, variant in enumerate(instance["causal"]):
        column = genotypes[:, variant].astype(np.float64)
        called = column >= 0
        mean = _fmean(column[called].tolist()) if called.any() else 0.0
        column[~called] = mean
        mafs.append(round(min(mean / 2.0, 1.0 - mean / 2.0), 6))
        g = g + column * instance["beta"][j, labels]
    g_mean = _fmean(g.tolist())
    g_var = math.fsum(((g - g_mean) ** 2).tolist()) / n
    eps = rng.standard_normal(n)
    if g_var > 0:
        noise_sd = math.sqrt(g_var * (1.0 - h2) / h2 * site["noise_scale"])
        y = (g + site["intercept"]) + noise_sd * eps
    else:
        y = site["intercept"] + eps
    y_mean = _fmean(y.tolist())
    y_var = math.fsum(((y - y_mean) ** 2).tolist()) / n
    return y, (round(g_var / y_var, 6) if y_var > 0 else 0.0), mafs


def build(spec, out_dir):
    """Write this site's bundle into ``out_dir`` (empty). Returns a summary for the answer key."""
    if spec.get("generator_version") != GENERATOR_VERSION:
        raise ValueError(
            f"this generator is version {GENERATOR_VERSION}; the spec was resolved for "
            f"version {spec.get('generator_version')}"
        )
    out = Path(out_dir)
    seed, shared, site = spec["seed"], spec["shared"], spec["site"]
    model = population_model(seed, shared)
    loci = select_loci(seed, shared, model)

    rng = _rng(spec["site_entropy"], _TAG_GENOTYPES)
    n = site["n_individuals"]
    labels = _labels(site["ancestry"], n, rng)
    genotypes = _genotypes(model, labels, rng)
    n_missing = int(round(n * genotypes.shape[1] * site["missing_rate"]))
    if n_missing:
        rows = rng.integers(0, n, n_missing)
        cols = rng.integers(0, genotypes.shape[1], n_missing)
        genotypes[rows, cols] = -1

    ids = [f"{spec['id_prefix']}{i + 1:06d}" for i in range(n)]
    _write_plink1(str(out / "site_genotypes"), genotypes, shared["chrom"], model["positions"], ids)
    _write_tsv(
        out / "site_manifest.tsv",
        ("FID", "IID", "superpopulation"),
        ((iid, iid, SUPERPOPULATIONS[k]) for iid, k in zip(ids, labels.tolist(), strict=True)),
    )
    _write_tsv(
        out / "reference_variants.tsv",
        ("snp_id", "chrom", "bp", "a1", "a2"),
        (
            (f"rs{j + 1}", shared["chrom"], int(bp), "A", "G")
            for j, bp in enumerate(model["positions"])
        ),
    )
    _write_tsv(
        out / "selected_loci.tsv",
        (
            "locus_id",
            "window_id",
            "chrom",
            "start_bp",
            "end_bp",
            "divergence_score",
            "stratum",
            "n_variants_in_window",
            "n_tag_snps",
        ),
        (
            (
                lo["locus_id"],
                lo["window_id"],
                shared["chrom"],
                lo["start_bp"],
                lo["end_bp"],
                f"{lo['divergence_score']:.6f}",
                lo["stratum"],
                lo["variants"].size,
                lo["variants"].size,
            )
            for lo in loci
        ),
    )

    pheno_dir = out / "phenotypes"
    pheno_dir.mkdir()
    summary = {"n_individuals": n, "ancestry_counts": {}, "instances": {}}
    for k, pop in enumerate(SUPERPOPULATIONS):
        count = int((labels == k).sum())
        if count:
            summary["ancestry_counts"][pop] = count
    for inst in instances(seed, shared, loci):
        noise = _rng(spec["site_entropy"], _TAG_NOISE, *inst["index"])
        y, h2, mafs = _phenotype(genotypes, labels, inst, site, noise)
        with open(pheno_dir / f"{inst['name']}.pheno", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("FID\tIID\ty\n")
            fh.writelines(
                f"{iid}\t{iid}\t{v:.6f}\n" for iid, v in zip(ids, y.tolist(), strict=True)
            )
        summary["instances"][inst["name"]] = {"empirical_h2": h2, "causal_maf": mafs}
    return summary


# ---------------------------------------------------------------------------
# The answer key (coordinator side)
# ---------------------------------------------------------------------------


def answer_key(seed, shared, summaries):
    """Rows of ``causal_manifest.tsv``: the truth, plus what each site's copy shows of it.

    ``summaries`` maps a site's client id to what :func:`build` returned for it.
    """
    model = population_model(seed, shared)
    loci = select_loci(seed, shared, model)
    sites = sorted(summaries)
    rows = []
    for inst in instances(seed, shared, loci):
        per_site = {s: summaries[s]["instances"][inst["name"]] for s in sites}
        causal = inst["causal"].tolist()
        row = {
            "locus_id": inst["locus"]["locus_id"],
            "architecture_id": _architecture_id(inst["arch"]),
            "replicate": inst["replicate"],
            "ncsl": inst["arch"]["ncsl"],
            "h2_target": inst["arch"]["h2"],
            "rg": inst["arch"]["rg"],
            "causal_mode": "shared",
            "causal_snp_ids": ",".join(f"rs{j + 1}" for j in causal),
            "causal_bp": ",".join(str(int(model["positions"][j])) for j in causal),
            "causal_snp_ids_by_pop_json": "",
            "per_site_mafs_json": _json({s: per_site[s]["causal_maf"] for s in sites}),
            "ancestry_specific_required": False,
            "ancestry_specific_used": False,
            "ancestry_divergent_required": False,
            "ancestry_divergent_used": False,
        }
        for s in sites:
            row[f"empirical_h2_{s}"] = per_site[s]["empirical_h2"]
        rows.append(row)
    return rows


def _json(value):
    return json.dumps(value, sort_keys=True)
