"""Heart-disease-shaped site data generated from a federation seed, at the site.

THIS FILE'S SOURCE IS SENT TO A PARTNER'S ENDPOINT AND EXECUTED THERE. It follows the
shipped-module rule (standard library and numpy only) for the reason, and under the
determinism rules, given in ``experiments/fine_mapping/synthetic.py``.

The records have Fed-Heart-Disease's shape -- 13 features and a binary label -- and none
of its content. They exist so a federation can train the experiment's model on as many
sites as it has, without the FLamby download and without four real centers capping the
site count.

FIXED EFFECTS AND RANDOM EFFECTS
--------------------------------
The federation seed fixes the true classifier: a weight per feature and an intercept,
with labels from a probit model (``y = 1[x.w + b + e > 0]``, ``e`` standard normal). Each
site's seed draws its records. The site's random effects, drawn on the coordinator by
:func:`resolve_site` and scaled by ``heterogeneity``, are covariate shift (a mean and a
scale per feature), a shift in disease prevalence, a label-noise rate, and the numbers of
training and held-out records. Each site's held-out set comes from its own distribution,
as in Fed-Heart-Disease, where each center is evaluated on its own patients.

``heart-disease.npz`` is written with fixed zip timestamps, because ``numpy.savez``
stamps the current time into the archive and identical arrays would otherwise give
different bytes on every run.
"""

import io
import math
import zipfile
from pathlib import Path

import numpy as np

EXPERIMENT = "flamby-heart-disease"
GENERATOR_VERSION = 1

N_FEATURES = 13
FILENAME = "heart-disease.npz"

_TAG_TRUTH = 1
_TAG_RECORDS = 11
_TAG_EFFECTS = 21

PROFILES = {
    "tiny": {"n_train": 24, "n_test": 16, "prevalence": 0.45, "signal": 1.0},
    "small": {"n_train": 200, "n_test": 60, "prevalence": 0.45, "signal": 1.0},
    "standard": {"n_train": 600, "n_test": 150, "prevalence": 0.45, "signal": 1.0},
}

SITE_FIELDS = ("n_train", "n_test", "prevalence_shift", "covariate_shift", "label_noise")


def _rng(entropy, *tags):
    return np.random.default_rng(np.random.SeedSequence([int(e) for e in entropy] + list(tags)))


def shared_params(profile, params=None):
    if profile not in PROFILES:
        raise ValueError(f"unknown heart-disease profile '{profile}'; known: {', '.join(PROFILES)}")
    shared = dict(PROFILES[profile])
    for key, value in (params or {}).items():
        if key not in shared:
            raise ValueError(
                f"unknown heart-disease synthetic parameter '{key}'; known: "
                f"{', '.join(sorted(shared))}"
            )
        shared[key] = value
    shared["n_train"], shared["n_test"] = int(shared["n_train"]), int(shared["n_test"])
    shared["prevalence"], shared["signal"] = float(shared["prevalence"]), float(shared["signal"])
    if shared["n_train"] < 4 or shared["n_test"] < 2:
        raise ValueError("a heart-disease site needs at least 4 training and 2 held-out records")
    if not 0 < shared["prevalence"] < 1 or shared["signal"] <= 0:
        raise ValueError("prevalence must be in (0, 1) and signal positive")
    return shared


def resolve_site(shared, heterogeneity, site_entropy, overrides=None):
    h = float(heterogeneity)
    rng = _rng(site_entropy, _TAG_EFFECTS)
    z = rng.standard_normal(3)
    site = {
        "n_train": max(4, int(round(shared["n_train"] * math.exp(0.6 * h * float(z[0]))))),
        "n_test": max(2, int(round(shared["n_test"] * math.exp(0.6 * h * float(z[0]))))),
        "prevalence_shift": round(0.75 * h * float(z[1]), 6),
        "covariate_shift": round(0.5 * h, 6),
        "label_noise": round(0.1 * h * float(rng.random()), 6),
    }
    for key, value in (overrides or {}).items():
        if key not in SITE_FIELDS:
            raise ValueError(
                f"unknown heart-disease site setting '{key}'; known: {', '.join(SITE_FIELDS)}"
            )
        site[key] = int(value) if key in ("n_train", "n_test") else float(value)
    if site["n_train"] < 4 or site["n_test"] < 2:
        raise ValueError("a site needs at least 4 training and 2 held-out records")
    if not 0 <= site["label_noise"] < 0.5 or site["covariate_shift"] < 0:
        raise ValueError("label_noise must be in [0, 0.5) and covariate_shift non-negative")
    return site


def true_model(seed, shared):
    """The classifier every site's labels come from."""
    from statistics import NormalDist

    rng = _rng([seed], _TAG_TRUTH)
    weights = rng.standard_normal(N_FEATURES) * (shared["signal"] / math.sqrt(N_FEATURES))
    # Under x ~ N(0, I), x.w + e is N(0, 1 + |w|^2); place the threshold for `prevalence`.
    spread = math.sqrt(1.0 + math.fsum(float(w) * float(w) for w in weights))
    intercept = NormalDist().inv_cdf(shared["prevalence"]) * spread
    return weights, intercept


def _records(n, weights, intercept, shift, scale, site, rng):
    x = shift + scale * rng.standard_normal((n, N_FEATURES))
    score = np.full(n, intercept + site["prevalence_shift"])
    for j in range(N_FEATURES):
        score = score + x[:, j] * float(weights[j])
    y = (score + rng.standard_normal(n) > 0).astype(np.int64)
    flip = rng.random(n) < site["label_noise"]
    y = np.where(flip, 1 - y, y)
    return x.astype(np.float32), y.reshape(-1, 1).astype(np.float32)


def _write_npz(path, arrays):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.ascontiguousarray(array), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, buffer.getvalue())


def build(spec, out_dir):
    """Write this site's ``heart-disease.npz`` into ``out_dir`` (empty)."""
    if spec.get("generator_version") != GENERATOR_VERSION:
        raise ValueError(
            f"this generator is version {GENERATOR_VERSION}; the spec was resolved for "
            f"version {spec.get('generator_version')}"
        )
    shared, site = spec["shared"], spec["site"]
    weights, intercept = true_model(spec["seed"], shared)
    rng = _rng(spec["site_entropy"], _TAG_RECORDS)
    shift = site["covariate_shift"] * rng.standard_normal(N_FEATURES)
    # math.exp per feature, not np.exp: numpy's vectorized exp can take a different code
    # path on a different CPU, and this value reaches every record.
    scale = np.array(
        [
            math.exp(0.5 * site["covariate_shift"] * float(v))
            for v in rng.standard_normal(N_FEATURES)
        ]
    )
    train_x, train_y = _records(site["n_train"], weights, intercept, shift, scale, site, rng)
    test_x, test_y = _records(site["n_test"], weights, intercept, shift, scale, site, rng)
    _write_npz(
        Path(out_dir) / FILENAME,
        {"train_x": train_x, "train_y": train_y, "test_x": test_x, "test_y": test_y},
    )
    return {
        "n_train": int(train_y.shape[0]),
        "n_test": int(test_y.shape[0]),
        "train_prevalence": round(float(train_y.mean()), 6),
    }
