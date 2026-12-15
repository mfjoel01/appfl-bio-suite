"""Synthetic sites: each site generates its own data from a federation seed.

WHY THIS EXISTS
---------------
A site that has set up its endpoint can run any experiment the suite ships, but until now
it also needed data the coordinator generated and carried to it: a multi-gigabyte bundle
per site, cut on the coordinator and handed over by transfer. That does not scale with a
federation that keeps adding sites, and handing every site the same bundle would make the
federation pointless -- identical sites teach a federated model nothing a single site
does not.

So an experiment in ``federation.yaml`` can declare a ``synthetic`` block instead of
per-site data. Before the run, the coordinator sends each site a small spec and the source
of the experiment's generator (``experiments/<pkg>/synthetic.py``); the site writes its
own bundle into its ``data_dir``. Nothing large moves, and a site that joins tomorrow gets
its data the same way.

FIXED EFFECTS AND RANDOM EFFECTS
--------------------------------
The federation ``seed`` fixes the shared truth every site's data is drawn around (causal
variants, effect sizes, the true classifier, allele frequencies). Each site's own stream
is mixed from that seed and the site's id (:func:`site_entropy`), so every site holds
different individuals, and its site-level random effects -- sample size, ancestry mix,
covariate shift, prevalence, noise -- are drawn from it and scaled by ``heterogeneity``.
The same seed and site always give the same bytes; a new site gets new data without
anyone choosing a seed for it. A coordinator can pin any random effect for one site in
that site's ``synthetic`` block.

THE COORDINATOR CHECKS EVERY BYTE
---------------------------------
The coordinator runs the same generator text on the same specs (:func:`build_local`).
That copy is what it needs anyway -- the fine-mapping answer key, the DRS registry, a
pooled baseline over every site's data -- and it is the expected value for every file at
every site. :func:`dispatch` compares each site's checksums with it before APPFL starts;
a mismatch stops the run. Determinism is checked, not assumed. The generators are written
so it holds (see ``experiments/fine_mapping/synthetic.py``), and numpy, whose random
streams can change between releases, is one of the packages the pre-run site check holds
every site to.

THIS RELAXES "SIMULATION IS COORDINATOR-SIDE ONLY", NARROWLY
------------------------------------------------------------
``core/simulation.py`` keeps simulation off partner machines because its dependencies
are heavy and its code imports the suite. Neither applies here: a generator imports only
the standard library and numpy, it is shipped as source like the experiment's dataset
loader, and it runs as one task before the run. The full ``simulate`` pipeline, with
PLINK and LD-divergence locus selection across sites, stays on the coordinator.

DATA SAFETY
-----------
:func:`materialize_site` writes only into an empty or missing ``data_dir``, or into one it
wrote itself (it leaves a ``SYNTHETIC.json`` stamp). A directory holding anything else --
a real bundle, say -- is refused rather than overwritten.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import types
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from appfl_bio_suite.core.config import FederationError
from appfl_bio_suite.core.experiments import get_spec

__all__ = [
    "Plan",
    "SitePlan",
    "LocalCopy",
    "DispatchReport",
    "STAMP_FILENAME",
    "SAMPLE_SEED",
    "SAMPLE_PLANS",
    "generator_source",
    "load_generator",
    "site_entropy",
    "make_plan",
    "plan_for",
    "materialize_site",
    "build_local",
    "apply",
    "dispatch",
    "sample_plan",
    "build_sample",
]

STAMP_FILENAME = "SYNTHETIC.json"
DEFAULT_ROOT = Path("local/synthetic")
DEFAULT_SITE_DIRNAME = "synthetic_data"
DEFAULT_DRS_HOSTNAME = "drs.local"
DEFAULT_TIMEOUT = 1800.0

# The bundled samples are these plans, built with this seed. tests/test_synthetic_sites.py
# rebuilds them and compares every byte with scripts/sample-data.sha256.
SAMPLE_SEED = 42
SAMPLE_PLANS: dict[str, dict[str, Any]] = {
    "fine-mapping": {
        "profile": "tiny",
        "heterogeneity": 0.5,
        "sites": [
            (
                "site-a",
                {"ancestry": {"EUR": 0.60, "AFR": 0.15, "AMR": 0.15, "CSA": 0.05, "EAS": 0.05}},
                {"permission": "DUO:0000042"},
            ),
            (
                "site-b",
                {"ancestry": {"AFR": 0.95, "EUR": 0.03, "CSA": 0.02}},
                {"permission": "DUO:0000006", "modifiers": [{"id": "DUO:0000018"}]},
            ),
            (
                "site-c",
                {"ancestry": {"MID": 0.50, "CSA": 0.30, "AFR": 0.10, "EUR": 0.10}},
                {"permission": "DUO:0000042", "modifiers": [{"id": "DUO:0000019"}]},
            ),
        ],
    },
    "gwas": {
        "profile": "tiny",
        "heterogeneity": 0.5,
        "sites": [("Site1", {"n_individuals": 250}, None), ("Site2", {"n_individuals": 150}, None)],
    },
    "flamby-heart-disease": {
        "profile": "tiny",
        "heterogeneity": 0.5,
        "sites": [("Site1", {}, None), ("Site2", {}, None)],
    },
}

# Pinned so a rebuilt sample registry is byte-identical; a registry records when it was
# made, and the sample's was "never" in any sense that matters.
_SAMPLE_TIME = "2026-01-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# Generators and seeds
# ---------------------------------------------------------------------------


def _generator_path(experiment: str) -> Path:
    spec = get_spec(experiment)
    if not spec.site_generator:
        raise FederationError(
            f"'{experiment}' has no site generator, so it cannot use synthetic sites. "
            "Experiments with one: " + ", ".join(sorted(s for s in _experiments_with_generators()))
        )
    return spec.package_path / f"{spec.site_generator}.py"


def _experiments_with_generators() -> list[str]:
    from appfl_bio_suite.core.experiments import REGISTRY

    return [name for name, spec in REGISTRY.items() if spec.site_generator]


def generator_source(experiment: str) -> str:
    """The exact text a site executes. The coordinator executes the same text."""
    return _generator_path(experiment).read_text(encoding="utf-8")


def load_generator(experiment: str, source: str | None = None) -> types.ModuleType:
    """The generator as a module, made from its source the way a site makes it."""
    module = types.ModuleType(f"synthetic_{experiment.replace('-', '_')}")
    text = source if source is not None else generator_source(experiment)
    exec(compile(text, f"<{experiment} synthetic generator>", "exec"), module.__dict__)  # noqa: S102
    return module


def _digest_words(text: str) -> list[int]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]


def site_entropy(seed: int, experiment: str, site_key: str) -> list[int]:
    """A site's own stream: the federation seed mixed with the experiment and site id.

    Keyed by the site's id (``site:`` in federation.yaml), not its client id, so renaming
    a client in one experiment does not change what that institution holds.
    """
    return [int(seed), *_digest_words(f"{experiment}\0{site_key}")]


def _id_prefix(experiment: str, site_key: str) -> str:
    return "SYN" + hashlib.sha256(f"ids\0{experiment}\0{site_key}".encode()).hexdigest()[:6]


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


@dataclass
class SitePlan:
    client_id: str
    site_key: str
    spec: dict[str, Any]
    # Where the site writes its bundle on its own machine. Not part of the plan's key:
    # moving the directory does not change the data.
    data_dir: str | None = None
    # The terms as the coordinator configured them, and the DATA_USE.json body made from
    # them once the bundle has a DRS id (which the profile names).
    data_use: dict[str, Any] | None = None
    profile: dict[str, Any] | None = None


@dataclass
class Plan:
    experiment: str
    seed: int
    profile: str
    heterogeneity: float
    shared: dict[str, Any]
    sites: list[SitePlan]
    source_sha256: str
    drs_hostname: str = DEFAULT_DRS_HOSTNAME

    def record(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "seed": self.seed,
            "profile": self.profile,
            "heterogeneity": self.heterogeneity,
            "generator_sha256": self.source_sha256,
            "drs_hostname": self.drs_hostname,
            "shared": self.shared,
            "sites": [
                {
                    "client_id": s.client_id,
                    "site": s.site_key,
                    "spec": s.spec,
                    "data_use": s.data_use,
                }
                for s in self.sites
            ],
        }

    @property
    def key(self) -> str:
        """Names the coordinator's copy: changes exactly when some site's bytes would."""
        text = json.dumps(self.record(), sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

    def site(self, client_id: str) -> SitePlan:
        for site in self.sites:
            if site.client_id == client_id:
                return site
        raise KeyError(client_id)

    def render(self) -> str:
        lines = [
            f"Synthetic {self.experiment} data: seed {self.seed}, profile '{self.profile}', "
            f"heterogeneity {self.heterogeneity:g} (plan {self.key})"
        ]
        width = max([len(s.client_id) for s in self.sites] + [6])
        for site in self.sites:
            effects = "  ".join(
                f"{key}={_short(value)}" for key, value in site.spec["site"].items()
            )
            lines.append(f"  {site.client_id:{width}}  {effects}")
            if site.data_dir:
                lines.append(f"  {'':{width}}  writes {site.data_dir}")
        return "\n".join(lines)


def _short(value: Any) -> str:
    if isinstance(value, dict):
        shown = sorted(((v, k) for k, v in value.items() if v), reverse=True)
        return ",".join(f"{k}:{v:.2f}" for v, k in shown)
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def make_plan(
    experiment: str,
    *,
    seed: int,
    profile: str,
    heterogeneity: float,
    params: dict[str, Any] | None = None,
    sites: list[tuple[str, str, dict[str, Any] | None, dict[str, Any] | None, str | None]],
    drs_hostname: str = DEFAULT_DRS_HOSTNAME,
) -> Plan:
    """Resolve every site's spec. ``sites`` holds (client_id, site_key, overrides, data
    use terms, data_dir)."""
    source = generator_source(experiment)
    generator = load_generator(experiment, source)
    try:
        shared = generator.shared_params(profile, params or {})
    except (ValueError, TypeError, KeyError) as exc:
        raise FederationError(f"synthetic {experiment}: {exc}") from exc

    keys = [site_key for _, site_key, *_ in sites]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise FederationError(
            f"synthetic {experiment}: site(s) {repeated} appear more than once. Synthetic "
            "data is keyed by site, so two entries for one site would hold the same people."
        )
    if not sites:
        raise FederationError(f"synthetic {experiment}: the experiment lists no sites")

    planned = []
    for client_id, site_key, overrides, data_use, data_dir in sites:
        entropy = site_entropy(seed, experiment, site_key)
        try:
            effects = generator.resolve_site(shared, heterogeneity, entropy, overrides or {})
        except (ValueError, TypeError, KeyError) as exc:
            raise FederationError(f"synthetic {experiment}, site {client_id}: {exc}") from exc
        if data_use is not None and experiment != "fine-mapping":
            raise FederationError(
                f"synthetic {experiment}, site {client_id}: data_use terms apply only to "
                "fine-mapping, whose loader enforces them"
            )
        spec = {
            "experiment": experiment,
            "generator_version": generator.GENERATOR_VERSION,
            "seed": int(seed),
            "site_key": site_key,
            "site_entropy": entropy,
            "id_prefix": _id_prefix(experiment, site_key),
            "shared": shared,
            "site": effects,
        }
        planned.append(SitePlan(client_id, site_key, spec, data_dir, data_use))
    return Plan(
        experiment=experiment,
        seed=int(seed),
        profile=profile,
        heterogeneity=float(heterogeneity),
        shared=shared,
        sites=planned,
        source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
        drs_hostname=drs_hostname,
    )


def plan_for(federation, experiment: str) -> Plan:
    """The plan a federation.yaml declares for one experiment."""
    exp = federation.experiment(experiment)
    cfg = exp.synthetic
    if cfg is None:
        raise FederationError(f"experiment '{experiment}' declares no synthetic block")
    drs = getattr(federation.ga4gh, "drs", None) if federation.ga4gh else None
    sites = []
    for entry in exp.sites:
        overrides = dict(entry.synthetic or {})
        terms = overrides.pop("data_use", None) or cfg.data_use
        data_dir = entry.data_dir or f"{entry.output_dir.rstrip('/')}/{DEFAULT_SITE_DIRNAME}"
        sites.append((entry.client_id, entry.site, overrides, terms, data_dir))
    return make_plan(
        experiment,
        seed=cfg.seed,
        profile=cfg.profile,
        heterogeneity=cfg.heterogeneity,
        params=cfg.params,
        sites=sites,
        drs_hostname=drs.hostname if drs is not None else DEFAULT_DRS_HOSTNAME,
    )


# ---------------------------------------------------------------------------
# What runs at a site
# ---------------------------------------------------------------------------


def materialize_site(source: str, spec: dict, data_dir: str, force: bool = False) -> dict:
    """Generate one site's bundle into ``data_dir`` and return its checksums.

    Runs on a partner's endpoint, and on the coordinator for its own copy. Self-contained
    on purpose: Globus Compute ships this function's source (``CombinedCode``), so it may
    use only the standard library and must not call anything else in this module.

    ``data_dir`` is written only when it is missing, empty, or stamped by an earlier call.
    A stamp matching ``spec`` means the bundle is already there; it is re-checksummed and
    reused unless ``force``. The new bundle is built in a sibling directory and swapped
    in, so an interrupted generation never leaves a half-written ``data_dir``.
    """
    import hashlib
    import json
    import os
    import shutil
    import types
    from pathlib import Path

    stamp_name = "SYNTHETIC.json"
    data_use = spec.get("data_use")
    stamp = (
        json.dumps({k: v for k, v in spec.items() if k != "data_use"}, sort_keys=True, indent=2)
        + "\n"
    )
    target = Path(data_dir)

    def checksums(root):
        out = {}
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            out[path.relative_to(root).as_posix()] = digest.hexdigest()
        return out

    def write_terms(root):
        profile = root / "DATA_USE.json"
        if data_use:
            profile.write_text(json.dumps(data_use, indent=2) + "\n", encoding="utf-8")
        elif profile.is_file():
            profile.unlink()

    ours = False
    if target.exists():
        if not target.is_dir():
            raise RuntimeError(f"{target} exists and is not a directory")
        present = target / stamp_name
        ours = present.is_file()
        if not ours and any(target.iterdir()):
            raise RuntimeError(
                f"{target} holds files the synthetic generator did not write, so it will "
                "not be overwritten. Point this site's data_dir at an empty directory, or "
                "leave data_dir unset to use <output_dir>/synthetic_data."
            )
        if ours and not force and present.read_text(encoding="utf-8") == stamp:
            write_terms(target)
            return {
                "status": "reused",
                "data_dir": str(target),
                "files": checksums(target),
                "summary": None,
            }

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.synthetic-{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        module = types.ModuleType("synthetic_generator")
        exec(compile(source, "<synthetic generator>", "exec"), module.__dict__)  # noqa: S102
        summary = module.build(spec, str(staging))
        (staging / stamp_name).write_text(stamp, encoding="utf-8")
        write_terms(staging)
        if target.exists():
            retired = target.parent / f".{target.name}.retired-{os.getpid()}"
            shutil.rmtree(retired, ignore_errors=True)
            target.rename(retired)
            staging.rename(target)
            shutil.rmtree(retired, ignore_errors=True)
        else:
            staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "status": "generated",
        "data_dir": str(target),
        "files": checksums(target),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# The coordinator's copy
# ---------------------------------------------------------------------------


@dataclass
class LocalCopy:
    root: Path
    site_dirs: dict[str, Path]
    files: dict[str, dict[str, str]]
    summaries: dict[str, Any]
    registry: Path | None = None
    answer_key: Path | None = None
    drs_uris: dict[str, str] = field(default_factory=dict)
    reused: bool = False


def _load_copy(plan: Plan, root: Path) -> LocalCopy:
    files = json.loads((root / "site_files.json").read_text(encoding="utf-8"))
    summaries = json.loads((root / "summaries.json").read_text(encoding="utf-8"))
    registry = root / "drs_registry.json"
    answer_key = root / "ground_truth" / "causal_manifest.tsv"
    copy = LocalCopy(
        root=root,
        site_dirs={s.client_id: root / s.client_id / "data" for s in plan.sites},
        files=files,
        summaries=summaries,
        registry=registry if registry.is_file() else None,
        answer_key=answer_key if answer_key.is_file() else None,
        reused=True,
    )
    _attach_data_use(plan, copy)
    return copy


def build_local(plan: Plan, root: Path | None = None) -> LocalCopy:
    """Generate every site's bundle on the coordinator, plus what only it holds.

    Reused when this exact plan was built before: the directory is named by the plan's
    key, which changes whenever any site's bytes would.
    """
    root = Path(root) if root is not None else DEFAULT_ROOT / plan.experiment / plan.key
    root = root.resolve()
    record = json.dumps(plan.record(), sort_keys=True, indent=2, default=str) + "\n"
    if (root / "COMPLETE").is_file() and (root / "plan.json").read_text(encoding="utf-8") == record:
        return _load_copy(plan, root)
    if root.exists() and any(root.iterdir()):
        if not (root / "plan.json").is_file():
            raise RuntimeError(
                f"{root} holds files this command did not write; choose an empty directory"
            )
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    source = generator_source(plan.experiment)
    generator = load_generator(plan.experiment, source)
    site_dirs: dict[str, Path] = {}
    summaries: dict[str, Any] = {}
    for site in plan.sites:
        site_dir = root / site.client_id / "data"
        result = materialize_site(source, site.spec, str(site_dir))
        site_dirs[site.client_id] = site_dir
        summaries[site.client_id] = result["summary"]

    copy = LocalCopy(root=root, site_dirs=site_dirs, files={}, summaries=summaries)
    if plan.experiment == "fine-mapping":
        _fine_mapping_extras(plan, generator, copy)
    _attach_data_use(plan, copy)
    for site in plan.sites:
        # Writes DATA_USE.json where the site has terms, exactly as the site will, and
        # returns the checksums every site's copy is held to.
        result = materialize_site(source, _dispatch_spec(site), str(site_dirs[site.client_id]))
        copy.files[site.client_id] = result["files"]

    (root / "site_files.json").write_text(json.dumps(copy.files, indent=2, sort_keys=True) + "\n")
    (root / "summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")
    (root / "plan.json").write_text(record, encoding="utf-8")
    (root / "COMPLETE").write_text("", encoding="utf-8")
    return copy


def _fine_mapping_extras(plan: Plan, generator, copy: LocalCopy) -> None:
    """The answer key, the fit's MAF filter, and a DRS id for every site's bundle."""
    import yaml

    from appfl_bio_suite.core.ga4gh.drs import build_registry

    rows = generator.answer_key(plan.seed, plan.shared, copy.summaries)
    truth = copy.root / "ground_truth" / "causal_manifest.tsv"
    truth.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with truth.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write("\t".join(str(row[c]) for c in columns) + "\n")
    copy.answer_key = truth

    (copy.root / "pipeline_config.yaml").write_text(
        yaml.safe_dump({"fine_mapping": {"maf": plan.shared["fit_maf"]}}, sort_keys=True)
    )
    registry = build_registry(copy.root, hostname=plan.drs_hostname, experiment="fine-mapping")
    copy.registry = registry.save(copy.root / "drs_registry.json")


def _attach_data_use(plan: Plan, copy: LocalCopy) -> None:
    """Resolve each site's DRS id, and the DUO profile that names it."""
    if copy.registry is None:
        return
    from appfl_bio_suite.core.ga4gh.drs import DrsRegistry

    registry = DrsRegistry.load(copy.registry)
    for site in plan.sites:
        obj = registry.by_name(site.client_id)
        if obj is not None:
            copy.drs_uris[site.client_id] = obj.self_uri
        site.profile = _profile(plan, site, copy.drs_uris.get(site.client_id))


def _profile(plan: Plan, site: SitePlan, drs_uri: str | None) -> dict[str, Any] | None:
    if not site.data_use:
        return None
    from appfl_bio_suite.core.ga4gh.duo import DataUseProfile, _snapshot_version

    terms = site.data_use
    profile = DataUseProfile(
        dataset_id=f"{plan.experiment}/{site.client_id}",
        site=site.client_id,
        drs_uri=drs_uri,
        description=(
            "SIMULATED DATA, generated at this site from the federation's seed. These "
            "individuals do not exist and no real consent was given, so these terms are "
            "illustrative rather than derived from a data access agreement. They are "
            "enforced exactly as real terms would be."
        ),
        steward=terms.get("steward", "the coordinator of this federation"),
        permission=terms["permission"],
        permission_value=list(terms.get("permission_value", [])),
        modifiers=[dict(m) for m in terms.get("modifiers", [])],
        duo_version=_snapshot_version(),
    )
    return profile.to_dict()


def _dispatch_spec(site: SitePlan) -> dict[str, Any]:
    spec = dict(site.spec)
    if site.profile:
        spec["data_use"] = site.profile
    return spec


# ---------------------------------------------------------------------------
# Pointing a federation at the data
# ---------------------------------------------------------------------------


def apply(federation, experiment: str, plan: Plan, copy: LocalCopy, *, remote: bool) -> None:
    """Point the experiment's sites at their synthetic data, in place.

    ``remote`` keeps each site's own ``data_dir`` (the site writes there); otherwise the
    sites read the coordinator's copy, which is how a serial run uses it.
    """
    exp = federation.experiment(experiment)
    for entry in exp.sites:
        site = plan.site(entry.client_id)
        data_dir = site.data_dir if remote else str(copy.site_dirs[entry.client_id])
        object.__setattr__(entry, "data_dir", data_dir)
        effects = site.spec["site"]
        if "n_individuals" in effects:
            object.__setattr__(entry, "expected_samples", int(effects["n_individuals"]))
        if entry.client_id in copy.drs_uris:
            object.__setattr__(entry, "drs_uri", copy.drs_uris[entry.client_id])
        profile = copy.site_dirs[entry.client_id] / "DATA_USE.json"
        object.__setattr__(entry, "data_use_profile", str(profile) if profile.is_file() else None)

    if experiment == "fine-mapping":
        from appfl_bio_suite.core.config import DrsService, GA4GHServices

        object.__setattr__(exp, "causal_manifest", str(copy.answer_key))
        if exp.maf is None:
            object.__setattr__(exp, "maf", plan.shared["fit_maf"])
        services = federation.ga4gh or GA4GHServices()
        drs = DrsService(hostname=plan.drs_hostname, registry=str(copy.registry))
        object.__setattr__(services, "drs", drs)
        object.__setattr__(federation, "ga4gh", services)
    elif experiment == "flamby-heart-disease":
        object.__setattr__(exp, "dataset", "SyntheticHeartDisease")
        object.__setattr__(exp, "num_clients", None)


# ---------------------------------------------------------------------------
# Generating at the sites
# ---------------------------------------------------------------------------


@dataclass
class SiteGeneration:
    client_id: str
    endpoint: str | None
    ok: bool
    status: str = ""
    elapsed: float = 0.0
    mismatched: list[str] = field(default_factory=list)
    error: str | None = None
    diagnosis: str | None = None

    def render(self) -> str:
        head = f"{self.client_id} ({self.endpoint})"
        if self.ok:
            return f"PASS  {head}  {self.status}, checksums match, {self.elapsed:.1f}s"
        out = [f"FAIL  {head}"]
        if self.error:
            out.append(f"      {self.error}")
        if self.mismatched:
            shown = ", ".join(self.mismatched[:5])
            more = f" and {len(self.mismatched) - 5} more" if len(self.mismatched) > 5 else ""
            out.append(f"      differs from the coordinator's copy: {shown}{more}")
        if self.diagnosis:
            out.extend(f"      {line}" for line in self.diagnosis.splitlines())
        return "\n".join(out)


@dataclass
class DispatchReport:
    experiment: str
    plan_key: str
    sites: list[SiteGeneration]

    @property
    def ok(self) -> bool:
        return all(site.ok for site in self.sites)

    def render(self) -> str:
        lines = [f"Synthetic data at the sites (plan {self.plan_key}):"]
        lines.extend(site.render() for site in self.sites)
        return "\n".join(lines)

    def write(self, directory: Path) -> Path:
        path = Path(directory) / "synthetic_sites.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "experiment": self.experiment,
            "plan": self.plan_key,
            "ok": self.ok,
            "sites": [site.__dict__ for site in self.sites],
        }
        path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        return path


def _compare(expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    names = sorted(set(expected) | set(actual))
    return [name for name in names if expected.get(name) != actual.get(name)]


def _globus_runner(credentials):
    """Submit ``fn(*args)`` to an endpoint and wait; returns a callable for :func:`dispatch`."""

    def run(uuid: str, timeout: float, fn: Callable, *args):
        from globus_compute_sdk import Executor
        from globus_compute_sdk.serialize import CombinedCode, ComputeSerializer

        kwargs = {"client": credentials[uuid].client()} if credentials else {}
        executor = Executor(endpoint_id=uuid, **kwargs)
        executor.task_group_id = None
        executor.serializer = ComputeSerializer(strategy_code=CombinedCode())
        try:
            return executor.submit(fn, *args).result(timeout=timeout)
        finally:
            # Not the context manager: its shutdown waits for a task the timeout gave up
            # on. Same reasoning as core/endpoint.py::smoke_test.
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception:  # noqa: BLE001 - cleanup must not replace the real result
                pass

    return run


def dispatch(
    federation,
    experiment: str,
    plan: Plan,
    copy: LocalCopy,
    *,
    credentials: dict | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    runner: Callable | None = None,
) -> DispatchReport:
    """Have every site generate its bundle, then hold its checksums to the coordinator's.

    A site that reports an existing bundle whose checksums differ (edited, or cut short
    by something outside the generator) is asked once more with ``force`` set.
    """
    from appfl_bio_suite.core.endpoint import explain_submit_failure

    run = runner or _globus_runner(credentials)
    source = generator_source(experiment)
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != plan.source_sha256:
        raise RuntimeError("the generator changed after the plan was made; plan again")
    endpoints = {e.client_id: e.endpoint_uuid for e in federation.experiment(experiment).sites}

    def one(site: SitePlan) -> SiteGeneration:
        uuid = endpoints.get(site.client_id)
        started = time.time()
        if not uuid:
            return SiteGeneration(site.client_id, None, ok=False, error="no endpoint registered")
        spec = _dispatch_spec(site)
        try:
            result = run(uuid, timeout, materialize_site, source, spec, site.data_dir)
            mismatched = _compare(copy.files[site.client_id], result["files"])
            if mismatched and result.get("status") == "reused":
                result = run(uuid, timeout, materialize_site, source, spec, site.data_dir, True)
                mismatched = _compare(copy.files[site.client_id], result["files"])
            return SiteGeneration(
                site.client_id,
                uuid,
                ok=not mismatched,
                status=f"{result.get('status')} in {result.get('data_dir')}",
                elapsed=time.time() - started,
                mismatched=mismatched,
                diagnosis=(
                    "The site ran the same generator on the same spec and wrote different "
                    "bytes. Check that its numpy matches the coordinator's (the pre-run "
                    "site check reports it)."
                    if mismatched
                    else None
                ),
            )
        except Exception as exc:  # noqa: BLE001 - every failure is reported per site
            return SiteGeneration(
                site.client_id,
                uuid,
                ok=False,
                elapsed=time.time() - started,
                error=f"{type(exc).__name__}: {exc}",
                diagnosis=explain_submit_failure(exc),
            )

    with ThreadPoolExecutor(max_workers=max(1, len(plan.sites))) as pool:
        results = list(pool.map(one, plan.sites))
    return DispatchReport(experiment, plan.key, results)


# ---------------------------------------------------------------------------
# The bundled samples
# ---------------------------------------------------------------------------


def sample_plan(experiment: str) -> Plan:
    """The plan the bundled sample for ``experiment`` is built from."""
    if experiment not in SAMPLE_PLANS:
        raise FederationError(f"no synthetic sample plan for '{experiment}'")
    cfg = SAMPLE_PLANS[experiment]
    return make_plan(
        experiment,
        seed=SAMPLE_SEED,
        profile=cfg["profile"],
        heterogeneity=cfg["heterogeneity"],
        sites=[(cid, cid, overrides, terms, None) for cid, overrides, terms in cfg["sites"]],
    )


def build_sample(experiment: str, destination: Path) -> list[Path]:
    """Rebuild a bundled sample into ``destination``. Returns the files written.

    The layout is the one ``simulate`` writes, so ``--sample-data`` runs exactly what a
    ``--data-root`` run would. The DRS registry is written without timestamps or local
    paths, so a rebuild is byte-identical to what ships.
    """
    import tempfile

    destination = Path(destination)
    plan = sample_plan(experiment)
    with tempfile.TemporaryDirectory(prefix="synthetic-sample-") as tmp:
        copy = build_local(plan, Path(tmp) / "copy")
        for site in plan.sites:
            target = destination / site.client_id / "data"
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(copy.site_dirs[site.client_id], target)
        if experiment == "fine-mapping":
            (destination / "ground_truth").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(copy.answer_key, destination / "ground_truth" / "causal_manifest.tsv")
            shutil.copyfile(
                copy.root / "pipeline_config.yaml", destination / "pipeline_config.yaml"
            )
            _write_sample_registry(copy.registry, destination / "drs_registry.json")
    return sorted(p for p in destination.rglob("*") if p.is_file())


def _write_sample_registry(source: Path, destination: Path) -> None:
    from appfl_bio_suite.core.ga4gh.drs import DrsRegistry

    registry = DrsRegistry.load(source)
    registry.created_time = _SAMPLE_TIME
    registry.source = "Bundled synthetic fine-mapping sample"
    registry.suite_version = ""
    for obj in registry.objects.values():
        obj.created_time = _SAMPLE_TIME
        obj.access_methods = []
    registry.save(destination)


def _main(argv: list[str]) -> int:  # pragma: no cover - thin wrapper for scripts/
    print(json.dumps(sample_plan(argv[0]).record(), indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main(sys.argv[1:]))
