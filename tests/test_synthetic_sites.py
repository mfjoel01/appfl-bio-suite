"""Synthetic sites: each site generates its own data from the federation's seed.

What these hold the feature to:

* the same seed and site give the same bytes, anywhere, and different sites differ;
* adding a site never changes what the existing sites hold;
* ``heterogeneity`` 0 gives every site the base effects, and overrides pin one site;
* a site writes only into an empty directory or one it wrote itself;
* the function a site runs works from its own source, without the suite installed;
* the coordinator stops a run when a site's bytes differ from its own copy;
* the bundled samples are exactly the generators' output for the sample plans.
"""

from __future__ import annotations

import hashlib
import inspect
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

from appfl_bio_suite.cli import main
from appfl_bio_suite.core import synthetic as sy
from appfl_bio_suite.core.config import Federation, FederationError
from appfl_bio_suite.core.experiments import get_spec, repo_root

GENERATING = ["fine-mapping", "gwas", "flamby-heart-disease"]


def _plan(
    experiment, *, sites=("site-a", "site-b", "site-c"), heterogeneity=0.5, seed=7, overrides=None
):
    overrides = overrides or {}
    return sy.make_plan(
        experiment,
        seed=seed,
        profile="tiny",
        heterogeneity=heterogeneity,
        sites=[(s, s, overrides.get(s), None, None) for s in sites],
    )


def _federation(experiment, tmp_path, *, synthetic=None, site_settings=None, sites=("a", "b")):
    site_settings = site_settings or {}
    return Federation.model_validate(
        {
            "schema_version": 1,
            "coordinator": {"identity": "coordinator@example.org"},
            "sites": [{"id": f"site-{s}", "name": f"Site {s.upper()}"} for s in sites],
            "experiments": {
                experiment: {
                    "service_account": "svc",
                    "endpoint_name": f"{experiment}-endpoint",
                    "synthetic": synthetic or {"seed": 11, "profile": "tiny"},
                    "sites": [
                        {
                            "site": f"site-{s}",
                            "client_id": f"Site{s.upper()}",
                            "endpoint_uuid": str(uuid.UUID(int=i + 1)),
                            "output_dir": str(tmp_path / "remote" / s / "out"),
                            **site_settings.get(s, {}),
                        }
                        for i, s in enumerate(sites)
                    ],
                }
            },
        }
    )


def _local_runner(calls=None, tamper=None):
    """Stands in for Globus Compute: runs the function here, as an endpoint would."""

    def run(uuid_, timeout, fn, *args):
        if calls is not None:
            calls.append((uuid_, args[3:]))
        result = fn(*args)
        if tamper:
            result = tamper(result)
        return result

    return run


# ---------------------------------------------------------------------------
# Seeds and plans
# ---------------------------------------------------------------------------


def test_each_site_gets_its_own_stable_stream():
    one = sy.site_entropy(7, "gwas", "site-a")
    assert one == sy.site_entropy(7, "gwas", "site-a")
    assert one != sy.site_entropy(7, "gwas", "site-b")
    assert one != sy.site_entropy(7, "fine-mapping", "site-a")
    assert one != sy.site_entropy(8, "gwas", "site-a")


@pytest.mark.parametrize("experiment", GENERATING)
def test_building_twice_gives_identical_bytes_and_sites_differ(experiment, tmp_path):
    plan = _plan(experiment)
    first = sy.build_local(plan, tmp_path / "first")
    second = sy.build_local(plan, tmp_path / "second")
    assert first.files == second.files

    a, b = first.files["site-a"], first.files["site-b"]
    data = [name for name in a if name != "SYNTHETIC.json" and not name.endswith((".bim", ".tsv"))]
    assert any(a[name] != b.get(name) for name in data), "two sites generated the same data"


@pytest.mark.parametrize("experiment", GENERATING)
def test_a_new_site_leaves_existing_sites_unchanged(experiment, tmp_path):
    """The property a growing federation depends on: joining changes nobody else's data."""
    before = sy.build_local(_plan(experiment, sites=("site-a", "site-b")), tmp_path / "before")
    after = sy.build_local(
        _plan(experiment, sites=("site-a", "site-b", "site-z")), tmp_path / "after"
    )
    for site in ("site-a", "site-b"):
        ignored = {"DATA_USE.json"}
        assert {k: v for k, v in before.files[site].items() if k not in ignored} == {
            k: v for k, v in after.files[site].items() if k not in ignored
        }


@pytest.mark.parametrize("experiment", GENERATING)
def test_zero_heterogeneity_gives_every_site_the_base_effects(experiment):
    plan = _plan(experiment, heterogeneity=0.0)
    effects = [site.spec["site"] for site in plan.sites]
    assert all(e == effects[0] for e in effects)
    varied = _plan(experiment, heterogeneity=1.0)
    assert len({repr(site.spec["site"]) for site in varied.sites}) == len(varied.sites)


def test_an_override_pins_one_site_and_leaves_the_rest_drawn():
    plan = _plan(
        "fine-mapping", overrides={"site-b": {"n_individuals": 777, "ancestry": {"AFR": 1}}}
    )
    drawn = _plan("fine-mapping")
    assert plan.site("site-b").spec["site"]["n_individuals"] == 777
    assert plan.site("site-b").spec["site"]["ancestry"]["AFR"] == 1.0
    assert plan.site("site-a").spec == drawn.site("site-a").spec


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"overrides": {"site-a": {"n_individual": 10}}}, "unknown fine-mapping site setting"),
        ({"overrides": {"site-a": {"ancestry": {"XYZ": 1}}}}, "unknown superpopulation"),
        ({"sites": ("site-a", "site-a")}, "more than once"),
    ],
)
def test_bad_plans_are_refused_with_the_reason(kwargs, message):
    with pytest.raises(FederationError, match=message):
        _plan("fine-mapping", **kwargs)


def test_unknown_profiles_and_parameters_are_refused():
    with pytest.raises(FederationError, match="unknown GWAS profile"):
        sy.make_plan(
            "gwas", seed=1, profile="huge", heterogeneity=0, sites=[("s", "s", None, None, None)]
        )
    with pytest.raises(FederationError, match="unknown GWAS synthetic parameter"):
        sy.make_plan(
            "gwas",
            seed=1,
            profile="tiny",
            heterogeneity=0,
            params={"n_people": 5},
            sites=[("s", "s", None, None, None)],
        )


def test_an_experiment_without_a_generator_cannot_use_synthetic_sites():
    with pytest.raises(FederationError, match="no site generator"):
        sy.make_plan(
            "methylation",
            seed=1,
            profile="tiny",
            heterogeneity=0,
            sites=[("s", "s", None, None, None)],
        )


def test_data_use_terms_are_for_fine_mapping_only():
    with pytest.raises(FederationError, match="apply only to fine-mapping"):
        sy.make_plan(
            "gwas",
            seed=1,
            profile="tiny",
            heterogeneity=0,
            sites=[("s", "s", None, {"permission": "DUO:0000042"}, None)],
        )


# ---------------------------------------------------------------------------
# What a site runs
# ---------------------------------------------------------------------------


def test_a_site_writes_only_where_it_may(tmp_path):
    plan = _plan("flamby-heart-disease")
    spec = plan.site("site-a").spec
    source = sy.generator_source("flamby-heart-disease")

    foreign = tmp_path / "real-bundle"
    foreign.mkdir()
    (foreign / "genotypes.bed").write_bytes(b"real data")
    with pytest.raises(RuntimeError, match="did not write"):
        sy.materialize_site(source, spec, str(foreign))
    assert (foreign / "genotypes.bed").read_bytes() == b"real data"

    target = tmp_path / "synthetic"
    first = sy.materialize_site(source, spec, str(target))
    assert first["status"] == "generated"
    again = sy.materialize_site(source, spec, str(target))
    assert again["status"] == "reused" and again["files"] == first["files"]
    forced = sy.materialize_site(source, spec, str(target), True)
    assert forced["status"] == "generated" and forced["files"] == first["files"]

    other = plan.site("site-b").spec
    replaced = sy.materialize_site(source, other, str(target))
    assert replaced["status"] == "generated" and replaced["files"] != first["files"]
    assert not list(tmp_path.glob(".synthetic.*")), "staging directories were left behind"


def test_the_site_function_runs_from_its_source_alone(tmp_path):
    """Globus Compute ships the function's text; it must not need the suite to run."""
    namespace: dict = {}
    exec(compile(inspect.getsource(sy.materialize_site), "<shipped>", "exec"), namespace)
    plan = _plan("gwas")
    expected = sy.build_local(plan, tmp_path / "coordinator").files["site-a"]
    shipped = namespace["materialize_site"](
        sy.generator_source("gwas"), plan.site("site-a").spec, str(tmp_path / "site")
    )
    assert shipped["files"] == expected


@pytest.mark.parametrize("experiment", GENERATING)
def test_generated_bundles_pass_the_site_loaders(experiment, tmp_path):
    import importlib

    from appfl_bio_suite.core.ga4gh.drs import DrsRegistry
    from appfl_bio_suite.core.ga4gh.resolve import trim_drs_object

    plan = _plan(experiment, heterogeneity=1.0)
    copy = sy.build_local(plan, tmp_path / "copy")
    loader = importlib.import_module(
        f"appfl_bio_suite.experiments.{get_spec(experiment).package}.dataset"
    )
    for site in plan.sites:
        data_dir = str(copy.site_dirs[site.client_id])
        if experiment == "fine-mapping":
            registry = DrsRegistry.load(copy.registry)
            obj = trim_drs_object(registry.resolve(copy.drs_uris[site.client_id]), registry)
            train, _ = loader.get_dataset(
                data_dir=data_dir, site_id=site.client_id, drs_object=obj, verify_bundles="full"
            )
            assert len(train) == site.spec["site"]["n_individuals"]
        elif experiment == "gwas":
            train, _ = loader.get_dataset(data_dir=data_dir, site_id=site.client_id)
            assert train.sample_size == site.spec["site"]["n_individuals"]
        else:
            train, test = loader.get_dataset("SyntheticHeartDisease", data_dir=data_dir)
            assert len(train) == site.spec["site"]["n_train"]
            assert len(test) == site.spec["site"]["n_test"]
            assert tuple(train[0][0].shape) == (13,)


def test_the_answer_key_names_causal_variants_every_site_holds(tmp_path):
    import csv

    copy = sy.build_local(_plan("fine-mapping"), tmp_path / "copy")
    with copy.answer_key.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows and all(row["causal_snp_ids"] for row in rows)
    bim = (copy.site_dirs["site-a"] / "site_genotypes.bim").read_text().split()
    for row in rows:
        assert set(row["causal_snp_ids"].split(",")) <= set(bim)
        assert {"empirical_h2_site-a", "empirical_h2_site-b", "empirical_h2_site-c"} <= set(row)


# ---------------------------------------------------------------------------
# The coordinator's side of a run
# ---------------------------------------------------------------------------


def test_dispatch_holds_every_site_to_the_coordinators_copy(tmp_path):
    fed = _federation("gwas", tmp_path)
    plan = sy.plan_for(fed, "gwas")
    copy = sy.build_local(plan, tmp_path / "coordinator")
    sy.apply(fed, "gwas", plan, copy, remote=True)

    calls: list = []
    report = sy.dispatch(fed, "gwas", plan, copy, runner=_local_runner(calls))
    assert report.ok, report.render()
    assert [c[1] for c in calls] == [(), ()]
    for entry in fed.experiment("gwas").sites:
        assert entry.data_dir == str(
            tmp_path / "remote" / entry.site[-1] / "out" / "synthetic_data"
        )
        assert Path(entry.data_dir, "SYNTHETIC.json").is_file()

    # Edited at a site after generation: found, regenerated once, and then it matches.
    victim = Path(fed.experiment("gwas").sites[0].data_dir) / "covariates.csv"
    victim.write_text("FID,IID,age,sex\n")
    calls.clear()
    report = sy.dispatch(fed, "gwas", plan, copy, runner=_local_runner(calls))
    assert report.ok, report.render()
    assert [c[1] for c in calls].count((True,)) == 1


def test_dispatch_stops_on_bytes_that_differ(tmp_path):
    fed = _federation("flamby-heart-disease", tmp_path)
    plan = sy.plan_for(fed, "flamby-heart-disease")
    copy = sy.build_local(plan, tmp_path / "coordinator")
    sy.apply(fed, "flamby-heart-disease", plan, copy, remote=True)

    def skew(result):
        result["files"]["heart-disease.npz"] = "0" * 64
        return result

    report = sy.dispatch(fed, "flamby-heart-disease", plan, copy, runner=_local_runner(tamper=skew))
    assert not report.ok
    assert "heart-disease.npz" in report.render()

    def unreachable(*args):
        raise TimeoutError("endpoint did not answer")

    report = sy.dispatch(fed, "flamby-heart-disease", plan, copy, runner=unreachable)
    assert not report.ok and "TimeoutError" in report.render()


def test_serial_runs_read_the_coordinators_copy(tmp_path):
    fed = _federation("fine-mapping", tmp_path)
    plan = sy.plan_for(fed, "fine-mapping")
    copy = sy.build_local(plan, tmp_path / "coordinator")
    sy.apply(fed, "fine-mapping", plan, copy, remote=False)
    exp = fed.experiment("fine-mapping")
    assert exp.causal_manifest == str(copy.answer_key)
    assert fed.ga4gh.drs.registry == str(copy.registry)
    for entry in exp.sites:
        assert entry.data_dir == str(copy.site_dirs[entry.client_id])
        assert entry.drs_uri and entry.expected_samples


@pytest.fixture
def quiet_launch(monkeypatch, tmp_path):
    """launch() with everything but the synthetic step stubbed out."""
    from appfl_bio_suite.core import launch, preflight, site_runtime

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        preflight, "run_preflight", lambda **k: SimpleNamespace(ok=True, render=lambda: "ok")
    )
    monkeypatch.setattr(launch, "enforce_data_use", lambda *a: (True, ""))
    launched: list = []
    monkeypatch.setattr(launch.subprocess, "call", lambda cmd, env: launched.append(cmd) or 0)
    checks: list = []

    def check(*args, **kwargs):
        checks.append(kwargs)
        return SimpleNamespace(ok=True, render=lambda: "site check", write=lambda d: d / "x.json")

    monkeypatch.setattr(site_runtime, "check_experiment_sites", check)
    return SimpleNamespace(launch=launch.launch, launched=launched, checks=checks)


def test_a_run_generates_at_the_sites_before_launching(quiet_launch, monkeypatch, tmp_path):
    fed = _federation("gwas", tmp_path)
    monkeypatch.setattr(sy, "_globus_runner", lambda credentials: _local_runner())
    assert quiet_launch.launch(fed, "gwas", out_dir=tmp_path / "configs") == 0
    assert len(quiet_launch.launched) == 1
    assert quiet_launch.checks[0]["data_dirs"] is False

    clients = yaml.safe_load((tmp_path / "configs" / "gwas_clients.yaml").read_text())["clients"]
    for client in clients:
        data_dir = Path(client["data_configs"]["dataset_kwargs"]["data_dir"])
        assert data_dir.name == "synthetic_data" and (data_dir / "SYNTHETIC.json").is_file()
    assert (tmp_path / "local" / "synthetic" / "gwas").is_dir()


def test_a_run_does_not_launch_when_a_site_differs(quiet_launch, monkeypatch, tmp_path):
    fed = _federation("gwas", tmp_path)

    def skew(result):
        result["files"]["covariates.csv"] = "0" * 64
        return result

    monkeypatch.setattr(sy, "_globus_runner", lambda credentials: _local_runner(tamper=skew))
    assert quiet_launch.launch(fed, "gwas", out_dir=tmp_path / "configs") == 1
    assert quiet_launch.launched == []


def test_a_dry_run_contacts_no_site(quiet_launch, monkeypatch, tmp_path):
    fed = _federation("gwas", tmp_path)
    monkeypatch.setattr(sy, "_globus_runner", lambda credentials: pytest.fail("dispatched"))
    assert quiet_launch.launch(fed, "gwas", out_dir=tmp_path / "configs", dry_run=True) == 0


def test_tes_runs_are_refused_for_synthetic_sites(quiet_launch, tmp_path):
    fed = _federation("gwas", tmp_path)
    with pytest.raises(ValueError, match="TES path"):
        quiet_launch.launch(fed, "gwas", out_dir=tmp_path / "configs", driver="tes")


def test_the_plan_command_shows_each_site(tmp_path):
    fed_path = tmp_path / "federation.yaml"
    fed = _federation(
        "fine-mapping", tmp_path, site_settings={"b": {"synthetic": {"n_individuals": 321}}}
    )
    record = fed.model_dump(mode="json", exclude_none=True, exclude={"source_path"})
    fed_path.write_text(yaml.safe_dump(record))
    result = CliRunner().invoke(
        main, ["synthetic", "plan", "fine-mapping", "--federation", str(fed_path)]
    )
    assert result.exit_code == 0, result.output
    assert "SiteA" in result.output and "n_individuals=321" in result.output

    result = CliRunner().invoke(
        main,
        [
            "run",
            "fine-mapping",
            "--driver",
            "serial",
            "--federation",
            str(fed_path),
            "--data-root",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 2 and "synthetic block" in result.output


# ---------------------------------------------------------------------------
# The bundled samples
# ---------------------------------------------------------------------------


def _inventory() -> dict[str, str]:
    lines = (repo_root() / "scripts" / "sample-data.sha256").read_text().splitlines()
    return {name: digest for digest, name in (line.split("  ", 1) for line in lines)}


@pytest.mark.parametrize("experiment", list(sy.SAMPLE_PLANS))
def test_the_bundled_sample_is_the_generators_output(experiment, tmp_path):
    inventory = _inventory()
    prefix = f"appfl_bio_suite/experiments/{get_spec(experiment).package}/sample"
    expected = {k[len(prefix) + 1 :]: v for k, v in inventory.items() if k.startswith(prefix + "/")}
    built = sy.build_sample(experiment, tmp_path)
    rebuilt = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in built
    }
    assert rebuilt == expected, (
        "The generator no longer reproduces the bundled sample. If that is intended, run "
        "scripts/build_sample_data.py and commit the samples with the inventory."
    )
