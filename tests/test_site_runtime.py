"""What `run` and `endpoint smoke` hold a site's runtime to, and the probe that reports it.

The model these protect: a site's install only supplies libraries, because every task's
code is shipped from the coordinator. So a site is held to the federation's pins and to
what the experiment's shipped code imports -- never to the coordinator's suite version --
and a new experiment is covered by the [site] extra every site installs.
"""

from __future__ import annotations

import json
import re
import tomllib
from types import SimpleNamespace

import pytest

from appfl_bio_suite.core import endpoint, site_runtime
from appfl_bio_suite.core.config import load_federation
from appfl_bio_suite.core.experiments import REGISTRY, get_spec, repo_root
from appfl_bio_suite.core.site_runtime import Requirements, compare, shipped_imports

# Import name -> distribution, where they differ, for the modules shipped code imports.
DISTRIBUTION_OF = {"sklearn": "scikit-learn", "pandas_plink": "pandas-plink"}


def _pyproject() -> dict:
    with (repo_root() / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[\[=<>;! ]", r, maxsplit=1)[0].lower() for r in requirements}


def _site_extra_closure() -> set[str]:
    """Every distribution a site gets from the base dependencies plus [site]."""
    project = _pyproject()["project"]
    extras = project["optional-dependencies"]
    names = _names(project["dependencies"])
    pending = ["site"]
    seen = set()
    while pending:
        extra = pending.pop()
        if extra in seen:
            continue
        seen.add(extra)
        for requirement in extras[extra]:
            nested = re.fullmatch(r"appfl-bio-suite\[(.+)\]", requirement)
            if nested:
                pending.extend(nested.group(1).split(","))
            else:
                names |= _names([requirement])
    return names


def _site_specs():
    return [s for s in REGISTRY.values() if s.implemented and s.shipped_modules]


def test_site_imports_are_read_from_the_shipped_code():
    gwas = shipped_imports(get_spec("gwas"))
    assert {"pandas", "pandas_plink", "sklearn", "scipy", "torch", "appfl"} <= set(gwas)
    # Optional, deferred, and opt-in: never required of a site.
    assert "cuml" not in gwas
    assert not {"json", "os", "pathlib", "__future__"} & set(gwas)
    assert "flamby" in shipped_imports(get_spec("flamby-heart-disease"))


@pytest.mark.parametrize("spec", _site_specs(), ids=lambda s: s.name)
def test_the_site_extra_provides_everything_shipped_code_imports(spec):
    """What makes 'set up once' true: [site] covers every experiment's site code.

    A new experiment whose shipped modules import something no site has fails here,
    before any site is asked to run it -- add the package to that experiment's partner
    extra, and so to [site], and sites get it with `site update`.
    """
    provided = _site_extra_closure() | {"flamby"}  # FLamby is installed by hand
    for module in shipped_imports(spec):
        assert DISTRIBUTION_OF.get(module, module) in provided, (
            f"{spec.name}'s shipped code imports {module}, which [site] does not install"
        )


def test_the_site_extra_includes_every_partner_extra():
    site = _pyproject()["project"]["optional-dependencies"]["site"]
    included = set(re.fullmatch(r"appfl-bio-suite\[(.+)\]", site[0]).group(1).split(","))
    for spec in REGISTRY.values():
        assert set(spec.partner_extras) <= included, spec.name


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

REQUIRED = Requirements(
    python="3.12",
    pins={"appfl": "1.10.0", "torch": "2.8.0", "dill": "0.3.9", "click": "8.1.8"},
    modules=("pandas", "pandas_plink"),
    constraints={"appfl": "1.10.0", "pandas": "2.2.2", "pandas-plink": "2.3.2"},
)


def _report(**changes):
    report = {
        "user": "svc",
        "python": "3.12.11",
        "versions": {
            "appfl": "1.10.0",
            "torch": "2.8.0+cpu",
            "dill": "0.3.9",
            "click": "8.1.8",
            "appfl-bio-suite": "0.1.0",
        },
        "modules": {
            "pandas": {"found": True, "distribution": "pandas", "version": "2.2.2"},
            "pandas_plink": {"found": True, "distribution": "pandas-plink", "version": "2.3.2"},
        },
        "readable": {"/data": True},
    }
    for key, value in changes.items():
        report[key] = {**report[key], **value} if isinstance(value, dict) else value
    return report


def test_a_matching_site_has_no_findings_whatever_its_suite_version():
    assert compare(_report(), REQUIRED, expected_user="svc", data_dir="/data") == []


@pytest.mark.parametrize(
    ("change", "level", "text"),
    [
        ({"python": "3.11.9"}, "fail", "needs a new runtime"),
        ({"versions": {"appfl": "1.9.0"}}, "fail", "appfl 1.9.0"),
        ({"versions": {"dill": None}}, "fail", "dill is not installed"),
        ({"versions": {"click": "8.2.0"}}, "warn", "click 8.2.0"),
        ({"modules": {"pandas_plink": {"found": False}}}, "fail", "cannot import pandas_plink"),
        (
            {"modules": {"pandas": {"found": True, "distribution": "pandas", "version": "2.3.0"}}},
            "warn",
            "pandas 2.3.0",
        ),
        ({"readable": {"/data": False}}, "fail", "data_dir /data"),
        ({"user": "someone"}, "warn", "ran as 'someone'"),
    ],
)
def test_each_problem_has_its_level(change, level, text):
    findings = compare(_report(**change), REQUIRED, expected_user="svc", data_dir="/data")
    assert len(findings) == 1
    assert findings[0].level == level
    assert text in findings[0].text


def test_the_coordinators_pins_and_python_are_what_a_site_is_held_to():
    required = site_runtime.requirements("gwas")
    assert required.python == "{}.{}".format(*__import__("sys").version_info[:2])
    assert set(required.pins) == set(site_runtime.RUNTIME_PACKAGES)
    assert "appfl-bio-suite" in required.packages


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------


def test_probe_reports_versions_modules_and_access(tmp_path):
    report = endpoint.where_am_i(
        ["pytest", "no-such-distribution"],
        ["json", "pytest", "no_such_module_anywhere"],
        [str(tmp_path), str(tmp_path / "missing")],
    )
    assert report["versions"]["pytest"]
    assert report["versions"]["no-such-distribution"] is None
    assert report["modules"]["json"]["found"] is True
    assert report["modules"]["pytest"]["distribution"] == "pytest"
    assert report["modules"]["no_such_module_anywhere"]["found"] is False
    assert report["readable"] == {str(tmp_path): True, str(tmp_path / "missing"): False}


def test_probe_with_no_arguments_is_unchanged():
    assert set(endpoint.where_am_i()) == {"node", "user", "cwd", "python"}


def test_probe_still_ships_as_source():
    """The arguments must not turn the probe back into a by-reference import."""
    import base64

    from globus_compute_sdk.serialize import CombinedCode

    payload = CombinedCode().serialize(endpoint.where_am_i)
    decoded = [payload.encode()]
    for chunk in payload.replace(":", "\n").split("\n"):
        try:
            decoded.append(base64.b64decode(chunk, validate=True))
        except Exception:  # noqa: BLE001 - a header line is not meant to decode
            continue
    assert b"packages_distributions" in b"".join(decoded)


# ---------------------------------------------------------------------------
# Checking an experiment's sites, and the launch gate
# ---------------------------------------------------------------------------


@pytest.fixture
def federation():
    return load_federation(repo_root() / "federation.yaml.example")


def _fake_smoke(monkeypatch, answer):
    calls = []

    def smoke(uuid, *, label, timeout, packages, modules, readable, **kwargs):
        calls.append({"uuid": uuid, "modules": modules, "readable": readable, **kwargs})
        payload_or_error = answer(label)
        if isinstance(payload_or_error, str):
            return endpoint.SmokeResult(uuid, label, False, 1.0, error=payload_or_error)
        return endpoint.SmokeResult(uuid, label, True, 1.0, payload_or_error)

    monkeypatch.setattr(endpoint, "smoke_test", smoke)
    return calls


def _good_payload(required, data_dir):
    return {
        "user": "gwas_svc",
        "python": required.python + ".0",
        "versions": {**required.pins, "appfl-bio-suite": "0.0.1"},
        "modules": {m: {"found": True} for m in required.modules},
        "readable": {data_dir: True},
    }


def test_every_site_is_probed_with_its_own_data_dir(federation, monkeypatch):
    required = site_runtime.requirements("gwas")
    dirs = {e.client_id: e.data_dir for e in federation.experiment("gwas").sites}
    calls = _fake_smoke(monkeypatch, lambda label: _good_payload(required, dirs[label]))
    check = site_runtime.check_experiment_sites(federation, "gwas", timeout=5)
    assert check.ok
    assert sorted(c["readable"][0] for c in calls) == sorted(dirs.values())
    assert all(c["modules"] == required.modules for c in calls)


def test_a_missing_module_fails_and_a_queue_wait_does_not(federation, monkeypatch, tmp_path):
    required = site_runtime.requirements("gwas")
    sites = [e.client_id for e in federation.experiment("gwas").sites]

    def answer(label):
        if label == sites[0]:
            return "TimeoutError: no result"
        payload = _good_payload(required, federation.experiment_site("gwas", label).data_dir)
        if label == sites[1]:
            payload["modules"]["pandas_plink"] = {"found": False}
        return payload

    _fake_smoke(monkeypatch, answer)
    check = site_runtime.check_experiment_sites(federation, "gwas", timeout=5)
    assert not check.ok
    by_site = {r.label: r for r in check.results}
    assert by_site[sites[0]].ok and by_site[sites[0]].timed_out
    assert not by_site[sites[1]].ok
    text = check.render()
    assert "cannot import pandas_plink" in text
    assert "site update" in text
    record = json.loads(check.write(tmp_path).read_text())
    assert record["sites"][sites[1]]["ok"] is False
    assert record["coordinator"]["pins"] == required.pins


def test_launch_stops_before_dispatch_when_a_site_fails(federation, monkeypatch, tmp_path):
    from appfl_bio_suite.core import launch, preflight

    monkeypatch.setattr(
        preflight, "run_preflight", lambda **k: SimpleNamespace(ok=True, render=lambda: "ok")
    )
    monkeypatch.setattr(launch, "enforce_data_use", lambda *a: (True, ""))
    dispatched = []
    monkeypatch.setattr(launch.subprocess, "call", lambda cmd, env: dispatched.append(cmd) or 0)

    def check(ok):
        result = SimpleNamespace(
            ok=ok, render=lambda: "site check", write=lambda d: d / "site_runtime.json"
        )
        monkeypatch.setattr(site_runtime, "check_experiment_sites", lambda *a, **k: result)

    check(False)
    assert launch.launch(federation, "gwas", out_dir=tmp_path) == 1
    assert dispatched == []

    check(True)
    assert launch.launch(federation, "gwas", out_dir=tmp_path) == 0
    assert len(dispatched) == 1

    # Skipped on request, and never for a loopback run.
    monkeypatch.setattr(site_runtime, "check_experiment_sites", pytest.fail)
    assert launch.launch(federation, "gwas", out_dir=tmp_path, site_check=False) == 0


def test_smoke_cli_fails_a_site_missing_what_its_experiment_imports(federation, monkeypatch):
    from click.testing import CliRunner

    from appfl_bio_suite import cli

    required = site_runtime.requirements("gwas")
    monkeypatch.setattr(cli, "_load", lambda _: federation)

    def smoke(uuid, *, label, timeout, packages, modules, readable, **kwargs):
        payload = _good_payload(required, readable[0] if readable else "")
        payload["modules"]["sklearn"] = {"found": False}
        return endpoint.SmokeResult(uuid, label, True, 1.0, payload)

    monkeypatch.setattr(endpoint, "smoke_test", smoke)
    result = CliRunner().invoke(cli.main, ["endpoint", "smoke", "--experiment", "gwas"])
    assert result.exit_code == 1, result.output
    assert "FAIL: cannot import sklearn" in result.output
    assert "runs suite 0.0.1" in result.output
