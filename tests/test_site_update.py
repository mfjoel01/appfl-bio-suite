"""`site update`: a release that only adds packages installs in place; one that changes
an installed package is a coordinated upgrade and is refused without --core.

pip is faked at the subprocess boundary. What is under test is the decision made from
pip's own dry-run report, the record left in the state directory, and that nothing is
installed when the answer is no.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner

import appfl_bio_suite
from appfl_bio_suite.cli import main
from appfl_bio_suite.core import onboarding as api
from appfl_bio_suite.core.config import load_federation
from appfl_bio_suite.core.experiments import repo_root
from appfl_bio_suite.core.partner import generate_bundle

TARGET = "9.0.0"


def make_wheel(directory: Path, version: str, pins: dict[str, str], name="appfl-bio-suite"):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"appfl_bio_suite-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(
            f"appfl_bio_suite-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        )
        wheel.writestr(
            "appfl_bio_suite/resources/constraints.txt",
            "# a comment\n" + "".join(f"{k}=={v}\n" for k, v in pins.items()),
        )
    return path


@pytest.fixture
def bundle(tmp_path):
    directory = generate_bundle(
        load_federation(repo_root() / "federation.yaml.example"),
        "gwas",
        "site-north",
        tmp_path / "bundles",
    )
    return api.read_bundle(directory)


def make_state(tmp_path, bundle, *, mode="multi-user"):
    bundle = bundle.model_copy(update={"endpoint_mode": mode})
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()
    site = api.SiteConfig.model_validate(
        {**bundle.defaults, "data_dir": str(data), "work_dir": str(work)}
    )
    state = tmp_path / "state"
    api.write_json(
        state / "state.json",
        {
            "bundle_digest": api.digest(bundle),
            "site": site.model_dump(mode="json"),
            "install_source": bundle.install_spec,
        },
    )
    api.write_json(state / "onboarding.json", bundle.model_dump())
    python = state / "runtime/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    return state, bundle


class FakePip:
    """Answers the pip commands update_site runs, and records them."""

    def __init__(self, installed: dict[str, str], would_install: list[tuple[str, str]]):
        self.installed = dict(installed)
        self.would_install = would_install
        self.calls: list[str] = []
        self.wheel_pins: dict[str, str] = {}

    def __call__(self, args, **kwargs):
        from types import SimpleNamespace

        command = args[3] if len(args) > 3 and args[1:3] == ["-m", "pip"] else args[1]
        if command == "list":
            listed = [{"name": k, "version": v} for k, v in self.installed.items()]
            return SimpleNamespace(stdout=json.dumps(listed))
        if command == "download":
            self.calls.append("download")
            directory = Path(args[args.index("-d") + 1])
            requirement = args[-1]
            version = requirement.split("==")[1] if "==" in requirement else TARGET
            make_wheel(directory, version, self.wheel_pins)
            return SimpleNamespace(stdout="")
        if command == "install" and "--dry-run" in args:
            self.calls.append("plan")
            report = {
                "install": [
                    {"metadata": {"name": name, "version": version}}
                    for name, version in self.would_install
                ]
            }
            Path(args[args.index("--report") + 1]).write_text(json.dumps(report))
            return SimpleNamespace(stdout="")
        if command == "install":
            self.calls.append("install")
            self.installed.update(dict(self.would_install))
            return SimpleNamespace(stdout="")
        if command == "check":
            self.calls.append("check")
            return SimpleNamespace(stdout="")
        raise AssertionError(f"unexpected command {args}")


@pytest.fixture
def pins(bundle):
    return dict(bundle.constraints)


def installed_for(bundle, pins):
    return {**pins, "appfl-bio-suite": bundle.suite_version}


def good_probe(bundle, pins, suite=TARGET):
    return {
        "bundle_digest": api.digest(bundle),
        "python": "3.12.11",
        "versions": {**{k: pins[k] for k in bundle.versions}, "appfl-bio-suite": suite},
        "user": bundle.service_account,
        "data_readable": True,
        "work_writable": True,
    }


def fake(monkeypatch, bundle, pins, would_install, *, probe=None):
    pip = FakePip(installed_for(bundle, pins), would_install)
    pip.wheel_pins = {**pins, **dict(would_install)}
    pip.wheel_pins.pop("appfl-bio-suite", None)
    monkeypatch.setattr(api, "run", pip)
    real_probe = api.runtime_probe

    def probe_script(*args):
        pip.calls.append("probe-built")
        return real_probe(*args)

    monkeypatch.setattr(api, "runtime_probe", probe_script)
    monkeypatch.setattr(
        api, "run_probe", lambda python, script: probe or good_probe(bundle, pip.wheel_pins)
    )
    return pip


def test_an_additive_release_installs_in_place_and_is_recorded(tmp_path, monkeypatch, bundle, pins):
    state, bundle = make_state(tmp_path, bundle)
    pip = fake(monkeypatch, bundle, pins, [("appfl-bio-suite", TARGET), ("newlib", "1.0")])

    result = api.update_site(state=state, version=TARGET)

    assert result.installed
    assert result.plan.adds == {"newlib": "1.0"}
    assert result.plan.changes == {}
    assert result.restart is None
    # The probe that verifies the install is built before pip replaces this module.
    assert pip.calls == ["download", "plan", "probe-built", "install", "check"]
    record = api.load_runtime(state)
    assert record.suite_version == TARGET
    assert record.previous_suite_version == bundle.suite_version
    assert set(record.extras) == {"gwas", "site"}
    # The bundle is untouched: receipts and the remote probe still bind to its digest.
    assert api.read_bundle(state / "onboarding.json", check_version=False) == bundle


def test_a_release_that_changes_an_installed_package_needs_core(
    tmp_path, monkeypatch, bundle, pins
):
    state, bundle = make_state(tmp_path, bundle)
    newer = [("appfl-bio-suite", TARGET), ("numpy", "2.0.0")]
    pip = fake(monkeypatch, bundle, pins, newer)

    with pytest.raises(ValueError, match="numpy 1.26.4 -> 2.0.0") as refused:
        api.update_site(state=state, version=TARGET)
    assert "Nothing was changed" in str(refused.value)
    assert "install" not in pip.calls
    assert api.load_runtime(state) is None

    pip.calls.clear()
    result = api.update_site(state=state, version=TARGET, core=True)
    assert result.plan.core
    assert "install" in pip.calls
    assert f"restart {bundle.endpoint_name}" in result.restart


def test_dry_run_changes_nothing(tmp_path, monkeypatch, bundle, pins):
    state, bundle = make_state(tmp_path, bundle)
    pip = fake(monkeypatch, bundle, pins, [("appfl-bio-suite", TARGET), ("numpy", "2.0.0")])
    result = api.update_site(state=state, version=TARGET, dry_run=True)
    assert not result.installed and result.plan.core
    assert "install" not in pip.calls
    assert api.load_runtime(state) is None


def test_a_bundled_wheel_is_installed_from_its_path(tmp_path, monkeypatch, bundle, pins):
    state, bundle = make_state(tmp_path, bundle)
    pip = fake(monkeypatch, bundle, pins, [("appfl-bio-suite", TARGET)])
    wheel = make_wheel(tmp_path / "dist", TARGET, pip.wheel_pins)
    result = api.update_site(state=state, wheel=wheel)
    assert "download" not in pip.calls
    assert result.plan.requirement.startswith(str(wheel))
    assert result.plan.requirement.endswith("[gwas,site]")


def test_a_failed_verification_leaves_no_record(tmp_path, monkeypatch, bundle, pins):
    state, bundle = make_state(tmp_path, bundle)
    wrong = good_probe(bundle, pins, suite="1.0.0")
    fake(monkeypatch, bundle, pins, [("appfl-bio-suite", TARGET)], probe=wrong)
    with pytest.raises(ValueError, match="appfl-bio-suite: expected 9.0.0"):
        api.update_site(state=state, version=TARGET)
    assert api.load_runtime(state) is None


def test_an_environment_built_by_hand_is_updated_without_a_state(
    tmp_path, monkeypatch, bundle, pins
):
    python = tmp_path / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    fake(monkeypatch, bundle, pins, [("appfl-bio-suite", TARGET)])
    result = api.update_site(python=python, version=TARGET)
    assert result.installed
    assert result.plan.extras == ["site"]

    pip = fake(monkeypatch, bundle, pins, [("appfl-bio-suite", "8.0.0")])
    pip.wheel_pins = {**pins}
    with pytest.raises(ValueError, match="does not match the release"):
        api.update_site(python=python, version=TARGET)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"state": None, "python": None}, "exactly one"),
        ({"version": "1.0", "wheel": Path("x.whl")}, "not both"),
        ({"extras": ["bad extra"]}, "invalid package extra"),
    ],
)
def test_bad_arguments_are_refused(tmp_path, bad, match):
    arguments = {"state": tmp_path, **bad}
    with pytest.raises(ValueError, match=match):
        api.update_site(**arguments)


def test_release_wheels_are_read_for_their_own_constraints(tmp_path):
    wheel = make_wheel(tmp_path, "1.2.3", {"Torch": "2.8.0", "pyarrow": "25.0.1"})
    assert api.read_release(wheel) == ("1.2.3", {"torch": "2.8.0", "pyarrow": "25.0.1"})

    other = make_wheel(tmp_path / "o", "1.0", {}, name="something-else")
    with pytest.raises(ValueError, match="not an appfl-bio-suite wheel"):
        api.read_release(other)

    bare = tmp_path / "bare.whl"
    with zipfile.ZipFile(bare, "w") as archive:
        archive.writestr("x.dist-info/METADATA", "Name: appfl-bio-suite\nVersion: 1\n")
    with pytest.raises(ValueError, match="not a release wheel"):
        api.read_release(bare)


# ---------------------------------------------------------------------------
# What the rest of onboarding makes of an updated state
# ---------------------------------------------------------------------------


def write_record(state, bundle, version):
    record = api.RuntimeRecord(
        suite_version=version,
        previous_suite_version=bundle.suite_version,
        versions=dict(bundle.versions),
        constraints=dict(bundle.constraints),
        extras=list(bundle.extras),
        updated_at="2026-12-10T00:00:00+00:00",
    )
    api.write_json(state / api.RUNTIME_RECORD, record.model_dump(mode="json"))
    return record


def test_an_updated_state_is_used_by_its_own_release(tmp_path, bundle):
    old = bundle.model_copy(update={"suite_version": "0.0.1"})
    state, old = make_state(tmp_path, old)
    with pytest.raises(ValueError, match="Bundle needs suite 0.0.1"):
        api.load_state(state)

    write_record(state, old, appfl_bio_suite.__version__)
    loaded, _ = api.load_state(state)
    assert loaded == old

    write_record(state, old, "99.0.0")
    with pytest.raises(ValueError, match="updated to suite 99.0.0.*runtime/bin/appfl-bio-suite"):
        api.load_state(state)


def test_verification_holds_the_runtime_to_the_installed_release(tmp_path, bundle):
    state, bundle = make_state(tmp_path, bundle)
    record = write_record(state, bundle, TARGET)
    report = good_probe(bundle, bundle.constraints)
    api.check_runtime(bundle, report, runtime=record)
    with pytest.raises(ValueError, match=f"expected {bundle.suite_version}"):
        api.check_runtime(bundle, report)


@pytest.mark.parametrize(
    ("mode", "unit", "expected"),
    [
        ("multi-user", False, "As root, restart the endpoint"),
        ("single-user", True, "systemctl restart"),
        ("single-user", False, "site activate --state"),
    ],
)
def test_restart_instructions_follow_the_endpoint_mode(tmp_path, bundle, mode, unit, expected):
    state, bundle = make_state(tmp_path, bundle, mode=mode)
    if unit:
        (state / f"{bundle.endpoint_name}.service").write_text("[Unit]\n")
    assert expected in api.restart_instructions(bundle, state)


def test_new_bundles_install_the_site_extra(bundle):
    assert bundle.extras == ["gwas", "site"]
    assert "[gwas,site]==" in bundle.install_spec


def test_cli_dry_run_prints_the_plan(tmp_path, monkeypatch, bundle, pins):
    state, bundle = make_state(tmp_path, bundle)
    fake(monkeypatch, bundle, pins, [("appfl-bio-suite", TARGET), ("newlib", "1.0")])
    result = CliRunner().invoke(
        main, ["site", "update", TARGET, "--state", str(state), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert f"-> {TARGET}" in result.output
    assert "Adds:     1 package(s): newlib 1.0" in result.output
    assert "nothing was changed" in result.output


def test_cli_refusal_is_one_message(tmp_path, monkeypatch, bundle, pins):
    state, bundle = make_state(tmp_path, bundle)
    fake(monkeypatch, bundle, pins, [("appfl-bio-suite", TARGET), ("numpy", "2.0.0")])
    result = CliRunner().invoke(main, ["site", "update", TARGET, "--state", str(state)])
    assert result.exit_code == 1
    assert "--core" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("stdout", "stderr", "shown", "hint"),
    [
        (
            "Collecting x\nThe conflict is caused by:\n    The user requested click==8.1.7\n"
            "    appfl-bio-suite 9.0.0 depends on click==8.1.8\n",
            "ERROR: ResolutionImpossible",
            "The user requested click==8.1.7",
            "Tell your coordinator",
        ),
        (
            "",
            "ERROR: Package requires a different Python: 3.12.1 not in '>=3.13'",
            "3.13",
            "new setup",
        ),
        ("", "no such option: --report", "--report", "pip install -U pip"),
    ],
)
def test_a_pip_refusal_says_why_and_what_to_do(stdout, stderr, shown, hint):
    import subprocess

    error = subprocess.CalledProcessError(1, ["pip"], output=stdout, stderr=stderr)
    message = api._explain_pip_failure(error, Path("/runtime/bin/python"), TARGET)
    assert shown in message
    assert hint in message
