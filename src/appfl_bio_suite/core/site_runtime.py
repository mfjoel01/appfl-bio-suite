"""What a site's runtime must provide for a run, and whether it does.

WHAT A SITE'S INSTALL IS FOR
----------------------------
Nothing a task runs at a site comes from the site's own copy of this suite. APPFL reads
each experiment's shipped modules on the coordinator and sends their source with every
task, and the suite's own probes travel as source too (see ``core/endpoint.py``). So a
site's installed release matters only for the libraries it brought with it:

* the Globus Compute stack, ``appfl``, ``torch``, ``numpy`` and ``dill``, which must match
  the coordinator's exactly or payloads stop deserializing; and
* whatever the experiment's shipped modules import, which must be importable there.

Both are checked here against what the coordinator holds: its ``constraints.txt``, and
the source it is about to ship. The imports are read from the shipped modules themselves
rather than declared in the registry, so a new experiment's site requirements need no
list kept by hand, and cannot drift from the code that has them.

The site's suite version is reported and recorded, never required. A site one release
behind runs a new experiment correctly as long as it has that experiment's libraries,
which is what lets an experiment ship without every site reinstalling.

WHEN THIS RUNS
--------------
``endpoint smoke`` prints it, and ``run`` checks every site before dispatching anything:
a missing library or a skewed pin otherwise surfaces as a failure on someone else's
cluster, after a queue wait, in a form that does not say which site or why.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "RUNTIME_PACKAGES",
    "OPTIONAL_IMPORTS",
    "Finding",
    "Requirements",
    "SiteCheck",
    "SiteResult",
    "canonical",
    "check_experiment_sites",
    "compare",
    "pins_from_text",
    "requirements",
    "shipped_imports",
]

SUITE = "appfl-bio-suite"

# The packages a site's runtime is held to, beyond what an experiment imports: everything
# involved in serialization and in running the endpoint itself. Onboarding records these
# in each bundle, and `site update` verifies them after installing.
RUNTIME_PACKAGES = (
    "globus-compute-sdk",
    "globus-compute-endpoint",
    "globus-compute-common",
    "globus-sdk",
    "globus-identity-mapping",
    "dill",
    "appfl",
    "torch",
    "numpy",
    "parsl",
    "click",
)

# Imports a shipped module may make only inside a function guarded by configuration, so
# a site without them still loads the module. cuml is opt-in GPU regression in the GWAS
# trainer. tests/test_shipped_modules.py holds shipped code to this.
OPTIONAL_IMPORTS = frozenset({"cuml"})

# How long `run` waits for every site's probe. The probes go out together, so this is
# the longest single queue wait, not their sum.
DEFAULT_TIMEOUT = 600.0


def canonical(name: str) -> str:
    """A distribution name as pip compares them: case and separators folded."""
    return re.sub(r"[-_.]+", "-", name).lower()


def pins_from_text(text: str) -> dict[str, str]:
    """``name==version`` lines of a constraints file, keyed by canonical name."""
    pins: dict[str, str] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, _, version = line.partition("==")
            pins[canonical(name.strip())] = version.strip()
    return pins


def _python(parts: int) -> str:
    return ".".join(str(n) for n in sys.version_info[:parts])


def _satisfies(installed: str, pinned: str) -> bool:
    from appfl_bio_suite.core.preflight import _satisfies_pin

    return _satisfies_pin(installed, pinned)


def shipped_imports(spec) -> tuple[str, ...]:
    """Top-level modules an experiment's shipped code imports that a site must provide.

    Every import counts, at any depth: deferring one into a function changes when it
    fails, not whether the site needs it. The standard library, ``__future__`` and
    :data:`OPTIONAL_IMPORTS` are left out.
    """
    roots: set[str] = set()
    for path in spec.shipped_module_paths():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                roots.add(node.module.split(".")[0])
    return tuple(
        sorted(
            root
            for root in roots
            if root not in sys.stdlib_module_names
            and root not in OPTIONAL_IMPORTS
            and root != "__future__"
        )
    )


@dataclass(frozen=True)
class Requirements:
    """What the coordinator will hold a site to, for one experiment or for none."""

    python: str
    pins: dict[str, str]
    modules: tuple[str, ...] = ()
    constraints: dict[str, str] = field(default_factory=dict)

    @property
    def packages(self) -> list[str]:
        """Distributions whose installed versions the probe reports."""
        return [*self.pins, SUITE]


def requirements(experiment: str | None = None, constraints: Path | None = None) -> Requirements:
    """The coordinator's own Python and pins, and what ``experiment`` ships."""
    from appfl_bio_suite.core.experiments import get_spec
    from appfl_bio_suite.core.onboarding import constraints_path

    pins = pins_from_text((constraints or constraints_path()).read_text(encoding="utf-8"))
    return Requirements(
        python=_python(2),
        pins={name: pins[name] for name in RUNTIME_PACKAGES if name in pins},
        modules=shipped_imports(get_spec(experiment)) if experiment else (),
        constraints=pins,
    )


@dataclass(frozen=True)
class Finding:
    level: str  # "fail" or "warn"
    text: str


def compare(
    report: dict[str, Any],
    required: Requirements,
    *,
    expected_user: str | None = None,
    data_dir: str | None = None,
) -> list[Finding]:
    """Hold one site's probe report to ``required``.

    A hard failure is something that breaks the run wherever it happens: a Python minor
    version that cannot read the coordinator's bytecode, a skewed serialization-critical
    pin, a module the shipped code imports and the site lacks, a data directory the
    worker cannot read. Everything else is a warning.
    """
    from appfl_bio_suite.core.preflight import FEDERATION_CRITICAL

    findings: list[Finding] = []
    python = str(report.get("python") or "")
    if ".".join(python.split(".")[:2]) != required.python:
        findings.append(
            Finding(
                "fail",
                f"Python {python or 'unknown'}; the coordinator runs {required.python}. "
                "Bytecode does not cross minor versions, so this needs a new runtime, "
                "not an update.",
            )
        )

    versions = report.get("versions") or {}
    for name, want in required.pins.items():
        have = versions.get(name)
        level = "fail" if name in FEDERATION_CRITICAL else "warn"
        if have is None:
            findings.append(Finding(level, f"{name} is not installed (pinned {want})"))
        elif not _satisfies(have, want):
            findings.append(Finding(level, f"{name} {have}; the federation pins {want}"))

    modules = report.get("modules") or {}
    for module in required.modules:
        info = modules.get(module) or {}
        if not info.get("found"):
            findings.append(
                Finding("fail", f"cannot import {module}, which this experiment's site code needs")
            )
            continue
        distribution, have = info.get("distribution"), info.get("version")
        want = required.constraints.get(canonical(distribution)) if distribution else None
        if (
            have
            and want
            and canonical(distribution) not in required.pins
            and not _satisfies(have, want)
        ):
            findings.append(Finding("warn", f"{distribution} {have}; the federation pins {want}"))

    user = report.get("user")
    if expected_user and user and user != expected_user:
        findings.append(
            Finding(
                "warn",
                f"ran as '{user}', but this site's service account is '{expected_user}'",
            )
        )

    if data_dir:
        readable = (report.get("readable") or {}).get(data_dir)
        if readable is False:
            findings.append(
                Finding(
                    "fail",
                    f"data_dir {data_dir} is missing or not readable by '{user or 'the worker'}'",
                )
            )
    return findings


def summary(report: dict[str, Any]) -> str:
    """One line naming what a site runs."""
    versions = report.get("versions") or {}
    parts = [f"suite {versions.get(SUITE) or 'not installed'}"]
    parts += [f"{name} {versions[name]}" for name in ("appfl", "torch") if versions.get(name)]
    parts.append(f"python {report.get('python') or '?'}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Checking every site of an experiment
# ---------------------------------------------------------------------------


@dataclass
class SiteResult:
    label: str
    uuid: str
    smoke: Any  # endpoint.SmokeResult
    findings: list[Finding]

    @property
    def timed_out(self) -> bool:
        return not self.smoke.ok and "Timeout" in (self.smoke.error or "")

    @property
    def ok(self) -> bool:
        """Whether this site lets the run go ahead.

        A probe that timed out is not a failure: it is waiting in the site's scheduler
        queue, where the run's own tasks would wait too.
        """
        if not self.smoke.ok:
            return self.timed_out
        return not any(f.level == "fail" for f in self.findings)


@dataclass
class SiteCheck:
    experiment: str
    required: Requirements
    results: list[SiteResult]
    timeout: float
    checked_at: float = field(default_factory=time.time)

    @property
    def ok(self) -> bool:
        return all(result.ok for result in self.results)

    def render(self) -> str:
        out = [f"\nSite check for '{self.experiment}' ({len(self.results)} site(s)):"]
        for result in self.results:
            if result.timed_out:
                out.append(
                    f"  wait  {result.label}: no answer within {self.timeout:.0f}s, most "
                    "likely its scheduler queue. Versions unchecked; launching anyway."
                )
                continue
            if not result.smoke.ok:
                out.append(f"  FAIL  {result.label}: {result.smoke.error}")
                out.extend(
                    f"        {line}" for line in (result.smoke.diagnosis or "").splitlines()
                )
                continue
            mark = "ok  " if result.ok else "FAIL"
            out.append(f"  {mark}  {result.label}: {summary(result.smoke.payload or {})}")
            for finding in result.findings:
                tag = "FAIL" if finding.level == "fail" else "warn"
                out.append(f"        {tag}: {finding.text}")
        if not self.ok:
            out.append(
                "\nA site is missing what this experiment needs. Most are fixed by the site\n"
                "running `appfl-bio-suite site update` (docs/partner/onboarding.md, "
                "'Updating').\nA data_dir failure means the data is not staged where "
                "federation.yaml says."
            )
        return "\n".join(out)

    def record(self) -> dict[str, Any]:
        """What each site ran, for the run's own record."""
        from appfl_bio_suite import __version__

        return {
            "experiment": self.experiment,
            "checked_at": self.checked_at,
            "coordinator": {
                "suite_version": __version__,
                "python": _python(3),
                "pins": self.required.pins,
                "site_modules": list(self.required.modules),
            },
            "sites": {
                result.label: {
                    "endpoint_id": result.uuid,
                    "ok": result.ok,
                    "error": result.smoke.error,
                    "runtime": result.smoke.payload,
                    "findings": [vars(f) for f in result.findings],
                }
                for result in self.results
            },
        }

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "site_runtime.json"
        path.write_text(json.dumps(self.record(), indent=2, default=str) + "\n")
        return path


def check_experiment_sites(
    federation,
    experiment: str,
    *,
    credentials: dict | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    data_dirs: bool = True,
) -> SiteCheck:
    """Probe every registered site of ``experiment`` at once and compare each.

    ``data_dirs=False`` skips the readable-``data_dir`` check, for synthetic sites whose
    data is generated after this check passes (core/synthetic.py).
    """
    from appfl_bio_suite.core.endpoint import smoke_test

    exp = federation.experiment(experiment)
    required = requirements(experiment)
    sites = [entry for entry in exp.sites if entry.endpoint_uuid]

    def probe(entry) -> SiteResult:
        uuid = entry.endpoint_uuid
        kwargs = {"client": credentials[uuid].client()} if credentials else {}
        smoke = smoke_test(
            uuid,
            label=entry.client_id,
            timeout=timeout,
            packages=required.packages,
            modules=required.modules,
            readable=[entry.data_dir] if entry.data_dir and data_dirs else [],
            **kwargs,
        )
        findings = []
        if smoke.ok:
            findings = compare(
                smoke.payload or {},
                required,
                expected_user=exp.service_account_for(entry),
                data_dir=entry.data_dir if data_dirs else None,
            )
        return SiteResult(entry.client_id, uuid, smoke, findings)

    with ThreadPoolExecutor(max_workers=max(1, len(sites))) as pool:
        results = list(pool.map(probe, sites))
    return SiteCheck(experiment, required, results, timeout)
