"""Generate a partner's complete setup bundle: config, docs, and mapping, all filled in.

WHY GENERATED RATHER THAN TEMPLATED
-----------------------------------
The guide this replaces handed partners a template full of ``<angle brackets>`` and
``# leave as-is`` annotations. Essentially every question a partner asked was about which
placeholder applied to them -- and one partner spent a week on a config whose placeholder
they had filled in correctly, because the real error was elsewhere and the placeholders
made it impossible to tell at a glance what was intentional.

Each partner runs exactly one experiment at one data center. There is no reason for them
to choose anything. The bundle contains their config with every value already resolved:
their client id, their data assignment, their expected sample count, their scheduler's
provider block, and the *coordinator's* identity read from federation.yaml.

THE CLOSED-SET GUARANTEE
------------------------
Documents are copied from ``docs/partner/`` and nowhere else. That directory is a closed
set: everything in it is safe to send, and nothing outside it can reach a partner.

This is a structural property, not a convention. :func:`generate_bundle` resolves every
source path and refuses to read anything outside that tree, and
``tests/test_docs.py::test_bundle_reads_only_partner_docs`` asserts it. "Did I
accidentally include my internal notes" stops being a judgment call made under time
pressure and becomes impossible.

It matters because the coordinator's own notes legitimately contain things a partner must
not see -- other partners' names, the fact that a dataset is simulated, debugging
narrative about a third site. Keeping those out by remembering to is not a control.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any

import yaml

from appfl_bio_suite.core.config import Federation
from appfl_bio_suite.core.experiments import get_spec, repo_root
from appfl_bio_suite.core.identity import build_mapping_document

__all__ = [
    "generate_bundle",
    "BundleContents",
    "partner_docs_root",
    "render_context",
    "unresolved_fields",
]


class BundleSecurityError(RuntimeError):
    """An attempt to read bundle content from outside docs/partner/."""


@dataclass
class BundleContents:
    """What a partner receives."""

    directory: Path
    files: list[Path]


def partner_docs_root() -> Path:
    """The only directory bundle documents may come from."""
    source = repo_root() / "docs" / "partner"
    return source if source.is_dir() else Path(__file__).parents[1] / "resources" / "partner"


def _assert_inside_partner_docs(path: Path) -> Path:
    """Refuse any path outside docs/partner/, symlinks included."""
    root = partner_docs_root().resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise BundleSecurityError(
            f"refusing to include {resolved}: bundle content may only come from "
            f"{root}.\n"
            "This is deliberate. Everything under docs/partner/ is safe to send; "
            "nothing outside it is. If a partner needs this file, move it into "
            "docs/partner/ and make sure it names no other site and no internal detail."
        )
    return resolved


def render_context(
    federation: Federation, experiment: str, site_key: str, *, manual_setup: bool = False
) -> dict[str, Any]:
    """Every value a partner-facing template may reference.

    Deliberately flat and fully resolved: a template that has to compute anything is a
    template that can compute it wrong.

    ``manual_setup`` selects which bundle the documents are rendered for: the
    `experiment package` ZIP, set up by `join`, or the `partner-bundle` directory that
    also carries the hand-built endpoint of Part 1.
    """
    from appfl_bio_suite import __version__, install_spec

    spec = get_spec(experiment)
    exp = federation.experiment(experiment)
    entry = federation.experiment_site(experiment, site_key)
    site = entry.resolved_site
    coordinator = federation.coordinator

    context = {
        # -- who is asking ------------------------------------------------
        # From federation.yaml, never a literal. A different coordinator running this
        # command gets correct bundles for their own federation with no code change.
        "coordinator_identity": coordinator.identity,
        "coordinator_identity_id": coordinator.identity_id or "",
        "coordinator_identity_match": coordinator.identity_regex,
        "coordinator_organization": coordinator.organization or "the coordinating site",
        "coordinator_contact": coordinator.contact or "",
        # -- the experiment -----------------------------------------------
        "experiment": experiment,
        "experiment_title": spec.title,
        "experiment_package": spec.package,
        # The experiment's own extra plus [site], every experiment's site libraries: a
        # site set up for one experiment can then run the next without installing
        # anything, and `site update` brings it whatever a later one adds.
        "partner_extras": ",".join([*spec.partner_extras, "site"]),
        # The full pip requirement, resolved here rather than assembled in the template.
        # A partner copy-pastes this line; it must not be something they compose.
        "install_spec": install_spec(",".join([*spec.partner_extras, "site"])),
        "suite_version": __version__,
        "service_account": exp.service_account_for(entry),
        "endpoint_name": exp.endpoint_name,
        "conda_env": exp.conda_env,
        # -- this partner -------------------------------------------------
        "site_id": site.id,
        "site_name": site.name,
        "client_id": entry.client_id,
        # The file the coordinator sends, as `experiment package` names it. The guide's
        # commands use it verbatim so nothing has to be substituted by the reader.
        "bundle_zip": f"{experiment}_{entry.client_id}.zip",
        "output_dir": entry.output_dir,
        # Where the partner puts their data. GWAS sites are told exactly where, because
        # the coordinator must know the path to configure the run. FLamby sites choose
        # for themselves -- FLamby resolves the location internally and never tells us --
        # so a concrete default is derived instead. It is a suggestion they can override,
        # but they are not asked to invent one: a placeholder here is a decision handed
        # to someone with less context than we have.
        "data_dir": entry.data_dir or f"{entry.output_dir.rstrip('/')}/data",
        # -- what this study declares about itself (GA4GH DUO) ------------
        #
        # A partner is entitled to know what they are being asked to serve before they
        # agree to serve it, and "the coordinator will tell you if you ask" is not a
        # governance control. Rendered here so the request is in the bundle rather than
        # in a conversation.
        "data_use_request": _data_use_summary(federation, experiment),
        "has_data_use_request": federation.data_use_request(experiment) is not None,
        "drs_uri": entry.drs_uri or "",
        "verify_bundles": (exp.ga4gh.verify_bundles if exp.ga4gh else "off"),
        "center": entry.center if entry.center is not None else "",
        "expected_train_samples": entry.expected_train_samples or "",
        "expected_samples": entry.expected_samples or "",
        # -- their cluster ------------------------------------------------
        "endpoint_mode": entry.endpoint_mode,
        "single_user": entry.endpoint_mode == "single-user",
        "scheduler": site.scheduler,
        "local_scheduler": site.scheduler == "local",
        "provider_type": site.provider_type,
        "launcher_type": site.launcher_type,
        "scheduler_slot": site.scheduler_slot,
        "scheduler_slot_value": site.scheduler_slot_value or "",
        "account": site.account or "",
        "walltime": site.walltime or "",
        "conda_module": site.conda_module or "",
        "interface": site.interface or "",
        # -- which setup the documents describe ---------------------------
        "manual_setup": manual_setup,
        # Whether this partner's endpoint comes from `join`. A single-user endpoint always
        # does: Part 1 builds a multi-user one and tells a single-user site to skip it.
        "uses_join": not manual_setup or entry.endpoint_mode == "single-user",
        # The experiment guide's filename. The ZIP has no Part 1, so its guide follows
        # 0-onboarding.md directly instead of leaving a gap in the numbering.
        "experiment_guide": f"{2 if manual_setup else 1}-{experiment}.md",
        # -- versions -----------------------------------------------------
        "globus_compute_version": "4.9.0",
        "python_version": "3.12",
    }

    # The endpoint template, rendered once. The setup guide shows it by including this
    # text, and the bundle installs this same text as a file. The guide used to carry its
    # own hand-kept copy of the YAML, which drifted: it rendered `account:` and
    # `module load` with nothing after them long after the file had learned to mark an
    # unknown value explicitly, so a partner copying from the guide got the bug the file
    # had been fixed for.
    context["worker_template"] = _render(
        _worker_template_source().read_text(encoding="utf-8"), context
    )

    # The identity mapping, serialized once, for the same reason. The guide used to build
    # its JSON by pasting the raw regex between quotes, which rendered
    # `"a.researcher@example\.edu"` -- an invalid JSON escape. Told to "replace the entire
    # contents with the block below", a partner installed a file the mapper could not parse.
    context["identity_mapping"] = (
        json.dumps(
            build_mapping_document(
                identity_match=context["coordinator_identity_match"],
                output_account=context["service_account"],
            ),
            indent=2,
        )
        + "\n"
    )
    return context


def _worker_template_source() -> Path:
    source = repo_root() / "partners" / "templates" / "user_config_template.yaml.j2"
    if not source.is_file():
        source = Path(__file__).parents[1] / "resources/templates/user_config_template.yaml.j2"
    if not source.is_file():
        raise RuntimeError(
            f"{source} does not exist. The endpoint template is missing from this installation. "
            "Reinstall the complete suite wheel."
        )
    return source


def _data_use_summary(federation: Federation, experiment: str) -> str:
    """The study's DUO request as a block of text, or "" when it declares none."""
    request = federation.data_use_request(experiment)
    return request.render() if request is not None else ""


def _render(template_text: str, context: dict[str, Any]) -> str:
    from jinja2 import StrictUndefined, Template

    # StrictUndefined so a template referencing a variable that does not exist fails
    # here, loudly, rather than silently rendering an empty string into a partner's
    # config -- which is exactly the class of bug this generator exists to prevent.
    return Template(template_text, undefined=StrictUndefined, keep_trailing_newline=True).render(
        **context
    )


def _client_config_block(federation: Federation, experiment: str, site_key: str) -> dict:
    """The partner's own client entry, exactly as it will appear in the run config.

    Note what is NOT here: `dataset_path`. That path is resolved on the coordinator's
    driver, which reads the file and ships its source to the worker. Asking a partner for
    it -- as an earlier version of the setup guide did -- is asking for a value that will
    never be used, and inviting them to create a file that will never be read.
    """
    from appfl_bio_suite.core.launch import build_client_configs

    entry = federation.experiment_site(experiment, site_key)
    for client in build_client_configs(federation, experiment, allow_unregistered=True):
        if client["client_id"] == entry.client_id:
            block = json.loads(json.dumps(client))  # deep copy
            block["data_configs"].pop("dataset_path", None)
            return block
    raise RuntimeError(f"could not resolve a client config for site '{site_key}'")


def generate_bundle(
    federation: Federation,
    experiment: str,
    site_key: str,
    out_dir: Path | None = None,
    *,
    manual_setup: bool = False,
) -> Path:
    """Write one partner's bundle and return its directory.

    By default this is what `experiment package` zips: everything `join` reads, and the
    guides for that one path. ``manual_setup`` adds the hand-built endpoint of Part 1 --
    its guide, worker template, identity mapping and validator -- for `partner-bundle`.

    The two are kept apart because they disagree. Part 1's worker template activates a
    conda environment the partner creates by hand; `site setup` writes its own template,
    under the same filename, for the runtime it installs. A ZIP carrying both left a
    partner to pick one, and copying the shipped template onto a `join`-built endpoint
    ran workers in an environment nothing had verified.
    """
    if get_spec(experiment).serial_runner:
        raise ValueError(f"'{experiment}' is a serial simulation; partner bundles are unavailable")
    entry = federation.experiment_site(experiment, site_key)
    context = render_context(federation, experiment, site_key, manual_setup=manual_setup)

    out_dir = out_dir or (Path("local") / "partner_bundles")
    destination = out_dir / f"{experiment}_{entry.client_id}"
    destination.mkdir(parents=True, exist_ok=True)

    docs_root = partner_docs_root()
    if not docs_root.is_dir():
        raise RuntimeError(
            f"{docs_root} does not exist. Partner documents are missing from this installation. "
            "Reinstall the complete suite wheel."
        )

    written: list[Path] = []

    # -- 1. the setup documents, rendered ----------------------------------
    # 0-onboarding.md is the `join` path, and the only setup guide in the ZIP. The manual
    # bundle keeps it beside Part 1, which is shared and identical for every experiment.
    doc_sources = [(docs_root / "onboarding.md", "0-onboarding.md")]
    if manual_setup:
        doc_sources.append((docs_root / "endpoint-setup.md", "1-endpoint-setup.md"))
    doc_sources.append(
        (docs_root / "experiments" / f"{experiment}.md", context["experiment_guide"])
    )
    for source, name in doc_sources:
        _assert_inside_partner_docs(source)
        if not source.is_file():
            raise RuntimeError(
                f"missing partner document {source}. Every experiment must have one; "
                "see docs/README.md for the four document roles."
            )
        rendered = _render(source.read_text(encoding="utf-8"), context)
        _check_no_placeholders_remain(rendered, source)
        target = destination / name
        target.write_text(rendered, encoding="utf-8")
        written.append(target)

    # -- 2. the study, in DUO terms ----------------------------------------
    #
    # Machine-readable beside the prose, because the site's own worker matches this
    # against its DATA_USE.json and refuses if the terms do not permit it. A partner who
    # wants to check that themselves, before agreeing to anything, needs the same object
    # the check will use -- not a paraphrase of it.
    request = federation.data_use_request(experiment)
    if request is not None:
        request_path = destination / "study-data-use-request.json"
        request_path.write_text(json.dumps(request.to_dict(), indent=2) + "\n", encoding="utf-8")
        written.append(request_path)

    # -- 3. the specification `join` reads ---------------------------------
    from appfl_bio_suite.core.onboarding import write_specification

    block = _client_config_block(federation, experiment, site_key)
    written.extend(write_specification(destination, context, federation, block))

    if manual_setup:
        written.extend(_write_manual_setup_files(destination, context, block))

    # -- 4. a manifest, so a stale bundle is detectable --------------------
    # A partner working from an outdated copy has already cost this project real time.
    # Recording what generated this one means the question is answerable.
    _write_bundle_manifest(destination, federation, experiment, entry, written)

    return destination


def _write_manual_setup_files(
    destination: Path, context: dict[str, Any], block: dict
) -> list[Path]:
    """The files Part 1 tells a partner to install by hand."""
    written: list[Path] = []

    # -- their client config block ------------------------------------------
    config_path = destination / "your-config-block.yaml"
    config_path.write_text(
        "# Your site's entry in the coordinator's client config.\n"
        "# Every value is already filled in -- send it back as-is unless a path is wrong\n"
        "# for your cluster. Paths here are on YOUR cluster and must be readable and\n"
        f"# writable by the service account '{context['service_account']}'.\n"
        "#\n"
        "# There is deliberately no `dataset_path`: that file is read on the\n"
        "# coordinator's machine and its contents are shipped to your worker, so it is\n"
        "# never a path on your cluster.\n\n" + yaml.safe_dump([block], sort_keys=False),
        encoding="utf-8",
    )
    written.append(config_path)

    # -- their identity mapping, ready to install ---------------------------
    # The same text Part 1 shows them, byte for byte -- see render_context().
    mapping_path = destination / "example_identity_mapping_config.json"
    mapping_path.write_text(context["identity_mapping"], encoding="utf-8")
    written.append(mapping_path)

    # -- their endpoint template, with their scheduler filled in ------------
    # The same text Part 1 shows them, byte for byte -- see render_context().
    target = destination / "user_config_template.yaml.j2"
    target.write_text(context["worker_template"], encoding="utf-8")
    written.append(target)

    # -- the validator, so they can check their own mapping -----------------
    validator = repo_root() / "partners" / "templates" / "validate_mapping.py"
    if not validator.is_file():
        validator = Path(__file__).parents[1] / "resources/templates/validate_mapping.py"
    if validator.is_file():
        target = destination / "validate_mapping.py"
        shutil.copy2(validator, target)
        written.append(target)
    return written


def unresolved_fields(federation: Federation, experiment: str, site_key: str) -> list[str]:
    """Scheduler values federation.yaml does not carry, which the partner must supply.

    The bundle's promise is that nothing in it is left for a partner to interpret. These
    two are the honest exception: a coordinator often genuinely does not know a partner's
    scheduler account or queue before onboarding them, and inventing one would be worse
    than asking.

    What is NOT acceptable is rendering them empty, which is what used to happen --
    `account:` with nothing after it parses as null, so the endpoint template looked
    complete, installed cleanly, and failed at job submission on the partner's cluster
    with an error naming neither the field nor the file. Returned here so the template can
    mark them explicitly and so the coordinator is told, at generation time, that the
    bundle they are about to send still has a blank in it.
    """
    site = federation.experiment_site(experiment, site_key).resolved_site
    if site.scheduler == "local":
        return []
    missing = []
    if not site.account:
        missing.append("account")
    if not site.scheduler_slot_value:
        missing.append(site.scheduler_slot)
    return missing


def _check_no_placeholders_remain(rendered: str, source: Path) -> None:
    """A rendered partner document must contain no placeholders. That is the point."""
    import re

    leftovers = set(re.findall(r"\{\{[^}]+\}\}", rendered))
    leftovers |= set(re.findall(r"<(?:your|YOUR|a )[^>\n]{2,40}>", rendered))
    if leftovers:
        raise RuntimeError(
            f"{source} still contains placeholders after rendering: "
            f"{sorted(leftovers)}\n"
            "A generated bundle must be complete -- every placeholder left in is a "
            "question the partner has to ask. Add the missing value to federation.yaml "
            "or to render_context()."
        )


def _write_bundle_manifest(
    destination: Path, federation: Federation, experiment: str, entry, written: list[Path]
) -> None:
    from datetime import datetime

    from appfl_bio_suite import __version__
    from appfl_bio_suite.core.onboarding import digest, file_checksums, read_bundle
    from appfl_bio_suite.core.simulation import _git_commit

    names = sorted(p.name for p in written)
    manifest = {
        "experiment": experiment,
        "client_id": entry.client_id,
        "site": entry.site,
        "generated_at": datetime.now(UTC).isoformat(),
        "suite_version": __version__,
        "suite_commit": _git_commit(),
        "coordinator_identity": federation.coordinator.identity,
        "files": names,
        # The digest a partner's registration.json records, so a receipt can be matched
        # to the bundle it was made from.
        "bundle_digest": digest(read_bundle(destination)),
        # Generation is deterministic, so a bundle is current exactly when these match a
        # fresh one for the same site. Without them, telling an old ZIP from a new one
        # meant unpacking both and diffing every file.
        "sha256": file_checksums(destination, names),
    }
    (destination / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
