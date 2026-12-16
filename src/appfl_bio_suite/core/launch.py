"""Build APPFL configs from a federation config, and launch runs.

Two responsibilities, deliberately separable:

1. **Resolve** a federation config plus an experiment's shipped templates into the exact
   server and client config APPFL expects. This is pure and testable, which matters --
   it is what the structural-parity test compares against the pre-migration tree.
2. **Launch** a run, after a preflight, with the failure modes named up front.

WHERE PATHS RESOLVE -- the distinction that has caused the most partner confusion
---------------------------------------------------------------------------------
APPFL's Globus Compute communicator reads dataset and trainer files **on the coordinating
driver**, inlines their source, and ships the text to the worker::

    with open(client_config.data_configs.dataset_path) as file:
        client_config.data_configs.dataset_source = file.read()
    del client_config.data_configs.dataset_path

So ``dataset_path`` and ``trainer_path`` are paths on *your* machine, for every client,
including partners on other continents. A partner is never asked for one, and a setup
guide that asks for one is wrong.

The opposite holds for ``data_dir``, ``output_dir``, and every logging path: those are
used on the worker, so they are absolute paths on the partner's own cluster. Relative
paths there resolve inside the endpoint's task working directory, which is not where
anyone expects.

This module keeps the two straight so that neither the config author nor the partner has
to.

GA4GH SETTINGS ARE RESOLVED HERE TOO, AND ONE OF THEM CAN STOP A LAUNCH
------------------------------------------------------------------------
Three things reach a client config from the GA4GH layer: the run's DUO data use request,
the DRS object that site is supposed to hold, and the TRS tool pin. They are resolved
here because they are per-site facts assembled from federation.yaml plus a registry file,
which is exactly what the rest of this module does.

The data use check is the one that can refuse to launch. A site whose declared terms do
not permit the declared study is not dispatched to, and the run stops before any task is
submitted -- the site would refuse it anyway, in its own process, and burning a queue
slot to be told so helps nobody.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from appfl_bio_suite.core.config import Federation
from appfl_bio_suite.core.experiments import ExperimentSpec, get_spec

__all__ = [
    "ResolvedRun",
    "enforce_data_use",
    "build_client_configs",
    "build_server_config",
    "resolve_run",
    "write_run_configs",
    "launch",
    "PlaceholderError",
]

# Tokens that mean a config was templated and never filled in. Launching with one of
# these present wastes a scheduler queue wait to discover a typo.
_PLACEHOLDER_TOKENS = ("REPLACE_WITH", "<your", "<YOUR", "TODO_FILL", "CHANGEME")


class PlaceholderError(RuntimeError):
    """A config still contains an unfilled placeholder."""


@dataclass
class ResolvedRun:
    """A run, fully resolved, ready to hand to APPFL."""

    experiment: str
    server_config: dict[str, Any]
    client_configs: list[dict[str, Any]]
    spec: ExperimentSpec

    @property
    def num_clients(self) -> int:
        return len(self.client_configs)


def _load_template(spec: ExperimentSpec, name: str) -> dict[str, Any]:
    path = spec.configs_path / name
    if not path.is_file():
        available = sorted(p.name for p in spec.configs_path.glob("*.yaml"))
        raise FileNotFoundError(
            f"no config template '{name}' for experiment '{spec.name}'.\n"
            f"Looked in: {spec.configs_path}\n"
            f"Available: {', '.join(available) or 'none'}"
        )
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _shipped_module_path(spec: ExperimentSpec, module: str) -> str:
    """Absolute path, on the DRIVER, to a module whose source gets shipped.

    Absolute because APPFL resolves it relative to the driver's working directory, and
    depending on where a launcher happened to `cd` is exactly the kind of fragility that
    turns into "works for me".
    """
    path = spec.package_path / f"{module}.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"experiment '{spec.name}' declares shipped module '{module}', but "
            f"{path} does not exist. Either create it or remove it from the registry's "
            "shipped_modules."
        )
    return str(path)


def build_client_configs(
    federation: Federation,
    experiment: str,
    spec: ExperimentSpec | None = None,
    *,
    allow_unregistered: bool = False,
) -> list[dict[str, Any]]:
    """One APPFL client config per participating site, fully resolved.

    Every value comes from federation.yaml. Nothing here is a literal, which is what lets
    a different coordinator run the same command and get correct configs for their own
    federation.
    """
    spec = spec or get_spec(experiment)
    exp = federation.experiment(experiment)
    if not allow_unregistered:
        missing = [entry.client_id for entry in exp.sites if not entry.endpoint_uuid]
        if missing:
            raise ValueError(f"Sites must register endpoints before launch: {', '.join(missing)}")
    template = _load_template(spec, "clients.template.yaml")
    defaults = template.get("client_defaults", {}) or {}

    configs: list[dict[str, Any]] = []
    for entry in exp.sites:
        # Deep copy, not dict(): a shallow copy leaves nested values (optim_args, and
        # anything else a template nests) shared between clients. PyYAML then emits them
        # as anchors and aliases -- `&id001` / `*id001` -- which is valid YAML but reads
        # as noise in a config a partner is asked to check, and makes a hand edit to one
        # client silently affect another.
        train = deepcopy(defaults.get("train_configs", {}))
        # Worker-side: absolute paths on the partner's own cluster.
        train["logging_output_dirname"] = entry.output_dir
        train["logging_output_filename"] = f"appfl_{entry.client_id}_{experiment}"

        data_kwargs = deepcopy(defaults.get("dataset_kwargs", {}))
        if experiment == "flamby-heart-disease":
            data_kwargs["dataset"] = exp.dataset
            data_kwargs["num_clients"] = exp.num_clients
            data_kwargs["client_id"] = entry.center
            if exp.dataset == "SyntheticHeartDisease":
                data_kwargs["data_dir"] = entry.data_dir
        elif experiment == "gwas":
            data_kwargs["data_dir"] = entry.data_dir
            data_kwargs["site_id"] = entry.client_id
            train["trainer_output_dirname"] = entry.output_dir
            # Federation-wide analysis settings, applied here rather than left to the
            # template. Both MUST be identical at every site: the aggregator refuses to
            # combine payloads computed over different variant sets, and two sites
            # disagreeing about significance would produce two different hits tables for
            # one federation. Setting them from the one config that describes the whole
            # federation is what makes "identical at every site" structural instead of a
            # thing the coordinator has to remember.
            if exp.variant_scaling is not None:
                train["variant_scaling"] = exp.variant_scaling
            if exp.hit_p_threshold is not None:
                train["hit_p_threshold"] = exp.hit_p_threshold
        elif experiment == "fine-mapping":
            data_kwargs["data_dir"] = entry.data_dir
            data_kwargs["site_id"] = entry.client_id
            train["trainer_output_dirname"] = entry.output_dir
            # Same argument as the GWAS settings above, with sharper teeth. The
            # coordinator pools one locus's second moments across sites; two sites on
            # different locus shards would each contribute to loci the other skipped,
            # and every affected locus would be fine-mapped on a smaller cohort than its
            # reported `n`. Nothing downstream can detect that, so the only defence is
            # for the values to come from the one config describing the whole federation.
            for field, value in (
                ("locus_n_shards", exp.locus_n_shards),
                ("locus_shard_index", exp.locus_shard_index),
                ("locus_limit", exp.locus_limit),
                ("instance_limit", exp.instance_limit),
                ("uplink_gram_dtype", exp.uplink_gram_dtype),
                ("secure_aggregation", exp.secure_aggregation),
            ):
                if value is not None:
                    train[field] = value
            if exp.pops:
                train["pops"] = list(exp.pops)
            if exp.covariate_adjustment == "fwl":
                train["covariates"] = exp.covariates_file or "covariates.tsv"
            _apply_ga4gh(federation, experiment, entry, train, data_kwargs)
        else:
            # A registered experiment with no branch here would get a client config
            # carrying no data assignment at all, and would fail on the worker with a
            # loader error that named nothing useful. Failing here names the fix.
            raise NotImplementedError(
                f"build_client_configs has no branch for experiment '{experiment}'.\n"
                "Add one that maps its federation.yaml fields onto train_configs and "
                "dataset_kwargs. Registering an experiment is not enough: the registry "
                "says what exists, this says how its per-site settings reach APPFL."
            )

        client: dict[str, Any] = {
            "endpoint_id": entry.endpoint_uuid,
            "client_id": entry.client_id,
            "train_configs": train,
            "data_configs": {
                # DRIVER-side path. APPFL reads this file here and ships its source.
                "dataset_path": _shipped_module_path(spec, "dataset"),
                "dataset_name": defaults.get("dataset_name", "get_dataset"),
                "dataset_kwargs": data_kwargs,
            },
        }
        configs.append(client)
    return configs


def _apply_ga4gh(
    federation: Federation,
    experiment: str,
    entry,
    train: dict[str, Any],
    data_kwargs: dict[str, Any],
) -> None:
    """Put this run's GA4GH facts into one site's client config.

    Everything here is optional and absent by default: a federation that declares no
    ``ga4gh`` block gets a client config byte-identical to the one it got before any of
    this existed, which is what made adding four specifications to a working experiment
    safe.
    """
    from appfl_bio_suite.core.ga4gh.resolve import resolve_drs_object, resolve_tool

    block = federation.experiment(experiment).ga4gh
    if block is None:
        return

    request = federation.data_use_request(experiment)
    if request is not None:
        # The request is sent to the site rather than the decision. The site decides;
        # sending it a verdict computed at the coordinator would make the site-side check
        # a formality, and the whole value of DUO here is that the refusal happens where
        # the data is.
        data_kwargs["data_use_request"] = request.to_dict()
    # Always on. `enforce_data_use: false` waives the coordinator's own launch gate and
    # nothing else: a site's refusal is decided on the site's terms, in the site's
    # process, and a flag in the coordinator's config that could switch it off would make
    # the party being checked the one who decides whether to be checked.
    data_kwargs["enforce_data_use"] = True
    data_kwargs["verify_bundles"] = block.verify_bundles

    drs_object = resolve_drs_object(federation, entry)
    if drs_object is not None:
        data_kwargs["drs_object"] = drs_object

    pin, _ = resolve_tool(federation, experiment, verify=False)
    if pin is not None:
        train["ga4gh_tool"] = pin


def apply_tes(federation: Federation, experiment: str, server_config: dict[str, Any]) -> None:
    """Put the TES settings the driver reads into a resolved server config.

    The driver reads ``server_configs.aggregator_kwargs.ga4gh.tes``. Nothing wrote it
    until this existed, so ``run --driver tes`` stopped at "no TES service URL" however
    complete ``federation.yaml`` was. Problems are raised here, all at once, so that
    ``--dry-run`` reports them rather than the driver one site at a time.
    """
    from appfl_bio_suite.core.ga4gh.resolve import resolve_tes, tes_problems

    if federation.experiment(experiment).ga4gh is None:
        raise ValueError(
            f"--driver tes needs an `experiments.{experiment}.ga4gh` block: the task's "
            "container image comes from its `tool` pin. Run `appfl-bio-suite ga4gh trs "
            "publish` and see docs/coordinator/ga4gh.md."
        )
    settings = resolve_tes(federation, experiment)
    problems = tes_problems(settings)
    if problems:
        raise ValueError("cannot build the TES tasks:\n  " + "\n  ".join(problems))
    aggregator_kwargs = server_config.setdefault("server_configs", {}).setdefault(
        "aggregator_kwargs", {}
    )
    aggregator_kwargs.setdefault("ga4gh", {})["tes"] = settings


def enforce_data_use(federation: Federation, experiment: str) -> tuple[bool, str]:
    """The coordinator-side data use gate. Returns ``(ok, report)``.

    ``ok`` is False when a participating site will not run this study *and* the experiment
    asks for enforcement. That covers a refusal, a term no program can evaluate, and a
    site with terms facing a run that declared no study -- the last because its worker
    refuses that unconditionally, so dispatching only spends an allocation to find out.

    A site with no recorded profile is not any of those. It is a site whose terms this
    coordinator has no copy of, and whose own worker remains the authority either way.
    """
    from appfl_bio_suite.core.ga4gh.resolve import resolve_data_use

    block = federation.experiment(experiment).ga4gh
    if block is None:
        return True, ""

    decisions = resolve_data_use(federation, experiment)
    if not decisions:
        return True, ""

    lines = ["data use (DUO):"]
    lines.extend("  " + d.render() for d in decisions)
    blocking = [d for d in decisions if d.blocking]

    if blocking and block.enforce_data_use:
        lines.append("")
        lines.append(
            f"{len(blocking)} site(s) will not run this study. Not launching.\n"
            "  denied        the declared purpose in `ga4gh.data_use_request` is wrong "
            "for this study, or that site should not be in this run.\n"
            "  undetermined  a term no program can evaluate. Read it, then record that "
            "you did by adding its id to `acknowledged`.\n"
            "  no-request    that site declares terms and this experiment declares no "
            "study. Its worker refuses that unconditionally."
        )
        return False, "\n".join(lines)
    if blocking:
        lines.append("")
        lines.append(
            f"WARNING: {len(blocking)} site(s) do not permit this study, and "
            "`enforce_data_use` is off. Their own workers will still refuse."
        )
    return True, "\n".join(lines)


def build_server_config(
    federation: Federation,
    experiment: str,
    variant: str = "default",
    spec: ExperimentSpec | None = None,
) -> dict[str, Any]:
    """The APPFL server config, with federation-derived values applied over a template."""
    spec = spec or get_spec(experiment)
    exp = federation.experiment(experiment)
    filename = "server.yaml" if variant == "default" else f"server.{variant}.yaml"
    config = _load_template(spec, filename)

    server = config.setdefault("server_configs", {})
    server["num_clients"] = len(exp.sites)

    if exp.rounds is not None:
        server["num_global_epochs"] = exp.rounds
    if exp.client_weights_mode is not None:
        server.setdefault("aggregator_kwargs", {})["client_weights_mode"] = exp.client_weights_mode
    # The pooled hits table must use the same threshold the sites did, so it comes from
    # the same place their client configs get it from.
    if exp.hit_p_threshold is not None:
        server.setdefault("aggregator_kwargs", {})["hit_p_threshold"] = exp.hit_p_threshold

    # Fine-mapping's aggregator settings. The answer key in particular belongs in
    # federation.yaml rather than in the shipped server config: whether a run can be
    # scored against ground truth is a fact about that federation's data, not about the
    # experiment. A real federation leaves it unset and gets credible sets it cannot
    # score, which is correct.
    for field, key in (
        ("causal_manifest", "causal_manifest"),
        ("susiex_binary", "susiex_binary"),
        ("fine_mapping_backend", "backend"),
        ("fine_mapping_output_dir", "output_dir"),
        ("fine_mapping_workers", "n_workers"),
        ("multisusie_rho", "multisusie_rho"),
        ("multisusie_min_abs_corr", "multisusie_min_abs_corr"),
        ("multisusie_min_mac", "multisusie_min_mac"),
        ("covariate_adjustment", "covariate_adjustment"),
        ("susiex_finite_sample_adjust", "susiex_finite_sample_adjust"),
        ("credible_set_level", "level"),
        ("pval_thresh", "pval_thresh"),
        ("maf", "maf"),
        ("keep_ambiguous", "keep_ambiguous"),
        ("n_signals", "n_signals"),
        ("max_iter", "max_iter"),
        ("tol", "tol"),
    ):
        if experiment != "fine-mapping" and (
            field.startswith("fine_mapping_")
            or field.startswith("multisusie_")
            or field in ("covariate_adjustment", "susiex_finite_sample_adjust")
        ):
            continue
        value = getattr(exp, field, None)
        if value is not None:
            server.setdefault("aggregator_kwargs", {})[key] = value

    if exp.secure_aggregation is not None:
        if experiment != "fine-mapping":
            raise ValueError("secure_aggregation is only supported for fine-mapping")
        from appfl_bio_suite.experiments.fine_mapping.trainer import secure_config

        public = secure_config(exp.secure_aggregation)
        if public["participants"] != sorted(site.client_id for site in exp.sites):
            raise ValueError("secure aggregation participants must match experiment sites")
        server.setdefault("aggregator_kwargs", {})["secure_aggregation"] = public
        config["client_configs"]["train_configs"]["secure_aggregation"] = public

    if experiment == "fine-mapping" and exp.fine_mapping_output_dir:
        server["logging_output_dirname"] = str(Path(exp.fine_mapping_output_dir) / "logs")

    # GA4GH provenance for the aggregator to write beside the results. Assembled from
    # the federation config rather than from the payloads, because it records what this
    # coordinator *intended* -- which is the half a site cannot attest to.
    if getattr(exp, "ga4gh", None) is not None:
        from appfl_bio_suite.core.ga4gh.resolve import run_provenance

        server.setdefault("aggregator_kwargs", {})["ga4gh"] = run_provenance(federation, experiment)

    # Fill in every `*_path` the experiment declares. These are DRIVER-side absolute
    # paths into the installed package: APPFL reads each file here and ships its source.
    # Absolute rather than relative because APPFL resolves them against the driver's
    # working directory, so a relative path silently depends on where the process was
    # started from.
    _resolve_config_paths(config, spec)
    return config


# Where each `*_path` key lives in the config tree. Server-level keys sit under
# `server_configs`; the rest are client-side.
_PATH_KEY_LOCATION = {
    "model_path": ("client_configs", "model_configs"),
    "loss_fn_path": ("client_configs", "train_configs"),
    "metric_path": ("client_configs", "train_configs"),
    "trainer_path": ("client_configs", "train_configs"),
    "aggregator_path": ("server_configs",),
}


def _resolve_config_paths(config: dict[str, Any], spec: ExperimentSpec) -> None:
    """Replace declared `*_path: null` entries with absolute package paths."""
    for key, module in spec.config_path_modules.items():
        location = _PATH_KEY_LOCATION.get(key)
        if location is None:
            raise KeyError(
                f"experiment '{spec.name}' declares config_path_modules['{key}'], but "
                f"launch.py does not know where '{key}' belongs in the config tree. "
                "Add it to _PATH_KEY_LOCATION."
            )
        node = config
        for part in location:
            node = node.setdefault(part, {})
        node[key] = _shipped_module_path(spec, module)


def resolve_run(
    federation: Federation,
    experiment: str,
    variant: str = "default",
    *,
    allow_unregistered: bool = False,
) -> ResolvedRun:
    spec = get_spec(experiment)
    exp = federation.experiment(experiment)
    if not exp.sites:
        raise RuntimeError(
            f"experiment '{experiment}' has no sites in {federation._where()}.\n"
            f"Add at least one under experiments.{experiment}.sites before running."
        )
    return ResolvedRun(
        experiment=experiment,
        server_config=build_server_config(federation, experiment, variant, spec),
        client_configs=build_client_configs(
            federation, experiment, spec, allow_unregistered=allow_unregistered
        ),
        spec=spec,
    )


def enable_result_spool(experiment: str, client_configs: list[dict[str, Any]]) -> None:
    """Let fine-mapping sites hold results over Globus Compute's 10 MiB result cap.

    Only for the Globus Compute driver, which knows how to fetch them back; see
    core/result_spool.py. Serial and TES runs keep the inline payload.
    """
    from appfl_bio_suite.core.result_spool import INLINE_LIMIT_BYTES

    if experiment != "fine-mapping":
        return
    for client in client_configs:
        client["train_configs"].setdefault("result_spool_bytes", INLINE_LIMIT_BYTES)


def enable_run_telemetry(experiment: str, client_configs: list[dict[str, Any]]) -> None:
    """Ask fine-mapping sites to report their stage timings with their result.

    Only for the drivers that record them (core/telemetry.py). The timings travel as
    task metadata, beside the payload, so the aggregated result does not change.
    """
    if experiment != "fine-mapping":
        return
    for client in client_configs:
        client["train_configs"].setdefault("telemetry", True)


def check_no_placeholders(config: Any, where: str) -> None:
    """Refuse to launch with an unfilled placeholder.

    Inherited from a launcher script that did this with grep, and worth keeping: the
    cost of catching it here is nothing, and the cost of catching it after a scheduler
    queue wait is a wasted allocation and a confusing failure.

    Comments are not consulted, which the original grep-based version got wrong -- a
    comment mentioning the placeholder token tripped the guard.
    """
    text = yaml.safe_dump(config)
    for token in _PLACEHOLDER_TOKENS:
        if token in text:
            raise PlaceholderError(
                f"{where} still contains the placeholder '{token}'.\n"
                "Fill in the real value in your federation.yaml before launching."
            )


def write_run_configs(run: ResolvedRun, out_dir: Path) -> tuple[Path, Path]:
    """Write resolved configs to disk and return (server_path, client_path)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    server_path = out_dir / f"{run.experiment}_server.yaml"
    client_path = out_dir / f"{run.experiment}_clients.yaml"

    check_no_placeholders(run.server_config, str(server_path))
    check_no_placeholders(run.client_configs, str(client_path))

    server_path.write_text(yaml.safe_dump(run.server_config, sort_keys=False), encoding="utf-8")
    client_path.write_text(
        yaml.safe_dump({"clients": run.client_configs}, sort_keys=False), encoding="utf-8"
    )
    return server_path, client_path


def launch(
    federation: Federation,
    experiment: str,
    variant: str = "default",
    out_dir: Path | None = None,
    dry_run: bool = False,
    driver: str = "globus_compute",
    watch: bool = False,
    site_credentials: Path | None = None,
    site_check: bool = True,
    site_check_timeout: float = 600.0,
    synthetic_timeout: float = 1800.0,
) -> int:
    """Resolve, write, and run. Returns the driver's exit code.

    Preflight runs first and a hard failure stops the launch. That ordering is the
    valuable part of the shell launchers this replaces: it is much cheaper to be told
    the environment is wrong now than to find out from a worker three time zones away.

    The same reasoning extends to the sites, when ``site_check`` is on and the driver is
    Globus Compute: every site is probed at once and held to what this experiment needs
    (core/site_runtime.py) before any task is dispatched. The probes start each site's
    worker job, and an idle job stays up for two minutes, so when the sites answer
    promptly the run's first tasks reuse it.

    An experiment with a ``synthetic`` block gets its data first: the coordinator builds
    its own copy of every site's bundle, and once the site check has passed each site
    generates its bundle from the same spec and has its checksums compared with that copy
    (core/synthetic.py). A serial run reads the coordinator's copy directly.
    """
    from appfl_bio_suite.core.preflight import run_preflight
    from appfl_bio_suite.core.site_credentials import CREDENTIALS_ENV, load_site_credentials

    credential_path = site_credentials or os.environ.get(CREDENTIALS_ENV)
    credentials = None
    if credential_path:
        if driver != "globus_compute":
            raise ValueError("Site credentials apply only to the globus_compute driver.")
        credentials = load_site_credentials(
            credential_path,
            # Registered sites only. One still onboarding is refused by name further
            # down, which is a better message than a missing-route error for `None`.
            [
                entry.endpoint_uuid
                for entry in federation.experiment(experiment).sites
                if entry.endpoint_uuid
            ],
        )

    synthetic_plan = synthetic_copy = None
    if getattr(federation.experiment(experiment), "synthetic", None) is not None:
        synthetic_plan, synthetic_copy = _prepare_synthetic(federation, experiment, driver)

    report = run_preflight(federation=federation, experiment=experiment, check="env")
    print(report.render(), file=sys.stderr)
    if not report.ok:
        print(
            "\nPreflight failed; not launching. Re-run with `preflight` for detail.",
            file=sys.stderr,
        )
        return 1

    ok, data_use_report = enforce_data_use(federation, experiment)
    if data_use_report:
        print("\n" + data_use_report, file=sys.stderr)
    if not ok:
        return 1

    if driver == "serial":
        # A serial run contacts no endpoint -- its driver drops `endpoint_id` -- so a
        # federation still onboarding a site can prove the rest of its configuration.
        run = resolve_run(federation, experiment, variant, allow_unregistered=True)
    elif driver == "tes":
        # A TES site needs no Globus Compute endpoint: joining without one is the point
        # of the TES path.
        run = resolve_run(federation, experiment, variant, allow_unregistered=True)
        apply_tes(federation, experiment, run.server_config)
    else:
        run = resolve_run(federation, experiment, variant)
    if driver == "globus_compute":
        enable_result_spool(experiment, run.client_configs)
    if driver in ("globus_compute", "serial"):
        enable_run_telemetry(experiment, run.client_configs)
    out_dir = out_dir or Path("local/configs/generated")
    server_path, client_path = write_run_configs(run, out_dir)

    print(f"\nResolved {run.num_clients} client(s) for '{experiment}':", file=sys.stderr)
    tes_sites = (
        ((run.server_config or {}).get("server_configs", {}).get("aggregator_kwargs") or {})
        .get("ga4gh", {})
        .get("tes", {})
        .get("sites", {})
        if driver == "tes"
        else {}
    )
    for client in run.client_configs:
        if driver == "tes":
            target = f"TES {tes_sites.get(client['client_id'], {}).get('url')}"
        else:
            target = (
                client["endpoint_id"] or "(no endpoint registered; not needed for a serial run)"
            )
        print(f"  {client['client_id']:10} -> {target}", file=sys.stderr)
    print(f"\nserver config: {server_path}\nclient config: {client_path}", file=sys.stderr)

    # Written beside the generated configs so that `--dry-run` shows exactly what the map
    # will be told, the same way it shows exactly what the partners will be sent.
    sidecar = _write_watch_sidecar(federation, experiment, out_dir) if watch else None
    if sidecar is not None:
        print(f"watch sidecar: {sidecar}", file=sys.stderr)

    if dry_run:
        print("\n--dry-run: stopping before launch.", file=sys.stderr)
        return 0

    if driver == "globus_compute" and site_check:
        from appfl_bio_suite.core.site_runtime import check_experiment_sites

        check = check_experiment_sites(
            federation,
            experiment,
            credentials=credentials,
            timeout=site_check_timeout,
            data_dirs=synthetic_plan is None,
        )
        print(check.render(), file=sys.stderr)
        logs = (run.server_config or {}).get("server_configs", {}).get("logging_output_dirname")
        try:
            print(f"site runtimes: {check.write(Path(logs) if logs else out_dir)}", file=sys.stderr)
        except OSError as exc:
            print(f"site runtimes not recorded: {exc}", file=sys.stderr)
        if not check.ok:
            print(
                "\nSite check failed; not launching. Fix the sites above, or launch anyway "
                "with --skip-site-check.",
                file=sys.stderr,
            )
            return 1

    if synthetic_plan is not None and driver == "globus_compute":
        from appfl_bio_suite.core.synthetic import dispatch

        print(
            f"\nGenerating synthetic data at {len(synthetic_plan.sites)} site(s)...",
            file=sys.stderr,
        )
        generated = dispatch(
            federation,
            experiment,
            synthetic_plan,
            synthetic_copy,
            credentials=credentials,
            timeout=synthetic_timeout,
        )
        print(generated.render(), file=sys.stderr)
        logs = (run.server_config or {}).get("server_configs", {}).get("logging_output_dirname")
        try:
            print(
                f"synthetic sites: {generated.write(Path(logs) if logs else out_dir)}",
                file=sys.stderr,
            )
        except OSError as exc:
            print(f"synthetic sites not recorded: {exc}", file=sys.stderr)
        if not generated.ok:
            print(
                "\nSynthetic data at the sites above does not match the coordinator's copy; "
                "not launching.",
                file=sys.stderr,
            )
            return 1

    cmd = _driver_command(driver, server_path, client_path, run.server_config, sidecar)
    print(f"\nlaunching: {shlex.join(cmd)}\n", file=sys.stderr)

    env = dict(os.environ)
    if credential_path:
        env[CREDENTIALS_ENV] = str(Path(credential_path).resolve())
    # The same caps the workers get. Without them a busy shared login node can refuse to
    # spawn threads during numpy import, and the driver dies before it dispatches.
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    return subprocess.call(cmd, env=env)


def _prepare_synthetic(federation: Federation, experiment: str, driver: str):
    """Plan and build the coordinator's copy, and point the sites at their data."""
    from appfl_bio_suite.core import synthetic
    from appfl_bio_suite.core.config import FederationError

    if driver == "tes":
        raise ValueError(
            "Synthetic sites generate their data through Globus Compute, or on this machine "
            "for a serial run. The TES path stages a bundle the coordinator names, so it "
            "cannot use them yet. Run with --driver globus_compute or --driver serial."
        )
    try:
        plan = synthetic.plan_for(federation, experiment)
    except FederationError as exc:
        raise ValueError(str(exc)) from exc
    copy = synthetic.build_local(plan)
    synthetic.apply(federation, experiment, plan, copy, remote=driver == "globus_compute")
    print(plan.render(), file=sys.stderr)
    state = "reused" if copy.reused else "built"
    print(f"coordinator copy ({state}): {copy.root}\n", file=sys.stderr)
    return plan, copy


def _write_watch_sidecar(federation: Federation, experiment: str, out_dir: Path) -> Path | None:
    """Write the map sidecar, or explain why the run will not appear on the map.

    A missing hivewatch, or a federation with no coordinates, is a reason to run without
    the map -- never a reason not to run. The launch is the expensive thing here.
    """
    from appfl_bio_suite.core.watch import WatchError, unplaced_report, write_sidecar

    try:
        path = write_sidecar(federation, experiment, out_dir / f"{experiment}_watch.json")
    except (WatchError, OSError) as exc:
        print(f"\n--watch: {exc}\nLaunching without the map.", file=sys.stderr)
        return None

    report = unplaced_report(federation, experiment)
    if report:
        print(f"\n--watch: {report}\n", file=sys.stderr)
    return path


def _driver_command(
    driver: str,
    server_path: Path,
    client_path: Path,
    server_config: dict[str, Any] | None = None,
    watch_sidecar: Path | None = None,
) -> list[str]:
    """Build the APPFL driver invocation.

    ``serial`` is the loopback path: coordinator and simulated sites in one process, no
    Globus Compute and no scheduler. It is what lets someone validate an install before
    recruiting a single partner, and it is the only federated path CI can run.
    """
    if driver == "globus_compute":
        cmd = [
            sys.executable,
            "-m",
            "appfl_bio_suite.core.drivers.globus_compute_driver",
            "--server-config",
            str(server_path),
            "--client-config",
            str(client_path),
        ]
        # APPFL's aggregators weight by sample size only if the server was TOLD each
        # client's sample size, and it is told by an extra round trip the driver makes
        # only on request. Without the flag the aggregator falls back to 1/num_clients
        # silently -- no warning, no error, just a differently-weighted result than the
        # one federation.yaml asked for. The serial driver collects sizes unconditionally
        # (they cost nothing in-process), so this only applies here.
        if _wants_sample_size_weighting(server_config):
            cmd.append("--get-sample-size")
        if watch_sidecar is not None:
            cmd += ["--watch", str(watch_sidecar)]
        return cmd
    if driver == "tes":
        cmd = [
            sys.executable,
            "-m",
            "appfl_bio_suite.core.drivers.tes_driver",
            "--server-config",
            str(server_path),
            "--client-config",
            str(client_path),
        ]
        if watch_sidecar is not None:
            cmd += ["--watch", str(watch_sidecar)]
        return cmd
    if driver == "serial":
        cmd = [
            sys.executable,
            "-m",
            "appfl_bio_suite.core.drivers.serial_driver",
            "--server-config",
            str(server_path),
            "--client-config",
            str(client_path),
        ]
        if watch_sidecar is not None:
            cmd += ["--watch", str(watch_sidecar)]
        return cmd
    raise ValueError(f"unknown driver '{driver}'. Known: globus_compute, serial, tes.")


def _wants_sample_size_weighting(server_config: dict[str, Any] | None) -> bool:
    """True when the resolved server config asks for sample-size client weighting."""
    if not server_config:
        return False
    aggregator_kwargs = (server_config.get("server_configs") or {}).get("aggregator_kwargs") or {}
    return aggregator_kwargs.get("client_weights_mode") == "sample_size"
