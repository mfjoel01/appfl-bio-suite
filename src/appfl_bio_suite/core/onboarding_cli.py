"""CLI for coordinator packaging and partner setup."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from functools import wraps
from pathlib import Path

import click
import yaml

from appfl_bio_suite.core import onboarding as api


def errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (
            ValueError,
            OSError,
            KeyError,
            RuntimeError,
            subprocess.CalledProcessError,
            zipfile.BadZipFile,
            TimeoutError,
            # A site.yaml or profile that is not valid YAML is the commonest thing a
            # partner gets wrong here, and deserves the same one-line answer.
            yaml.YAMLError,
        ) as exc:
            raise click.ClickException(str(exc)) from exc

    return wrapped


@click.group()
def site():
    """Set up a partner from a coordinator bundle and a small local YAML file."""


@site.command("init")
@click.argument("bundle", type=click.Path(exists=True, path_type=Path))
@click.option("--out", type=click.Path(path_type=Path), default="site.yaml")
@errors
def init(bundle, out):
    """Write the local settings to edit; never overwrite an existing file."""
    import yaml

    spec = api.read_bundle(bundle)
    with out.open("x") as handle:
        handle.write(yaml.safe_dump(spec.defaults, sort_keys=False))
    fields = [*api.scheduler_fields(spec.scheduler), "data_dir", "work_dir"]
    click.echo(f"Edit {out}: {', '.join(fields)}.")


@site.command("setup")
@click.argument("bundle", type=click.Path(exists=True, path_type=Path))
@click.option("--local", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--state", required=True, type=click.Path(path_type=Path))
@click.option("--python", default=sys.executable, help="Python 3.12 executable for the runtime.")
@click.option(
    "--install-source", help="Override release requirement with a wheel/path plus extras."
)
@errors
def setup(bundle, local, state, python, install_source):
    """Install the pinned runtime and generate endpoint files; safe to rerun."""
    spec = api.read_bundle(bundle)
    config = api.resolve_site(spec, local)
    destination = api.setup_site(
        spec,
        config,
        state,
        python=python,
        install_source=install_source,
        wheel=api.read_wheel(bundle, spec) if not install_source else None,
    )
    click.echo(f"Runtime and configuration prepared in {destination}")
    if spec.endpoint_mode == "single-user":
        click.echo(
            f"Stage the data, then as {spec.service_account} with the site's service-account "
            "credentials in a 0600 file, run:"
        )
        click.echo(
            f"  appfl-bio-suite site activate --state {destination} "
            f"--credentials-file {api.credentials_hint(spec)}"
        )
        return
    click.echo(f"Administrator: create/authorize POSIX account {spec.service_account}, then run:")
    click.echo(f"  appfl-bio-suite site activate --state {destination}")


def single_user_activated(state: Path, activated: dict) -> None:
    click.echo(f"Endpoint configured at {activated['endpoint']} and started (detached).")
    click.echo(f"Endpoint UUID: {activated['endpoint_id']}")
    if activated["unit"] is not None:
        unit = activated["unit"]
        command = state / "runtime/bin/globus-compute-endpoint"
        click.echo(
            "To keep it running across logouts and reboots, hand it to systemd. First stop "
            "the detached copy, as this same account (not root):\n"
            f"  PATH={state / 'runtime/bin'}:$PATH {command} stop {unit.stem}\n"
            "Then, as root:\n"
            f"  install -m 644 {unit} /etc/systemd/system/{unit.name}\n"
            f"  systemctl daemon-reload && systemctl enable --now {unit.name}"
        )


@site.command("activate")
@click.option("--state", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--credentials-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Single-user only: 0600 file with GLOBUS_COMPUTE_CLIENT_ID and "
    "GLOBUS_COMPUTE_CLIENT_SECRET lines. Otherwise read from the environment.",
)
@errors
def activate(state, credentials_file):
    """Configure and start the endpoint: as root for multi-user, as the service account
    for single-user."""
    bundle, _ = api.load_state(state)
    if bundle.endpoint_mode == "single-user":
        activated = api.activate_single_user(state, credentials_file)
        single_user_activated(state.resolve(), activated)
        click.echo(
            f"As {bundle.service_account}, finish with: site verify --state {state.resolve()} "
            f"--endpoint-id {activated['endpoint_id']}"
        )
        return
    if credentials_file is not None:
        raise ValueError("--credentials-file applies to single-user endpoints only")
    endpoint = api.activate_site(state)
    click.echo(f"Endpoint configured at {endpoint}")
    click.echo("Read its UUID with globus-compute-endpoint list as this same administrator.")
    click.echo("As the service account, run site verify --state PATH --endpoint-id UUID.")


@site.command("verify")
@click.option("--state", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--endpoint-id", help="UUID reported by the administrator's endpoint.")
@click.option(
    "--runtime-only", is_flag=True, help="Check runtime/access without producing a receipt."
)
@errors
def verify(state, endpoint_id, runtime_only):
    """As the service account, verify local runtime/access and produce registration.json."""
    if not runtime_only and not endpoint_id:
        raise ValueError("Supply --endpoint-id UUID, or use --runtime-only")
    if runtime_only and endpoint_id:
        raise ValueError("Use either --runtime-only or --endpoint-id")
    api.verify_site(state, endpoint_id)
    click.echo("Local checks passed.")
    if endpoint_id:
        click.echo(f"Send {state.resolve() / 'registration.json'} to the coordinator.")
        click.echo("Remote worker verification is still required before this site is ready.")


@site.command("update")
@click.argument("release", required=False)
@click.option(
    "--state",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="The state directory `join` or `site setup` made.",
)
@click.option(
    "--python",
    "python",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Instead of --state: the Python of an environment set up by hand.",
)
@click.option(
    "--wheel",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Install this release wheel instead of downloading one.",
)
@click.option("--extra", "extras", multiple=True, help="Another package extra to install.")
@click.option(
    "--core",
    is_flag=True,
    help="Allow changing the versions of installed packages. Only when your coordinator "
    "asks: it is a coordinated upgrade, and the endpoint restarts afterwards.",
)
@click.option("--dry-run", is_flag=True, help="Show what would change, and change nothing.")
@errors
def update(release, state, python, wheel, extras, core, dry_run):
    """Update this site's runtime to RELEASE (default: the newest), in place.

    New experiments and new site code arrive this way: no new endpoint, account or
    environment. A release that only adds packages installs at any time and needs no
    restart. One that changes an installed package is refused without --core.

    Run it as the account that ran setup. Do not run it during a run.
    """
    # Nothing below may import another appfl_bio_suite module: pip replaces this
    # package's files partway through, and a fresh import would load the new release's
    # code into this process alongside the old.
    result = api.update_site(
        state=state,
        python=python,
        version=release,
        wheel=wheel,
        extras=extras,
        core=core,
        dry_run=dry_run,
        on_plan=lambda plan: click.echo(plan.render() + "\n"),
    )
    plan = result.plan
    if not result.installed:
        if plan.core:
            click.echo(
                "This release changes installed packages, so it installs only with --core, "
                "as part of an upgrade your coordinator coordinates."
            )
        click.echo("--dry-run: nothing was changed.")
        return
    click.echo(f"\nUpdated to {plan.target}; the runtime matches the release's pins.")
    if result.restart:
        click.echo(result.restart)
    else:
        click.echo(
            "No restart needed: no installed package changed version, so the running "
            "endpoint is unaffected. The next task can use what was added."
        )
    click.echo(f"Tell your coordinator this site now runs {plan.target}.")


@site.command("check-data")
@click.argument("bundle", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--data-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Where the data actually is, if not the directory the bundle suggests.",
)
@errors
def check_data(bundle, data_dir):
    """Load the staged data exactly as the experiment task will, as this account."""
    spec = api.read_bundle(bundle)
    for line in api.check_data(spec, data_dir):
        click.echo(line)


@click.group()
def experiment():
    """Package onboarding bundles and verify partner registrations."""


@experiment.command("package")
@click.argument("experiment_name")
@click.option("--federation", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--wheel",
    type=click.Path(exists=True, path_type=Path),
    help="Include a matching suite wheel so partners need no repository checkout.",
)
@click.option("--site", "sites", multiple=True, help="Site/client ID; omit to package every site.")
@click.option("--out", required=True, type=click.Path(path_type=Path))
@errors
def package(experiment_name, federation, sites, out, wheel):
    """Generate one distributable ZIP per site using an existing federation.yaml."""
    from appfl_bio_suite.core.config import load_federation
    from appfl_bio_suite.core.partner import generate_bundle

    fed = load_federation(federation)
    entries = fed.experiment(experiment_name).sites
    selected = sites or tuple(entry.client_id for entry in entries)
    for key in selected:
        destination = generate_bundle(fed, experiment_name, key, out)
        if wheel:
            api.attach_wheel(destination, wheel)
        # Archive only the generated manifest's allowlist, never stale/extra local files.
        import json

        manifest = json.loads((destination / "bundle_manifest.json").read_text())
        archive = Path(str(destination) + ".zip")
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name in [*manifest["files"], "bundle_manifest.json"]:
                zipped.write(destination / name, name)
        click.echo(archive)


@experiment.command("register")
@click.argument("receipt", type=click.Path(exists=True, path_type=Path))
@click.option("--bundle", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", required=True, type=click.Path(path_type=Path))
@click.option("--federation", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--updated-federation", required=True, type=click.Path(path_type=Path))
@click.option("--timeout", default=300.0, type=click.FloatRange(min=1))
@click.option(
    "--site-credentials",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    envvar="APPFL_BIO_SUITE_GLOBUS_CREDENTIALS",
    help="Coordinator-only routing manifest. Required for single-user endpoints; the probe "
    "authenticates as the route for the receipt's endpoint.",
)
@errors
def register(receipt, bundle, out, timeout, federation, updated_federation, site_credentials):
    """Check a receipt against its bundle and verify a real remote worker before readiness."""
    import yaml

    spec = api.read_bundle(bundle)
    if updated_federation.exists() or out.exists():
        raise ValueError(
            "Choose new output files; existing registration/config files are preserved"
        )
    if updated_federation.resolve() == out.resolve():
        raise ValueError("Registration and federation outputs must be different files")
    registration = api.Receipt.model_validate_json(receipt.read_text())
    document = api.updated_federation(spec, registration, federation)
    credential = None
    if site_credentials is not None:
        from appfl_bio_suite.core.site_credentials import load_site_credentials

        endpoint_id = str(registration.endpoint_id)
        credential = load_site_credentials(site_credentials, [endpoint_id])[endpoint_id]
    result = api.register_site(spec, receipt, out, timeout, credential)
    updated_federation.parent.mkdir(parents=True, exist_ok=True)
    updated_federation.write_text(yaml.safe_dump(document, sort_keys=False))
    click.echo(f"Ready: {result['client_id']} ({result['endpoint_id']}); saved {out}")
