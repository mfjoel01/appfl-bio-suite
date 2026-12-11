"""Browser federation tools: ``python -m appfl_bio_suite.browserfl <command>``.

hello-world     run milestone 0 end to end on this machine and write a timing report
serve-mock      run the daemon and mock platform FL API for external site clients (JS SDK)
export-schemas  write the wire schema as JSON Schema files

The merge job has its own entry point: ``python -m appfl_bio_suite.browserfl.merge``.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
from pathlib import Path


def _hello(args) -> int:
    from .hello import run_hello_world

    kwargs = json.loads(args.aggregator_kwargs) if args.aggregator_kwargs else None
    report = run_hello_world(
        args.out,
        config=args.config,
        rounds=args.rounds,
        aggregator=args.aggregator,
        aggregator_kwargs=kwargs,
        merge_runner="inline" if args.inline else "subprocess",
        parity=args.parity,
    )
    print((args.out / "report" / "REPORT.md").read_text())
    ok = report["federation_state"] == "finished" and not report["site_errors"]
    if args.parity:
        ok = ok and report["parity"]["identical"]
    return 0 if ok else 1


def _serve(args) -> int:
    from ..experiments.methylation.pipeline import load_config
    from . import layout
    from .api import MockPlatformApi, serve
    from .daemon import DaemonSettings, LocalDaemon
    from .formats import get_codec
    from .hello import FEDERATION_ID
    from .methylation import MethylationFederation, site_ids
    from .schema import AppflSettings
    from .storage import LocalStore

    if args.out.exists():
        print(f"output directory already exists: {args.out}", file=sys.stderr)
        return 2
    run_config = load_config(args.config)
    federation = MethylationFederation.build(run_config)
    args.out.mkdir(parents=True)
    for site, shard in federation.shards.items():
        (args.out / "sites" / site).mkdir(parents=True)
        shard.save(args.out / "sites" / site / "shard.safetensors")
    store = LocalStore(args.out / "bucket" / FEDERATION_ID)
    daemon = LocalDaemon(
        store,
        DaemonSettings(
            federation_id=FEDERATION_ID,
            sites=site_ids(),
            rounds=args.rounds or run_config.rounds,
            appfl=AppflSettings(
                aggregator_kwargs={"client_weights_mode": "sample_size"}, min_sites=args.min_sites
            ),
            round_seconds=args.round_seconds,
            merge_runner="inline" if args.inline else "subprocess",
        ),
        federation.training,
    )
    daemon.initialize(get_codec("safetensors").encode(federation.initial_state))
    tokens = {secrets.token_urlsafe(24): site for site in site_ids()}
    api = MockPlatformApi(daemon, tokens)
    server = serve(api, host=args.host, port=args.port)
    print(
        json.dumps(
            {
                "base_url": api.base_url,
                "federation_id": FEDERATION_ID,
                "tokens": {site: token for token, site in tokens.items()},
                "shards": {
                    s: str(args.out / "sites" / s / "shard.safetensors") for s in site_ids()
                },
                "bucket": str(store.root),
            }
        ),
        flush=True,
    )
    stop = threading.Event()
    try:
        daemon.run(stop, args.tick)
        # Sites are still polling for the last round's status; the real API stays up.
        stop.wait(args.linger)
    except KeyboardInterrupt:
        stop.set()
    finally:
        server.shutdown()
    snapshot = daemon.snapshot()
    (args.out / "federation-state.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    print(
        json.dumps(
            {
                "state": snapshot["state"],
                "version": snapshot["current_version"],
                "model": layout.model_key(snapshot["current_version"]),
            }
        ),
        flush=True,
    )
    return 0 if snapshot["state"] == "finished" else 1


def _schemas(args) -> int:
    from .schema import export_json_schemas

    for path in export_json_schemas(args.directory):
        print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m appfl_bio_suite.browserfl",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    hello = commands.add_parser("hello-world", help="run milestone 0 on this machine")
    hello.add_argument("--out", type=Path, required=True)
    hello.add_argument("--config", default="ci-tiny", help="methylation scenario or YAML path")
    hello.add_argument("--rounds", type=int)
    hello.add_argument("--aggregator", default="FedAvgAggregator")
    hello.add_argument("--aggregator-kwargs", help="JSON, e.g. FedAdam's server_* settings")
    hello.add_argument("--inline", action="store_true", help="run the merge job in-process")
    hello.add_argument(
        "--parity",
        action="store_true",
        help="also run the in-process experiment and compare models",
    )
    hello.set_defaults(func=_hello)

    serve = commands.add_parser("serve-mock", help="daemon + mock API for external sites")
    serve.add_argument("--out", type=Path, required=True)
    serve.add_argument("--config", default="ci-tiny")
    serve.add_argument("--rounds", type=int)
    serve.add_argument("--min-sites", type=int, default=4)
    serve.add_argument("--round-seconds", type=float)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--tick", type=float, default=0.5)
    serve.add_argument("--inline", action="store_true")
    serve.add_argument(
        "--linger",
        type=float,
        default=30.0,
        help="keep serving this many seconds after the federation stops, so sites see it",
    )
    serve.set_defaults(func=_serve)

    schemas = commands.add_parser("export-schemas", help="write JSON Schema files")
    schemas.add_argument("directory", type=Path)
    schemas.set_defaults(func=_schemas)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
