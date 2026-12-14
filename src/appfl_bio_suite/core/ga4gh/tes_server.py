"""A small TES 1.1 server that runs tasks as local processes, for tests and demonstrations.

WHY THIS EXISTS
---------------
This suite's TES path is a client: a partner runs Funnel, TESK or a cloud TES, and the
driver submits to it. Until one of those is in the loop, nothing exercised the path end
to end -- the driver's tests used a stub that returned canned states and never ran a
command, and that is how ``run fine-mapping --driver tes`` came to be unrunnable without
anyone noticing (the TES settings never reached the driver). This server closes the gap.
It speaks the TES 1.1 HTTP API, stages inputs, runs each executor's command, stages the
outputs, and reports states and logs the way a real service does. So the TES path can run
on one machine, in CI, and in front of somebody who wants to see it.

WHAT IT IS NOT
--------------
A sandbox. Executors run as this account, on this machine, with no container: a task's
``image`` is recorded and not used, and its command runs with this interpreter's
environment. Inputs are linked rather than copied, so a task could write through to its
source. Bind it to localhost, which is the default. A site that wants TES in production
runs Funnel or TESK, which pull the image and isolate the task.

HOW A TASK RUNS
---------------
Each task gets ``<workdir>/<task id>/root``, a directory standing in for the container's
filesystem. An input declared at ``/data/bundle`` lands at ``root/data/bundle``, and any
command argument that is, or starts with, a declared container path is rewritten to point
there. Inputs and outputs may only touch the directories the server was started with
(``storage_roots``), which is what Funnel's ``AllowedDirs`` does and what this server
advertises as its ``storage`` in service-info.

ONE EXTENSION, ON PURPOSE
-------------------------
Given a DRS registry, the server resolves ``drs://`` inputs against it and stages the
object's ``file://`` copy. TES leaves ``drs://`` inputs undefined -- the GA4GH federated
learning project logs it as an API gap (gif-project-federated-learning issue #27) -- and
Funnel and TESK resolve none. Showing a TES service that does is cheaper than arguing for
one. Without a registry, a ``drs://`` input fails the task with a message that says so.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from appfl_bio_suite.core.ga4gh.tes import TERMINAL_STATES, TES_VERSION, TesTask

__all__ = ["LocalTesService", "serve"]

API = "/ga4gh/tes/v1"
VIEWS = ("MINIMAL", "BASIC", "FULL")

# How much of an executor's stdout and stderr a FULL view returns. TES allows a server to
# truncate both, and a log of megabytes in every poll is a cost nobody asked for.
_LOG_TAIL_BYTES = 64 * 1024

# How often a running executor checks whether its task was cancelled.
_CANCEL_POLL_SECONDS = 0.2


class _TaskFailed(RuntimeError):
    """The service could not run the task: a SYSTEM_ERROR, not the command's fault."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _tail(path: Path) -> str:
    if not path.is_file():
        return ""
    with open(path, "rb") as handle:
        size = handle.seek(0, os.SEEK_END)
        handle.seek(max(0, size - _LOG_TAIL_BYTES))
        return handle.read().decode("utf-8", "replace")


class LocalTesService:
    """The task store and executor behind :func:`serve`. Usable directly in tests."""

    def __init__(
        self,
        workdir: str | Path,
        storage_roots: list[str | Path] | None = None,
        drs_registry: Any = None,
        executables: dict[str, list[str]] | None = None,
        organization: str = "appfl-bio-suite",
    ):
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.storage_roots = [Path(root).resolve() for root in (storage_roots or [])] or [
            self.workdir
        ]
        self.registry = drs_registry
        # The task names an image this server does not run, so the suite's own command
        # runs with this interpreter. Always, rather than only when it is not on PATH: a
        # different install on PATH would make the result depend on the shell.
        self.executables = {
            "appfl-bio-suite": [sys.executable, "-m", "appfl_bio_suite.cli"],
            **(executables or {}),
        }
        self.organization = organization
        # PYTHONPATH entries are resolved now, against where the server was started:
        # each executor runs in its task's own directory, where a relative entry such as
        # `src` would point at nothing.
        self._cwd = Path.cwd()
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._process: dict[str, subprocess.Popen] = {}
        self._order: list[str] = []

    # -- the API ------------------------------------------------------------

    def service_info(self) -> dict[str, Any]:
        from appfl_bio_suite import __version__

        return {
            "id": "local.appfl-bio-suite.tes",
            "name": "appfl-bio-suite local TES (testing and demonstrations)",
            "type": {"group": "org.ga4gh", "artifact": "tes", "version": TES_VERSION},
            "description": (
                "Runs tasks as processes on this machine, without containers. Not a "
                "sandbox: use Funnel or TESK in production."
            ),
            "organization": {"name": self.organization, "url": ""},
            "version": __version__,
            "environment": "test",
            "storage": [root.as_uri() for root in self.storage_roots],
            "tesResources_backend_parameters": [],
        }

    def create(self, body: dict[str, Any]) -> str:
        """Accept a task and start it. Raises ValueError on a malformed document."""
        task = TesTask.model_validate(body)
        if not task.executors:
            raise ValueError("a task needs at least one executor")
        task_id = uuid.uuid4().hex[:16]
        record = task.request_body()
        record.update(id=task_id, state="QUEUED", creation_time=_now(), logs=[])
        with self._lock:
            self._records[task_id] = record
            self._cancel[task_id] = threading.Event()
            self._order.append(task_id)
        threading.Thread(target=self._run, args=(task_id,), daemon=True).start()
        return task_id

    def get(self, task_id: str, view: str = "MINIMAL") -> dict[str, Any]:
        """One task, in the view asked for. KeyError when unknown, ValueError on a bad view."""
        view = (view or "MINIMAL").upper()
        if view not in VIEWS:
            raise ValueError(f"view must be one of {', '.join(VIEWS)}, not '{view}'")
        with self._lock:
            record = json.loads(json.dumps(self._records[task_id]))
        return self._project(record, view)

    def list(self, query: dict[str, list[str]]) -> dict[str, Any]:
        """``GET /tasks`` with the TES 1.1 filters: name prefix, state, tags, paging."""
        view = (query.get("view") or ["MINIMAL"])[0].upper()
        if view not in VIEWS:
            raise ValueError(f"view must be one of {', '.join(VIEWS)}, not '{view}'")
        prefix = (query.get("name_prefix") or [""])[0]
        state = (query.get("state") or [""])[0]
        keys = query.get("tag_key") or []
        values = query.get("tag_value") or []
        try:
            size = int((query.get("page_size") or ["256"])[0])
            start = int((query.get("page_token") or ["0"])[0] or 0)
        except ValueError as exc:
            raise ValueError("page_size and page_token must be integers") from exc

        with self._lock:
            records = [json.loads(json.dumps(self._records[i])) for i in reversed(self._order)]

        def keep(record: dict[str, Any]) -> bool:
            if prefix and not str(record.get("name") or "").startswith(prefix):
                return False
            if state and record.get("state") != state:
                return False
            tags = record.get("tags") or {}
            for index, key in enumerate(keys):
                # A key with no value at its position only has to be present.
                wanted = values[index] if index < len(values) else ""
                if key not in tags or (wanted and tags[key] != wanted):
                    return False
            return True

        matched = [record for record in records if keep(record)]
        page = matched[start : start + max(1, size)]
        out: dict[str, Any] = {"tasks": [self._project(record, view) for record in page]}
        if start + len(page) < len(matched):
            out["next_page_token"] = str(start + len(page))
        return out

    def cancel(self, task_id: str) -> None:
        """Cancel a task. A finished task is left as it is. KeyError when unknown."""
        with self._lock:
            record = self._records[task_id]
            if record["state"] in TERMINAL_STATES:
                return
            self._cancel[task_id].set()
            record["state"] = "CANCELING"
            process = self._process.get(task_id)
        if process is not None and process.poll() is None:
            process.terminate()

    # -- views ----------------------------------------------------------------

    @staticmethod
    def _project(record: dict[str, Any], view: str) -> dict[str, Any]:
        if view == "MINIMAL":
            return {"id": record["id"], "state": record["state"]}
        if view == "BASIC":
            # Exactly what TES 1.1 says BASIC leaves out.
            for entry in record.get("inputs", []) or []:
                entry.pop("content", None)
            for attempt in record.get("logs", []) or []:
                attempt.pop("system_logs", None)
                for executor in attempt.get("logs", []) or []:
                    executor.pop("stdout", None)
                    executor.pop("stderr", None)
        return record

    # -- running a task -------------------------------------------------------

    def _set(self, task_id: str, **fields: Any) -> None:
        with self._lock:
            record = self._records[task_id]
            # A cancel that arrived while the task was staging is final.
            if record["state"] in ("CANCELING", "CANCELED") and fields.get("state") not in (
                None,
                "CANCELED",
            ):
                fields.pop("state")
            record.update(fields)

    def _run(self, task_id: str) -> None:
        with self._lock:
            task = TesTask.model_validate(self._records[task_id])
        cancelled = self._cancel[task_id]
        workspace = self.workdir / task_id
        root = workspace / "root"
        attempt: dict[str, Any] = {
            "start_time": _now(),
            "logs": [],
            "outputs": [],
            "system_logs": [],
            "metadata": {
                "backend": "local-process",
                "workspace": str(workspace),
                "image_not_used": ",".join(e.image for e in task.executors),
            },
        }
        self._set(task_id, state="INITIALIZING", logs=[attempt])
        final = "COMPLETE"
        try:
            mapping = self._stage_inputs(task, root)
            for entry in task.outputs:
                if "*" in entry.path:
                    raise _TaskFailed(f"output {entry.path}: wildcard outputs are not supported")
                target = root / entry.path.lstrip("/")
                if entry.type == "DIRECTORY":
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                mapping.append((entry.path.rstrip("/"), target))
            for volume in task.volumes:
                target = root / volume.lstrip("/")
                target.mkdir(parents=True, exist_ok=True)
                mapping.append((volume.rstrip("/"), target))
            # Longest first, so /out/logs is rewritten before /out.
            mapping.sort(key=lambda pair: len(pair[0]), reverse=True)

            if not cancelled.is_set():
                self._set(task_id, state="RUNNING")
            for index, executor in enumerate(task.executors):
                if cancelled.is_set():
                    break
                code = self._run_executor(task_id, index, executor, root, mapping, attempt)
                if cancelled.is_set():
                    break
                if code != 0 and not executor.ignore_error:
                    final = "EXECUTOR_ERROR"
                    break
            if cancelled.is_set():
                final = "CANCELED"
            elif final == "COMPLETE":
                self._stage_outputs(task, root, attempt)
        except _TaskFailed as exc:
            attempt["system_logs"].append(str(exc))
            final = "SYSTEM_ERROR"
        except Exception as exc:  # noqa: BLE001 - the service, not the task, failed
            attempt["system_logs"].append(f"{type(exc).__name__}: {exc}")
            final = "SYSTEM_ERROR"
        attempt["end_time"] = _now()
        with self._lock:
            self._process.pop(task_id, None)
        self._set(task_id, state=final, logs=[attempt])

    def _check_allowed(self, path: Path, url: str) -> None:
        if not any(path == root or root in path.parents for root in self.storage_roots):
            allowed = ", ".join(str(root) for root in self.storage_roots)
            raise _TaskFailed(
                f"{url} is outside this server's storage ({allowed}). Start it with "
                f"--allow-dir for that directory."
            )

    def _resolve_input(self, url: str) -> Path:
        parsed = urlparse(url)
        if parsed.scheme in ("", "file"):
            path = Path(parsed.path if parsed.scheme else url).resolve()
            self._check_allowed(path, url)
            return path
        if parsed.scheme == "drs":
            if self.registry is None:
                raise _TaskFailed(
                    f"{url}: TES does not define how a drs:// input is staged, and this "
                    "server was started without a DRS registry to resolve it against. "
                    "Give the site a file:// `tes_bundle_url`, or start the server with "
                    "--drs-registry."
                )
            local = self.registry.resolve(url).local_path()
            if local is None:
                raise _TaskFailed(f"{url} has no file:// access method this server can read")
            local = local.resolve()
            self._check_allowed(local, url)
            return local
        raise _TaskFailed(f"{url}: this server stages file:// and drs:// inputs only")

    def _stage_inputs(self, task: TesTask, root: Path) -> list[tuple[str, Path]]:
        mapping: list[tuple[str, Path]] = []
        for entry in task.inputs:
            target = root / entry.path.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            if entry.content is not None:
                target.write_text(entry.content, encoding="utf-8")
            elif entry.url:
                source = self._resolve_input(entry.url)
                if entry.type == "DIRECTORY":
                    if not source.is_dir():
                        raise _TaskFailed(f"input {entry.url} is not a directory")
                    # Linked, not copied: a bundle is gigabytes at chromosome scale.
                    target.symlink_to(source, target_is_directory=True)
                else:
                    if not source.is_file():
                        raise _TaskFailed(f"input {entry.url} is not a file")
                    shutil.copyfile(source, target)
            else:
                raise _TaskFailed(f"input {entry.path} has neither a url nor content")
            mapping.append((entry.path.rstrip("/"), target))
        return mapping

    @staticmethod
    def _map(value: str, mapping: list[tuple[str, Path]]) -> str:
        for container_path, host_path in mapping:
            if value == container_path:
                return str(host_path)
            if value.startswith(container_path + "/"):
                return str(host_path) + value[len(container_path) :]
        return value

    def _environment(self, extra: dict[str, str]) -> dict[str, str]:
        env = dict(os.environ)
        env.update(extra)
        if env.get("PYTHONPATH"):
            entries = env["PYTHONPATH"].split(os.pathsep)
            env["PYTHONPATH"] = os.pathsep.join(
                str((self._cwd / entry).resolve()) if entry and not os.path.isabs(entry) else entry
                for entry in entries
            )
        return env

    def _host_path(self, value: str | None, root: Path, mapping) -> Path | None:
        if not value:
            return None
        mapped = self._map(value, mapping)
        return Path(mapped) if mapped != value else root / value.lstrip("/")

    def _run_executor(self, task_id, index, executor, root, mapping, attempt) -> int:
        command = [self._map(arg, mapping) for arg in executor.command]
        program = self.executables.get(command[0]) if command else None
        if program:
            command = [*program, *command[1:]]
        workdir = self._host_path(executor.workdir, root, mapping) or root
        workdir.mkdir(parents=True, exist_ok=True)
        workspace = root.parent
        stdout = self._host_path(executor.stdout, root, mapping) or (
            workspace / f"executor-{index}.stdout"
        )
        stderr = self._host_path(executor.stderr, root, mapping) or (
            workspace / f"executor-{index}.stderr"
        )
        stdin = self._host_path(executor.stdin, root, mapping)
        stdout.parent.mkdir(parents=True, exist_ok=True)
        stderr.parent.mkdir(parents=True, exist_ok=True)

        log: dict[str, Any] = {"start_time": _now()}
        attempt["logs"].append(log)
        with (
            open(stdout, "wb") as out,
            open(stderr, "wb") as err,
            open(stdin, "rb") if stdin else open(os.devnull, "rb") as source,
        ):
            try:
                process = subprocess.Popen(
                    command,
                    cwd=workdir,
                    env=self._environment(executor.env),
                    stdin=source,
                    stdout=out,
                    stderr=err,
                )
            except OSError as exc:
                raise _TaskFailed(f"could not start {command[0]!r}: {exc}") from exc
            with self._lock:
                self._process[task_id] = process
            cancelled = self._cancel[task_id]
            while process.poll() is None:
                if cancelled.wait(_CANCEL_POLL_SECONDS):
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        log.update(
            end_time=_now(),
            exit_code=process.returncode,
            stdout=_tail(stdout),
            stderr=_tail(stderr),
        )
        return process.returncode

    def _stage_outputs(self, task: TesTask, root: Path, attempt: dict[str, Any]) -> None:
        for entry in task.outputs:
            source = root / entry.path.lstrip("/")
            parsed = urlparse(entry.url)
            if parsed.scheme not in ("", "file"):
                raise _TaskFailed(f"output {entry.url}: this server writes file:// outputs only")
            target = Path(parsed.path if parsed.scheme else entry.url).resolve()
            self._check_allowed(target, entry.url)
            if entry.type == "DIRECTORY":
                if not source.is_dir():
                    raise _TaskFailed(f"output {entry.path} is not a directory")
                files = sorted(path for path in source.rglob("*") if path.is_file())
                pairs = [(path, target / path.relative_to(source)) for path in files]
            else:
                if not source.is_file():
                    raise _TaskFailed(f"output {entry.path} was not written")
                pairs = [(source, target)]
            for origin, destination in pairs:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origin, destination)
                attempt["outputs"].append(
                    {
                        "url": destination.as_uri(),
                        "path": "/" + str(origin.relative_to(root)),
                        "size_bytes": str(destination.stat().st_size),
                    }
                )


def serve(
    service: LocalTesService,
    host: str = "127.0.0.1",
    port: int = 8000,
    token: str | None = None,
) -> ThreadingHTTPServer:
    """Return a threading HTTP server for ``service``. The caller starts it.

    Returned rather than started, like the DRS server, so that a test can bind port 0
    and read the real port back. With ``token`` set every route, service-info included,
    requires ``Authorization: Bearer <token>``.
    """

    class Handler(BaseHTTPRequestHandler):
        server_version = "appfl-bio-suite-tes"

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, message: str) -> None:
            self._send(code, {"status_code": code, "msg": message})

        def _authorized(self) -> bool:
            if token is None or self.headers.get("Authorization") == f"Bearer {token}":
                return True
            self._error(401, "this service requires a bearer token")
            return False

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's interface
            if not self._authorized():
                return
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            query = parse_qs(parsed.query)
            try:
                if path == f"{API}/service-info":
                    self._send(200, service.service_info())
                elif path == f"{API}/tasks":
                    self._send(200, service.list(query))
                elif path.startswith(f"{API}/tasks/"):
                    task_id = path[len(f"{API}/tasks/") :]
                    view = (query.get("view") or ["MINIMAL"])[0]
                    self._send(200, service.get(task_id, view))
                else:
                    self._error(404, f"no route {path}")
            except KeyError:
                self._error(404, f"no task {path.rsplit('/', 1)[-1]}")
            except ValueError as exc:
                self._error(400, str(exc))

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's interface
            if not self._authorized():
                return
            path = urlparse(self.path).path.rstrip("/")
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            try:
                if path == f"{API}/tasks":
                    payload = json.loads(body or b"{}")
                    if not isinstance(payload, dict):
                        raise ValueError("a task is a JSON object")
                    self._send(200, {"id": service.create(payload)})
                elif path.startswith(f"{API}/tasks/") and path.endswith(":cancel"):
                    service.cancel(path[len(f"{API}/tasks/") : -len(":cancel")])
                    self._send(200, {})
                else:
                    self._error(404, f"no route {path}")
            except KeyError:
                self._error(404, f"no task in {path}")
            except ValueError as exc:
                # pydantic's ValidationError and a body that is not JSON both land here.
                self._error(400, str(exc))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), Handler)
