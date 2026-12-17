"""A local stand-in for the platform's FL API: the HTTP surface the JS SDK calls.

The platform owns the real API. These routes are the proposal the SDK's ``HttpTransport``
speaks, so the SDK can be built and tested before staging access. Every request carries
``Authorization: Bearer <token>``, standing in for the user's platform session; the token
decides which site the caller is. The browser never talks to APPFL.

Routes (JSON in and out; errors are ``browserfl.error`` documents)::

    GET  /api/fl/v1/federations/{fid}/configuration          -> browserfl.configuration
    POST /api/fl/v1/federations/{fid}/rounds/{r}/model-link  -> browserfl.link (GET)
    POST /api/fl/v1/federations/{fid}/rounds/{r}/upload-links-> browserfl.upload-links (PUT x2)
    POST /api/fl/v1/federations/{fid}/rounds/{r}/complete    -> browserfl.status
    GET  /api/fl/v1/federations/{fid}/rounds/{r}/status      -> browserfl.status
    POST /api/fl/v1/federations/{fid}/actions/{name}         -> browserfl.action

Signed links (``/objects/{key}?method=..&expires=..&max_bytes=..&sig=..``) imitate S3
presigned URLs. The signature is an HMAC over the method, key, expiry and size limit, so
a link opens one object, for one method, until it expires. Upload links are only issued
for the caller's own two files in a round that is open.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import layout
from .daemon import LocalDaemon, UploadRejected
from .schema import ActionResult, ApiError, Link, UploadLinks, check_key, dumps

API_PREFIX = "/api/fl/v1/federations/"
MAX_JSON_BYTES = 64 * 1024
LINK_SECONDS = 300
_ROUTE = re.compile(
    r"^/api/fl/v1/federations/(?P<fid>[a-z0-9-]+)/(?:"
    r"(?P<configuration>configuration)"
    r"|rounds/(?P<round>[0-9]{1,6})/(?P<op>model-link|upload-links|complete|status)"
    r"|actions/(?P<action>[a-z][a-z0-9-]{0,63}))$"
)


class ApiFailure(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.error = ApiError(code=code, message=message, retryable=retryable)


class MockPlatformApi:
    """The API's behaviour, independent of HTTP, so tests can call it directly."""

    def __init__(self, daemon: LocalDaemon, tokens: dict[str, str], *, secret: bytes | None = None):
        self.daemon = daemon
        self.tokens = dict(tokens)
        self.secret = secret or secrets.token_bytes(32)
        self.base_url = ""
        self.reports: dict[str, dict] = {}
        self.left: set[str] = set()
        self.requests: list[dict] = []
        self._lock = threading.Lock()

    # -------------------------------------------------------------- signing

    def _signature(self, method: str, key: str, expires: int, max_bytes: int) -> str:
        message = f"{method}\n{key}\n{expires}\n{max_bytes}".encode()
        return hmac.new(self.secret, message, hashlib.sha256).hexdigest()

    def sign(
        self, method: str, key: str, *, max_bytes: int = 0, seconds: int = LINK_SECONDS
    ) -> Link:
        expires = int(time.time()) + seconds
        signature = self._signature(method, key, expires, max_bytes)
        query = f"method={method}&expires={expires}&max_bytes={max_bytes}&sig={signature}"
        return Link(
            url=f"{self.base_url}/objects/{quote(key)}?{query}",
            method=method,
            expires_at=datetime.fromtimestamp(expires, UTC),
            headers={"Content-Type": "application/octet-stream"} if method == "PUT" else {},
        )

    def verify(self, method: str, key: str, query: dict[str, list[str]]) -> int:
        """Check a signed link and return its byte limit (0 means none)."""
        try:
            signed_method = query["method"][0]
            expires = int(query["expires"][0])
            max_bytes = int(query["max_bytes"][0])
            signature = query["sig"][0]
        except (KeyError, IndexError, ValueError):
            raise ApiFailure(403, "bad_link", "the link is missing its signature") from None
        expected = self._signature(signed_method, key, expires, max_bytes)
        if signed_method != method or not hmac.compare_digest(expected, signature):
            raise ApiFailure(403, "bad_link", "the link's signature does not match")
        if time.time() > expires:
            raise ApiFailure(403, "link_expired", "the link has expired; ask for a new one")
        return max_bytes

    # -------------------------------------------------------------- the API

    def site_for(self, authorization: str | None) -> str:
        if not authorization or not authorization.startswith("Bearer "):
            raise ApiFailure(401, "unauthenticated", "send Authorization: Bearer <token>")
        site = self.tokens.get(authorization[len("Bearer ") :].strip())
        if site is None:
            raise ApiFailure(401, "unauthenticated", "the token is not valid")
        return site

    def handle(self, method: str, path: str, site: str, body: dict[str, Any]) -> bytes:
        match = _ROUTE.match(path)
        if not match:
            raise ApiFailure(404, "not_found", f"no route {path}")
        if match["fid"] != self.daemon.settings.federation_id:
            raise ApiFailure(404, "unknown_federation", f"no federation {match['fid']}")
        if match["configuration"]:
            self._expect(method, "GET")
            return dumps(self.daemon.configuration_for(site))
        if match["action"]:
            self._expect(method, "POST")
            return dumps(self._action(site, match["action"], body))
        number = int(match["round"])
        operation = match["op"]
        try:
            record = self.daemon.round(number)
        except KeyError:
            raise ApiFailure(404, "unknown_round", f"round {number} does not exist") from None
        if operation == "status":
            self._expect(method, "GET")
            return dumps(self.daemon.status_for(site, number))
        self._expect(method, "POST")
        if operation == "model-link":
            return dumps(self.sign("GET", record.manifest.model.key))
        if operation == "upload-links":
            if site not in record.manifest.sites:
                raise ApiFailure(403, "not_selected", f"{site} is not in round {number}")
            if record.state != "open" or self.daemon.state != "running":
                raise ApiFailure(409, "round_closed", f"round {number} is not accepting updates")
            if site in record.uploaded:
                raise ApiFailure(
                    409, "already_uploaded", f"{site} already completed round {number}"
                )
            limit = record.manifest.appfl.max_update_bytes
            return dumps(
                UploadLinks(
                    update=self.sign("PUT", layout.update_key(number, site), max_bytes=limit),
                    meta=self.sign("PUT", layout.meta_key(number, site), max_bytes=MAX_JSON_BYTES),
                )
            )
        try:
            return dumps(self.daemon.mark_uploaded(site, number))
        except UploadRejected as rejected:
            raise ApiFailure(rejected.status, rejected.code, str(rejected)) from None

    def _action(self, site: str, name: str, body: dict[str, Any]) -> ActionResult:
        if name == "ping":
            return ActionResult(name=name, ok=True, detail={"site_id": site})
        if name == "data-readiness":
            report = body.get("report")
            if not isinstance(report, dict) or len(json.dumps(report)) > 16 * 1024:
                raise ApiFailure(400, "invalid_report", "send {'report': {...}} under 16 KiB")
            with self._lock:
                self.reports[site] = report
            return ActionResult(name=name, ok=True, detail={"stored": True})
        if name == "leave":
            with self._lock:
                self.left.add(site)
            return ActionResult(
                name=name, ok=True, detail={"note": "takes effect when the next round opens"}
            )
        raise ApiFailure(404, "unknown_action", f"no action named {name}")

    @staticmethod
    def _expect(method: str, wanted: str) -> None:
        if method != wanted:
            raise ApiFailure(405, "method_not_allowed", f"use {wanted}")


class _Handler(BaseHTTPRequestHandler):
    server_version = "PlatformMock/1"
    api: MockPlatformApi  # set on the subclass made by serve()

    def log_message(self, format, *args):  # noqa: A002 - silence per-request logging
        return

    def _send(self, status: int, body: bytes, content_type="application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _cors(self) -> None:
        # The SDK runs on a platform page, a different origin from the API and the bucket.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, PUT, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")

    def _fail(self, failure: ApiFailure) -> None:
        self._send(failure.status, dumps(failure.error))

    def _body(self, limit: int) -> bytes:
        length = self.headers.get("Content-Length")
        if length is None:
            if self.command == "PUT":
                raise ApiFailure(411, "length_required", "send Content-Length")
            return b""
        try:
            size = int(length)
        except ValueError:
            raise ApiFailure(400, "bad_length", "Content-Length is not a number") from None
        if size < 0 or (limit and size > limit):
            raise ApiFailure(413, "too_large", f"the body is larger than {limit} bytes")
        return self.rfile.read(size)

    def _record(self, status_hint: str) -> None:
        with self.api._lock:
            self.api.requests.append(
                {
                    "t": time.time(),
                    "method": self.command,
                    "path": urlparse(self.path).path,
                    "what": status_hint,
                }
            )

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        self._dispatch()

    def do_POST(self):  # noqa: N802
        self._dispatch()

    def do_PUT(self):  # noqa: N802
        self._dispatch()

    def _dispatch(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path.startswith("/objects/"):
                self._object(unquote(url.path[len("/objects/") :]), parse_qs(url.query))
                return
            if not url.path.startswith(API_PREFIX):
                raise ApiFailure(404, "not_found", f"no route {url.path}")
            site = self.api.site_for(self.headers.get("Authorization"))
            raw = self._body(MAX_JSON_BYTES)
            try:
                body = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                raise ApiFailure(400, "bad_json", "the request body is not JSON") from None
            if not isinstance(body, dict):
                raise ApiFailure(400, "bad_json", "the request body must be a JSON object")
            response = self.api.handle(self.command, url.path, site, body)
            self._record("api")
            self._send(200, response)
        except ApiFailure as failure:
            self._fail(failure)
        except Exception as error:  # noqa: BLE001
            self._fail(ApiFailure(500, "internal_error", f"{type(error).__name__}", True))

    def _object(self, key: str, query: dict[str, list[str]]) -> None:
        try:
            check_key(key)
        except ValueError:
            raise ApiFailure(400, "bad_key", "invalid object key") from None
        if self.command not in ("GET", "PUT"):
            raise ApiFailure(405, "method_not_allowed", "objects support GET and PUT")
        limit = self.api.verify(self.command, key, query)
        store = self.api.daemon.store
        if self.command == "GET":
            try:
                data = store.read(key)
            except KeyError:
                raise ApiFailure(404, "no_such_object", key) from None
            self._record("object_get")
            self._send(200, data, "application/octet-stream")
            return
        data = self._body(limit)
        store.write(key, data)
        self._record("object_put")
        self._send(200, b"{}")


def serve(api: MockPlatformApi, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Start the mock API on a background thread; ``api.base_url`` says where."""
    handler = type("PlatformHandler", (_Handler,), {"api": api})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    api.base_url = f"http://{host}:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, name="platform-mock-api", daemon=True).start()
    return server
