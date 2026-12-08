"""A Python site client with the same five calls as the JS SDK.

It is the reference the SDK is checked against, and it drives simulated sites in the
hello world. Calls and their APPFL counterparts:

==========================  =======================  ======================================
Call                        APPFL equivalent          What it does
==========================  =======================  ======================================
``get_configuration``       ``GetConfiguration``      round, base version, training settings
``get_global_model``        ``GetGlobalModel``        signed link, download, sha256 check
``update_global_model``     ``UpdateGlobalModel``     upload links, PUT update and meta,
                                                      then mark the site complete
``get_status``              client-driven polling     where the round stands
``invoke_custom_action``    ``InvokeCustomAction``    extras such as a data readiness report
==========================  =======================  ======================================

Only the standard library is used for HTTP, so the client has no install of its own.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .schema import (
    ActionResult,
    ApiError,
    Link,
    RoundStatus,
    SiteConfiguration,
    UpdateMeta,
    UploadLinks,
    dumps,
    loads,
)
from .storage import sha256_hex

SDK_VERSION = "0.1.0"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class Planet9Error(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.retryable = retryable


@dataclass
class Planet9Client:
    base_url: str
    federation_id: str
    token: str
    timeout: float = 60.0
    retries: int = 3
    backoff: float = 0.25
    timings_ms: dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ HTTP

    def _request(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        delay = self.backoff
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                payload = error.read()
                try:
                    problem = loads(ApiError, payload)
                    failure = Planet9Error(
                        error.code, problem.code, problem.message, problem.retryable
                    )
                except ValueError:
                    failure = Planet9Error(
                        error.code, "http_error", payload[:200].decode(errors="replace")
                    )
                if (error.code in RETRY_STATUSES or failure.retryable) and attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise failure from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise Planet9Error(0, "network_error", str(error), True) from None
        raise AssertionError("unreachable")

    def _api(self, method: str, path: str, body: dict[str, Any] | None = None) -> bytes:
        url = f"{self.base_url}/api/fl/v1/federations/{self.federation_id}/{path}"
        headers = {"Authorization": f"Bearer {self.token}"}
        data = None
        if method == "POST":
            data = json.dumps(body or {}).encode()
            headers["Content-Type"] = "application/json"
        return self._request(method, url, data, headers)

    # ------------------------------------------------------------- the five calls

    def get_configuration(self) -> SiteConfiguration:
        return loads(SiteConfiguration, self._api("GET", "configuration"))

    def get_global_model(self, configuration: SiteConfiguration) -> bytes:
        """Download the round's version N and check it against the configuration."""
        if configuration.round is None or configuration.model is None:
            raise ValueError("this site has no model to download right now")
        link = loads(Link, self._api("POST", f"rounds/{configuration.round}/model-link"))
        data = self._request("GET", link.url, headers=link.headers)
        if len(data) != configuration.model.bytes or sha256_hex(data) != configuration.model.sha256:
            raise Planet9Error(
                0, "model_mismatch", "downloaded model failed its sha256 check", True
            )
        return data

    def update_global_model(
        self,
        configuration: SiteConfiguration,
        update: bytes,
        *,
        sample_count: int | None,
        local_steps: int,
        train_seconds: float,
        timings_ms: dict[str, float] | None = None,
    ) -> RoundStatus:
        """Upload the update and its meta.json through signed links, then mark complete."""
        number = configuration.round
        meta = UpdateMeta(
            federation_id=configuration.federation_id,
            site_id=configuration.site_id,
            round=number,
            base_version=configuration.base_version,
            update_kind=configuration.update_kind,
            format=configuration.model.format,
            sha256=sha256_hex(update),
            bytes=len(update),
            sample_count=sample_count,
            local_steps=local_steps,
            train_seconds=train_seconds,
            sdk_version=SDK_VERSION,
            timings_ms=timings_ms or {},
        )
        links = loads(UploadLinks, self._api("POST", f"rounds/{number}/upload-links"))
        self._request("PUT", links.update.url, update, links.update.headers)
        self._request("PUT", links.meta.url, dumps(meta), links.meta.headers)
        return loads(RoundStatus, self._api("POST", f"rounds/{number}/complete"))

    def get_status(self, number: int) -> RoundStatus:
        return loads(RoundStatus, self._api("GET", f"rounds/{number}/status"))

    def invoke_custom_action(self, name: str, body: dict[str, Any] | None = None) -> ActionResult:
        return loads(ActionResult, self._api("POST", f"actions/{name}", body or {}))

    def wait_for_round(
        self, number: int, *, poll_seconds: float = 1.0, timeout: float = 3600.0
    ) -> RoundStatus:
        """Poll until the round is merged or failed, or the federation stops."""
        deadline = time.monotonic() + timeout
        while True:
            status = self.get_status(number)
            if status.round_state in ("merged", "failed") or status.federation_state != "running":
                return status
            if time.monotonic() > deadline:
                raise Planet9Error(0, "timeout", f"round {number} did not finish in {timeout}s")
            time.sleep(poll_seconds)


@dataclass
class SiteRun:
    """What one simulated site did, round by round."""

    site_id: str
    rounds: list[dict] = field(default_factory=list)


Trainer = Callable[[bytes, SiteConfiguration], tuple[bytes, int | None, int, dict[str, float]]]
"""(version N bytes, configuration) -> (update bytes, sample_count, local_steps, timings_ms)."""


def run_site(
    client: Planet9Client,
    trainer: Trainer,
    *,
    poll_seconds: float = 0.5,
    round_timeout: float = 3600.0,
) -> SiteRun:
    """Take part in every round this site is selected for, until the federation stops."""
    configuration = client.get_configuration()
    run = SiteRun(configuration.site_id)
    while configuration.federation_state == "running":
        number = configuration.round
        if (
            number is None
            or not configuration.selected
            or configuration.round_state != "open"
            or configuration.uploaded
        ):
            if number is not None:
                client.wait_for_round(number, poll_seconds=poll_seconds, timeout=round_timeout)
            else:
                time.sleep(poll_seconds)
            configuration = client.get_configuration()
            continue
        timings: dict[str, float] = {}
        start = time.perf_counter()
        model = client.get_global_model(configuration)
        timings["download"] = _ms(start)
        update, sample_count, local_steps, trainer_timings = trainer(model, configuration)
        timings.update(trainer_timings)
        start = time.perf_counter()
        client.update_global_model(
            configuration,
            update,
            sample_count=sample_count,
            local_steps=local_steps,
            train_seconds=trainer_timings.get("train", 0.0) / 1e3,
            timings_ms={k: v for k, v in timings.items()},
        )
        timings["upload"] = _ms(start)
        start = time.perf_counter()
        status = client.wait_for_round(number, poll_seconds=poll_seconds, timeout=round_timeout)
        timings["wait_for_merge"] = _ms(start)
        run.rounds.append(
            {
                "round": number,
                "base_version": configuration.base_version,
                "round_state": status.round_state,
                "new_version": status.new_version,
                "bytes_down": len(model),
                "bytes_up": len(update),
                "timings_ms": timings,
            }
        )
        if status.round_state == "failed":
            break
        configuration = client.get_configuration()
    return run


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1e3, 3)
