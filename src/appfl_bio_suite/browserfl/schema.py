"""Wire schema shared by the platform's FL API, the JS SDK, the daemon and the APPFL merge job.

Version 1 is the design in ``docs/coordinator/browserfl/``. Every document carries
``schema_version`` and ``kind``, and unknown fields are refused, so a reader never
half-understands a file written by a newer component. A change to any field is a new
schema version.

Documents and who writes them:

========================  ======================  ==========================================
Document                  Written by              Read by
========================  ======================  ==========================================
``round.json``            daemon                  merge job, Platform FL API
``meta.json``             site (JS SDK)           merge job, daemon
``result.json``           merge job (last file)   daemon
``configuration``         Platform FL API         site (``getConfiguration``)
``status``                Platform FL API         site (``getStatus``)
``link``/``upload-links`` Platform FL API         site (signed object-store links)
========================  ======================  ==========================================

Object keys inside documents are relative to the federation root, never absolute URIs, so
a federation's folder can be copied between buckets without rewriting its records.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = 1

Identifier = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]
"""Federation and site ids: lowercase letters, digits and dashes, as in S3 keys and URLs."""

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def check_key(key: str) -> str:
    """Refuse keys that could escape the federation root or name a folder."""
    parts = key.split("/")
    if key.startswith("/") or any(part in ("", ".", "..") for part in parts[:-1]):
        raise ValueError(f"object key {key!r} must be relative, without empty, . or .. parts")
    if parts[-1] in (".", ".."):
        raise ValueError(f"object key {key!r} must not end in . or ..")
    return key


ObjectKey = Annotated[
    str, Field(pattern=r"^[A-Za-z0-9._/-]{1,512}$", max_length=512), AfterValidator(check_key)
]
"""A key relative to the federation root. No leading slash and no ``.`` or ``..`` parts."""

FormatName = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9.-]{0,31}$")]
UpdateKind = Literal["weights", "delta"]
NonNegativeFinite = Annotated[float, Field(ge=0, allow_inf_nan=False)]
TimingMap = Annotated[
    dict[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")], NonNegativeFinite],
    Field(max_length=32),
]


class _Document(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = SCHEMA_VERSION


def utc_now() -> datetime:
    return datetime.now(UTC)


class ModelRef(BaseModel):
    """A model file in the object store: what it is, and how to check it arrived intact."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    key: ObjectKey
    format: FormatName
    sha256: Sha256
    bytes: int = Field(ge=1)


class TrainingSettings(BaseModel):
    """What one site does locally in a round. ``pipeline`` is opaque to APPFL and the SDK.

    It is handed unchanged to the site's trainer (the Wasm module on the platform), which is
    the only component that knows the model architecture and its preprocessing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    local_epochs: int | None = Field(default=None, ge=1)
    local_steps: int | None = Field(default=None, ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0, allow_inf_nan=False)
    pipeline: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_budget(self) -> TrainingSettings:
        if (self.local_epochs is None) == (self.local_steps is None):
            raise ValueError("set exactly one of local_epochs and local_steps")
        return self


AGGREGATOR_NAME = r"^[A-Z][A-Za-z0-9]{0,63}$"


class AppflSettings(BaseModel):
    """The ``appfl`` section of ``round.json``: everything the merge job needs to decide.

    ``client_weights_mode`` sits under ``aggregator_kwargs``, where APPFL reads it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    aggregator: Annotated[str, Field(pattern=AGGREGATOR_NAME)] = "FedAvgAggregator"
    aggregator_kwargs: dict[str, Any] = Field(default_factory=dict)
    min_sites: int = Field(default=1, ge=1)
    update_kind: UpdateKind = "weights"
    state_in: ObjectKey | None = None
    max_update_bytes: int = Field(default=512 * 1024 * 1024, ge=1)


class RoundManifest(_Document):
    """``round.json``: one round, fixed when the daemon opens it."""

    kind: Literal["browserfl.round"] = "browserfl.round"
    federation_id: Identifier
    round: int = Field(ge=1)
    base_version: int = Field(ge=0)
    sites: list[Identifier] = Field(min_length=1, max_length=1000)
    model: ModelRef
    training: TrainingSettings
    appfl: AppflSettings
    output_prefix: ObjectKey
    created_at: AwareDatetime
    deadline: AwareDatetime | None = None

    @field_validator("sites")
    @classmethod
    def _unique_sites(cls, sites: list[str]) -> list[str]:
        if len(set(sites)) != len(sites):
            raise ValueError("sites must be unique")
        return sites

    @field_validator("output_prefix")
    @classmethod
    def _prefix_is_folder(cls, prefix: str) -> str:
        if not prefix.endswith("/"):
            raise ValueError("output_prefix must end with '/'")
        return prefix

    @model_validator(mode="after")
    def _enough_sites(self) -> RoundManifest:
        if self.appfl.min_sites > len(self.sites):
            raise ValueError("appfl.min_sites is larger than the number of selected sites")
        return self


class UpdateMeta(_Document):
    """``meta.json``: written by a site next to its ``update.bin``."""

    kind: Literal["browserfl.update"] = "browserfl.update"
    federation_id: Identifier
    site_id: Identifier
    round: int = Field(ge=1)
    base_version: int = Field(ge=0)
    update_kind: UpdateKind
    format: FormatName
    sha256: Sha256
    bytes: int = Field(ge=1)
    sample_count: int | None = Field(default=None, ge=1)
    local_steps: int = Field(ge=0)
    train_seconds: NonNegativeFinite
    sdk_version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+([-+][0-9A-Za-z.-]+)?$")]
    timings_ms: TimingMap = Field(default_factory=dict)


RejectionCode = Literal[
    "site_not_selected",
    "missing_meta",
    "invalid_meta",
    "wrong_federation",
    "wrong_round",
    "wrong_site",
    "stale_base_version",
    "wrong_update_kind",
    "wrong_format",
    "too_large",
    "sha256_mismatch",
    "size_mismatch",
    "undecodable",
    "tensor_mismatch",
    "nonfinite_values",
]


class AcceptedUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    site_id: Identifier
    sha256: Sha256
    sample_count: int | None = Field(default=None, ge=1)
    weight: float = Field(ge=0, le=1, allow_inf_nan=False)
    update_norm: NonNegativeFinite
    """L2 norm of the site's change against version N, over floating-point tensors."""


class RejectedUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    site_id: str = Field(max_length=200)
    reason: RejectionCode
    detail: str = Field(default="", max_length=2000)


class OutputRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    key: ObjectKey
    format: FormatName
    sha256: Sha256
    bytes: int = Field(ge=1)


class ErrorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    code: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
    message: str = Field(max_length=4000)


class MergeResult(_Document):
    """``result.json``: the merge job's verdict, always the last file it writes."""

    kind: Literal["browserfl.result"] = "browserfl.result"
    federation_id: Identifier | None
    round: int | None = Field(ge=1)
    base_version: int | None = Field(ge=0)
    status: Literal["merged", "failed"]
    new_version: int | None = Field(default=None, ge=1)
    engine: Literal["appfl"] = "appfl"
    versions: dict[str, str] = Field(default_factory=dict)
    aggregator: str | None = None
    weights_mode: Literal["sample_size", "equal"] | None = None
    weights_note: str | None = Field(default=None, max_length=2000)
    min_sites: int | None = Field(default=None, ge=1)
    accepted: list[AcceptedUpdate] = Field(default_factory=list)
    rejected: list[RejectedUpdate] = Field(default_factory=list)
    outputs: dict[Literal["model", "state"], OutputRef] = Field(default_factory=dict)
    timings_ms: TimingMap = Field(default_factory=dict)
    error: ErrorInfo | None = None
    started_at: AwareDatetime
    finished_at: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> MergeResult:
        if self.status == "merged":
            missing = [
                name
                for name in ("federation_id", "round", "base_version", "new_version", "aggregator")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(f"a merged result needs {', '.join(missing)}")
            if self.new_version != self.base_version + 1:
                raise ValueError("new_version must be base_version + 1")
            if "model" not in self.outputs or self.error is not None:
                raise ValueError("a merged result needs a model output and no error")
            if self.min_sites is None or len(self.accepted) < self.min_sites:
                raise ValueError("a merged result needs at least min_sites accepted updates")
        elif self.error is None:
            raise ValueError("a failed result needs an error")
        return self


# --------------------------------------------------------------------------------------
# Platform FL API responses, as the JS SDK receives them.
# --------------------------------------------------------------------------------------

RoundState = Literal["open", "merging", "merged", "failed"]
FederationState = Literal["running", "paused", "finished"]


class SiteConfiguration(_Document):
    """``getConfiguration()``: what this site should do now."""

    kind: Literal["browserfl.configuration"] = "browserfl.configuration"
    federation_id: Identifier
    site_id: Identifier
    federation_state: FederationState
    selected: bool
    round: int | None = Field(default=None, ge=1)
    round_state: RoundState | None = None
    base_version: int | None = Field(default=None, ge=0)
    uploaded: bool = False
    update_kind: UpdateKind | None = None
    model: ModelRef | None = None
    training: TrainingSettings | None = None
    deadline: AwareDatetime | None = None
    max_update_bytes: int | None = Field(default=None, ge=1)


class RoundStatus(_Document):
    """``getStatus()``: where a round stands, from one site's point of view."""

    kind: Literal["browserfl.status"] = "browserfl.status"
    federation_id: Identifier
    site_id: Identifier
    round: int = Field(ge=1)
    round_state: RoundState
    federation_state: FederationState
    uploaded: bool
    uploaded_sites: int = Field(ge=0)
    selected_sites: int = Field(ge=1)
    new_version: int | None = Field(default=None, ge=1)
    next_round: int | None = Field(default=None, ge=1)


class Link(_Document):
    """A short-lived signed object-store link, like an S3 presigned URL."""

    kind: Literal["browserfl.link"] = "browserfl.link"
    url: str = Field(min_length=1, max_length=8192)
    method: Literal["GET", "PUT"]
    expires_at: AwareDatetime
    headers: dict[str, str] = Field(default_factory=dict)


class UploadLinks(_Document):
    """Two upload links scoped to one site and one round: the update, then its metadata."""

    kind: Literal["browserfl.upload-links"] = "browserfl.upload-links"
    update: Link
    meta: Link


class ActionResult(_Document):
    """``invokeCustomAction()``: extras outside the training loop."""

    kind: Literal["browserfl.action"] = "browserfl.action"
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
    ok: bool
    detail: dict[str, Any] = Field(default_factory=dict)


class ApiError(_Document):
    """The body of every non-2xx response from the platform's FL API."""

    kind: Literal["browserfl.error"] = "browserfl.error"
    code: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
    message: str = Field(max_length=4000)
    retryable: bool = False


DOCUMENTS: dict[str, type[_Document]] = {
    "round": RoundManifest,
    "update": UpdateMeta,
    "result": MergeResult,
    "configuration": SiteConfiguration,
    "status": RoundStatus,
    "link": Link,
    "upload-links": UploadLinks,
    "action": ActionResult,
    "error": ApiError,
}


def dumps(document: BaseModel) -> bytes:
    """Canonical JSON: sorted keys, no NaN or infinity, trailing newline."""
    value = document.model_dump(mode="json")
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def loads[T: BaseModel](model: type[T], data: bytes | str) -> T:
    """Parse and validate one document, raising ``ValueError`` with the reason."""
    try:
        return model.model_validate_json(data)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in item['loc']) or '<document>'}: {item['msg']}"
            for item in error.errors()[:5]
        )
        raise ValueError(f"invalid {model.__name__}: {problems}") from None


def json_schemas() -> dict[str, dict]:
    """JSON Schema for every document, keyed by file stem (``round`` -> round.schema.json)."""
    schemas = {}
    for name, model in DOCUMENTS.items():
        schema = model.model_json_schema(mode="serialization")
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"https://appfl.github.io/browserfl/v{SCHEMA_VERSION}/{name}.schema.json"
        schemas[name] = schema
    return schemas


def export_json_schemas(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, schema in json_schemas().items():
        path = directory / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
        written.append(path)
    return written
