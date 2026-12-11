"""The browser federation wire schema refuses what it does not understand."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch

from appfl_bio_suite.browserfl import formats, layout
from appfl_bio_suite.browserfl.formats import (
    FormatError,
    FormatUnavailable,
    decode_safetensors,
    encode_safetensors,
    get_codec,
    register_codec,
)
from appfl_bio_suite.browserfl.schema import (
    AppflSettings,
    ErrorInfo,
    MergeResult,
    ModelRef,
    RoundManifest,
    TrainingSettings,
    UpdateMeta,
    dumps,
    json_schemas,
    loads,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "sdk" / "browserfl-js" / "schemas"
NOW = datetime(2026, 12, 7, tzinfo=UTC)
HASH = "9f" * 32


def example_meta(**changes) -> dict:
    """The meta.json example from the design, with a full hash."""
    meta = {
        "schema_version": 1,
        "kind": "browserfl.update",
        "federation_id": "methylation",
        "site_id": "site-a",
        "round": 12,
        "base_version": 11,
        "update_kind": "weights",
        "format": "safetensors",
        "sha256": HASH,
        "bytes": 1024,
        "sample_count": 184,
        "local_steps": 40,
        "train_seconds": 312.4,
        "sdk_version": "0.1.0",
    }
    meta.update(changes)
    return meta


def test_example_meta_parses_and_round_trips():
    meta = loads(UpdateMeta, json.dumps(example_meta()))
    assert meta.base_version == 11 and meta.sample_count == 184
    assert loads(UpdateMeta, dumps(meta)) == meta


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"sha256": "9f2c…e1"}, "sha256"),
        ({"surprise": 1}, "Extra inputs"),
        ({"schema_version": 2}, "schema_version"),
        ({"site_id": "Site A"}, "site_id"),
        ({"update_kind": "gradients"}, "update_kind"),
        ({"train_seconds": float("nan")}, "train_seconds"),
        ({"sample_count": 0}, "sample_count"),
        ({"timings_ms": {"Download": 1.0}}, "timings_ms"),
    ],
)
def test_update_meta_rejects(changes, message):
    with pytest.raises(ValueError, match=message):
        loads(UpdateMeta, json.dumps(example_meta(**changes)))


def test_sample_count_is_optional():
    meta = example_meta()
    del meta["sample_count"]
    assert loads(UpdateMeta, json.dumps(meta)).sample_count is None


@pytest.mark.parametrize("key", ["../escape", "/absolute", "a//b", "a/./b", "a/..", ".", "a b"])
def test_object_keys_cannot_escape_the_federation_root(key):
    with pytest.raises(ValueError):
        ModelRef(key=key, format="safetensors", sha256=HASH, bytes=1)


def manifest(**changes) -> RoundManifest:
    values = dict(
        federation_id="fed",
        round=1,
        base_version=0,
        sites=["site-a", "site-b"],
        model=ModelRef(key=layout.model_key(0), format="safetensors", sha256=HASH, bytes=8),
        training=TrainingSettings(local_epochs=1, batch_size=8, learning_rate=0.1),
        appfl=AppflSettings(min_sites=2),
        output_prefix=layout.output_prefix(1),
        created_at=NOW,
    )
    values.update(changes)
    return RoundManifest(**values)


def test_round_manifest_checks_sites_and_budget():
    assert loads(RoundManifest, dumps(manifest())) == manifest()
    with pytest.raises(ValueError, match="unique"):
        manifest(sites=["site-a", "site-a"])
    with pytest.raises(ValueError, match="min_sites"):
        manifest(appfl=AppflSettings(min_sites=3))
    with pytest.raises(ValueError, match="exactly one"):
        TrainingSettings(local_epochs=1, local_steps=4, batch_size=8, learning_rate=0.1)
    with pytest.raises(ValueError, match="exactly one"):
        TrainingSettings(batch_size=8, learning_rate=0.1)
    with pytest.raises(ValueError, match="end with"):
        manifest(output_prefix="rounds/r000001/output")


def test_merge_result_must_be_consistent():
    base = dict(federation_id="fed", round=1, base_version=0, started_at=NOW, finished_at=NOW)
    with pytest.raises(ValueError, match="needs an error"):
        MergeResult(status="failed", **base)
    with pytest.raises(ValueError, match="new_version"):
        MergeResult(status="merged", new_version=2, aggregator="FedAvgAggregator", **base)
    with pytest.raises(ValueError, match="model output"):
        MergeResult(status="merged", new_version=1, aggregator="FedAvgAggregator", **base)
    failed = MergeResult(
        status="failed", error=ErrorInfo(code="too_few_sites", message="x"), **base
    )
    assert loads(MergeResult, dumps(failed)).error.code == "too_few_sites"


def test_layout_round_trips_manifest_uris():
    assert layout.split_manifest_uri("s3://b/p/fed/rounds/r000012/round.json") == (
        "s3://b/p/fed",
        12,
    )
    assert layout.site_of_update(layout.update_key(3, "site-a"), 3) == "site-a"
    with pytest.raises(ValueError):
        layout.split_manifest_uri("s3://b/fed/rounds/12/round.json")


def test_committed_json_schemas_are_current():
    """The SDK ships these files. Regenerate with: python -m appfl_bio_suite.browserfl
    export-schemas sdk/browserfl-js/schemas"""
    for name, schema in json_schemas().items():
        committed = json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text())
        assert committed == json.loads(json.dumps(schema)), f"{name}.schema.json is stale"


# ------------------------------------------------------------------- safetensors


def test_safetensors_round_trips_every_supported_dtype():
    state = {
        "f32": torch.randn(2, 3),
        "f64": torch.randn(4, dtype=torch.float64),
        "f16": torch.randn(3, dtype=torch.float16),
        "i64": torch.tensor([[1, -2], [3, 4]]),
        "i32": torch.tensor([7], dtype=torch.int32),
        "i16": torch.tensor([-3], dtype=torch.int16),
        "i8": torch.tensor([-1, 1], dtype=torch.int8),
        "u8": torch.tensor([255], dtype=torch.uint8),
        "flag": torch.tensor([True, False]),
        "scalar": torch.tensor(2.5),
        "empty": torch.zeros(0, 3),
    }
    data = encode_safetensors(state, {"version": "3"})
    assert data == encode_safetensors(state, {"version": "3"})
    decoded, metadata = decode_safetensors(data)
    assert metadata == {"version": "3"} and list(decoded) == list(state)
    for name, tensor in state.items():
        assert decoded[name].dtype == tensor.dtype and torch.equal(decoded[name], tensor)
    header_length = int.from_bytes(data[:8], "little")
    assert header_length % 8 == 0


def _file(header: dict, body: bytes = b"") -> bytes:
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw + body


@pytest.mark.parametrize(
    "data, message",
    [
        (b"\x01", "shorter"),
        ((10**9).to_bytes(8, "little") + b"{}", "out of range"),
        ((4).to_bytes(8, "little") + b"nope", "not JSON"),
        (_file([]), "JSON object"),
        (_file({"a": {"dtype": "Q8", "shape": [1], "data_offsets": [0, 1]}}, b"x"), "dtype"),
        (
            _file({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"x" * 4),
            "disagree",
        ),
        (_file({"a": {"dtype": "U8", "shape": [True], "data_offsets": [0, 1]}}, b"x"), "shape"),
        (_file({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 2]}}, b"x"), "offsets"),
        (
            _file(
                {
                    "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
                    "b": {"dtype": "U8", "shape": [2], "data_offsets": [1, 3]},
                },
                b"xyz",
            ),
            "overlaps",
        ),
        (_file({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}, b"xy"), "trailing"),
        (
            _file({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1], "x": 1}}, b"x"),
            "malformed",
        ),
        (_file({"__metadata__": {"k": 1}}), "metadata"),
    ],
)
def test_safetensors_refuses_malformed_files(data, message):
    with pytest.raises(FormatError, match=message):
        decode_safetensors(data)


def test_bfloat16_and_unknown_formats_are_refused_clearly(monkeypatch):
    with pytest.raises(FormatError, match="bfloat16"):
        encode_safetensors({"a": torch.zeros(1, dtype=torch.bfloat16)})
    with pytest.raises(FormatUnavailable, match="known formats"):
        get_codec("onnx")


def test_a_platform_format_is_added_as_a_codec(monkeypatch):
    monkeypatch.setattr(formats, "_CODECS", dict(formats._CODECS))

    class Raw:
        name = "vendor-patch"

        def decode(self, data):
            return {"w": torch.frombuffer(bytearray(data), dtype=torch.uint8)}

        def encode(self, state, metadata=None):
            return state["w"].numpy().tobytes()

    register_codec(Raw())
    assert get_codec("vendor-patch").decode(b"\x01\x02")["w"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="name"):
        register_codec(type("Nameless", (), {"name": ""})())
