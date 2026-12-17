"""The step 1 merge job: what it accepts, what it refuses, and what it writes last."""

import copy
import io
import json

import pytest
import torch
from omegaconf import OmegaConf

from appfl_bio_suite.browserfl import layout
from appfl_bio_suite.browserfl.formats import get_codec
from appfl_bio_suite.browserfl.merge import main, run_merge
from appfl_bio_suite.browserfl.schema import (
    AppflSettings,
    MergeResult,
    ModelRef,
    RoundManifest,
    TrainingSettings,
    UpdateMeta,
    dumps,
    loads,
    utc_now,
)
from appfl_bio_suite.browserfl.storage import LocalStore, S3Store, sha256_hex

CODEC = get_codec("safetensors")
FED = "fed"
ADAM = {
    "server_learning_rate": 0.1,
    "server_adapt_param": 0.001,
    "server_momentum_param_1": 0.9,
    "server_momentum_param_2": 0.99,
}


class RecordingStore(LocalStore):
    def __init__(self, root):
        super().__init__(root)
        self.writes: list[str] = []

    def write(self, key, data):
        self.writes.append(key)
        super().write(key, data)


def base_state(value: float = 0.0) -> dict:
    return {"w": torch.full((2, 3), value), "b": torch.full((3,), value)}


def site_state(value: float) -> dict:
    return {"w": torch.full((2, 3), value), "b": torch.full((3,), -value)}


def open_round(store, number, base, sites, appfl: AppflSettings, base_version=None):
    version = number - 1 if base_version is None else base_version
    data = CODEC.encode(base)
    store.write(layout.model_key(version), data)
    manifest = RoundManifest(
        federation_id=FED,
        round=number,
        base_version=version,
        sites=sites,
        model=ModelRef(
            key=layout.model_key(version),
            format="safetensors",
            sha256=sha256_hex(data),
            bytes=len(data),
        ),
        training=TrainingSettings(local_epochs=1, batch_size=8, learning_rate=0.1),
        appfl=appfl,
        output_prefix=layout.output_prefix(number),
        created_at=utc_now(),
    )
    store.write(layout.manifest_key(number), dumps(manifest))
    return manifest


def upload(store, manifest, site, state, *, sample_count=10, data=None, **meta_changes):
    data = CODEC.encode(state) if data is None else data
    store.write(layout.update_key(manifest.round, site), data)
    values = dict(
        federation_id=manifest.federation_id,
        site_id=site,
        round=manifest.round,
        base_version=manifest.base_version,
        update_kind=manifest.appfl.update_kind,
        format="safetensors",
        sha256=sha256_hex(data),
        bytes=len(data),
        sample_count=sample_count,
        local_steps=5,
        train_seconds=0.1,
        sdk_version="0.1.0",
    )
    values.update(meta_changes)
    store.write(layout.meta_key(manifest.round, site), dumps(UpdateMeta(**values)))


def merge(store, number) -> MergeResult:
    return run_merge(store.uri(layout.manifest_key(number)), store=store)


def merged_model(store, result):
    return CODEC.decode(store.read(result.outputs["model"].key))


def test_fedavg_weights_by_sample_count_and_writes_result_last(tmp_path):
    store = RecordingStore(tmp_path)
    m = open_round(
        store,
        1,
        base_state(),
        ["site-a", "site-b"],
        AppflSettings(aggregator_kwargs={"client_weights_mode": "sample_size"}, min_sites=2),
    )
    upload(store, m, "site-a", site_state(1.0), sample_count=30)
    upload(store, m, "site-b", site_state(5.0), sample_count=10)
    store.writes.clear()
    result = merge(store, 1)
    assert result.status == "merged" and result.new_version == 1
    assert result.weights_mode == "sample_size"
    assert {a.site_id: a.weight for a in result.accepted} == {"site-a": 0.75, "site-b": 0.25}
    model = merged_model(store, result)
    assert torch.allclose(model["w"], torch.full((2, 3), 2.0))
    assert torch.allclose(model["b"], torch.full((3,), -2.0))
    assert store.writes[-1] == layout.result_key(1)
    assert loads(MergeResult, store.read(layout.result_key(1))) == result
    a = next(u for u in result.accepted if u.site_id == "site-a")
    assert a.update_norm == pytest.approx((6 * 1.0 + 3 * 1.0) ** 0.5)


def test_missing_sample_count_falls_back_to_equal_weights_for_everyone(tmp_path):
    store = LocalStore(tmp_path)
    m = open_round(
        store,
        1,
        base_state(),
        ["site-a", "site-b"],
        AppflSettings(aggregator_kwargs={"client_weights_mode": "sample_size"}, min_sites=2),
    )
    upload(store, m, "site-a", site_state(1.0), sample_count=30)
    upload(store, m, "site-b", site_state(5.0), sample_count=None)
    result = merge(store, 1)
    assert result.weights_mode == "equal" and "site-b" in result.weights_note
    assert torch.allclose(merged_model(store, result)["w"], torch.full((2, 3), 3.0))


def test_one_site_fedavg_returns_that_sites_model(tmp_path):
    """Milestone 0b's check: FedAvg of one site equals that site's model.

    Equal to float32 rounding, not bit for bit: APPFL computes N + 1.0 * (site - N),
    and (x - N) + N need not round back to x. Starting from N = 0 it is exact.
    """
    store = LocalStore(tmp_path)
    m = open_round(store, 1, base_state(0.3), ["site-a"], AppflSettings(min_sites=1))
    state = {"w": torch.randn(2, 3), "b": torch.randn(3)}
    upload(store, m, "site-a", state)
    model = merged_model(store, merge(store, 1))
    assert all(torch.allclose(model[k], state[k], rtol=0, atol=1e-6) for k in state)
    exact = LocalStore(tmp_path / "exact")
    m = open_round(exact, 1, base_state(0.0), ["site-a"], AppflSettings(min_sites=1))
    upload(exact, m, "site-a", state)
    model = merged_model(exact, merge(exact, 1))
    assert all(torch.equal(model[k], state[k]) for k in state)


def test_bad_updates_are_rejected_with_reasons_and_the_rest_merge(tmp_path):
    store = LocalStore(tmp_path)
    sites = ["good-1", "good-2", "stale", "tampered", "kind", "shape", "nan", "nometa"]
    m = open_round(store, 1, base_state(), sites, AppflSettings(min_sites=2))
    upload(store, m, "good-1", site_state(1.0))
    upload(store, m, "good-2", site_state(3.0))
    upload(store, m, "stale", site_state(9.0), base_version=7)
    upload(store, m, "tampered", site_state(9.0))
    store.write(layout.update_key(1, "tampered"), CODEC.encode(site_state(8.0)))
    upload(store, m, "kind", site_state(9.0), update_kind="delta")
    upload(store, m, "shape", {"w": torch.zeros(3, 2), "b": torch.zeros(3)})
    upload(store, m, "nan", {"w": torch.full((2, 3), float("nan")), "b": torch.zeros(3)})
    store.write(layout.update_key(1, "nometa"), CODEC.encode(site_state(9.0)))
    store.write(layout.update_key(1, "intruder"), CODEC.encode(site_state(9.0)))
    result = merge(store, 1)
    assert result.status == "merged"
    assert [a.site_id for a in result.accepted] == ["good-1", "good-2"]
    assert {r.site_id: r.reason for r in result.rejected} == {
        "intruder": "site_not_selected",
        "kind": "wrong_update_kind",
        "nan": "nonfinite_values",
        "nometa": "missing_meta",
        "shape": "tensor_mismatch",
        "stale": "stale_base_version",
        "tampered": "sha256_mismatch",
    }
    assert torch.allclose(merged_model(store, result)["w"], torch.full((2, 3), 2.0))


def test_too_few_sites_fails_the_round_without_a_model(tmp_path, capsys):
    store = LocalStore(tmp_path)
    m = open_round(store, 1, base_state(), ["site-a", "site-b"], AppflSettings(min_sites=2))
    upload(store, m, "site-a", site_state(1.0))
    upload(store, m, "site-b", site_state(1.0), base_version=5)
    assert main(["--manifest", store.uri(layout.manifest_key(1))]) == 1
    result = loads(MergeResult, store.read(layout.result_key(1)))
    assert result.status == "failed" and result.error.code == "too_few_sites"
    assert not store.exists(layout.output_model_key(1))
    assert json.loads(capsys.readouterr().out)["rejected"] == {"site-b": "stale_base_version"}


@pytest.mark.parametrize(
    "appfl, model_format, code",
    [
        (AppflSettings(aggregator="FedMagicAggregator"), "safetensors", "invalid_settings"),
        (AppflSettings(aggregator="FedAdamAggregator"), "safetensors", "invalid_settings"),
        (AppflSettings(), "vendor-patch", "format_unavailable"),
    ],
)
def test_unrunnable_rounds_fail_before_reading_updates(tmp_path, appfl, model_format, code):
    store = LocalStore(tmp_path)
    m = open_round(store, 1, base_state(), ["site-a"], appfl)
    if model_format != "safetensors":
        m = m.model_copy(update={"model": m.model.model_copy(update={"format": model_format})})
        store.write(layout.manifest_key(1), dumps(m))
    result = merge(store, 1)
    assert result.status == "failed" and result.error.code == code


def test_base_model_must_match_round_json(tmp_path):
    store = LocalStore(tmp_path)
    m = open_round(store, 1, base_state(), ["site-a"], AppflSettings())
    upload(store, m, "site-a", site_state(1.0))
    store.write(layout.model_key(0), CODEC.encode(base_state(0.5)))
    assert merge(store, 1).error.code == "base_model_mismatch"


def test_delta_updates_are_added_back_onto_version_n(tmp_path):
    store = LocalStore(tmp_path)
    appfl = AppflSettings(update_kind="delta", min_sites=2)
    m = open_round(store, 1, base_state(1.0), ["site-a", "site-b"], appfl)
    upload(store, m, "site-a", {"w": torch.full((2, 3), 0.5), "b": torch.zeros(3)})
    upload(store, m, "site-b", {"w": torch.full((2, 3), 1.5), "b": torch.zeros(3)})
    model = merged_model(store, merge(store, 1))
    assert torch.allclose(model["w"], torch.full((2, 3), 2.0))
    assert torch.allclose(model["b"], torch.full((3,), 1.0))


def test_sum_aggregator_adds_counts_exactly(tmp_path):
    store = LocalStore(tmp_path)
    base = {"counts": torch.tensor([10, 20, 30])}
    m = open_round(
        store, 1, base, ["site-a", "site-b"], AppflSettings(aggregator="SumAggregator", min_sites=2)
    )
    upload(store, m, "site-a", {"counts": torch.tensor([11, 20, 35])})
    upload(store, m, "site-b", {"counts": torch.tensor([10, 27, 30])})
    model = merged_model(store, merge(store, 1))
    assert model["counts"].dtype == torch.int64
    assert model["counts"].tolist() == [11, 27, 35]


def _rounds_of_updates():
    torch.manual_seed(0)
    return [
        {site: {"w": torch.randn(2, 3), "b": torch.randn(3)} for site in ("site-a", "site-b")}
        for _ in range(3)
    ]


def test_fedadam_state_round_trips_across_three_stateless_jobs(tmp_path):
    """Milestone 1b: three one-shot jobs equal one long-lived FedAdam aggregator."""
    from appfl.algorithm.aggregator import FedAdamAggregator

    rounds = _rounds_of_updates()
    start = {"w": torch.randn(2, 3), "b": torch.randn(3)}
    reference = FedAdamAggregator(
        model=None, aggregator_configs=OmegaConf.create({**ADAM, "client_weights_mode": "equal"})
    )
    reference.global_state = copy.deepcopy(start)
    expected = None
    for updates in rounds:
        expected = reference.aggregate(copy.deepcopy(updates))

    store = LocalStore(tmp_path)
    current, state_in = start, None
    for number, updates in enumerate(rounds, start=1):
        appfl = AppflSettings(
            aggregator="FedAdamAggregator", aggregator_kwargs=ADAM, min_sites=2, state_in=state_in
        )
        m = open_round(store, number, current, list(updates), appfl)
        for site, state in updates.items():
            upload(store, m, site, state)
        result = merge(store, number)
        assert result.status == "merged" and "state" in result.outputs
        current, state_in = merged_model(store, result), result.outputs["state"].key
    assert all(torch.allclose(current[k], expected[k], atol=0, rtol=0) for k in expected)

    # Without the carried state, the second and third rounds restart Adam's moments.
    forgetful = LocalStore(tmp_path / "forgetful")
    current = start
    for number, updates in enumerate(rounds, start=1):
        appfl = AppflSettings(aggregator="FedAdamAggregator", aggregator_kwargs=ADAM, min_sites=2)
        m = open_round(forgetful, number, current, list(updates), appfl)
        for site, state in updates.items():
            upload(forgetful, m, site, state)
        current = merged_model(forgetful, merge(forgetful, number))
    assert not torch.allclose(current["w"], expected["w"])


def test_appfl_unseeded_would_step_from_the_first_upload(tmp_path):
    """Why the job sets global_state: unseeded, FedAdam starts from site-a's model."""
    from appfl.algorithm.aggregator import FedAdamAggregator

    updates = _rounds_of_updates()[0]
    start = {"w": torch.zeros(2, 3), "b": torch.zeros(3)}
    unseeded = FedAdamAggregator(
        model=None, aggregator_configs=OmegaConf.create({**ADAM, "client_weights_mode": "equal"})
    ).aggregate(copy.deepcopy(updates))
    store = LocalStore(tmp_path)
    m = open_round(
        store,
        1,
        start,
        list(updates),
        AppflSettings(aggregator="FedAdamAggregator", aggregator_kwargs=ADAM, min_sites=2),
    )
    for site, state in updates.items():
        upload(store, m, site, state)
    seeded = merged_model(store, merge(store, 1))
    assert not torch.allclose(seeded["w"], unseeded["w"])


def test_cli_reads_batch_environment_and_reports(tmp_path, monkeypatch, capsys):
    store = LocalStore(tmp_path)
    m = open_round(store, 1, base_state(), ["site-a"], AppflSettings())
    upload(store, m, "site-a", site_state(2.0))
    monkeypatch.setenv("MANIFEST_URI", store.uri(layout.manifest_key(1)))
    monkeypatch.setenv("RESULT_URI", store.uri(layout.result_key(1)))
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["new_version"] == 1
    monkeypatch.setenv("MANIFEST_URI", "s3://bucket/not-a-round.json")
    assert main([]) == 2


class FakeS3:
    """Just enough of a boto3 S3 client for S3Store, listing two keys per page."""

    class exceptions:  # noqa: N801 - mirrors boto3's client.exceptions
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def get_object(self, Bucket, Key):  # noqa: N803
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket, Key, Body):  # noqa: N803
        self.objects[(Bucket, Key)] = bytes(Body)

    def head_object(self, Bucket, Key):  # noqa: N803
        from botocore.exceptions import ClientError

        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def delete_object(self, Bucket, Key):  # noqa: N803
        self.objects.pop((Bucket, Key), None)

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        objects = self.objects

        class Paginator:
            def paginate(self, Bucket, Prefix):  # noqa: N803
                keys = sorted(k for b, k in objects if b == Bucket and k.startswith(Prefix))
                for start in range(0, len(keys), 2):
                    yield {"Contents": [{"Key": k} for k in keys[start : start + 2]]}

        return Paginator()


def test_merge_runs_against_an_s3_bucket_prefix():
    client = FakeS3()
    store = S3Store("bucket", "federations/fed", client=client)
    S3Store("bucket", "federations/fed-old", client=client).write("stray.bin", b"not ours")
    m = open_round(store, 1, base_state(), ["site-a", "site-b"], AppflSettings(min_sites=2))
    upload(store, m, "site-a", site_state(1.0))
    upload(store, m, "site-b", site_state(3.0))
    assert "stray.bin" not in store.list("") and len(store.list("")) == 6
    result = run_merge("s3://bucket/federations/fed/rounds/r000001/round.json", store=store)
    assert result.status == "merged" and result.rejected == []
    assert ("bucket", "federations/fed/rounds/r000001/result.json") in client.objects
    assert torch.allclose(merged_model(store, result)["w"], torch.full((2, 3), 2.0))
    key = layout.update_key(1, "site-a")
    assert store.size(key) == len(store.read(key))
    assert store.uri(key) == f"s3://bucket/federations/fed/{key}"
    for missing in (store.read, store.size):
        with pytest.raises(KeyError):
            missing("nothing-here")
    assert not store.exists("nothing-here")
    store.delete(key)
    assert not store.exists(key)
