"""The local daemon and mock platform FL API, and the methylation experiment run through both."""

import json
import threading
import urllib.error
import urllib.request

import pytest
import torch

from appfl_bio_suite.browserfl import layout
from appfl_bio_suite.browserfl.api import MockPlatformApi, serve
from appfl_bio_suite.browserfl.client import SiteClient, SiteError
from appfl_bio_suite.browserfl.daemon import DaemonSettings, LocalDaemon
from appfl_bio_suite.browserfl.formats import get_codec
from appfl_bio_suite.browserfl.schema import (
    AppflSettings,
    Link,
    TrainingSettings,
    UploadLinks,
    loads,
)
from appfl_bio_suite.browserfl.storage import LocalStore

CODEC = get_codec("safetensors")
TRAINING = TrainingSettings(local_epochs=1, batch_size=4, learning_rate=0.1)


@pytest.fixture
def federation(tmp_path, request):
    options = getattr(request, "param", {})
    sites = options.get("sites", ["site-a", "site-b"])
    store = LocalStore(tmp_path / "bucket")
    daemon = LocalDaemon(
        store,
        DaemonSettings(
            federation_id="fed",
            sites=sites,
            rounds=options.get("rounds", 1),
            appfl=AppflSettings(min_sites=options.get("min_sites", len(sites))),
            round_seconds=options.get("round_seconds"),
            merge_runner="inline",
        ),
        lambda number: TRAINING,
    )
    daemon.initialize(CODEC.encode({"w": torch.zeros(3)}))
    tokens = {f"token-{site}": site for site in [*sites, "site-outsider"]}
    api = MockPlatformApi(daemon, tokens)
    server = serve(api)
    stop, paused = threading.Event(), threading.Event()

    def tick():
        while not stop.is_set():
            if not paused.is_set():
                daemon.tick()
            stop.wait(0.05)

    threading.Thread(target=tick, daemon=True).start()
    api.paused = paused
    yield daemon, api
    stop.set()
    server.shutdown()


def client(api, site) -> SiteClient:
    return SiteClient(api.base_url, "fed", f"token-{site}", retries=0, timeout=10)


def contribute(c: SiteClient, value: float):
    configuration = c.get_configuration()
    model = CODEC.decode(c.get_global_model(configuration))
    update = CODEC.encode({"w": model["w"] + value})
    return configuration, c.update_global_model(
        configuration, update, sample_count=10, local_steps=1, train_seconds=0.01
    )


def http(method, url, data=None, headers=None):
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_two_sites_complete_a_round_over_http(federation):
    daemon, api = federation
    a, b = client(api, "site-a"), client(api, "site-b")
    configuration = a.get_configuration()
    assert (
        configuration.selected and configuration.round == 1 and configuration.round_state == "open"
    )
    assert configuration.training == TRAINING and configuration.base_version == 0
    _, status = contribute(a, 1.0)
    assert status.uploaded and status.uploaded_sites == 1 and status.round_state == "open"
    contribute(b, 3.0)
    final = a.wait_for_round(1, poll_seconds=0.05, timeout=60)
    assert final.round_state == "merged" and final.new_version == 1
    assert final.federation_state == "finished"
    published = CODEC.decode(daemon.store.read(layout.model_key(1)))
    assert torch.allclose(published["w"], torch.full((3,), 2.0))
    assert daemon.store.list(layout.updates_prefix(1)) == []
    assert a.invoke_custom_action("ping").detail == {"site_id": "site-a"}


def test_signed_links_are_scoped_to_one_object_method_and_time(federation):
    _, api = federation
    a = client(api, "site-a")
    configuration = a.get_configuration()
    links = loads(UploadLinks, a._api("POST", "rounds/1/upload-links"))
    url = links.update.url
    assert http("PUT", url, b"x" * 8)[0] == 200
    other = url.replace(layout.update_key(1, "site-a"), layout.update_key(1, "site-b"))
    assert json.loads(http("PUT", other, b"x")[1])["code"] == "bad_link"
    assert json.loads(http("GET", url)[1])["code"] == "bad_link"
    later = url.replace("expires=", "expires=9")
    assert http("PUT", later, b"x")[0] == 403
    expired: Link = api.sign("PUT", layout.update_key(1, "site-a"), seconds=-1)
    assert json.loads(http("PUT", expired.url, b"x")[1])["code"] == "link_expired"
    small = api.sign("PUT", layout.meta_key(1, "site-a"), max_bytes=4)
    assert http("PUT", small.url, b"x" * 5)[0] == 413
    model_link = loads(Link, a._api("POST", "rounds/1/model-link"))
    assert http("GET", model_link.url)[0] == 200 and configuration.model.bytes > 0


def test_tokens_and_selection_decide_what_a_site_may_do(federation):
    _, api = federation
    status, body = http("GET", f"{api.base_url}/api/fl/v1/federations/fed/configuration")
    assert status == 401 and json.loads(body)["code"] == "unauthenticated"
    with pytest.raises(SiteError, match="unauthenticated"):
        SiteClient(api.base_url, "fed", "forged", retries=0).get_configuration()
    outsider = client(api, "site-outsider")
    assert not outsider.get_configuration().selected
    with pytest.raises(SiteError, match="not_selected"):
        outsider._api("POST", "rounds/1/upload-links")
    a = client(api, "site-a")
    with pytest.raises(SiteError, match="upload_missing"):
        a._api("POST", "rounds/1/complete")
    contribute(a, 1.0)
    with pytest.raises(SiteError, match="already_uploaded"):
        a._api("POST", "rounds/1/upload-links")
    with pytest.raises(SiteError, match="unknown_round"):
        a.get_status(7)


def test_wrong_base_version_is_refused_at_complete(federation):
    _, api = federation
    a = client(api, "site-a")
    configuration = a.get_configuration().model_copy(update={"base_version": 4})
    model = CODEC.encode({"w": torch.ones(3)})
    with pytest.raises(SiteError, match="invalid_meta"):
        a.update_global_model(configuration, model, sample_count=1, local_steps=1, train_seconds=0)


@pytest.mark.parametrize(
    "federation",
    [{"sites": ["site-a", "site-b", "site-c"], "min_sites": 2, "round_seconds": 1}],
    indirect=True,
)
def test_round_timer_merges_the_sites_that_made_it(federation):
    daemon, api = federation
    contribute(client(api, "site-a"), 1.0)
    contribute(client(api, "site-b"), 2.0)
    status = client(api, "site-c").wait_for_round(1, poll_seconds=0.05, timeout=60)
    assert status.round_state == "merged" and not status.uploaded
    result = daemon.round(1).result
    assert sorted(a.site_id for a in result.accepted) == ["site-a", "site-b"]


@pytest.mark.parametrize("federation", [{"round_seconds": 0.5}], indirect=True)
def test_round_timer_with_too_few_sites_pauses_the_federation(federation):
    daemon, api = federation
    contribute(client(api, "site-a"), 1.0)
    status = client(api, "site-a").wait_for_round(1, poll_seconds=0.05, timeout=60)
    assert status.round_state == "failed" and status.federation_state == "paused"
    assert "round timer ran out" in daemon.round(1).failure


def test_a_failed_merge_pauses_the_federation_and_sites_see_it(federation):
    daemon, api = federation
    a, b = client(api, "site-a"), client(api, "site-b")
    contribute(a, 1.0)
    api.paused.set()  # hold the daemon so the bucket can be damaged before the merge
    contribute(b, 2.0)
    daemon.store.write(layout.update_key(1, "site-b"), CODEC.encode({"w": torch.ones(3) * 9}))
    api.paused.clear()
    status = a.wait_for_round(1, poll_seconds=0.05, timeout=60)
    assert status.round_state == "failed" and status.federation_state == "paused"
    assert "too_few_sites" in daemon.round(1).failure
    assert daemon.current_version == 0
    assert a.get_configuration().federation_state == "paused"


# ------------------------------------------------------------- the methylation run


def test_methylation_through_the_federation_files_matches_the_in_process_experiment(tmp_path):
    """Every federation file, the API, the daemon and the merge job change nothing: the
    published model is bit-for-bit the in-process experiment's federated model."""
    from appfl_bio_suite.browserfl.hello import run_hello_world

    report = run_hello_world(
        tmp_path / "hello", merge_runner="inline", parity=True, tick_seconds=0.05
    )
    assert report["site_errors"] == {}
    assert report["federation_state"] == "finished" and report["current_version"] == 3
    assert report["parity"]["identical"], report["parity"]
    bucket = LocalStore(tmp_path / "hello" / "bucket" / "methylation-hello-world")
    for number in (1, 2, 3):
        assert bucket.list(layout.updates_prefix(number)) == []
        assert json.loads(bucket.read(layout.result_key(number)))["status"] == "merged"
    for run in report["sites"].values():
        assert [r["round"] for r in run["rounds"]] == [1, 2, 3]
        assert {"download", "copy_in", "train", "copy_out", "upload"} <= set(
            run["rounds"][0]["timings_ms"]
        )
    assert (
        (tmp_path / "hello" / "report" / "REPORT.md").read_text().startswith("# Browser federation")
    )


def test_site_shards_round_trip_and_trainer_refuses_other_pipelines(tmp_path):
    from appfl_bio_suite.browserfl.methylation import MethylationFederation, SiteShard, train_site
    from appfl_bio_suite.experiments.methylation.pipeline import load_config

    federation = MethylationFederation.build(load_config("ci-tiny"))
    shard = federation.shards["site-4"]
    shard.save(tmp_path / "shard.safetensors")
    loaded = SiteShard.load(tmp_path / "shard.safetensors")
    assert loaded.site_id == "site-4" and loaded.classes == shard.classes
    assert (loaded.X == shard.X).all() and (loaded.y == shard.y).all()
    assert sum(federation.sample_counts().values()) == len(federation.prepared.train)
    training = federation.training(1)
    foreign = training.model_copy(update={"pipeline": {**training.pipeline, "name": "other-model"}})
    with pytest.raises(ValueError, match="methylation-mlp"):
        train_site(federation.initial_state, shard, foreign)
