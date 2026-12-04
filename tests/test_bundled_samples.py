"""Bundled samples must reach the real loaders in an offline serial run."""

import hashlib
import importlib
import json

import pytest
from click.testing import CliRunner

from appfl_bio_suite import sample_data_path
from appfl_bio_suite.cli import main
from appfl_bio_suite.core.experiments import get_spec, implemented_experiments
from appfl_bio_suite.core.launch import build_client_configs


@pytest.mark.parametrize("experiment", implemented_experiments())
def test_sample_run_loads_bundled_data(experiment, monkeypatch, tmp_path):
    root = sample_data_path(experiment)
    monkeypatch.chdir(tmp_path)

    def unexpected_federation(*args, **kwargs):
        pytest.fail("A sample run should build its own local federation")

    monkeypatch.setattr("appfl_bio_suite.cli._load", unexpected_federation)
    if experiment == "methylation":
        from appfl_bio_suite.experiments.methylation import runner
        from appfl_bio_suite.experiments.methylation.dataset import MethylationData

        def check_cohort(out, config, input_path):
            assert input_path == root / "cohort.npz"
            data = MethylationData.load(input_path)
            assert data.X.shape == (config.samples, config.cpgs)
            manifest = json.loads((root / "manifest.json").read_text())
            assert hashlib.sha256(input_path.read_bytes()).hexdigest() == manifest["dataset_sha256"]

        monkeypatch.setattr(runner, "run_experiment", check_cohort)
    else:

        def check_launch(*, federation, variant, driver, **options):
            assert variant == "loopback"
            assert driver == "serial"
            spec = get_spec(experiment)
            loader = importlib.import_module(f"appfl_bio_suite.experiments.{spec.package}.dataset")
            for client in build_client_configs(federation, experiment):
                kwargs = client["data_configs"]["dataset_kwargs"]
                if experiment == "fine-mapping":
                    assert kwargs["drs_object"]
                    kwargs["verify_bundles"] = "full"
                train, test = loader.get_dataset(**kwargs)
                assert len(train) > 0
                if experiment == "flamby-heart-disease":
                    assert train[0][0].shape == (13,)
                    assert len(test) == 32
            return 0

        monkeypatch.setattr("appfl_bio_suite.core.launch.launch", check_launch)

    result = CliRunner().invoke(main, ["run", experiment, "--sample-data"], catch_exceptions=False)
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "options",
    [
        ["--driver", "globus_compute"],
        ["--driver", "tes"],
        ["--federation", "f.yaml"],
        ["--data-root", "other"],
    ],
)
def test_sample_run_rejects_conflicting_inputs(options):
    result = CliRunner().invoke(main, ["run", "gwas", "--sample-data", *options])
    assert result.exit_code == 2
    assert "--sample-data uses a local serial run" in result.output
