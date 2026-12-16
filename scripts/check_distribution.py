"""Check release metadata, required wheel resources and the reviewed synthetic fixtures."""

import hashlib
import tarfile
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement


def check_sample_files(files):
    """Compare archived sample paths and bytes to the reviewed fixture inventory."""
    manifest = Path(__file__).with_name("sample-data.sha256")
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    seen = set()
    for name, content in files:
        assert name in expected, f"Unreviewed sample file: {name}"
        assert name not in seen, f"Duplicate sample file: {name}"
        assert hashlib.sha256(content).hexdigest() == expected[name], f"Changed sample: {name}"
        seen.add(name)
    missing = expected.keys() - seen
    assert not missing, f"Missing sample files: {sorted(missing)}"


def is_sample(name):
    return name.startswith("appfl_bio_suite/experiments/") and "/sample/" in name


def sdist_samples(archive):
    for member in archive:
        # An sdist wraps src/ in a single project-version directory.
        _, _, relative = member.name.partition("/")
        name = relative.removeprefix("src/")
        if relative.startswith("src/") and is_sample(name) and not member.isdir():
            assert member.isfile(), f"Unexpected sample archive member: {name}"
            yield name, archive.extractfile(member).read()


def main():
    expected_license = (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
    wheels = list(Path("dist").glob("*.whl"))
    assert len(wheels) == 1, f"Expected one release wheel, found {wheels}"
    with ZipFile(wheels[0]) as wheel:
        names = wheel.namelist()
        check_sample_files(
            (info.filename, wheel.read(info))
            for info in wheel.infolist()
            if is_sample(info.filename) and not info.is_dir()
        )
        metadata = BytesParser().parsebytes(
            wheel.read(next(name for name in names if name.endswith(".dist-info/METADATA")))
        )
        for value in metadata.get_all("Requires-Dist", []):
            assert Requirement(value).url is None, f"PyPI rejects direct dependencies: {value}"
        for suffix in [
            "resources/constraints.txt",
            "resources/partner/endpoint-setup.md",
            "resources/templates/validate_mapping.py",
            "resources/templates/user_config_template.yaml.j2",
            "experiments/fine_mapping/fedfm/UPSTREAM.json",
            "experiments/fine_mapping/sample/ground_truth/causal_manifest.tsv",
            "experiments/flamby_heart_disease/sample/Site1/data/heart-disease.npz",
            "experiments/fine_mapping/synthetic.py",
            "experiments/gwas/sample/Site1/data/EUR.synthetic.100k.ld.maf.bed",
            "experiments/methylation/sample/cohort.npz",
        ]:
            assert f"appfl_bio_suite/{suffix}" in names, f"Missing wheel resource: {suffix}"
        for directory, extension in [
            ("core/ga4gh/data", ".json"),
            ("core/watch_assets", ".js"),
            ("core/plot_assets", ".css"),
            ("experiments/gwas/configs", ".yaml"),
            ("experiments/fine_mapping/configs", ".yaml"),
        ]:
            assert any(
                n.startswith(f"appfl_bio_suite/{directory}/") and n.endswith(extension)
                for n in names
            ), f"Missing packaged assets: {directory}"
        license_path = next(
            name for name in names if ".dist-info/" in name and name.endswith("/LICENSE")
        )
        assert wheel.read(license_path) == expected_license, "Wheel license mismatch"
    sdists = list(Path("dist").glob("*.tar.gz"))
    assert len(sdists) == 1, f"Expected one source distribution, found {sdists}"
    with tarfile.open(sdists[0]) as archive:
        check_sample_files(sdist_samples(archive))
        root = sdists[0].name.removesuffix(".tar.gz")
        assert archive.extractfile(f"{root}/LICENSE").read() == expected_license, (
            "Source distribution license mismatch"
        )
    print(f"Validated {wheels[0]} and {sdists[0]} ({metadata['Name']} {metadata['Version']})")


if __name__ == "__main__":
    main()
