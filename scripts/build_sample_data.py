"""Rebuild the bundled synthetic samples and the checksum inventory that pins them.

    python scripts/build_sample_data.py           # rebuild the samples, rewrite the inventory
    python scripts/build_sample_data.py --check   # rebuild elsewhere and compare, change nothing

The fine-mapping, GWAS and heart-disease samples are the synthetic-site generators' output
for the plans in ``core/synthetic.py::SAMPLE_PLANS`` at seed 42, so this rebuilds them
byte for byte. The methylation sample comes from its own generator
(``experiments/methylation/simulation.py``) and is left as it is; its checksums are carried
into the inventory unchanged.

Run it after changing a generator on purpose, review the diff, and commit the samples and
``scripts/sample-data.sha256`` together. ``scripts/check_distribution.py`` holds the release
archives to that inventory.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from appfl_bio_suite.core.experiments import get_spec  # noqa: E402
from appfl_bio_suite.core.synthetic import SAMPLE_PLANS, build_sample  # noqa: E402

INVENTORY = ROOT / "scripts" / "sample-data.sha256"
PACKAGE = ROOT / "src"
KEEP = ("methylation",)


def sample_dir(experiment: str) -> Path:
    return get_spec(experiment).package_path / "sample"


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory_lines(directories: dict[str, Path]) -> list[str]:
    """``<sha256>  appfl_bio_suite/experiments/<pkg>/sample/<path>``, sorted by path."""
    lines = []
    for experiment, directory in directories.items():
        prefix = sample_dir(experiment).relative_to(PACKAGE).as_posix()
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            lines.append(f"{checksum(path)}  {prefix}/{path.relative_to(directory).as_posix()}")
    return sorted(lines, key=lambda line: line.split("  ", 1)[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare only; write nothing")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="sample-data-") as tmp:
        built = {}
        for experiment in SAMPLE_PLANS:
            built[experiment] = Path(tmp) / experiment
            build_sample(experiment, built[experiment])
        directories = {**built, **{e: sample_dir(e) for e in KEEP}}
        lines = inventory_lines(directories)

        if args.check:
            expected = INVENTORY.read_text(encoding="utf-8").splitlines()
            if lines != expected:
                missing = sorted(set(expected) - set(lines))
                extra = sorted(set(lines) - set(expected))
                print("The generators no longer reproduce the bundled samples.")
                for line in missing[:10]:
                    print(f"  inventory: {line}")
                for line in extra[:10]:
                    print(f"  rebuilt:   {line}")
                return 1
            print(f"Rebuilt samples match {INVENTORY.name} ({len(lines)} files).")
            return 0

        for experiment, directory in built.items():
            target = sample_dir(experiment)
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(directory, target)
            print(f"wrote {target.relative_to(ROOT)}")

    INVENTORY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {INVENTORY.relative_to(ROOT)} ({len(lines)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
