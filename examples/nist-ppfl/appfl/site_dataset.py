"""NIST PPFL site loader. Written to the suite's shipped-module rules: self-contained.

A site's shard is two files in its own directory:

    genotypes.npy   (n, n_snps) int8 genotype codes, as in the NIST benchmark (0/1/2)
    phenotype.npy   (n,) phenotype values (class codes or continuous)

The loader validates the shard and reports its size. The trainer reads the arrays.
"""

from pathlib import Path

import numpy as np


class SiteShard:
    def __init__(self, data_dir, site_id):
        self.data_dir = Path(data_dir).resolve()
        self.site_id = str(site_id)
        for name in ("genotypes.npy", "phenotype.npy"):
            if not (self.data_dir / name).is_file():
                raise FileNotFoundError(f"{self.site_id}: missing {self.data_dir / name}")
        self.n = int(np.load(self.data_dir / "phenotype.npy", mmap_mode="r").shape[0])

    def __len__(self):
        return self.n

    def load(self):
        X = np.load(self.data_dir / "genotypes.npy")
        y = np.load(self.data_dir / "phenotype.npy")
        return X, y


def get_dataset(data_dir, site_id, **kwargs):
    """APPFL dataset entry point: (train_dataset, val_dataset)."""
    return SiteShard(data_dir=data_dir, site_id=site_id), None
