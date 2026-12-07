"""Resolve release configurations and load prepared enhancer-gene pair features."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class EPIConfig:
    filename: Path
    raw: dict
    root: Path

    def path(self, key):
        return self.root / self.raw["paths"][key]

    def backbone_paths(self, seed):
        folder = self.path("backbone_dir")
        return (
            folder / self.raw["backbone_config_pattern"].format(seed=seed),
            folder / self.raw["backbone_pattern"].format(seed=seed),
        )

    def prepared_path(self, seed):
        return self.path("prepared_dir") / f"seed_{seed}.pt"

    def fold_path(self, seed, chrom):
        return self.path("fold_model_dir") / f"seed_{seed}" / f"{chrom}.pt"

    def parameters(self, seed):
        path = self.filename.parent / self.raw["folds"]
        folds = json.loads(path.read_text(encoding="utf-8"))["folds"]
        if str(seed) not in folds:
            raise ValueError(f"No fold settings for backbone seed {seed} in {path}. Available: {', '.join(folds)}")
        return folds[str(seed)]


def load_config(path, data_root=None):
    filename = Path(path).expanduser().resolve()
    raw = json.loads(filename.read_text(encoding="utf-8"))
    root = (
        Path(data_root).resolve() if data_root is not None else (filename.parent / raw["paths"]["data_root"]).resolve()
    )
    return EPIConfig(filename, raw, root)


def checkpoint_digest(path):
    digest = sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_torch(path):
    """Load a trusted, locally prepared cache or a verified release checkpoint."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def binary_column(series):
    import pandas as pd

    normalized = series.map(lambda v: str(v).lower() if pd.notna(v) else None)
    valid = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}
    unexpected = set(normalized.dropna()) - set(valid)
    if unexpected:
        raise ValueError(f"Unexpected binary values: {sorted(unexpected)}")
    return normalized.map(valid).to_numpy(dtype=float)


class PairData:
    """Read prepared features. Legacy caches without column names use the published scalar order."""

    def __init__(self, pack, backbone, seed, training_chromosomes, device):
        import numpy as np
        import pandas as pd
        import torch

        from .features import CONTACT_COLUMNS, SCALARS

        expected_names = (*SCALARS, *CONTACT_COLUMNS)
        if "scalar_names" in pack and tuple(pack["scalar_names"]) != expected_names:
            raise ValueError("Prepared scalar feature names or order differ from the published model")
        self.seed = int(seed)
        self.device = torch.device(device)
        self.original = backbone
        self.original_train = set(training_chromosomes)
        self.backbone_sha = pack["backbone_sha256"]
        self.genes = pack["genes"]
        self.meta = pd.DataFrame(pack["metadata"]).reset_index(drop=True)
        self.covered = np.asarray(pack["covered"], dtype=bool)
        self.row_gene = np.asarray(pack["row_gene"], dtype=int)
        self.pool = torch.as_tensor(pack["pool"], dtype=torch.float32, device=self.device)
        self.X = np.asarray(pack["Xpre"], dtype=np.float32).copy()
        n = len(self.meta)
        if (
            int(pack["seed"]) != self.seed
            or self.X.shape != (n, 1024 + len(expected_names))
            or self.pool.ndim != 2
            or self.pool.shape[0] != n
            or self.row_gene.shape != (n,)
            or self.covered.shape != (n,)
        ):
            raise ValueError("Prepared inputs have incompatible dimensions or seed")
        if self.meta["name"].isna().any() or self.meta["name"].duplicated().any():
            raise ValueError("Provide a unique name for every candidate pair")
        if "row_ids" in pack and list(pack["row_ids"]) != list(self.meta["name"]):
            raise ValueError("Candidate-pair IDs differ between matrix and metadata")
        if not np.array_equal(self.covered, self.row_gene >= 0) or (
            self.covered.any() and self.row_gene.max() >= len(self.genes)
        ):
            raise ValueError("Invalid pair-to-gene index or coverage mask")
        if "covered" in self.meta and not np.array_equal(binary_column(self.meta.covered), self.covered):
            raise ValueError("Coverage mask differs from the metadata")
        # Keep unmodified missing values for independent imputation in every fold.
        self.hic = self.X[:, -2].copy()
        flags = self.X[:, -1]
        self.missing = flags == 1
        if (
            not np.isin(flags, (0, 1)).all()
            or not np.array_equal(self.missing, np.isnan(self.hic))
            or not np.isfinite(self.hic[~self.missing]).all()
            or not np.isfinite(self.X[:, :-2]).all()
        ):
            raise ValueError("Unexpected non-finite feature or measured Hi-C missing flag")
        self.y = binary_column(self.meta.Regulated) if "Regulated" in self.meta else np.full(n, np.nan)
        self.raw = torch.as_tensor(self.X, device=self.device)

    def impute(self, value):
        import math

        import numpy as np
        import torch

        if not math.isfinite(value):
            raise ValueError("No finite training-fold Hi-C imputation value")
        self.X[:, -2] = np.where(self.missing, value, self.hic)
        self.raw[:, -2].copy_(torch.as_tensor(self.X[:, -2], device=self.device))

    def batch(self, gids):
        import torch

        records = [self.genes[int(gid)] for gid in gids]
        n = max(len(g["h"]) for g in records)

        def padded(key, shape, dtype):
            a = torch.zeros((len(records), n, *shape), dtype=dtype)
            for i, gene in enumerate(records):
                data = torch.as_tensor(gene[key])
                a[i, : len(data)] = data
            return a.to(self.device)

        return {
            "h": padded("h", (256,), torch.float32),
            "prefix": padded("prefix", (256,), torch.float32),
            "coords": padded("coords", (), torch.float32),
            "mask": padded("mask", (), torch.bool),
            "promoter": torch.tensor([g["promoter"] for g in records], device=self.device),
            "teacher_expr": torch.tensor([g["teacher_expr"] for g in records], dtype=torch.float32, device=self.device),
            "gids": gids,
        }

    def live_features(self, rows, batch, context):
        import numpy as np

        result = self.raw[rows].clone()
        for i, gid in enumerate(batch["gids"]):
            idx = np.flatnonzero(self.row_gene[rows] == gid)
            result[idx, 512:768] = self.pool[rows[idx], : context.shape[1]] @ context[i]
            result[idx, 768:1024] = context[i, batch["promoter"][i]]
        return result


def load_store(config, seed, device, prepared=None):
    from .backbone import load_backbone

    config_path, checkpoint_path = config.backbone_paths(seed)
    pack = load_torch(prepared or config.prepared_path(seed))
    original, original_cfg = load_backbone(config_path, checkpoint_path, device)
    identity = original.source_checkpoint_sha256 or checkpoint_digest(checkpoint_path)
    if identity != pack["backbone_sha256"]:
        raise ValueError("The prepared data were generated with different SPARTA backbone weights")
    return PairData(pack, original, seed, original_cfg["training"]["train_chromosomes"], device)
