"""Replay the three released chr16 candidate pairs using the real K562 fold weights."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Directory containing backbones/ and fold_models/")
    parser.add_argument("--work-dir", type=Path, required=True, help="Directory for the prepared features and scores")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent.parent
    fixture = repo / "examples/epi/k562_chrom16"
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    base = repo / "configs/epi/k562.json"
    cfg = json.loads(base.read_text(encoding="utf-8"))
    cfg["folds"] = str(base.parent / cfg["folds"])
    cfg["paths"].update(
        data_root=str(args.assets.resolve()),
        pairs=str(fixture / "training_K562.tsv.gz"),
        tss_reference=str(fixture / "tss_reference.bed"),
        hdf5_dir=str(fixture / "hdf5"),
    )
    demo = work / "demo.json"
    demo.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    features = work / "features.pt"
    scores = work / "predictions.tsv"
    common = ["--config", str(demo), "--seed", "3407", "--device", args.device]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sparta.epi.prepare",
            *common,
            "--contact-features",
            str(fixture / "contacts.tsv.gz"),
            "--output",
            str(features),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sparta.epi.predict",
            *common,
            "--fold",
            "chr16",
            "--prepared",
            str(features),
            "--output",
            str(scores),
        ],
        check=True,
    )
    expected = pd.read_csv(fixture / "expected.tsv", sep="\t").set_index("name")
    actual = pd.read_csv(scores, sep="\t").set_index("name")
    if not expected.index.is_unique or set(actual.index) != set(expected.index) or not actual.index.is_unique:
        raise ValueError("The scored pairs differ from the example cohort")
    actual = actual.loc[expected.index]
    np.testing.assert_allclose(actual.score, expected.score, atol=2e-5, rtol=1e-4)
    print(actual.to_string())
    print(f"Verified {len(actual)} predictions against the published chr16 fold.")


if __name__ == "__main__":
    main()
