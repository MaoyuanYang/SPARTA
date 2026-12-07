"""Evaluate SPARTA-EPI chromosome-held-out predictions on the K562 CRISPR benchmark."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

DEFAULT_SEED = 3407
BENCHMARK_COLUMNS = ("name", "chrTSS", "measuredGeneEnsemblId", "Dataset", "Regulated", "distanceToTSS")


def read_table(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def load_predictions(path, seed=DEFAULT_SEED):
    """Read one backbone seed from a wide score file or long per-fold predictions."""
    files = sorted(p for p in path.rglob("*") if p.name.endswith((".tsv", ".tsv.gz"))) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No TSV predictions found in {path}")
    score = f"score_{seed}"
    required = ["name", "fold_chromosome", score]
    frames = []
    for file in files:
        frame = read_table(file)
        if {"seed", "score"}.issubset(frame.columns):
            if frame["seed"].isna().any() or score in frame:
                raise ValueError(f"Missing or ambiguous seed in {file}")
            frame = frame.loc[frame["seed"] == seed].rename(columns={"score": score})
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing prediction columns in {file}: {sorted(missing)}")
        frames.append(frame.loc[:, required])
    table = pd.concat(frames, ignore_index=True)
    if table.empty:
        raise ValueError(f"No predictions for seed {seed}")
    if table["name"].duplicated().any() or table.isna().any().any():
        raise ValueError("Pair IDs must be unique and scores and fold assignments must be complete")
    values = table[score].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Expected finite probabilities in [0, 1]")
    return table


def load_cohort(benchmark, predictions, seed=DEFAULT_SEED):
    truth = pd.read_csv(benchmark, sep="\t", usecols=BENCHMARK_COLUMNS)
    scored = load_predictions(predictions, seed)
    if truth.isna().any().any() or truth["name"].duplicated().any():
        raise ValueError("Incomplete or duplicated benchmark records")
    if set(truth["name"]) != set(scored["name"]):
        raise ValueError("The prediction file must cover exactly the benchmark pair IDs, including uncovered pairs")
    data = truth.merge(scored, on="name", validate="one_to_one", sort=False)
    if not data["chrTSS"].equals(data["fold_chromosome"]):
        raise ValueError("A prediction's held-out chromosome does not match its target TSS")
    labels = data["Regulated"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if labels.isna().any() or (data["distanceToTSS"] < 0).any():
        raise ValueError("Invalid benchmark labels or genomic distances")
    data["Regulated"] = labels.astype(bool)
    return data


def top_n_recall(labels, scores):
    """Use the expected true-positive count when a tie crosses the top-n cutoff."""
    n = int(labels.sum())
    cutoff = np.partition(scores, len(scores) - n)[len(scores) - n]
    above, tied = scores > cutoff, scores == cutoff
    expected_hits = labels[above].sum() + (n - above.sum()) * labels[tied].mean()
    return float(expected_hits / n)


def evaluate(data, seed=DEFAULT_SEED):
    """Compute one backbone's AP by distance and screen, and mean recall across genes."""
    score = f"score_{seed}"
    result_column = f"seed_{seed}"
    distance = data["distanceToTSS"]
    subsets = {
        "distance_le10kb": distance <= 10_000,
        "distance_10to50kb": (distance > 10_000) & (distance <= 50_000),
        "distance_50to100kb": (distance > 50_000) & (distance <= 100_000),
        "distance_gt100kb": distance > 100_000,
    }
    for screen in sorted(data["Dataset"].unique()):
        subsets[f"screen_{screen}"] = data["Dataset"] == screen
    labels = data["Regulated"].to_numpy()
    mixed = []
    for group in data.groupby("measuredGeneEnsemblId", sort=False).indices.values():
        if 0 < labels[group].sum() < len(group):
            mixed.append(group)
    if not mixed:
        raise ValueError("No genes have both positive and negative pairs")
    records = []
    for name, mask in subsets.items():
        rows = data.loc[mask]
        if not 0 < rows["Regulated"].sum() < len(rows):
            raise ValueError(f"Cannot evaluate this single-class subset: {name}")
        record = dict(
            metric="AP",
            subset=name,
            pairs=len(rows),
            positives=int(rows["Regulated"].sum()),
            genes=rows["measuredGeneEnsemblId"].nunique(),
        )
        record[result_column] = average_precision_score(rows["Regulated"], rows[score])
        records.append(record)
    idx = np.concatenate(mixed)
    record = dict(
        metric="mean_top_n_recall",
        subset="mixed_genes",
        pairs=len(idx),
        positives=int(labels[idx].sum()),
        genes=len(mixed),
    )
    scores = data[score].to_numpy()
    record[result_column] = np.mean([top_n_recall(labels[g], scores[g]) for g in mixed])
    records.append(record)
    return pd.DataFrame.from_records(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmark", type=Path, help="Official training_K562 GRCh38 TSV or TSV.gz")
    source.add_argument("--config", type=Path, help="EPI configuration containing paths.pairs")
    parser.add_argument("--data-root", type=Path, help="Override the configured data root")
    parser.add_argument("--predictions", type=Path, required=True, help="Released wide TSV or directory of fold TSVs")
    parser.add_argument("--seed", type=int, help="Backbone seed to evaluate (default: first configured seed or 3407)")
    parser.add_argument("--output", type=Path, help="Write metrics for the selected backbone seed to a TSV")
    args = parser.parse_args()
    benchmark = args.benchmark
    seed = args.seed
    if args.config:
        from .data import load_config

        config = load_config(args.config, args.data_root)
        benchmark = config.path("pairs")
        if seed is None and config.raw.get("seeds"):
            seed = int(config.raw["seeds"][0])
    elif args.data_root:
        parser.error("--data-root applies to --config")
    if seed is None:
        seed = DEFAULT_SEED
    metrics = evaluate(load_cohort(benchmark, args.predictions, seed), seed)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(args.output, sep="\t", index=False, float_format="%.16g")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
