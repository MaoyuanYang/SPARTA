"""Score prepared enhancer-gene pairs with a published or refitted SPARTA-EPI fold."""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .data import load_config, load_store, load_torch
from .model import AdapterBackbone, EPIHead


def anchor_logits(data, anchor):
    scaled = (data.X[:, 1024:] - np.asarray(anchor["mean"])) / np.asarray(anchor["scale"])
    return scaled @ np.asarray(anchor["coef"]) + float(anchor["intercept"])


@torch.inference_mode()
def score_rows(data, artifact, rows):
    """Return scores in the requested order; uncovered candidate pairs receive zero."""
    if artifact["initial_original_sha256"] != data.backbone_sha:
        raise ValueError("This fold was trained from different SPARTA backbone weights")
    if artifact["scaler"].get("context", "pre") != "pre":
        raise ValueError("Expected pre-final SPARTA representations")
    rows = np.asarray(rows, dtype=int)
    if rows.ndim != 1 or (len(rows) and (rows.min() < 0 or rows.max() >= len(data.meta))):
        raise ValueError("Invalid candidate row indices")
    data.impute(artifact["hic_oe_imputation"])
    out = np.zeros(len(rows), dtype=np.float64)
    valid_pos = np.flatnonzero(data.covered[rows])
    if not len(valid_pos):
        return out
    device = data.device
    head = EPIHead().to(device).eval()
    head.load_state_dict(artifact["head"])
    logits = torch.as_tensor(anchor_logits(data, artifact["anchor"]), dtype=torch.float32, device=device)
    mean = torch.as_tensor(artifact["scaler"]["mean"], dtype=torch.float32, device=device)
    scale = torch.as_tensor(artifact["scaler"]["scale"], dtype=torch.float32, device=device)

    def score(positions, raw):
        source_rows = rows[positions]
        total = logits[source_rows] + head((raw - mean) / scale)
        out[positions] = expit(total.cpu().numpy().astype(float))

    if artifact["live"]:
        student = AdapterBackbone(data.original).to(device).eval()
        student.load_adapter(artifact["adapter"])
        gene_ids = np.unique(data.row_gene[rows[valid_pos]])
        for begin in range(0, len(gene_ids), 8):
            gids = gene_ids[begin : begin + 8]
            positions = valid_pos[np.isin(data.row_gene[rows[valid_pos]], gids)]
            batch = data.batch(gids)
            context, _, _ = student(batch)
            score(positions, data.live_features(rows[positions], batch, context))
    else:
        for positions in np.array_split(valid_pos, int(np.ceil(len(valid_pos) / 2048))):
            score(positions, data.raw[rows[positions]])
    if not np.isfinite(out).all():
        raise ValueError("Non-finite EPI scores")
    return out


def write_scores(data, rows, scores, chromosome, path):
    """Write a long-form TSV (optionally gzip-compressed) atomically."""
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "name": data.meta.iloc[rows]["name"].to_numpy(),
            "fold_chromosome": chromosome,
            "seed": data.seed,
            "score": scores,
        }
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        frame.to_csv(tmp, sep="\t", index=False, compression="gzip" if path.suffix == ".gz" else None)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--fold", required=True, help="Held-out chromosome used to identify the fold model")
    parser.add_argument("--prepared", help="Feature pack for a new candidate cohort")
    parser.add_argument("--checkpoint", help="Use a locally refitted fold instead of the configured fold checkpoint")
    parser.add_argument("--all-pairs", action="store_true", help="Score every candidate with the specified fold")
    parser.add_argument("--output", help="TSV output path; required when scoring all pairs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config, args.data_root)
    params = config.parameters(args.seed)
    if args.fold not in params:
        parser.error(f"Unknown fold {args.fold}")
    if args.all_pairs and not args.output:
        parser.error("Specify --output with --all-pairs")
    if args.prepared and not args.output:
        parser.error("Specify --output for a custom feature pack")
    data = load_store(config, args.seed, args.device, args.prepared)
    rows = np.arange(len(data.meta)) if args.all_pairs else np.flatnonzero(data.meta.chrTSS.eq(args.fold).to_numpy())
    if not len(rows):
        parser.error("No candidate pairs in the selected scope")
    artifact = load_torch(args.checkpoint or config.fold_path(args.seed, args.fold))
    if artifact["seed"] != params[args.fold]["run_seed"]:
        raise ValueError("Fold checkpoint does not match the selected seed and chromosome")
    scores = score_rows(data, artifact, rows)
    path = args.output or config.path("output_dir") / "predictions" / f"seed_{args.seed}" / f"{args.fold}.tsv"
    write_scores(data, rows, scores, args.fold, path)


if __name__ == "__main__":
    main()
