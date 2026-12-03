"""Refit the measured-Hi-C SPARTA-EPI model on its published chromosome folds."""

import argparse
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

from .data import load_config, load_store, load_torch
from .features import energy_sampling_settings
from .model import AdapterBackbone, EPIHead
from .predict import anchor_logits, score_rows, write_scores


def moments(values):
    values = values.astype(np.float64)
    mean, sd = values.mean(0), values.std(0)
    sd[sd < 1e-8] = 1
    return mean, sd


def fit_baseline(data, train, c):
    inputs = data.X[train, 1024:]
    mean, scale = moments(inputs)
    est = LogisticRegression(C=c, solver="lbfgs", max_iter=3000, tol=1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        est.fit((inputs - mean) / scale, data.y[train])
    return {"mean": mean, "scale": scale, "coef": est.coef_[0], "intercept": float(est.intercept_[0])}


def fit_scaler(data, train):
    x = data.X[train]
    # Enhancers and promoters share the same normalization within each vector type.
    lm, ls = moments(np.concatenate((x[:, :256], x[:, 256:512])))
    cm, cs = moments(np.concatenate((x[:, 512:768], x[:, 768:1024])))
    sm, ss = moments(x[:, 1024:])
    return {
        "mean": np.concatenate((lm, lm, cm, cm, sm)),
        "scale": np.concatenate((ls, ls, cs, cs, ss)),
        "context": "pre",
    }


def ranking_pairs(data, train):
    """Each gene-screen group has equal total weight; break distance ties by pair order."""
    groups = {}
    for i in train:
        key = data.meta.group_gene_study.iat[i]
        groups.setdefault(key, []).append(i)
    distance = np.log1p(data.meta.distanceToTSS.to_numpy(float))
    sampled = []
    for _, rows in sorted(groups.items()):
        positives = [i for i in rows if data.y[i] == 1]
        negatives = [i for i in rows if data.y[i] == 0]
        if not positives or not negatives:
            continue
        pairs = []
        for p in positives:
            matched = sorted(negatives, key=lambda n: (abs(distance[n] - distance[p]), n))[:4]
            pairs.extend((p, n) for n in matched)
        sampled.append(np.asarray(pairs, dtype=int))
    if not sampled:
        return np.empty((0, 2), dtype=int), np.empty(0)
    weights = [np.full(len(p), 1 / (len(sampled) * len(p))) for p in sampled]
    return np.concatenate(sampled), np.concatenate(weights)


def retention_targets(data, train, options=None):
    options = options or {}
    edges, count = energy_sampling_settings(options)
    floor = float(options.get("energy_scale_floor", 1e-3))
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("energy_scale_floor must be finite and positive.")
    genes = [int(g) for g in np.unique(data.row_gene[train]) if data.genes[int(g)]["chrom"] in data.original_train]
    for g in genes:
        record = data.genes[g]
        if record.get("energy_sampling", ((20000, 100000), 128)) != (edges, count):
            raise ValueError("Retention energy sampling changed; rerun feature preparation with this configuration.")
        if len(record["energy_samples"]) != len(edges) + 1:
            raise ValueError("Prepared energy sample count does not match the configured distance bins.")
    scales = []
    for k in range(len(edges) + 1):
        values = [data.genes[g]["energy_samples"][k]["values"] for g in genes]
        joined = np.concatenate(values) if values else np.empty(0)
        scales.append(max(float(np.std(joined.astype(float))) if len(joined) else 1.0, floor))
    return set(genes), scales


def retention_loss(data, batch, energy, expression, members, scales):
    energies, expressions = [], []
    for pos, gid in enumerate(batch["gids"]):
        if int(gid) not in members:
            continue
        expressions.append(F.smooth_l1_loss(expression[pos], batch["teacher_expr"][pos], reduction="sum"))
        strata = []
        for k, sample in enumerate(data.genes[int(gid)]["energy_samples"]):
            if len(sample["i"]):
                target = torch.as_tensor(sample["values"], device=data.device)
                error = (energy[pos, sample["i"], sample["j"]] - target) / scales[k]
                strata.append(F.smooth_l1_loss(error, torch.zeros_like(target)))
        if strata:
            energies.append(torch.stack(strata).mean())
    zero = energy.sum() * 0.0
    return (torch.stack(expressions).sum() if expressions else zero, torch.stack(energies).sum() if energies else zero)


def fit_fold(data, chrom, options, settings):
    """Use the fold-local settings selected for the published matched refit."""
    meta = data.meta
    if "group_gene_study" not in meta or not np.isfinite(data.y).all():
        raise ValueError("Training requires experimental labels and gene-screen groups for each row")
    test = np.flatnonzero(meta.chrTSS.eq(chrom).to_numpy())
    train = np.flatnonzero(meta.chrTSS.ne(chrom).to_numpy() & data.covered)
    if not len(test) or set(np.unique(data.y[train])) != {0.0, 1.0}:
        raise ValueError(f"No test pairs or missing training class for {chrom}")
    run_seed, rank_weight = settings["run_seed"], settings["rank_weight"]
    impute = float(np.nanmean(data.hic[train].astype(np.float64)))
    data.impute(impute)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)
    head = EPIHead().to(data.device)
    torch.manual_seed((run_seed + 12345) % (2**31 - 1))
    student = AdapterBackbone(data.original).to(data.device)
    anchor = fit_baseline(data, train, settings["C"])
    scaler = fit_scaler(data, train)
    mean = torch.as_tensor(scaler["mean"], dtype=torch.float32, device=data.device)
    sd = torch.as_tensor(scaler["scale"], dtype=torch.float32, device=data.device)
    logits = torch.as_tensor(anchor_logits(data, anchor), dtype=torch.float32, device=data.device)
    labels = torch.as_tensor(data.y, dtype=torch.float32, device=data.device)
    pairs, weights = ranking_pairs(data, train)
    members, energy_scales = retention_targets(data, train, options)
    gids = np.unique(data.row_gene[train])
    gene_batch = int(options["gene_batch"])
    n_batches = int(np.ceil(len(gids) / gene_batch))
    rows_by_gene = {g: train[data.row_gene[train] == g] for g in gids}
    epochs = {phase: settings[phase + "_epochs"] for phase in ("warmup", "adapt")}
    for phase, limit in epochs.items():
        adapt = phase == "adapt"
        groups = [{"params": list(head.parameters()), "lr": options["head_lr"]}]
        if adapt:
            groups.append({"params": student.adapter_parameters(), "lr": options["adapter_lr"]})
        optimizer = torch.optim.AdamW(groups, weight_decay=options["weight_decay"])
        for epoch in range(1, limit + 1):
            head.train()
            student.eval()
            rng = np.random.default_rng((run_seed + epoch * 1009 + 100000 * adapt) % (2**32))
            gene_order = rng.permutation(gids)
            dropout_seed = (run_seed + epoch * 101 + 90000 * adapt) % (2**31 - 1)
            torch.manual_seed(dropout_seed)
            torch.cuda.manual_seed_all(dropout_seed)
            for begin in range(0, len(gene_order), gene_batch):
                batch_ids = gene_order[begin : begin + gene_batch]
                rows = np.concatenate([rows_by_gene[g] for g in batch_ids])
                optimizer.zero_grad(set_to_none=True)
                if adapt:
                    batch = data.batch(batch_ids)
                    z, energy, expression = student(batch)
                    raw = data.live_features(rows, batch, z)
                else:
                    raw = data.raw[rows]
                score = logits[rows] + head((raw - mean) / sd)
                bce = F.binary_cross_entropy_with_logits(score, labels[rows], reduction="sum") * n_batches / len(train)
                rank = expr_loss = energy_loss = score.sum() * 0.0
                if rank_weight and len(pairs):
                    select = np.isin(data.row_gene[pairs[:, 0]], batch_ids)
                    if select.any():
                        index = {int(row): i for i, row in enumerate(rows)}
                        pos = [index[i] for i in pairs[select, 0]]
                        neg = [index[i] for i in pairs[select, 1]]
                        w = torch.as_tensor(weights[select], dtype=score.dtype, device=data.device)
                        rank = (F.softplus(-(score[pos] - score[neg])) * w).sum() * n_batches
                if adapt and members:
                    expr_loss, energy_loss = retention_loss(data, batch, energy, expression, members, energy_scales)
                    expr_loss = expr_loss * n_batches / len(members)
                    energy_loss = energy_loss * n_batches / len(members)
                loss = (
                    bce
                    + rank_weight * rank
                    + options["retain_expr"] * expr_loss
                    + options["retain_energy"] * energy_loss
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite {phase} loss for {chrom}")
                loss.backward()
                parameters = list(head.parameters()) + (student.adapter_parameters() if adapt else [])
                torch.nn.utils.clip_grad_norm_(parameters, options["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
            print(f"{chrom} {phase} epoch {epoch}/{limit}", flush=True)
    artifact = {
        "method": "SPARTA_FT",
        "C": settings["C"],
        "rank_weight": rank_weight,
        "seed": run_seed,
        "selected_epochs": epochs,
        "live": epochs["adapt"] > 0,
        "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "adapter": student.adapter_state(),
        "scaler": scaler,
        "anchor": anchor,
        "hic_oe_imputation": impute,
        "initial_original_sha256": data.backbone_sha,
    }
    return artifact, test


def save_checkpoint(artifact, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(artifact, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--prepared")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--fold", help="Fit only the named chromosome (default: all configured chromosomes)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = load_config(args.config, args.data_root)
    params = config.parameters(args.seed)
    if args.fold and args.fold not in params:
        parser.error(f"Unknown fold {args.fold}")
    data = load_store(config, args.seed, args.device, args.prepared)
    chromosomes = set(data.meta.chrTSS)
    if chromosomes != set(params):
        raise ValueError("Official K562 training requires all configured chromosomes")
    output = config.path("output_dir")
    for chromosome in [args.fold] if args.fold else params:
        artifact, test = fit_fold(data, chromosome, config.raw["training"], params[chromosome])
        path = output / "fold_models" / f"seed_{args.seed}" / f"{chromosome}.pt"
        save_checkpoint(artifact, path)
        scores = score_rows(data, load_torch(path), test)
        destination = output / "predictions" / f"seed_{args.seed}" / f"{chromosome}.tsv"
        write_scores(data, test, scores, chromosome, destination)


if __name__ == "__main__":
    main()
