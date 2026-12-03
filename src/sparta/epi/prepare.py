"""Prepare enhancer-gene features and frozen SPARTA states from GRCh38 inputs."""

import argparse
import hashlib
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from sparta.data.hdf5_dataset import SpartaHDF5Dataset

from .backbone import load_backbone
from .contacts import extract_contacts, read_contact_table
from .features import (
    CONTACT_COLUMNS,
    SCALARS,
    TRACKS,
    eligible_nodes,
    energy_sampling_settings,
    region_features,
    region_weights,
    teacher_energy_samples,
)


def read_pairs(pairs_file, tss_file):
    """Keep stable public IDs and use the independent GRCh38 coordinate columns."""
    pairs = pd.read_csv(pairs_file, sep="\t", float_precision="round_trip")
    required = {"name", "chrom", "chromStart", "chromEnd", "chrTSS", "measuredGeneSymbol"}
    if not required.issubset(pairs) or pairs.empty:
        raise ValueError(f"Expected at least one pair with columns {sorted(required)}.")
    if pairs[list(required)].isna().any().any() or pairs.name.duplicated().any():
        raise ValueError("Pair names must be unique and required fields cannot be empty.")
    if "CellType" in pairs and not pairs.CellType.eq("K562").all():
        raise ValueError("This configuration expects one cohort of K562 pairs.")
    if not pairs.chrom.eq(pairs.chrTSS).all():
        raise ValueError("SPARTA-EPI expects cis enhancer-gene pairs.")
    for field in ("chromStart", "chromEnd"):
        if not pd.api.types.is_integer_dtype(pairs[field]) or pairs[field].lt(0).any():
            raise ValueError(f"{field} must contain nonnegative integer GRCh38 coordinates.")
    if pairs.chromEnd.lt(pairs.chromStart).any():
        raise ValueError("An enhancer interval ends before its start.")
    pairs["name"] = pairs.name.astype(str)
    pairs["CellType"] = "K562"
    pairs["row_id"] = np.arange(len(pairs))
    if "measuredGeneEnsemblId" not in pairs:
        pairs["measuredGeneEnsemblId"] = ""
    if "Regulated" in pairs:
        labels = pairs.Regulated.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
        if labels.isna().any():
            raise ValueError("Regulated must contain binary labels. Omit it for unlabeled predictions.")
        pairs["Regulated"] = labels
    tss = pd.read_csv(tss_file, sep="\t", usecols=range(4))
    tss.columns = ["chrom", "start", "end", "symbol"]
    if tss["symbol"].duplicated().any() or (tss.end <= tss.start).any():
        raise ValueError("Expected a reference interval per gene symbol in the TSS500 file.")
    references = tss.set_index("symbol").reindex(pairs.measuredGeneSymbol)
    mapped = references.chrom.notna().to_numpy()
    if np.any(mapped & (references.chrom.to_numpy() != pairs.chrom.to_numpy())):
        raise ValueError("A gene's chromosome disagrees with the TSS500 reference.")
    tss_pos = ((references.start + references.end) / 2).to_numpy()
    if not mapped.all():
        if not {"startTSS", "endTSS"}.issubset(pairs):
            raise ValueError("Provide startTSS and endTSS for genes outside the reference.")
        tss_pos[~mapped] = ((pairs.startTSS + pairs.endTSS) / 2).to_numpy()[~mapped]
    if not np.isfinite(tss_pos).all() or np.any(tss_pos < 0):
        raise ValueError("Invalid TSS coordinate.")
    pairs["reference_tss_center"] = tss_pos
    if "distanceToTSS" not in pairs:
        midpoint = (pairs.chromStart + pairs.chromEnd) // 2
        pairs["distanceToTSS"] = np.maximum(np.abs(midpoint - tss_pos) - 1, 0)
    if not np.isfinite(pairs.distanceToTSS).all() or pairs.distanceToTSS.lt(0).any():
        raise ValueError("distanceToTSS must be finite and nonnegative.")
    intervals = {}
    for chrom, group in tss.groupby("chrom"):
        group = group.sort_values("start")
        intervals[chrom] = (group.start.to_numpy(), np.maximum.accumulate(group.end.to_numpy()))
    return pairs, intervals


def _decoded(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def gene_assignments(pairs, paths):
    """Prefer a unique mapped Ensembl ID; use a unique HDF5 gene symbol as fallback."""
    by_id, by_symbol = {}, defaultdict(list)
    offset = 0
    for path in paths:
        with h5py.File(path, "r") as h5:
            ids, names, chroms = (h5[field][:] for field in ("gene_id", "gene_name", "chromosome"))
            for i, (gid, name, chrom) in enumerate(zip(ids, names, chroms, strict=True)):
                gid = _decoded(gid).split(".")[0]
                if gid in by_id:
                    raise ValueError(f"Duplicate HDF5 gene {gid}.")
                by_id[gid] = (offset + i, _decoded(chrom))
                by_symbol[_decoded(name)].append(gid)
            offset += len(ids)
    grouped = defaultdict(list)
    mapped = []
    for i, row in enumerate(pairs.itertuples()):
        ids = set(re.findall(r"ENSG[0-9]+", str(row.measuredGeneEnsemblId)))
        candidates = ids.intersection(by_id) or by_symbol.get(row.measuredGeneSymbol, [])
        gid = next(iter(candidates)) if len(candidates) == 1 else None
        if gid is not None and by_id[gid][1] == row.chrTSS:
            grouped[by_id[gid][0]].append(i)
            mapped.append(gid)
        else:
            mapped.append(None)
    return grouped, mapped


def build_pack(pairs, tss, contacts, hdf5_dir, backbone, seed, backbone_sha256, device, training_options=None):
    """Match the fitted model's gene order, prefix states, pooling weights and pair features."""
    edges, count = energy_sampling_settings(training_options or {})
    paths = sorted(path for path in Path(hdf5_dir).iterdir() if path.suffix.lower() in {".hdf5", ".h5"})
    pairs = pairs.copy()
    grouped, mapped = gene_assignments(pairs, paths)
    pairs["mapped_gene_id"] = mapped
    symbols = pairs.mapped_gene_id.fillna(pairs.measuredGeneSymbol)
    if "Dataset" in pairs:
        studies = pairs.Dataset.fillna(pairs.get("Reference", "")).astype(str)
        pairs["group_gene_study"] = symbols + "|" + studies
    dataset = SpartaHDF5Dataset(paths, return_hic=False, return_metadata=True)
    if dataset.selected_epigenomic_tracks != TRACKS or dataset.window_bp != 1024:
        raise ValueError(f"Expected 1,024-bp windows with tracks ordered {TRACKS}.")
    if backbone.input_schema is not None and backbone.input_schema != dataset.input_metadata:
        raise ValueError("HDF5 preprocessing metadata differs from the expression checkpoint.")
    n = len(pairs)
    features = np.zeros((n, 1024 + len(SCALARS) + len(CONTACT_COLUMNS)), dtype=np.float32)
    features[:, -2:] = contacts
    row_gene = np.full(n, -1, dtype=np.int64)
    pool = np.zeros((n, dataset.max_nodes), dtype=np.float32)
    genes = []
    capture = {}

    def capture_input(key):
        def hook(module, args):
            capture[key] = args[0].detach().cpu().clone()[0]

        return hook

    layers = backbone.physics_based_transformer.layers
    hooks = [
        layers[2].register_forward_pre_hook(capture_input("prefix")),
        layers[3].register_forward_pre_hook(capture_input("context")),
    ]
    keys = ("dna_sequence", "epigenomic_signals", "genomic_coordinates", "promoter_mask", "node_mask")
    empty = (np.array([], dtype=int), np.array([], dtype=int))
    try:
        for index in sorted(grouped):  # The fitted training schedule iterates HDF5 gene order.
            sample = dataset[index]
            chrom = sample["chromosome"]
            centers = sample["absolute_coordinates"].numpy().astype(np.int64)
            mask = sample["node_mask"].numpy()
            pmask = sample["promoter_mask"].numpy()
            promoter = int(np.flatnonzero(pmask & mask).item())
            eligible = eligible_nodes(centers, mask, pmask, tss.get(chrom, empty))
            selected = {}
            for i in grouped[index]:
                row = pairs.iloc[i]
                hits = np.flatnonzero(eligible & (centers - 512 < row.chromEnd) & (centers + 512 > row.chromStart))
                if hits.size:
                    selected[i] = hits
            if not selected:
                continue
            inputs = {k: sample[k].unsqueeze(0).to(device) for k in keys}
            with torch.inference_mode():
                output = backbone(**inputs, return_intermediates=True)
            used = (
                "regulatory_node_embedding",
                "regulatory_effect",
                "promoter_interaction_probability",
                "path_insulation_force",
                "distance_decay_force",
                "interaction_energy",
                "regulatory_potential",
                "biochemical_affinity",
            )
            out = {k: output[k][0].detach().float().cpu().numpy() for k in used}
            context = capture["context"].numpy()
            activity = sample["epigenomic_signals"].numpy().mean(axis=-1)
            gid = sample["gene_id"].split(".")[0]
            coords = sample["genomic_coordinates"]
            for i, hits in selected.items():
                row = pairs.iloc[i]
                weights, fraction = region_weights(row.chromStart, row.chromEnd, centers[hits])
                features[i, :-2] = region_features(
                    out, context, activity, hits, promoter, weights, fraction, row.distanceToTSS, int(mask.sum()) - 1
                )
                pool[i, hits] = weights
                row_gene[i] = len(genes)
            genes.append(
                {
                    "cell": "K562",
                    "gene_id": gid,
                    "chrom": chrom,
                    "promoter": promoter,
                    "h": torch.from_numpy(out["regulatory_node_embedding"].copy()),
                    "prefix": capture["prefix"],
                    "coords": coords,
                    "mask": sample["node_mask"],
                    "teacher_expr": float(output["predicted_expression"][0]),
                    "energy_sampling": (edges, count),
                    "energy_samples": teacher_energy_samples(
                        seed, "K562", gid, coords.numpy(), mask, out["interaction_energy"], edges, count
                    ),
                }
            )
    finally:
        for hook in hooks:
            hook.remove()
        dataset.close()
    pairs["covered"] = row_gene >= 0
    return {
        "seed": seed,
        "backbone_sha256": backbone_sha256,
        "row_ids": pairs.name.tolist(),
        "metadata": pairs.to_dict(orient="records"),
        "covered": row_gene >= 0,
        "genes": genes,
        "row_gene": row_gene,
        "pool": pool,
        "Xpre": features,
        "scalar_names": [*SCALARS, *CONTACT_COLUMNS],
    }


def prepare(config, seed, device, pairs_path=None, contacts_path=None, output=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pairs, tss = read_pairs(pairs_path or config.path("pairs"), config.path("tss_reference"))
    if contacts_path is None and config.raw.get("paths", {}).get("contact_features"):
        contacts_path = config.path("contact_features")
    if contacts_path:
        contact = read_contact_table(contacts_path, pairs)
    else:
        hic_input = config.raw["paths"]["hic_file"]
        if not str(hic_input).startswith(("https://", "http://")):
            hic_input = config.path("hic_file")
        contact = extract_contacts(hic_input, pairs)
    model_config, checkpoint = config.backbone_paths(seed)
    model, _ = load_backbone(model_config, checkpoint, device)
    sha = model.source_checkpoint_sha256
    if not sha:
        with Path(checkpoint).open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024**2), b""):
                checksum.update(chunk)
            sha = checksum.hexdigest()
    pack = build_pack(
        pairs, tss, contact, config.path("hdf5_dir"), model, seed, sha, device, config.raw.get("training")
    )
    output = Path(output or config.prepared_path(seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        torch.save(pack, tmp)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Prepared {len(pairs)} pairs ({int(pack['covered'].sum())} covered) for seed {seed}: {output}")


def main():
    from .data import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--pairs", type=Path, help="Optional alternative input pairs (TSV or TSV.GZ).")
    parser.add_argument("--contact-features", type=Path, help="Measured log1p(O/E) and missing flags keyed by name.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    prepare(
        load_config(args.config, args.data_root), args.seed, args.device, args.pairs, args.contact_features, args.output
    )


if __name__ == "__main__":
    main()
