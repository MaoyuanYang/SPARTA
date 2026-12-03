"""Extract measured, distance-normalized K562 contact features from a 5-kb .hic map."""

import os
import tempfile

import numpy as np
import pandas as pd

from .features import CONTACT_COLUMNS


def _read_straw(fn, *args):
    # hic-straw may report I/O failure to the native stderr fd and return an empty list.
    # An empty, successful read at a valid bin pair is a legitimate measured zero.
    with tempfile.TemporaryFile() as messages:
        previous = os.dup(2)
        try:
            os.dup2(messages.fileno(), 2)
            result = fn(*args)
        finally:
            os.dup2(previous, 2)
            os.close(previous)
        messages.seek(0)
        diagnostic = messages.read().decode(errors="replace").strip()
    if diagnostic:
        raise OSError(f"hic-straw: {diagnostic}")
    return result


def read_contact_table(path, pairs):
    """Align a precomputed feature table by official pair ID, preserving prediction row order."""
    table = pd.read_csv(path, sep="\t", dtype={"name": str}, float_precision="round_trip")
    required = {"name", *CONTACT_COLUMNS}
    if not required.issubset(table.columns) or table["name"].duplicated().any():
        raise ValueError("Contact table must have unique name and both measured Hi-C feature columns.")
    missing_ids = set(pairs["name"]) - set(table["name"])
    if missing_ids:
        raise ValueError(f"No measured Hi-C records for {len(missing_ids)} input pairs.")
    matched = table.set_index("name").loc[pairs["name"]]
    for key in ("chrom", "chromStart", "chromEnd", "chrTSS", "reference_tss_center"):
        if key in matched and not np.array_equal(matched[key].to_numpy(), pairs[key].to_numpy()):
            raise ValueError(f"Input coordinates disagree with the contact table in {key}.")
    result = matched.loc[:, list(CONTACT_COLUMNS)].to_numpy(dtype=np.float64)
    values, flags = result.T
    if not np.isin(flags, [0, 1]).all() or not np.array_equal(np.isnan(values), flags.astype(bool)):
        raise ValueError("Invalid measured Hi-C missingness flag.")
    if not np.isfinite(values[flags == 0]).all() or np.any(values[flags == 0] < 0):
        raise ValueError("Measured log1p(O/E) must be finite and nonnegative when present.")
    return result.astype(np.float32)


def extract_contacts(hic_file, pairs):
    """Read measured contact at enhancer midpoint and reference TSS for each cis pair."""
    import hicstraw

    resolution = 5000
    hic = _read_straw(hicstraw.HiCFile, str(hic_file))
    if hic.getGenomeID() not in ("hg38", "GRCh38") or resolution not in hic.getResolutions():
        raise ValueError("Expected a GRCh38 .hic map supporting 5-kb resolution.")
    lookup = {c.name: c for c in hic.getChromosomes()}
    output = np.full((len(pairs), 2), np.nan, dtype=np.float32)
    for chrom, group in pairs.groupby("chrom", sort=False):
        c = lookup.get(chrom) or lookup.get(chrom.removeprefix("chr"))
        if c is None:
            raise ValueError(f"{chrom} is missing from the Hi-C map.")
        oe = _read_straw(hic.getMatrixZoomData, c.name, c.name, "oe", "SCALE", "BP", resolution)
        raw = _read_straw(hic.getMatrixZoomData, c.name, c.name, "observed", "NONE", "BP", resolution)
        norm = np.asarray(_read_straw(oe.getNormVector, c.index), dtype=np.float64)
        expected = np.asarray(_read_straw(oe.getExpectedValues), dtype=np.float64)
        enh_pos = ((group.chromStart + group.chromEnd) // 2).to_numpy()
        tss_pos = group.reference_tss_center.to_numpy()
        if np.any(enh_pos >= c.length) or np.any(tss_pos < 0) or np.any(tss_pos >= c.length):
            raise ValueError(f"Pair coordinates outside {chrom}.")
        e = (enh_pos // resolution).astype(int)
        t = (tss_pos // resolution).astype(int)
        dist = abs(e - t)
        if max(e.max(), t.max()) >= len(norm) or dist.max() >= len(expected):
            raise ValueError(f"Incomplete SCALE normalization or expected-distance curve for {chrom}.")
        counts = np.zeros(len(group), dtype=np.float64)
        for promoter_bin in np.unique(t):
            selected = np.flatnonzero(t == promoter_bin)
            p = int(promoter_bin * resolution)
            positions = e[selected] * resolution
            entries = _read_straw(raw.getRecords, int(positions.min()), int(positions.max()), p, p)
            observed = {(record.binX, record.binY): record.counts for record in entries}
            for index, x in zip(selected, positions, strict=True):
                counts[index] = observed.get((min(int(x), p), max(int(x), p)), 0.0)
        if not np.isfinite(counts).all() or np.any(counts < 0):
            raise ValueError("Invalid observed Hi-C count.")
        n1, n2, exp = norm[e], norm[t], expected[dist]
        ok = np.isfinite(n1) & np.isfinite(n2) & np.isfinite(exp) & (n1 > 0) & (n2 > 0) & (exp > 0)
        idx = group.index.to_numpy()
        output[idx[ok], 0] = np.log1p(counts[ok] / (n1[ok] * n2[ok]) / exp[ok])
        output[idx, 1] = ~ok
    return output
