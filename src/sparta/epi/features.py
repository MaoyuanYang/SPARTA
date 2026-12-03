"""Map experimental intervals to distal nodes and pool enhancer-promoter features."""

import hashlib
from itertools import pairwise

import numpy as np

TRACKS = ["ATAC", "CTCF", "RAD21", "H3K27ac", "H3K4me3", "H3K4me1", "H3K27me3", "H3K9me3"]
SCALARS = (
    "log1p_distance",
    "energy_mean",
    "log_contact_mean",
    "log1p_path_mean",
    "distance_force_mean",
    "signed_log_phi_mean",
    "alpha_mean",
    "signed_log_effect_mean",
    "signed_log_effect_max",
    "region_mean_log1p_ATAC",
    "promoter_mean_log1p_ATAC",
    "region_mean_log1p_H3K27ac",
    "promoter_mean_log1p_H3K27ac",
    "coverage_fraction",
    "log1p_hit_count",
    "log1p_valid_distal_nodes",
)
CONTACT_COLUMNS = ("log1p_hic_observed_over_expected_distance", "hic_missing")


def region_weights(start, end, centers):
    """Split each covered base among all overlapping 1,024-bp windows, then normalize."""
    centers = np.asarray(centers, dtype=np.int64)
    left, right = centers - 512, centers + 512
    if len(centers) == 0 or end < start or np.any((left >= end) | (right <= start)):
        raise ValueError("Expected one or more overlapping distal windows.")
    if start == end:  # Official point intervals must fall strictly inside each window.
        return np.full(len(centers), 1.0 / len(centers)), 1.0
    bounds = np.unique(np.clip(np.r_[start, end, left, right], start, end))
    shares = np.zeros(len(centers), dtype=np.float64)
    covered = 0
    for a, b in pairwise(bounds):
        active = (left < b) & (right > a)
        if active.any():
            shares[active] += (b - a) / active.sum()
            covered += b - a
    return shares / covered, covered / (end - start)


def eligible_nodes(centers, node_mask, promoter_mask, tss_intervals):
    """Exclude padding, the target promoter and any node intersecting a reference TSS500."""
    starts, max_ends = tss_intervals
    index = np.searchsorted(starts, centers + 512, side="left")
    overlap = np.zeros(len(centers), dtype=bool)
    positive = index > 0
    overlap[positive] = max_ends[index[positive] - 1] > centers[positive] - 512
    return node_mask & ~promoter_mask & ~overlap


def region_features(out, context, activity, hits, promoter, weights, fraction, distance, n_distal):
    """Four role-specific vectors followed by the sixteen SPARTA pair predictors."""

    def pooled(values):
        return np.tensordot(weights, values[hits], axes=(0, 0))

    def signed_log(value):
        return np.sign(value) * np.log1p(abs(value))

    local = out["regulatory_node_embedding"]
    effect = out["regulatory_effect"]
    contact = pooled(out["promoter_interaction_probability"])
    path = pooled(out["path_insulation_force"][promoter])
    scalars = np.asarray(
        [
            np.log1p(distance),
            pooled(out["interaction_energy"][promoter]),
            np.log(max(contact, 1e-12)),
            np.log1p(max(float(path), 0.0)),
            pooled(out["distance_decay_force"][promoter]),
            signed_log(pooled(out["regulatory_potential"])),
            pooled(out["biochemical_affinity"]),
            signed_log(pooled(effect)),
            signed_log(effect[hits].max()),
            pooled(activity[:, 0]),
            activity[promoter, 0],
            pooled(activity[:, 3]),
            activity[promoter, 3],
            fraction,
            np.log1p(len(hits)),
            np.log1p(n_distal),
        ],
        dtype=np.float32,
    )
    values = np.concatenate((pooled(local), local[promoter], pooled(context), context[promoter], scalars))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite features from a covered SPARTA node.")
    return values.astype(np.float32)


def energy_sampling_settings(options):
    edges = tuple(options.get("energy_bins", (20000, 100000)))
    count = options.get("energy_sample_per_bin", 128)
    if any(not np.isfinite(x) or x <= 0 for x in edges) or any(a >= b for a, b in pairwise(edges)):
        raise ValueError("energy_bins must be strictly increasing positive distances.")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("energy_sample_per_bin must be a positive integer.")
    return edges, count


def teacher_energy_samples(seed, cell, gene, coordinates, mask, energy, edges=(20000, 100000), count=128):
    """Fixed distance-stratified teacher contacts for the expression/energy retention objective."""
    salt = int(hashlib.sha256(f"{cell}|{gene}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng((seed + salt) % (2**31 - 1))
    ii, jj = np.triu_indices(len(mask), k=1)
    keep = mask[ii] & mask[jj]
    ii, jj = ii[keep], jj[keep]
    distance = np.abs(coordinates[ii] - coordinates[jj])
    result = []
    for lower, upper in pairwise((0, *edges, np.inf)):
        take = np.flatnonzero((distance >= lower) & (distance < upper))
        if len(take) > count:
            take = np.sort(rng.choice(take, count, replace=False))
        a, b = ii[take], jj[take]
        result.append({"i": a, "j": b, "values": energy[a, b].copy()})
    return result
