import numpy as np
import pandas as pd
import pytest

from sparta.epi.data import PairData
from sparta.epi.evaluate import SEEDS, load_cohort, top_n_recall
from sparta.epi.features import CONTACT_COLUMNS, SCALARS, region_weights


def test_prepared_scalar_order_and_legacy_cache():
    pytest.importorskip("torch")
    pack = {
        "seed": 42,
        "backbone_sha256": "example",
        "genes": [],
        "metadata": [{"name": "pair_a"}],
        "covered": [False],
        "row_gene": [-1],
        "pool": [[0.0]],
        "Xpre": np.zeros((1, 1042), dtype=np.float32),
    }
    legacy = PairData(pack, None, 42, [], "cpu")
    pack["scalar_names"] = [*SCALARS, *CONTACT_COLUMNS]
    named = PairData(pack, None, 42, [], "cpu")
    np.testing.assert_array_equal(named.X, legacy.X)
    pack["scalar_names"][:2] = reversed(pack["scalar_names"][:2])
    with pytest.raises(ValueError, match="scalar feature names or order"):
        PairData(pack, None, 42, [], "cpu")


def test_shared_bases_split_their_weight():
    # Windows span [0,1024) and [512,1536); the enhancer covers [0,1024).
    weights, coverage = region_weights(0, 1024, np.array([512, 1024]))
    np.testing.assert_allclose(weights, [0.75, 0.25])
    assert coverage == 1


def test_gene_recall_uses_fractional_credit_at_tied_cutoff():
    labels = np.array([1, 1, 0, 0], dtype=bool)
    scores = np.array([1, 0.5, 0.5, 0.5])
    assert top_n_recall(labels, scores) == pytest.approx(2 / 3)


def test_fold_outputs_align_by_pair_and_held_out_chromosome(tmp_path):
    benchmark = pd.DataFrame(
        {
            "name": ["pair_a", "pair_b"],
            "chrTSS": ["chr2", "chr1"],
            "measuredGeneEnsemblId": ["gene_a", "gene_b"],
            "Dataset": ["screen", "screen"],
            "Regulated": [True, False],
            "distanceToTSS": [10000, 25000],
        }
    )
    source = tmp_path / "truth.tsv"
    benchmark.to_csv(source, sep="\t", index=False)
    pred = tmp_path / "predictions"
    pred.mkdir()
    for seed in SEEDS:
        pd.DataFrame(
            {"name": ["pair_b", "pair_a"], "fold_chromosome": ["chr1", "chr2"], "seed": [seed] * 2, "score": [0.1, 0.7]}
        ).to_csv(pred / f"{seed}.tsv", sep="\t", index=False)
    assert load_cohort(source, pred)["score_3407"].tolist() == [0.7, 0.1]
    benchmark.loc[0, "chrTSS"] = "chr3"
    benchmark.to_csv(source, sep="\t", index=False)
    with pytest.raises(ValueError, match="held-out chromosome"):
        load_cohort(source, pred)
