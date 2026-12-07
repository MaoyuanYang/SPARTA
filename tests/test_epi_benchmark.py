import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sparta.epi.data import PairData
from sparta.epi.evaluate import DEFAULT_SEED, evaluate, load_cohort, load_predictions, read_table, top_n_recall
from sparta.epi.features import CONTACT_COLUMNS, SCALARS, region_weights

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/epi"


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
    for seed in (3407, 42):
        pd.DataFrame(
            {
                "name": ["pair_b", "pair_a"],
                "fold_chromosome": ["chr1", "chr2"],
                "seed": [seed] * 2,
                "score": [0.1, 0.7] if seed == 3407 else [0.2, 0.3],
            }
        ).to_csv(pred / f"{seed}.tsv", sep="\t", index=False)
    assert load_cohort(source, pred)["score_3407"].tolist() == [0.7, 0.1]
    assert load_cohort(source, pred, 42)["score_42"].tolist() == [0.3, 0.2]
    with pytest.raises(ValueError, match="No predictions for seed"):
        load_cohort(source, pred, 777)
    benchmark.loc[0, "chrTSS"] = "chr3"
    benchmark.to_csv(source, sep="\t", index=False)
    with pytest.raises(ValueError, match="held-out chromosome"):
        load_cohort(source, pred)


def test_paper_scores_match_23_single_seed_fold_files(tmp_path):
    config = ROOT / "configs/epi"
    settings = json.loads((config / "k562_folds.json").read_text())
    manifest = json.loads((config / "k562_weights_manifest.json").read_text())
    assert json.loads((config / "k562.json").read_text())["seeds"] == manifest["seeds"] == [DEFAULT_SEED] == [3407]
    assert list(settings["folds"]) == list(manifest["backbones"]) == ["3407"]
    scores = load_predictions(EXAMPLES / "k562_oof.tsv.gz")
    assert list(scores) == ["name", "fold_chromosome", "score_3407"]
    assert len(scores) == 10356
    assert scores["fold_chromosome"].nunique() == manifest["folds_per_seed"] == 23
    assert set(scores["fold_chromosome"]) == set(settings["folds"]["3407"]) == set(settings["splits"])
    for chrom, rows in scores.groupby("fold_chromosome"):
        assert len(rows) == settings["splits"][chrom]["n_test"]
        assert f"fold_models/seed_3407/{chrom}.pt" in manifest["files_sha256"]
        rows.rename(columns={"score_3407": "score"}).assign(seed=3407).to_csv(
            tmp_path / f"{chrom}.tsv", sep="\t", index=False
        )
    expected = scores.set_index("name").sort_index()
    pd.testing.assert_frame_equal(load_predictions(tmp_path).set_index("name").sort_index(), expected, check_exact=True)


def test_single_seed_metrics_and_legacy_wide_input(tmp_path):
    # Two candidates for each gene in each distance bin. Seed 42 reverses all rankings.
    data = pd.DataFrame(
        {
            "name": [f"p{i}" for i in range(8)],
            "fold_chromosome": "chr1",
            "score_3407": [0.9, 0.1] * 4,
            "score_42": [0.1, 0.9] * 4,
        }
    )
    path = tmp_path / "scores.tsv"
    data.to_csv(path, sep="\t", index=False)
    for seed, ap, recall in [(3407, 1.0, 1.0), (42, 0.5, 0.0)]:
        cohort = load_predictions(path, seed).assign(
            distanceToTSS=np.repeat([10000, 50000, 100000, 100001], 2),
            Dataset="screen",
            measuredGeneEnsemblId=np.repeat(["a", "b", "c", "d"], 2),
            Regulated=[True, False] * 4,
        )
        result = evaluate(cohort, seed)
        assert list(result.columns[5:]) == [f"seed_{seed}"]
        assert result[f"seed_{seed}"].tolist() == [ap] * 5 + [recall]
    with pytest.raises(ValueError, match="score_2026"):
        load_predictions(path, 2026)


@pytest.mark.parametrize("bad_score", ["", "inf", "-0.1", "1.1"])
def test_incomplete_or_invalid_score_rejected(tmp_path, bad_score):
    path = tmp_path / "predictions.tsv"
    path.write_text(f"name\tfold_chromosome\tscore_3407\na\tchr1\t{bad_score}\n")
    with pytest.raises(ValueError, match=r"complete|finite"):
        load_predictions(path)


def test_duplicate_pair_within_selected_seed_rejected(tmp_path):
    path = tmp_path / "predictions.tsv"
    path.write_text("name\tfold_chromosome\tseed\tscore\na\tchr1\t3407\t0.3\na\tchr1\t3407\t0.2\n")
    with pytest.raises(ValueError, match="unique"):
        load_predictions(path)


def test_other_seed_cannot_supply_missing_pair(tmp_path):
    benchmark = tmp_path / "benchmark.tsv"
    benchmark.write_text(
        "name\tchrTSS\tmeasuredGeneEnsemblId\tDataset\tRegulated\tdistanceToTSS\n"
        "a\tchr1\tg1\tscreen\tTrue\t1000\nb\tchr1\tg1\tscreen\tFalse\t2000\n"
    )
    path = tmp_path / "predictions.tsv"
    path.write_text("name\tfold_chromosome\tseed\tscore\na\tchr1\t3407\t0.3\nb\tchr1\t42\t0.2\n")
    with pytest.raises(ValueError, match="exactly the benchmark pair IDs"):
        load_cohort(benchmark, path)


def test_paper_metrics_against_public_benchmark():
    benchmark = Path(os.environ.get("SPARTA_EPI_BENCHMARK", ROOT / "data/epi/training_K562.tsv.gz"))
    if not benchmark.exists() and "SPARTA_EPI_BENCHMARK" not in os.environ:
        pytest.skip("Set SPARTA_EPI_BENCHMARK to the public training_K562 GRCh38 table")
    cohort = load_cohort(benchmark, EXAMPLES / "k562_oof.tsv.gz")
    expected = read_table(EXAMPLES / "k562_expected_metrics.tsv")
    assert len(cohort) == 10356 and cohort["Regulated"].sum() == 471
    assert len(expected) == 8
    pd.testing.assert_frame_equal(evaluate(cohort), expected, rtol=0, atol=1e-12)
