# SPARTA-EPI

SPARTA-EPI scores a candidate enhancer–gene pair in K562. It combines the
enhancer and promoter representations learned by SPARTA with genomic distance,
activity, predicted contacts, regulatory effects, node coverage and measured
K562 Hi-C. This guide covers the full model used in Fig. 6 and Supplementary
Table S4. The three examples below have different input requirements.

| Task | Inputs |
| --- | --- |
| Recalculate the paper's EPI metrics | The public CRISPR table and the out-of-fold scores included here |
| Run an end-to-end example | The included three candidate pairs and local checkpoints matching the benchmark |
| Score new pairs or refit the published folds | Gene-level SPARTA HDF5 inputs, reference TSSs, candidate pairs, contact features and local model checkpoints |

Run the commands from the top level of the repository. Install the EPI extra
with `python -m pip install -e ".[epi]"`. The published fitting environment
used Python 3.10, PyTorch 2.9.1 with CUDA 12.8, NumPy 1.26.4 and
scikit-learn 1.7.2. Exact recorded versions are in
[`configs/epi/k562.json`](../configs/epi/k562.json). The small scoring example
also runs on CPU. For just the first example, NumPy, pandas and scikit-learn
are sufficient when running from this checkout with `PYTHONPATH=src`.

## 1. Recalculate Fig. 6b,c and Supplementary Table S4

Download the authors' [combined K562 CRISPR benchmark, v1.0.0](https://github.com/EngreitzLab/CRISPR_comparison/blob/v1.0.0/resources/crispr_data/README.md).
Use the GRCh38 `training_K562` file. The benchmark contains 10,356 pairs and
471 positives according to its `Regulated` column. Supplementary Table S6
lists the tested pairs and their experimental labels.

```bash
mkdir -p data/epi
curl -fL https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/v1.0.0/resources/crispr_data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz \
  -o data/epi/training_K562.tsv.gz
python -m sparta.epi.evaluate --config configs/epi/k562.json \
  --predictions examples/epi/k562_oof.tsv.gz --output data/epi/metrics.tsv
```

Fig. 6b,c and Supplementary Table S4 use the SPARTA backbone trained with
seed 3407. Each pair was scored by the EPI model fitted with the target gene's
chromosome held out. The evaluator joins `score_3407` to labels by the public
pair ID, checks the held-out chromosome and retains pairs without an eligible
distal node (score zero). AP denotes average precision, reported as auPRC in the paper.

| Measurement | Seed 3407 |
| --- | ---: |
| AP, ≤10 kb | 0.869950 |
| AP, >10 to 50 kb | 0.771295 |
| AP, >50 to 100 kb | 0.739871 |
| AP, >100 kb | 0.339339 |
| Mean top-*n* recall | 0.707367 |
| AP, Gasperini2019 | 0.735371 |
| AP, Nasser2021 | 0.644785 |
| AP, Schraivogel2020 | 0.351815 |

For top-*n* recall, *n* is the number of positives for the gene. The evaluator
averages recall over the 127 genes with both positive and negative tested pairs.
Ties crossing the cutoff receive fractional credit. See the
[expected output](../examples/epi/k562_expected_metrics.tsv) for full precision
and subset sizes. With the benchmark downloaded and pytest installed, run
`python -m pytest tests/test_epi_benchmark.py` to check all eight values.
Set `SPARTA_EPI_BENCHMARK` if the benchmark file is at a different path.

The evaluator selects one backbone seed per run. It defaults to the first
entry in the configuration's `seeds` list, or 3407 with `--benchmark`.
Use `--seed N` to select `score_N` from a wide table or the rows with
`seed=N` from per-fold files. The
[v1.0.0 archive](https://github.com/MaoyuanYang/SPARTA/tree/sparta-epi-v1.0.0)
retains the additional seeds and their across-seed mean. To compare that
archive with the paper, use its `seed_3407` metrics column.

## 2. Score three real K562 pairs

To replay these three predictions, supply the seed 3407 SPARTA backbone, its model
configuration and the corresponding chr16 SPARTA-EPI checkpoint locally. The expected
paths and checksums are listed in [`k562_weights_manifest.json`](../configs/epi/k562_weights_manifest.json).
To reproduce the published benchmark metrics directly from scores, use section 1.

```bash
python scripts/epi_example.py --assets data/epi --work-dir data/epi/demo --device cpu
```

This runs feature preparation and prediction for the chr16 fold of seed 3407.
The example uses original gene-level inputs for *SOCS1* and *METTL9* and
precomputed measured contacts for the three candidate pairs. It includes an
enhancer with two overlapping nodes and a pair with no eligible node. The
program compares each score with the archived fold prediction. It needs
neither the genome-wide HDF5 inputs nor the full Hi-C map.

## 3. Prepare features for a new set of pairs

Edit the file paths in `configs/epi/k562.json`, or use `--data-root` to point
to a directory arranged as below. The default data root resolves relative to
the JSON configuration file. The fold-settings filename also resolves relative
to that file. Command-line file overrides such as `--pairs` and `--output`
resolve relative to your working directory.

```text
data/epi/
  backbones/                       # local SPARTA backbone checkpoints and configs
  fold_models/                     # local SPARTA-EPI checkpoints used for prediction
  hdf5/                            # one K562 SPARTA input file per chromosome
  CollapsedGeneBounds.hg38.TSS500bp.bed
  training_K562.tsv.gz
  ENCFF621AIY.hic                  # for extraction from the measured map
```

**Genomic inputs.** Use the [GRCh38 TSS500 reference](https://github.com/EngreitzLab/CRISPR_comparison/blob/v1.0.0/resources/genome_annotations/CollapsedGeneBounds.hg38.TSS500bp.bed)
and the official GRCh38 coordinate columns. Treat `name` as an opaque identifier.
Some official IDs embed coordinates from another assembly. For new cis pairs,
provide unique `name`, `chrom`, `chromStart`, `chromEnd`, `chrTSS` and
`measuredGeneSymbol`. Supply `measuredGeneEnsemblId` where available, plus
`startTSS` and `endTSS` if the symbol has no reference TSS. For the benchmark,
keep its supplied `distanceToTSS`. Scoring new pairs does not require CRISPR
labels. Training and benchmark evaluation additionally use the experimental
labels and screening study.

**Gene-level HDF5.** The paper's EPI backbone used node windows generated by
SPARTA preprocessing commit
[`70dbbe6`](https://github.com/MaoyuanYang/SPARTA/tree/70dbbe61e2c2fdef79858b2f91fc2a7cafc3dcbf),
which used the ATAC peak interval midpoint. For an exact benchmark replay,
use [the preprocessing configuration](../configs/epi/k562_preprocessing.yaml)
with that commit and compare the resulting gene IDs, node coordinates and
masks to [the HDF5 manifest](../configs/epi/k562_hdf5_manifest.json).
The [K562 input instructions](../configs/epi/README.md) give the commands to rebuild these files.
The full 23-file dataset is approximately 57.4 GB. The small example includes
only the two required gene samples.

**Measured Hi-C.** The EPI pair feature uses [ENCFF621AIY](https://www.encodeproject.org/files/ENCFF621AIY/)
at 5-kb resolution. This is a separate input from the Hi-C map used in
expression-model preprocessing. Feature extraction uses the enhancer midpoint
and reference TSS, SCALE balancing, the expectation at that bin separation,
and `log1p(observed/expected)`. It records a missingness flag. The training
fold supplies the imputation value and normalization parameters. Use a local
`.hic` file, or pass `--contact-features` with a tab-separated table containing
`name`, `log1p_hic_observed_over_expected_distance` and `hic_missing`.
The latter two columns must contain a nonnegative value and 0 for a measured
contact, or an empty value and 1 for a missing contact.

For the entire published benchmark, [the precomputed measured contacts](../examples/epi/k562_measured_contacts.tsv.gz)
contain all 10,356 pairs, including 12 missing values. Passing this file skips
the 33.8 GB Hi-C download. New locations outside that table require the map.

```bash
python -m sparta.epi.prepare --config configs/epi/k562.json --seed 3407 \
  --pairs candidates.tsv --output data/epi/candidates_3407.pt
python -m sparta.epi.predict --config configs/epi/k562.json --seed 3407 --fold chr16 \
  --prepared data/epi/candidates_3407.pt --output data/epi/chr16_scores.tsv
```

By default the prediction command scores pairs whose target TSS lies on the
named held-out chromosome. To score candidates on several chromosomes, run
the corresponding fold for each chromosome. The `--all-pairs` option applies
one specified fold to all supplied rows; predictions from that mode can only
serve as held-out benchmark scores for rows on the specified test chromosome.

**How the score is formed.** At each tested enhancer, every covered base
contributes equally. If several eligible distal-node windows cover that base,
they share its weight. SPARTA-EPI pools node outputs and enhancer representations
using these weights. It retains local and chromatin-context representations
for both enhancer and promoter. The baseline fits a logistic regression on
18 scalar features, including the Hi-C value and missingness flag. Shared
enhancer/promoter projections and pair encodings supply a residual correction
to the fixed baseline log odds. The sigmoid of their sum gives the EPI score.
The [feature implementation](../src/sparta/epi/features.py) gives the columns,
transformations and their order.

## Refit the published chromosome folds

The measured-Hi-C model reused the fold-specific settings selected by inner
validation for the original EPI experiment. Adding measured contacts was
followed by a refit on the eligible training chromosomes. The 23 entries in
[`k562_folds.json`](../configs/epi/k562_folds.json) specify logistic regularization,
ranking-loss weight, warm-up and adapter epochs and an EPI `run_seed` for
each chromosome. The training command uses each fold's recorded initialization
seed with the same seed 3407 SPARTA backbone.

With all K562 inputs in place, run one fold by adding `--fold chr16` to the
training command. The following commands refit all 23 folds and evaluate
their combined predictions:

```bash
python -m sparta.epi.prepare --config configs/epi/k562.json --seed 3407 \
  --contact-features examples/epi/k562_measured_contacts.tsv.gz
python -m sparta.epi.training --config configs/epi/k562.json --seed 3407
python -m sparta.epi.evaluate --config configs/epi/k562.json \
  --predictions data/epi/outputs/predictions/seed_3407 --output data/epi/refit_metrics.tsv
```

Refits write new checkpoints and fold predictions under `paths.output_dir`.
To score using a newly fitted checkpoint, pass its path via `--checkpoint`.
For comparisons with Fig. 6, select the fold that held out the chromosome of the target gene.
