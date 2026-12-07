# K562 configuration and input provenance

`k562.json` defines the inputs, data paths and training settings for SPARTA-EPI. The default data root is `data/epi/` in this repository. The `--data-root` option overrides it. The paths for the pairs, processed chromosome files, measured contact map, backbones and fold models are relative to that root.

The K562 benchmark uses SPARTA backbone seed 3407. `k562_folds.json` records the 23 outer chromosome splits and the three inner validation folds for each split. Each held-out chromosome has its own logistic regularization, ranking-loss weight, warmup and adaptation epoch counts, and EPI initialization seed (`run_seed`). Keep these fold-specific seeds unchanged. The measured-Hi-C model reused the settings selected without measured Hi-C and was refitted on the outer training chromosomes. Zero adaptation epochs keep the backbone frozen throughout training.

## Native K562 inputs used for the benchmark

The EPI study used K562 node inputs built by [SPARTA at `70dbbe6`](https://github.com/MaoyuanYang/SPARTA/tree/70dbbe61e2c2fdef79858b2f91fc2a7cafc3dcbf). That version uses the midpoint of each accessible interval for node placement. The later summit-based dataset builder produces different nodes. For the published EPI experiment, use the historical preprocessing code and `k562_preprocessing.yaml`. The YAML records the reference files, eight K562 signal tracks, public accession URLs and preprocessing options.

To rebuild the HDF5 files, run the following from this repository root with the historical SPARTA dependencies installed. Supply the path to a separate checkout of the indicated commit.

```bash
PREPROCESSOR=/path/to/SPARTA-70dbbe6
CONFIG="$PWD/configs/epi/k562_preprocessing.yaml"
for stage in download anchors labels dataset; do
  python "$PREPROCESSOR/scripts/run_pipeline.py" run --config "$CONFIG" --stage "$stage" || exit 1
done
```

The YAML resolves its paths relative to its own location. Downloaded inputs go in `data/epi/raw/`, TSS anchors and expression labels in `data/epi/preprocessing/`, and the 23 chromosome files in `data/epi/hdf5/`. Set these paths in the YAML to build elsewhere.

The K562 backbone input pipeline uses Hi-C accession [ENCFF616PUW](https://www.encodeproject.org/files/ENCFF616PUW/). The additional pair-level measured contact in SPARTA-EPI uses [ENCFF621AIY](https://www.encodeproject.org/files/ENCFF621AIY/). The archived benchmark values for this second input are supplied in `examples/epi/k562_measured_contacts.tsv.gz`; use `--contact-features` to read them for the published pairs.

`k562_hdf5_manifest.json` lists the original file hashes, sizes and gene counts. A fresh build can encode different HDF5 metadata, including a hash of its configuration paths. To verify node placement and order independently of that metadata, compare the listed SHA-256 digests of the versioned gene IDs in row order (UTF-8, one per line including a final newline), the full genomic-coordinate array (little-endian signed 64-bit integers in C order), and the full mask array (unsigned bytes in C order). The three arrays verify indexing and node selection; the complete file checksum covers all arrays. The original 23 files contain 19,016 genes and total 57,376,223,467 bytes.

## Fitted weights

`k562_weights_manifest.json` identifies the seed 3407 backbone, its model configuration and the 23 SPARTA-EPI fold models. It lists the SHA-256 digest of each file and the original backbone checkpoint. Use the fold that held out the target gene's chromosome. Recalculating metrics from the included scores requires none of these weights.

To refit another backbone, supply its own checkpoint, configuration and matching fold settings. To evaluate existing predictions from another seed, use `--seed` with its scores. The evaluator does not require fold settings or weights.
