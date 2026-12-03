# K562 configuration and input provenance

`k562.json` defines the inputs, data paths and training settings for SPARTA-EPI. The default data root is `data/epi/` in this repository. The `--data-root` option overrides it. The paths for the pairs, processed chromosome files, measured contact map, backbones and fold models are relative to that root.

`k562_folds.json` contains the 23 chromosome splits and the 69 sets of fitted-run parameters. For each outer test chromosome, it records the training chromosomes and the three inner chromosome splits used for selection. Each backbone seed and test chromosome has its own logistic regularization, ranking-loss weight, warmup and adaptation epoch counts, and initialization seed. The measured-Hi-C model reused the choices from the corresponding inner validation of the original EPI model, then refit with measured Hi-C on the outer training chromosomes. An adaptation count of zero is a selected outcome.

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

`k562_weights_manifest.json` identifies the three frozen backbone parameter sets, their model configurations, and the 69 seed-by-chromosome fold models. It records a SHA-256 digest for each checkpoint or configuration file as well as the identifiers of the original backbone checkpoints. Use a fold model together with the backbone from the same seed. For the benchmark, each prediction uses the fold that held out the target gene's chromosome.
