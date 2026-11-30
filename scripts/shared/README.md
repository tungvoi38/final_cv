# Shared implementation

One implementation is reused by both groups through qualified imports.

| Module | Responsibility |
|---|---|
| `dataset_kuro` | Raw integrity, physical preprocessing, fixed normalization, D4 and optional SAR noise |
| `model_sma` | Original SMA recurrence, epoch snapshots, selection and resume |
| `splits` | Footprint primitive, LOEO helpers, train-only 18/9-event folds and 959-patch validation checks |
| `prediction_cache` | Verified single-seed/EoA OOF caches and aligned seed aggregation |
| `utils` | Identical report I/O, CLI dispatch and source-path resolution without importing GPU modules |

The dataset and ClassMix modules still support the notebooks' standalone-file
handoff. Cache modules reuse research feature extractors: those fields are part
of the existing cache schema. Saved fields remain intact. Historical source
basenames resolve to current merged files through `utils.SOURCE_ALIASES`; their
hashes are the current files' hashes, never substituted historical hashes.

Other historical writers differ in overwrite policy, encoding, empty-row handling
or atomic replacement. They were not merged: that would change behavior.
