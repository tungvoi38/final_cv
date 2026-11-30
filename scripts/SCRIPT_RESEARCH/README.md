# Research extensions

Các module ở đây giữ nguyên phương pháp đã có, ngoài phạm vi chính của report.
Chạy từ repo root với environment/paths trong
[project runbook](../SCRIPT_PROJECT/README.md). Không coi artifact lịch sử là
final test mới. Các lệnh tạo kết quả dùng output mới; không đổi locks để resume.

Trước khi dùng archived caches, đọc phần [đường dẫn nhúng và mount](../SCRIPT_PROJECT/README.md#đường-dẫn-nhúng-trong-json-đổi-biến-shell-chưa-đủ).
Lệnh `adapt_event_bias cache` bên dưới dùng selection từ recipe trong repo;
đặt `$SELECTION` hoặc `$RAW` trong shell không tự thay các đường dẫn đó.
`--cache`, `--run` và `--out` cũng không rewrite đường dẫn trong frozen manifests.
Riêng `adapt_event_bias` còn yêu cầu
`<thư_mục_cha_của_repo>/artifacts/a3-eoa-flip-tta-q8H1dB/results` qua hằng
`VAL_ARTIFACT`; `ARTIFACTS` trong shell không đổi được vị trí này. Cần chép/mount
đúng thư mục đó. Benchmark mặc định cũng dùng
`../artifacts/a3-eoa-flood-diagnostics-YtaAJg/results`, nhưng có cờ `--historical`
ở stage `plan` để chỉ định vị trí khác.

## Inventory and boundaries

| Nội dung | Module / trạng thái |
|---|---|
| BBSE, EM, Otsu, entropy, flip consistency | `adapt_event_bias`, `bias_objectives` |
| Expected IoU, conservative variant | `adapt_expected_iou` (including the existing `--conservative` option) |
| Temporal negative control | `adapt_temporal_control` |
| CCLA affine / patch bias | `adapt_local_context`, `ccla_analysis` |
| Patch/spatial oracle, gating | `diagnose_spatial_oracle`, `diagnose_patch_gating` |
| Graph Cut | `adapt_graph_cut` |
| Mixed historical benchmark | `evaluate_method_benchmark`: scalar/IW/CCLA/Graph Cut/oracles together |
| SAR scattering, texture, morphology | `diagnose_sar_scattering` |
| LOEO | `run_loeo`; split helpers shared with the project cross-fit protocol |
| ClassMix | `augmentation_classmix.ClassMix`; QC notebook retained |
| SAR noise | Optional existing branch in `shared.dataset_kuro`, off in report recipe |
| MixStyle | Existing implementation in `src/geoid/dg/mixstyle.py`; no new runner |
| CORAL, class-CORAL, TerraMind | Existing proposed interfaces/skeletons in `src/geoid`; not an implemented report pipeline |
| Robust CCLA, edge/spatial refinement, Optuna, Mixup | Historical mentions or artifact consumers; complete active trainers/generators are not present |

No missing method was implemented as part of this refactor. Some methods live in
one CLI with flags; no second copy was created. OOF orchestration stays in
SCRIPT_PROJECT, while CCLA optimization/report implementations are here. Shared
cache schemas include CCLA features and retain their historical names.

## Validation bias experiments

`cache` and `cache-views` require GPU and the frozen selection; reuse their existing
outputs if available. `evaluate` consumes caches, locks target-unlabeled choices
before scoring and writes `evaluation_config.json`, bias locks, curves and CSV.
The validation events were historically inspected/used for checkpoint selection.

```bash
python -m scripts.SCRIPT_RESEARCH.adapt_event_bias cache --out "$OUT/research_mean_cache"
python -m scripts.SCRIPT_RESEARCH.adapt_event_bias cache-views \
  --cache "$OUT/research_mean_cache" --out "$OUT/research_view_cache"
python -m scripts.SCRIPT_RESEARCH.adapt_event_bias evaluate \
  --cache "$OUT/research_mean_cache" --view-cache "$OUT/research_view_cache" \
  --otsu --entropy --out "$OUT/research_bias"
```

Expected IoU, temporal-control, local-context and spatial-oracle CLIs require
their own archived cache/reference inputs. Inspect their exact argument contracts:

```bash
python -m scripts.SCRIPT_RESEARCH.adapt_expected_iou --help
python -m scripts.SCRIPT_RESEARCH.adapt_temporal_control --help
python -m scripts.SCRIPT_RESEARCH.adapt_local_context --help
python -m scripts.SCRIPT_RESEARCH.diagnose_spatial_oracle --help
python -m scripts.SCRIPT_RESEARCH.diagnose_patch_gating --help
python -m scripts.SCRIPT_RESEARCH.diagnose_sar_scattering --help
```

Do not substitute labels/caches between 1000-patch validation, 959-patch validation,
best-SMA and fixed-epoch-20 variants. The input checkers intentionally reject this.

## OOF CCLA and mixed historical benchmark

The [project OOF commands](../SCRIPT_PROJECT/README.md#05-oof-cross-fitting) create
CCLA predictor artifacts as required by the original runners. Their `fit`,
`evaluate` and `mismatch` stages delegate to these research modules. This does not
make CCLA a required comparator in the report narrative.

The mixed benchmark requires existing robust and Graph Cut artifacts. Their
absence is a real prerequisite failure; the refactor does not generate a new
Robust CCLA method. Complete benchmark sequence, only when those inputs exist:

```bash
read -r -p 'Existing Robust CCLA results: ' ROBUST
read -r -p 'Existing Graph Cut results: ' GRAPH
export BENCH="$OUT/research_historical_benchmark"
python -m scripts.SCRIPT_RESEARCH.evaluate_method_benchmark plan --run "$OOF" \
  --robust-results "$ROBUST" --graph-results "$GRAPH" --out "$BENCH"
python -m scripts.SCRIPT_RESEARCH.evaluate_method_benchmark cache --out "$BENCH"
python -m scripts.SCRIPT_RESEARCH.evaluate_method_benchmark predict --out "$BENCH"
python -m scripts.SCRIPT_RESEARCH.evaluate_method_benchmark score --out "$BENCH"
```

`cache`: GPU, input-only logits/SAR/masks. `predict`: source and target-unlabeled
optimization, serializes prediction/bias locks. `score`: labels and oracle diagnostics
only after locks. Outputs include `test_predictions_lock.json`, `test_bias_lock.json`,
`results/event_confusions.npz`, `event_metrics.csv`, `summary.csv`, diagnostic tables.
The historical-path default can be overridden with `--historical` at `plan`.
Frozen PyMaxflow version must match the Graph Cut source run.

CPU-only synthetic checks, no dataset/checkpoints/training:

```bash
python -m scripts.SCRIPT_RESEARCH.adapt_graph_cut self-test
python -m scripts.SCRIPT_RESEARCH.evaluate_method_benchmark self-test
```

## LOEO

The existing protocol uses 33 development events, excludes the ten official test
events, purges target footprints and selects on inner validation. It is **not**
the 27-event, three-fold OOF protocol of the main project.

```bash
export LOEO_NEW="$OUT/research_loeo"
python -m scripts.SCRIPT_RESEARCH.run_loeo plan --raw "$RAW" --out "$LOEO_NEW"
# This command trains up to 33 x 3 runs; do not run merely to inspect the repo.
python -m scripts.SCRIPT_RESEARCH.run_loeo run --all --out "$LOEO_NEW"
python -m scripts.SCRIPT_RESEARCH.run_loeo summarize --out "$LOEO_NEW"
```

Use `run --target EVENT_ID` for one target listed in the generated `folds.csv`.
`summarize` can consume an existing study directory without training. Completed
33×3 execution is not verified locally; never fill missing folds with synthetic
scores. Existing run IDs, hashes and manifests remain authoritative.
