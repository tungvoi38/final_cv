# Towards Robust Cross-Event Flood Segmentation

**From Model Stability to Decision Optimization** — Computer Vision project on
the pinned Kuro Siwo release. The implemented path is ResNet50–U-Net with SAR/DEM,
Vanilla ERM, SMA/EoA, threshold diagnostics and OOF decision optimization.

The repository also contains exploratory methods and the earlier GEOID bootstrap.
Their presence does not establish experimental validation. Historical results live
on the research machine; this checkout does not include data, weights or predictions.

## Start here

Follow the [project runbook](scripts/SCRIPT_PROJECT/README.md) in this order:

**01 Data Preparation → 02 Vanilla ERM → 03 Model Stabilization →
04 Threshold Diagnosis → 05 OOF Cross-Fitting → 06 Decision Optimization →
07 Evaluation and Analysis.**

The runbook gives Linux/Bash commands, required inputs, outputs and reuse paths,
including [machine-specific paths](scripts/SCRIPT_PROJECT/README.md#các-đường-dẫn-bạn-cần-sửa)
and [embedded historical paths](scripts/SCRIPT_PROJECT/README.md#đường-dẫn-nhúng-trong-json-đổi-biến-shell-chưa-đủ).
Changing shell variables alone does not relocate frozen artifacts. Some commands
require the original path layout and source snapshot; this is not a complete
from-scratch reproduction using only the checkout.
The order describes the report: cross-split threshold analysis in step 04 needs
the existing OOF caches from step 05, or must wait until they have been generated.
Read the prerequisite list before launching any command. Installation does not
automatically run experiments.

## Environment

Run from the repository root. Python 3.11/3.12 is supported. Core infrastructure
dependencies are locked by `uv.lock`:

```bash
uv sync --locked --group dev --no-editable
uv run --locked --no-editable pytest -q
uv run --locked --no-editable python -m scripts.SCRIPT_PROJECT.repository check
```

For the U-Net pipeline, use the original run's `requirements.txt` when available.
The recorded source environment is Python 3.12.3, torch 2.8.0+cu126, SMP 0.5.0
and an RTX A5000; the exact historical TorchVision/trainer snapshots are not
fully available. A compatible setup is not proof of bitwise historical replay.
See [environment setup](scripts/SCRIPT_PROJECT/README.md#environment-and-paths)
for GPU installation and the separate CPU verification environment.

Training, AMP inference and OOF export require CUDA. OOF/LOEO/training locks use
POSIX `fcntl`, so use Linux or WSL2. CPU can run saved-count analyses and synthetic
tests; some CPU analyses still import torch through shared helpers.
`--help` does not train, download weights or open the dataset.

## Layout and entry points

```text
scripts/
  SCRIPT_PROJECT/    report pipeline, OOF orchestration, infrastructure CLIs
  SCRIPT_RESEARCH/   exploratory adaptation, CCLA, spatial methods, LOEO
  shared/            dataset, SMA, fold/cache utilities, table I/O, source paths
configs/             original frozen recipes and bootstrap configurations
src/geoid/           earlier infrastructure and proposed DG/model interfaces
notebooks/           raw acquisition, preprocessing/QC, Colab bootstrap
tests/               synthetic and structural regression checks
docs/                protocols, handoff, migration map and audit
reports/             preserved historical infrastructure reports
outputs/             ignored local run/evaluation outputs
```

Use package entry points:

CLI filenames follow `verb_subject.py`; shared libraries use descriptive nouns
such as `dataset_kuro.py` and `model_sma.py`. The U-Net trainer is `train_model.py`.

```bash
python -m scripts.SCRIPT_PROJECT.train_model --help
python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla_eoa --help
python -m scripts.SCRIPT_RESEARCH.adapt_graph_cut --help
```

The old flat `python scripts/<name>.py` entry points have been replaced. There
are no duplicate compatibility scripts. The full [old–new mapping and audit](docs/SCRIPTS_REFACTOR.md)
includes the final tree. Import shared code through `scripts.shared` from the
checkout root. `scripts` is a checkout package; the core wheel installs `geoid`.

## Reuse and scientific scope

- **Validation-selected:** raw online epochs 14/9/10 for the historical Vanilla
  seeds; best-SMA epochs 14/18/20 for EoA, with optional Flip TTA and locked +0.95.
- **Fixed epoch 20:** the three-seed SMA EoA+Flip used by OOF/historical threshold
  studies. Its footprint-filtered validation scope has 959 patches, versus the
  1,000 official validation patches in the selected-checkpoint comparison.
- **Source-only:** OOF scalar F1 and event-macro IoU thresholds. **Target-unlabeled
  adaptation:** IW-IoU. **Oracle:** target-label-dependent diagnostics only.
- Historical test curves, oracles and method comparisons are **exploratory**.
  Repeated inspection causes test-set erosion; do not present them as a new
  untouched final test or tune against them. Geographic footprint checks do not
  establish parent-scene independence.

Configs, dataset revisions, hashes and saved results are preserved. Never edit an
old hash lock to make refactored source pass. Resume and staged evaluators that pin
source hashes may require their original checkout. The audit explains the limits.
The complete 20-epoch paired test diagnostic is **not available** in this checkout;
missing observations must remain missing.

## Further documentation

- [Project runbook](scripts/SCRIPT_PROJECT/README.md)
- [Research extensions and their dependencies](scripts/SCRIPT_RESEARCH/README.md)
- [Research handoff and historical run IDs](docs/KURO_SIWO_RESEARCH_HANDOFF.md)
- [Migration audit, limitations and verification](docs/SCRIPTS_REFACTOR.md)
- [Architecture](docs/ARCHITECTURE.md), [contracts](docs/CONTRACTS.md),
  [ADRs](docs/decisions/README.md), [contributing](docs/CONTRIBUTING.md)

GEOID configuration checks use `repository preflight --dry-run`; its training
execution remains unimplemented. The unavailable `evaluate.py` stub was removed.
Use `train_model` for the implemented Kuro experiment. All research ADRs remain
proposed; implementation and tests do not grant Research Lead approval.
