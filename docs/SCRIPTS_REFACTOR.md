# Scripts audit and structural migration

Task: **Towards Robust Cross-Event Flood Segmentation: From Model Stability to
Decision Optimization**. Date: 2026-11-29 (Asia/Saigon). Base commit:
`738c30e4778242ea183f7de90e1f61504a3d1b05`.
Branch: `refactor/scripts-project-research`. No commit, push or merge performed.

## Scope and evidence

The task covers all 52 original Python modules in `scripts/` (excluding the
package marker), their configs, imports, entry points, tests and documentation.
The local raw/processed directories contained no experiment data. The user
confirmed that checkpoints/logs/results are on another machine and waived their
inspection for this refactor. Historical figures in the research handoff are
therefore references, not independently verified results from this session.

The original architecture/contracts describe an earlier GEOID bootstrap, while
the current Kuro pipeline implements different inputs and existing metric
conventions. This refactor preserves the code's Kuro behavior; it does not make
it conform to an unapproved research proposal. All prior ADRs remain proposed.

## Changes and decisions

- Organized the original modules into SCRIPT_PROJECT, SCRIPT_RESEARCH or shared,
  then consolidated related modules at the user's request. The final layout has
  41 implementation modules (54 after the first pass), excluding package markers.
  Removed the unavailable `evaluate.py` stub; it had no evaluation implementation.
  There are no legacy forwarding wrappers or duplicated implementations.
- Combined repository tools (five commands), saved-run reports (two commands),
  ERM evaluation (individual/ensemble), shared utilities, split protocols,
  prediction caches, bias objectives, Expected IoU variants and CCLA analysis.
  Distinct metric/rule constants have explicit names to avoid shadowing.
  Historical provenance basenames resolve to the current merged source files.
- Qualified imports, package CLI commands, child trainer invocations and
  source-hash paths now resolve across groups. Child training uses the repository
  root explicitly. Notebook standalone-copy imports remain standalone.
- Shared nine identical report I/O definitions through three functions in
  `scripts/shared/utils.py`. Different writer policies remain separate. Removed
  verified unused imports, including redirecting an indirect re-export consumer
  before removing that import.
- Formatted code consistently, wrapped report strings without changing their
  values, named two local lambdas, clarified an ambiguous bound and unused loop
  variables, and made two existing shortest-input `zip` operations explicit with
  `strict=False`. A synchronous nonescaping closure retains its existing behavior
  with a documented lint exception.
- Delayed POSIX `fcntl` imports until the unchanged locks are needed. Import and
  help work on Windows; actual POSIX training/resume remains Linux-only.
- Retained exact frozen configs and historical report contents. No methods,
  splits, metrics, seed values, losses, sampling, checkpoint rules or cache schemas
  were redesigned. No training, tuning, dataset/weight download or real-data
  inference was performed.
- Added the seven-step project runbook, research/shared guides, an explicit
  dependency list for the verification environment and proposed ADR-0020.
  `uv.lock` and the core dependency contract remain unchanged.

OOF orchestration is in PROJECT because it produces the report's OOF predictions.
The existing runner also calls CCLA fit/report code in RESEARCH, and its verified
cache schema includes CCLA features. The mixed historical benchmark remains in
RESEARCH because it includes Graph Cut/Robust CCLA and oracle paths. Project
analyses consume its saved outputs. Removing these dependencies would redesign
the historical protocol, so the runbook documents them explicitly.

## Preservation and verification

The machine-readable [migration manifest](scripts_migration.json) records every
old/new path, original checkout SHA-256 and computation fingerprint. Fingerprints
are independently checked against the base Git commit. Normalization is limited
to documented imports, paths, subprocess launching, equivalent local naming,
lambda-to-function syntax, explicit `strict=False`, and separately verified I/O
extraction. All remaining arithmetic, control flow, defaults, assertions and
output field names stay in the comparison. This supports structural equivalence;
it does not establish floating-point replay across hardware or package versions.

Original tracked configs/reports were byte-identical before/after locally. The
committed regression check normalizes CRLF/LF for portability across Git checkouts.
Computation hashes also ignore Python 3.12's empty AST `type_params` field and
were checked with both Python 3.11 and 3.12.

First-pass checks (before the additional consolidation):

| Check | Result |
|---|---|
| Baseline core pytest before migration | 76 passed, 7 skipped (optional dependencies absent) |
| Expanded CPU suite | 121 passed, 2 skipped; skips are POSIX resume/lock tests on Windows |
| Original/current computation fingerprints | All 52 match; also verified against base Git source |
| Imports / CLI help | 54 modules and 40 CLI `--help` invocations passed, offline |
| Graph Cut synthetic self-test | 3 passed |
| Historical benchmark synthetic self-test | 3 passed; no real historical data used |
| Ruff lint / format | Full repository passed |
| Syntax and notebooks | Scripts/tests compiled; all 30 notebook code cells parsed, not executed |
| Infrastructure entry points | Report generation to scratch output and training dry-run passed |
| Governance with review-ready PR metadata | Zero hard failures, zero warnings; three Lead review notices remain |

Verification used Python 3.12.13 and torch 2.8.0+cpu in a separate ignored
`.venv-refactor`, since the pre-existing `.venv` referenced a missing interpreter.
`requirements-unet.txt` pins the direct packages used for this check, not the
historical training environment or every transitive package. Exact local logs and
the full environment snapshot are in ignored `outputs/refactor-audit/`.

Run checks from a configured environment:

```bash
python -m pytest -q
ruff check .
ruff format --check .
python -m compileall -q scripts tests
python -m scripts.SCRIPT_PROJECT.repository check
python -m scripts.SCRIPT_RESEARCH.adapt_graph_cut self-test
python -m scripts.SCRIPT_RESEARCH.evaluate_method_benchmark self-test
```

## Consolidation verification

The manifest retains the first-pass computation hashes. Before deriving the
consolidation guards, all 52 first-pass snapshots were checked against those
hashes. For merged files, every computational top-level statement is compared
individually: function/class bodies, decorators, defaults and constants remain
covered. The documented adaptations are identifier disambiguation, optional
`argv` forwarding in CLI handlers and removal of a module qualifier after merging.
Module descriptions, imports and launch footers are excluded from these statement
guards and are covered by import/CLI checks. Unmerged modules retain whole-module
checks. The deleted unavailable stub is recorded explicitly, not claimed preserved.

Final consolidation checks:

| Check | Result |
|---|---|
| CPU pytest, including computation/config preservation | 122 passed, 2 POSIX-only tests skipped on Windows |
| Imported names in the consolidated modules | 229 bindings checked, zero conflicts |
| Imports / CLI help | All 41 implementation modules and 44 root/subcommand help invocations passed offline |
| Graph Cut / historical benchmark synthetic self-tests | 3 + 3 passed; no real-data inference |
| Ruff lint and formatting / compilation | Passed for the full repository / scripts and tests |
| Repository report and configuration preflight | Passed with scratch output and `--dry-run` |
| Governance | Zero hard failures, zero warnings; three Lead review notices |
| Notebooks / Git whitespace | All 30 code cells parsed, not executed; `git diff --check` passed |

Local detailed logs live in ignored `outputs/consolidation-audit/`; earlier logs
remain separately available. Final modules: PROJECT 22, RESEARCH 14, shared 5.

## Artifact reuse and source-hash compatibility

No old artifact is rewritten or deleted. Saved metrics/curves and stateless
analyses can be reused with their original provenance inputs. Selected checkpoint
evaluation still checks checkpoint hashes, model shape and its own recipe gates.
Changing package paths/formatting changes source hashes even when the computation
is equivalent. In particular:

| Consumer | Consequence |
|---|---|
| Trainer `--resume` | Requires original full config and trainer/loader/SMA hashes |
| OOF/LOEO plan → train/export | Old source-pinned plans may reject the new checkout |
| Frozen EoA validation → test / Flip TTA lock | Code identity checks remain strict |
| Historical benchmark cache → predict → score | Requires its frozen source/input/checkpoint identities |
| Saved-table analyses | Can reuse compatible archived tables/caches, still validating input locks |

For a rejected historical run, use its original source snapshot in a separate
checkout. Do not change hashes, remove guards or relabel an artifact as generated
by this refactor. New experiments need a new run/config/source record. A migration
manifest is an audit aid, not permission to bypass a frozen execution gate.

## Status and unresolved limitations

This table records the refactor handoff. The later [local reproduction check](KURO_REPRODUCTION.md)
locates the archived 15-epoch generator and the three OOF audit files, and verifies
planning and saved-result audit on the research machine.

| Item | Status / limitation |
|---|---|
| Script reorganization, imports, docs, shared I/O | Implemented and CPU-tested; not merged/integrated |
| Real-data metric equivalence | Not experimentally validated here; artifacts unavailable by user confirmation |
| GPU training/inference and Linux locks | Not executed; two resume tests skipped on Windows |
| 20-epoch checkpoint diagnostics | Implemented; full paired historical test coverage unavailable. Handoff records 120 validation rows and six test pairs; keep missing cells empty |
| 15-epoch diagnostic generator | Original artifact location documented; complete generator absent from current checkout |
| OOF planning from scratch | Blocked without the three external audit files; their generator is absent |
| Exact historical retraining | Trainer/SMA snapshots and full original environment not fully recoverable from supplied checkout |
| Robust CCLA / refinement / Optuna / Mixup | Some historical mentions/consumers remain; no missing implementation was invented |
| CORAL / TerraMind pipeline | Proposed interfaces/skeletons, not a completed experiment pipeline |
| Spatial independence | Preserve official splits, report footprint scope; parent-scene independence unverified |
| Historical test reuse | Exploratory with test-set erosion, never an untouched final test |
| ADR-0020 / scientific approval | Proposed; @tungvoi38 review required before integration |

## Review-ready PR metadata

Responsible developer identity was not supplied. No agent/session identifier was
invented. The task itself is the specification; no GitHub issue/PR was created.

```yaml governance
responsible_developer: unknown
agent_tool: OpenAI Codex
agent_model: GPT-6 family; exact model variant not available
agent_session: not available
related_issue: user-task-scripts-structural-refactor-2026-11-29
commits: uncommitted worktree based on 738c30e4778242ea183f7de90e1f61504a3d1b05
decision_level: L2
architecture_impact: package layout and entry points only; see ADR-0020
adrs: [ADR-0020]
lead_review: required
experiment_impact: existing computations and recipes preserved; source-hash changes prevent transparent resume of frozen historical runs
```

## Naming standard (2026-11-30)

At the user's request, renamed 33 implementation modules and five matching test
files. No additional modules were added or removed: the total remains 41.

- CLI files use `verb_subject.py`: `train_model`, `evaluate_checkpoint`,
  `evaluate_erm`, `analyze_eoa`, `adapt_iw_iou`, `run_crossfit_ccla`.
- Library files use descriptive nouns: `dataset_kuro`, `augmentation_classmix`,
  `model_sma`, `prediction_cache`, `bias_objectives`, `ccla_analysis`.
- Avoid repeating `unet` in every filename; the trainer still implements U-Net.
  Preserve method distinctions such as EoA, CCLA, IW-IoU, LOEO and Flip TTA.
- Keep the requested PROJECT/RESEARCH/shared grouping and existing subcommands.
  Imports, subprocess entry points, CI, notebooks, test references and active
  documentation now use the current names.
- Historical source-hash keys and frozen artifacts retain their identities.
  `SOURCE_ALIASES` maps those keys to actual current files; source-hash locks still
  reject mismatched historical snapshots. Old names in this audit and provenance
  manifests are deliberate, not executable compatibility modules.

Computation guards reverse only the recorded module/path renames before comparing
the prior fingerprints; no expected computation hashes were regenerated.
Verification logs for this stage are under ignored `outputs/naming-audit/`.

The final naming-stage CPU suite passed 122 tests; two POSIX-only tests were
skipped on Windows. Ruff lint/format, compilation, report/preflight checks and
both synthetic self-test groups passed. Configs, historical reports, `pyproject.toml`
and `uv.lock` are unchanged. The remaining old flat paths in historical ADRs
refer to implementations already absent before this task; they are not renamed
into fabricated replacements. This stage remains uncommitted on the feature
branch; no training, experiment validation, push or merge was performed.
All 41 module imports and 44 root/subcommand `--help` invocations passed offline;
30 notebook code cells parsed successfully (not executed). No stale executable
references to the renamed modules remain in scripts, notebooks or workflows.

### Renamed implementation modules

| Previous path | Current path |
|---|---|
| scripts/SCRIPT_PROJECT/ablate_unet_bias_crossfitting.py | scripts/SCRIPT_PROJECT/ablate_bias_crossfitting.py |
| scripts/SCRIPT_PROJECT/adapt_unet_iw_iou.py | scripts/SCRIPT_PROJECT/adapt_iw_iou.py |
| scripts/SCRIPT_PROJECT/analyze_unet_model_threshold_robustness.py | scripts/SCRIPT_PROJECT/analyze_model_threshold_robustness.py |
| scripts/SCRIPT_PROJECT/analyze_unet_sar_threshold_robustness.py | scripts/SCRIPT_PROJECT/analyze_sar_threshold_robustness.py |
| scripts/SCRIPT_PROJECT/analyze_unet_threshold_sensitivity.py | scripts/SCRIPT_PROJECT/analyze_threshold_sensitivity.py |
| scripts/SCRIPT_PROJECT/audit_unet_checkpoint_instability.py | scripts/SCRIPT_PROJECT/audit_checkpoint_instability.py |
| scripts/SCRIPT_PROJECT/audit_unet_historical_test.py | scripts/SCRIPT_PROJECT/audit_historical_test.py |
| scripts/SCRIPT_PROJECT/audit_unet_iw_iou.py | scripts/SCRIPT_PROJECT/audit_iw_iou.py |
| scripts/SCRIPT_PROJECT/bootstrap_unet_events.py | scripts/SCRIPT_PROJECT/bootstrap_events.py |
| scripts/SCRIPT_PROJECT/diagnose_unet_event_gap.py | scripts/SCRIPT_PROJECT/diagnose_event_gap.py |
| scripts/SCRIPT_PROJECT/evaluate_unet.py | scripts/SCRIPT_PROJECT/evaluate_checkpoint.py |
| scripts/SCRIPT_PROJECT/evaluate_unet_eoa.py | scripts/SCRIPT_PROJECT/evaluate_eoa.py |
| scripts/SCRIPT_PROJECT/evaluate_unet_eoa_diagnostics.py | scripts/SCRIPT_PROJECT/analyze_eoa.py |
| scripts/SCRIPT_PROJECT/evaluate_unet_eoa_flip_tta.py | scripts/SCRIPT_PROJECT/evaluate_eoa_flip_tta.py |
| scripts/SCRIPT_PROJECT/evaluate_unet_erm.py | scripts/SCRIPT_PROJECT/evaluate_erm.py |
| scripts/SCRIPT_PROJECT/evaluate_unet_oof_source_reference.py | scripts/SCRIPT_PROJECT/evaluate_oof_source_reference.py |
| scripts/SCRIPT_PROJECT/report_unet.py | scripts/SCRIPT_PROJECT/report_runs.py |
| scripts/SCRIPT_PROJECT/run_ccla_crossfit.py | scripts/SCRIPT_PROJECT/run_crossfit_ccla.py |
| scripts/SCRIPT_PROJECT/run_ccla_crossfit_eoa.py | scripts/SCRIPT_PROJECT/run_crossfit_ccla_eoa.py |
| scripts/SCRIPT_PROJECT/train_unet.py | scripts/SCRIPT_PROJECT/train_model.py |
| scripts/SCRIPT_RESEARCH/adapt_unet_event_bias.py | scripts/SCRIPT_RESEARCH/adapt_event_bias.py |
| scripts/SCRIPT_RESEARCH/adapt_unet_expected_iou.py | scripts/SCRIPT_RESEARCH/adapt_expected_iou.py |
| scripts/SCRIPT_RESEARCH/adapt_unet_graph_cut.py | scripts/SCRIPT_RESEARCH/adapt_graph_cut.py |
| scripts/SCRIPT_RESEARCH/adapt_unet_local_context.py | scripts/SCRIPT_RESEARCH/adapt_local_context.py |
| scripts/SCRIPT_RESEARCH/adapt_unet_temporal_control.py | scripts/SCRIPT_RESEARCH/adapt_temporal_control.py |
| scripts/SCRIPT_RESEARCH/audit_unet_bias_failures.py | scripts/SCRIPT_RESEARCH/audit_bias_failures.py |
| scripts/SCRIPT_RESEARCH/diagnose_unet_patch_gating.py | scripts/SCRIPT_RESEARCH/diagnose_patch_gating.py |
| scripts/SCRIPT_RESEARCH/diagnose_unet_spatial_oracle.py | scripts/SCRIPT_RESEARCH/diagnose_spatial_oracle.py |
| scripts/SCRIPT_RESEARCH/evaluate_unet_best_methods_test.py | scripts/SCRIPT_RESEARCH/evaluate_method_benchmark.py |
| scripts/SCRIPT_RESEARCH/kuro_augmentation.py | scripts/SCRIPT_RESEARCH/augmentation_classmix.py |
| scripts/SCRIPT_RESEARCH/run_unet_loeo.py | scripts/SCRIPT_RESEARCH/run_loeo.py |
| scripts/shared/kuro_dataset.py | scripts/shared/dataset_kuro.py |
| scripts/shared/unet_sma.py | scripts/shared/model_sma.py |

## Portability review of the runbook (2026-11-30)

User task: verify that another machine's operator knows which paths to change.
The prior examples exposed shell variables but did not sufficiently distinguish
CLI inputs from absolute paths embedded in frozen selections/configs. The runbook
now documents prerequisites by task, repo/WSL setup, editable path variables,
per-command relocation limits, a guarded read-only bind-mount example, top-level
and embedded-selection path checks, output handling and common failure modes.
Research documentation also identifies its checkout-relative artifact constants.
Changing environment variables does not rewrite frozen artifact paths or hashes.

Code review found the renamed loader's hash producer returns `dataset_kuro.py`
while Vanilla audit still indexed `kuro_dataset.py`. Corrected that lookup and
added a regression test reaching the producer/consumer boundary without external
artifacts. The computation normalizer now reverses recorded basename renames as
well as qualified paths; prior computation digests were not regenerated. Metrics,
training, configs, frozen hashes and source-identity checks remain unchanged.

Executed: 123 pytest tests passed, two POSIX-only tests skipped on Windows;
repository Ruff lint/format and Git whitespace checks passed. Parsed 25 Bash
documentation blocks with Git Bash `-n` and three Python heredocs with `ast.parse`.
No documented install/mount/training command was executed. No data, checkpoint,
GPU replay or other-machine end-to-end validation was available. Source snapshots
and external OOF audit inputs remain prerequisites, not reconstructed evidence.
Syntax-check logs are in ignored `outputs/reproducibility-audit/`.

## Complete old–new mapping

Original checkout to current files; deleted placeholders are explicit.

| Old | New |
|---|---|
| scripts/ablate_unet_bias_crossfitting.py | scripts/SCRIPT_PROJECT/ablate_bias_crossfitting.py |
| scripts/adapt_unet_event_bias.py | scripts/SCRIPT_RESEARCH/adapt_event_bias.py |
| scripts/adapt_unet_expected_iou.py | scripts/SCRIPT_RESEARCH/adapt_expected_iou.py |
| scripts/adapt_unet_graph_cut.py | scripts/SCRIPT_RESEARCH/adapt_graph_cut.py |
| scripts/adapt_unet_iw_iou.py | scripts/SCRIPT_PROJECT/adapt_iw_iou.py |
| scripts/adapt_unet_local_context.py | scripts/SCRIPT_RESEARCH/adapt_local_context.py |
| scripts/adapt_unet_temporal_control.py | scripts/SCRIPT_RESEARCH/adapt_temporal_control.py |
| scripts/analyze_runs.py | scripts/SCRIPT_PROJECT/report_runs.py |
| scripts/analyze_unet_model_threshold_robustness.py | scripts/SCRIPT_PROJECT/analyze_model_threshold_robustness.py |
| scripts/analyze_unet_sar_threshold_robustness.py | scripts/SCRIPT_PROJECT/analyze_sar_threshold_robustness.py |
| scripts/analyze_unet_threshold_sensitivity.py | scripts/SCRIPT_PROJECT/analyze_threshold_sensitivity.py |
| scripts/audit_ccla_scalar_bias.py | scripts/SCRIPT_PROJECT/audit_ccla_scalar_bias.py |
| scripts/audit_unet_bias_failures.py | scripts/SCRIPT_RESEARCH/audit_bias_failures.py |
| scripts/audit_unet_checkpoint_instability.py | scripts/SCRIPT_PROJECT/audit_checkpoint_instability.py |
| scripts/audit_unet_historical_test.py | scripts/SCRIPT_PROJECT/audit_historical_test.py |
| scripts/audit_unet_iw_iou.py | scripts/SCRIPT_PROJECT/audit_iw_iou.py |
| scripts/bootstrap_unet_events.py | scripts/SCRIPT_PROJECT/bootstrap_events.py |
| scripts/ccla_crossfit_analysis.py | scripts/SCRIPT_RESEARCH/ccla_analysis.py |
| scripts/ccla_crossfit_cache.py | scripts/shared/prediction_cache.py |
| scripts/ccla_crossfit_protocol.py | scripts/shared/splits.py |
| scripts/ccla_eoa_cache.py | scripts/shared/prediction_cache.py |
| scripts/ccla_eoa_reports.py | scripts/SCRIPT_RESEARCH/ccla_analysis.py |
| scripts/check_governance.py | scripts/SCRIPT_PROJECT/repository.py |
| scripts/diagnose_sar_scattering.py | scripts/SCRIPT_RESEARCH/diagnose_sar_scattering.py |
| scripts/diagnose_unet_event_gap.py | scripts/SCRIPT_PROJECT/diagnose_event_gap.py |
| scripts/diagnose_unet_patch_gating.py | scripts/SCRIPT_RESEARCH/diagnose_patch_gating.py |
| scripts/diagnose_unet_spatial_oracle.py | scripts/SCRIPT_RESEARCH/diagnose_spatial_oracle.py |
| scripts/download_data.py | scripts/SCRIPT_PROJECT/repository.py |
| scripts/evaluate.py | Removed: unavailable placeholder |
| scripts/evaluate_unet.py | scripts/SCRIPT_PROJECT/evaluate_checkpoint.py |
| scripts/evaluate_unet_best_methods_test.py | scripts/SCRIPT_RESEARCH/evaluate_method_benchmark.py |
| scripts/evaluate_unet_eoa.py | scripts/SCRIPT_PROJECT/evaluate_eoa.py |
| scripts/evaluate_unet_eoa_diagnostics.py | scripts/SCRIPT_PROJECT/analyze_eoa.py |
| scripts/evaluate_unet_eoa_flip_tta.py | scripts/SCRIPT_PROJECT/evaluate_eoa_flip_tta.py |
| scripts/evaluate_unet_online_ensemble.py | scripts/SCRIPT_PROJECT/evaluate_erm.py |
| scripts/evaluate_unet_oof_source_reference.py | scripts/SCRIPT_PROJECT/evaluate_oof_source_reference.py |
| scripts/evaluate_unet_vanilla.py | scripts/SCRIPT_PROJECT/evaluate_erm.py |
| scripts/generate_report.py | scripts/SCRIPT_PROJECT/repository.py |
| scripts/inspect_data.py | scripts/SCRIPT_PROJECT/repository.py |
| scripts/kuro_augmentation.py | scripts/SCRIPT_RESEARCH/augmentation_classmix.py |
| scripts/kuro_dataset.py | scripts/shared/dataset_kuro.py |
| scripts/loeo_splits.py | scripts/shared/splits.py |
| scripts/report_unet_ablation.py | scripts/SCRIPT_PROJECT/report_runs.py |
| scripts/run_ccla_crossfit.py | scripts/SCRIPT_PROJECT/run_crossfit_ccla.py |
| scripts/run_ccla_crossfit_eoa.py | scripts/SCRIPT_PROJECT/run_crossfit_ccla_eoa.py |
| scripts/run_unet_loeo.py | scripts/SCRIPT_RESEARCH/run_loeo.py |
| scripts/train.py | scripts/SCRIPT_PROJECT/repository.py |
| scripts/train_unet.py | scripts/SCRIPT_PROJECT/train_model.py |
| scripts/unet_bias_objectives.py | scripts/SCRIPT_RESEARCH/bias_objectives.py |
| scripts/unet_conservative_expected_iou.py | scripts/SCRIPT_RESEARCH/adapt_expected_iou.py |
| scripts/unet_otsu_delta.py | scripts/SCRIPT_RESEARCH/bias_objectives.py |
| scripts/unet_sma.py | scripts/shared/model_sma.py |

## Final scripts tree

```text
scripts/
  __init__.py
  SCRIPT_PROJECT/
    __init__.py
    ablate_bias_crossfitting.py
    adapt_iw_iou.py
    analyze_eoa.py
    analyze_model_threshold_robustness.py
    analyze_sar_threshold_robustness.py
    analyze_threshold_sensitivity.py
    audit_ccla_scalar_bias.py
    audit_checkpoint_instability.py
    audit_historical_test.py
    audit_iw_iou.py
    bootstrap_events.py
    diagnose_event_gap.py
    evaluate_checkpoint.py
    evaluate_eoa.py
    evaluate_eoa_flip_tta.py
    evaluate_erm.py
    evaluate_oof_source_reference.py
    README.md
    report_runs.py
    repository.py
    run_crossfit_ccla.py
    run_crossfit_ccla_eoa.py
    train_model.py
  SCRIPT_RESEARCH/
    __init__.py
    adapt_event_bias.py
    adapt_expected_iou.py
    adapt_graph_cut.py
    adapt_local_context.py
    adapt_temporal_control.py
    audit_bias_failures.py
    augmentation_classmix.py
    bias_objectives.py
    ccla_analysis.py
    diagnose_patch_gating.py
    diagnose_sar_scattering.py
    diagnose_spatial_oracle.py
    evaluate_method_benchmark.py
    README.md
    run_loeo.py
  shared/
    __init__.py
    dataset_kuro.py
    model_sma.py
    prediction_cache.py
    README.md
    splits.py
    utils.py
```
