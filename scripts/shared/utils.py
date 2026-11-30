"""Shared table I/O, source-file provenance paths and small CLI dispatch."""

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


GROUPS = ("SCRIPT_PROJECT", "SCRIPT_RESEARCH", "shared")

# Historical provenance keys resolve to the one current implementation.
# These are file locations, never aliases for an old source digest.
SOURCE_ALIASES = {
    "check_governance.py": "repository.py",
    "generate_report.py": "repository.py",
    "train.py": "repository.py",
    "download_data.py": "repository.py",
    "inspect_data.py": "repository.py",
    "report_unet_ablation.py": "report_runs.py",
    "analyze_runs.py": "report_runs.py",
    "evaluate_unet_vanilla.py": "evaluate_erm.py",
    "evaluate_unet_online_ensemble.py": "evaluate_erm.py",
    "paths.py": "utils.py",
    "io.py": "utils.py",
    "loeo_splits.py": "splits.py",
    "ccla_crossfit_protocol.py": "splits.py",
    "ccla_crossfit_cache.py": "prediction_cache.py",
    "ccla_eoa_cache.py": "prediction_cache.py",
    "unet_otsu_delta.py": "bias_objectives.py",
    "unet_bias_objectives.py": "bias_objectives.py",
    "unet_conservative_expected_iou.py": "adapt_expected_iou.py",
    "ccla_crossfit_analysis.py": "ccla_analysis.py",
    "ccla_eoa_reports.py": "ccla_analysis.py",
    "ablate_unet_bias_crossfitting.py": "ablate_bias_crossfitting.py",
    "adapt_unet_iw_iou.py": "adapt_iw_iou.py",
    "analyze_unet_model_threshold_robustness.py": "analyze_model_threshold_robustness.py",
    "analyze_unet_sar_threshold_robustness.py": "analyze_sar_threshold_robustness.py",
    "analyze_unet_threshold_sensitivity.py": "analyze_threshold_sensitivity.py",
    "audit_unet_checkpoint_instability.py": "audit_checkpoint_instability.py",
    "audit_unet_historical_test.py": "audit_historical_test.py",
    "audit_unet_iw_iou.py": "audit_iw_iou.py",
    "bootstrap_unet_events.py": "bootstrap_events.py",
    "diagnose_unet_event_gap.py": "diagnose_event_gap.py",
    "evaluate_unet_eoa.py": "evaluate_eoa.py",
    "evaluate_unet_eoa_diagnostics.py": "analyze_eoa.py",
    "evaluate_unet_eoa_flip_tta.py": "evaluate_eoa_flip_tta.py",
    "evaluate_unet_erm.py": "evaluate_erm.py",
    "evaluate_unet_oof_source_reference.py": "evaluate_oof_source_reference.py",
    "adapt_unet_event_bias.py": "adapt_event_bias.py",
    "adapt_unet_expected_iou.py": "adapt_expected_iou.py",
    "adapt_unet_graph_cut.py": "adapt_graph_cut.py",
    "adapt_unet_local_context.py": "adapt_local_context.py",
    "adapt_unet_temporal_control.py": "adapt_temporal_control.py",
    "audit_unet_bias_failures.py": "audit_bias_failures.py",
    "diagnose_unet_patch_gating.py": "diagnose_patch_gating.py",
    "diagnose_unet_spatial_oracle.py": "diagnose_spatial_oracle.py",
    "evaluate_unet_best_methods_test.py": "evaluate_method_benchmark.py",
    "run_unet_loeo.py": "run_loeo.py",
    "train_unet.py": "train_model.py",
    "evaluate_unet.py": "evaluate_checkpoint.py",
    "report_unet.py": "report_runs.py",
    "run_ccla_crossfit.py": "run_crossfit_ccla.py",
    "run_ccla_crossfit_eoa.py": "run_crossfit_ccla_eoa.py",
    "kuro_dataset.py": "dataset_kuro.py",
    "kuro_augmentation.py": "augmentation_classmix.py",
    "unet_sma.py": "model_sma.py",
}


def source_path(name):
    """Resolve a unique script basename; missing or ambiguous sources fail closed."""
    if Path(name).name != name or not name.endswith(".py"):
        raise ValueError(f"Expected a Python source basename: {name}")
    name = SOURCE_ALIASES.get(name, name)
    matches = [REPO / "scripts" / group / name for group in GROUPS]
    matches = [path for path in matches if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one source file for {name}: {matches}")
    return matches[0]


def dispatch_cli(commands, description):
    """Select a workflow; leave its arguments and help to its original parser."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("command", choices=commands)
    selected = parser.parse_args(sys.argv[1:2])
    return commands[selected.command](sys.argv[2:])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
