"""Check the local Kuro Siwo report inputs without starting MLflow or inference."""

import argparse
import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scripts.shared.utils import REPO, read_csv, read_json

FULL_RUN = "a3-pre-variability-eoa-full20-dBl4IU"
PILOT_RUN = "a3-ccla-crossfit-pilot-k4h5Au"
OOF_RUN = "a3-ccla-crossfit-eoa-i6QSLo"
HISTORICAL_RUN = "a3-best-methods-test-bhrsk8"
AUDIT_DIR = "a3-ccla-crossfit-audit-1nLYTP"
RAW_HASH = "4830fe6f23bf9750dee0c765850724b55026bf5d47cb67162d3ef7dcb04c3bbd"
AUDIT_HASHES = {
    "proposed_train_crossfit_manifest.json": (
        "67a4a9d5e86049258c6f828ca71fdbd799a986f66f77747c63e6a554c7014f4e"
    ),
    "proposed_validation_scope.json": (
        "29f2e465788c54eefc6bb68b70beb063f15d18273098eb8e792fe9543ddb9232"
    ),
    "full_train_epoch20_checkpoints.csv": (
        "35bdfbfcc5881d986aff9c6239c89fc7825d588505fab5275914bb8d7652fa6e"
    ),
}
SEEDS = (42, 43, 44)
VANILLA_RUN = "vanilla-erm-vanilla-erm-validation-vFYh6v"
FLIP_RECIPE = REPO / "configs/experiments/unet_a3_eoa_flip_tta.json"
DIAGNOSTICS = "eoa_checkpoint_selection_a3-eoa-20261122-103709-e87dffdb/diagnostics_DIAGNOSTIC_ONLY"


def check_file(path, *, sha256=None, size=None):
    with path.open("rb") as stream:
        if size is not None and path.stat().st_size != size:
            raise ValueError(f"Unexpected file size: {path}")
        if sha256 is not None and hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch: {path}")


def check_inputs(kuro, runs, artifacts, verify_large_files):
    raw = kuro / "raw/geobench_kuro_siwo.tortilla"
    full = kuro / "eoa" / FULL_RUN
    audit = runs / AUDIT_DIR
    check_file(raw, sha256=RAW_HASH if verify_large_files else None, size=7_529_588_233)
    for name, sha256 in AUDIT_HASHES.items():
        check_file(audit / name, sha256=sha256)

    recipe = read_json(FLIP_RECIPE)
    selection_path = full / "comparison/selection.json"
    check_file(selection_path, sha256=recipe["selection_sha256"])
    frozen_selection = Path(recipe["selection"])
    if frozen_selection.resolve() != selection_path.resolve():
        check_file(frozen_selection, sha256=recipe["selection_sha256"])
    selection = read_json(selection_path)
    if Path(selection["protocol"]["training"]["raw"]).resolve() != raw.resolve():
        raise ValueError(f"Selection refers to a different raw archive: {raw}")
    for group in ("online", "sma"):
        members = selection[group]
        if tuple(sorted(member["seed"] for member in members)) != SEEDS:
            raise ValueError(f"Expected seeds 42, 43 and 44 in {group} selection")
    for member in [selection["original_erm"], *selection["online"], *selection["sma"]]:
        check_file(
            Path(member["checkpoint"]),
            sha256=member["sha256"] if verify_large_files else None,
        )
    for member in read_csv(audit / "full_train_epoch20_checkpoints.csv"):
        check_file(
            Path(member["checkpoint"]),
            sha256=member["sha256"] if verify_large_files else None,
            size=int(member["bytes"]),
        )

    for root in (kuro / PILOT_RUN, kuro / OOF_RUN):
        for name in ("frozen_config.json", "validation_manifest.json", "results/summary.csv"):
            check_file(root / name)
        for fold in (1, 2, 3):
            check_file(root / f"fold-{fold}/split_manifest.json")
    check_file(kuro / OOF_RUN / "fit/oof_patch_curves.npz")
    for name in (
        "frozen_config.json",
        "test_manifest.json",
        "test_bias_lock.json",
        "test_predictions_lock.json",
        "results/event_confusions.npz",
        "results/event_metrics.csv",
        "results/summary.csv",
    ):
        check_file(kuro / HISTORICAL_RUN / name)
    check_file(runs / "a3-11ch-ablation-yd6pBu/results/ablation.csv")
    check_file(artifacts / "a3-eoa-flip-tta-q8H1dB/results/validation_comparison.csv")
    for name in ("frozen_config.json", "metrics_by_seed.csv", "mean_std.csv"):
        check_file(artifacts / "vanilla-erm-validation-vFYh6v" / VANILLA_RUN / name)
    check_file(
        artifacts / DIAGNOSTICS / "checkpoint_diagnostics.py",
        sha256="47896f7b8230850b9ccf7176d8253b22c99bbcc4e874f9075f2aec4464ecdf17",
    )
    check_file(
        kuro / "eoa/a3-eoa-20261122-103709-e87dffdb/requirements.txt",
        sha256="9f0cb952a724ffe51b113894b4c01f5ebdd8d42de01d076ca54f245aefee2aaf",
    )


def check_tracking(parent, run_names):
    database = parent / "mlflow.db"
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as connection:
        for name in run_names:
            run_id = (parent / name / "mlflow_run_id.txt").read_text(encoding="utf-8").strip()
            row = connection.execute(
                "SELECT name, status, artifact_uri FROM runs WHERE run_uuid = ?", (run_id,)
            ).fetchone()
            if row is None or row[:2] != (name, "FINISHED"):
                raise ValueError(f"Expected finished MLflow run {name} ({run_id}) in {database}")
            uri = urlsplit(row[2])
            if uri.scheme != "file" or uri.netloc:
                raise ValueError(f"Expected a local artifact URI for MLflow run {run_id}")
            metric = connection.execute(
                "SELECT 1 FROM latest_metrics WHERE run_uuid = ? LIMIT 1", (run_id,)
            ).fetchone()
            if metric is None:
                raise ValueError(f"No MLflow metrics for {name} ({run_id})")
            for filename in ("config.json", "history.csv", "summary.json"):
                check_file(Path(unquote(uri.path)) / filename)
            print(f"MLflow {name}: {run_id} FINISHED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kuro-root", type=Path, default=Path("/DATA/phun/kuro_siwo"))
    parser.add_argument("--runs", type=Path, default=REPO.parent / "run")
    parser.add_argument("--artifacts", type=Path, default=REPO.parent / "artifacts")
    parser.add_argument(
        "--verify-large-files", action="store_true", help="Hash raw and checkpoints"
    )
    args = parser.parse_args()

    kuro = args.kuro_root.resolve()
    try:
        check_inputs(kuro, args.runs, args.artifacts, args.verify_large_files)
        check_tracking(kuro / "eoa" / FULL_RUN, [f"{FULL_RUN}-seed{seed}" for seed in SEEDS])
        for fold in ("fold-1", "fold-2", "fold-3"):
            check_tracking(kuro / PILOT_RUN / fold, [f"{PILOT_RUN}-{fold}-seed42"])
            for seed in (43, 44):
                check_tracking(
                    kuro / OOF_RUN / fold / f"seed-{seed}", [f"{OOF_RUN}-{fold}-seed{seed}"]
                )
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Kuro Siwo input check failed: {error}\n")
    print("Report inputs and OOF audit checked.")
    if args.verify_large_files:
        print("Raw archive and ten checkpoint entries checked by SHA-256.")


if __name__ == "__main__":
    main()
