"""Reuse the verified OOF split and bind newly trained full20 checkpoints to it."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.SCRIPT_PROJECT.check_reproduction import AUDIT_HASHES, SEEDS
from scripts.SCRIPT_PROJECT.evaluate_eoa import digest
from scripts.SCRIPT_PROJECT.run_crossfit_ccla_eoa import full_member
from scripts.shared.dataset_kuro import RAW_SHA256, REVISION, read_metadata, verify_raw
from scripts.shared.splits import FOLDS, development, footprint_neighbors, split_rows, verify_plan
from scripts.shared.utils import read_json, write_csv


SPLIT_FILES = ("proposed_train_crossfit_manifest.json", "proposed_validation_scope.json")


def build_split_inputs(raw):
    verify_raw(raw)
    frame = read_metadata(raw)
    dev, events = development(frame)
    train = split_rows(frame, "train")
    sizes = train.groupby("actid").size().to_dict()
    held = {fold: [] for fold in FOLDS}
    loads = dict.fromkeys(FOLDS, 0)
    for event in sorted(events["train"], key=lambda e: (-sizes[e], e)):
        fold = min((f for f in FOLDS if len(held[f]) < 9), key=lambda f: (loads[f], f))
        held[fold].append(event)
        loads[fold] += sizes[event]
    ids = train["tortilla:id"].astype(str).tolist()
    nearby = footprint_neighbors(train)
    folds = []
    for fold, holdout in held.items():
        target = {i for i, e in enumerate(train.actid) if e in holdout}
        purged = {j for i in target for j in nearby[i]} - target
        folds.append(dict(
            fold=fold, holdout_events=sorted(holdout),
            source_events=sorted(events["train"] - set(holdout)),
            holdout_patch_ids=[ids[i] for i in sorted(target)],
            excluded_overlap_patch_ids=[ids[i] for i in sorted(purged)],
            source_patch_ids=[p for i, p in enumerate(ids) if i not in target | purged],
        ))
    roles = dev["tortilla:data_split"].to_numpy()
    dev_ids = dev["tortilla:id"].astype(str).tolist()
    selected = [
        dev_ids[i] for i, near in enumerate(footprint_neighbors(dev))
        if roles[i] == "validation" and not (roles[near] == "train").any()
    ]
    plan = dict(dataset_sha256=RAW_SHA256, dataset_revision=REVISION,
                split="official train only", folds=folds)
    scope = dict(retain_full_train=dict(primary_validation_patch_ids=selected))
    verify_plan(frame, plan, scope)
    return dict(zip(SPLIT_FILES, (plan, scope), strict=True))


def prepare(audit, runs, out, *, raw=None):
    split_files = {}
    if audit is None:
        split_files = {
            name: (json.dumps(data, indent=2) + "\n").encode()
            for name, data in build_split_inputs(raw).items()
        }
    else:
        for name in SPLIT_FILES:
            data = (audit / name).read_bytes()
            split_files[name] = data
            if hashlib.sha256(data).hexdigest() != AUDIT_HASHES[name]:
                raise ValueError(f"OOF split does not match the original audit: {audit / name}")

    checkpoints = []
    identity = None
    for seed in SEEDS:
        run = runs / f"{runs.name}-seed{seed}"
        cfg = read_json(run / "config.json")
        summary = read_json(run / "summary.json")
        if (
            cfg["run_id"] != run.name
            or cfg["val_split"] != "validation"
            or cfg["selection"] != "pooled_miou"
            or summary["completed_epochs"] != 20
            or (raw is not None and Path(cfg["raw"]).resolve() != raw)
        ):
            raise ValueError(f"Expected a completed full20 validation run: {run}")
        current_identity = {
            key: value for key, value in cfg.items() if key not in {"run_id", "seed", "gpu"}
        }
        if identity is None:
            identity = current_identity
        elif identity != current_identity:
            raise ValueError(f"Full20 training configuration differs across seeds: {run}")
        path = run / "checkpoints/epoch_020.pt"
        record = {"seed": seed, "checkpoint": str(path), "sha256": digest(path)}
        member = full_member(record)
        checkpoints.append({**member, "bytes": path.stat().st_size})

    out.mkdir(parents=True, exist_ok=False)
    for name, data in split_files.items():
        (out / name).write_bytes(data)
    write_csv(out / "full_train_epoch20_checkpoints.csv", checkpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audit", type=Path, help="Original OOF split audit")
    source.add_argument("--raw", type=Path, help="Regenerate splits from the pinned raw archive")
    parser.add_argument("--runs", required=True, type=Path, help="Parent of the three full20 runs")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.audit, args.runs.resolve(), args.out, raw=args.raw.resolve() if args.raw else None)
    print(f"Prepared OOF planning inputs: {args.out}")


if __name__ == "__main__":
    main()
