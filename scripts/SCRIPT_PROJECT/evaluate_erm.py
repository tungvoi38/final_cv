"""Validate individual Vanilla ERM checkpoints or their frozen online ensemble."""

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.SCRIPT_PROJECT.analyze_eoa import pr_curve, rank_pooled
from scripts.SCRIPT_PROJECT.evaluate_eoa import (
    FLIP_TTA_BASELINE,
    check_protocol,
    check_run,
    digest,
    evaluation_code_hashes,
    freeze_member,
    load_calibrated_selection,
    load_json,
    load_model,
    pre_variability_inputs,
    write_json,
)
from scripts.SCRIPT_PROJECT.evaluate_eoa import METRICS as ONLINE_METRICS
from scripts.SCRIPT_PROJECT.evaluate_eoa_flip_tta import (
    BIASES,
    FLIPS,
    ZERO,
    best_bias,
    collect,
    metrics,
    save_csv,
)
from scripts.SCRIPT_PROJECT.train_model import (
    FLOOD,
    IGNORE,
    N_CLASSES,
    flood_event_scores,
    move,
    scores,
    seed_everything,
)
from scripts.shared.dataset_kuro import CONFIG, KuroDataset, RawArchive, json_hash
from scripts.shared.utils import dispatch_cli, source_path, write_csv

METRICS = (
    "pooled_miou",
    "pooled_flood_iou",
    "pooled_flood_f1",
    "pooled_flood_precision",
    "pooled_flood_recall",
    "pooled_flood_ap",
    "event_macro_flood_iou",
    "event_flood_iou_std",
)


def audit_members(fresh_root=None):
    recipe = load_json(FLIP_TTA_BASELINE)
    reference_path = Path(recipe["selection"])
    if digest(reference_path) != recipe["selection_sha256"]:
        raise ValueError("Reference selection hash mismatch")
    reference = load_json(reference_path)
    protocol = reference["protocol"]
    check_protocol(protocol)
    if reference["selection_metric"] != "validation_pooled_miou":
        raise ValueError("Expected validation pooled mIoU selection")
    expected = protocol["training"] | protocol["member_training_overrides"]
    if evaluation_code_hashes()["dataset_kuro.py"] != expected["loader_sha256"]:
        raise ValueError("Installed loader differs from the frozen data pipeline")
    fresh_protocol = protocol | {"training": expected}
    members = []
    for original in reference["online"]:
        seed = original["seed"]
        reuse = fresh_root is None
        if reuse:
            run = Path(original["checkpoint"]).parent
        else:
            run = fresh_root / f"{fresh_root.name}-seed{seed}"
        cfg, summary, manifest_hash = check_run(run, fresh_protocol, averaged=reuse)
        if cfg["seed"] != seed or manifest_hash != reference["manifest_records_hash"]:
            raise ValueError(f"{run}: seed or dataset manifest mismatch")
        member = freeze_member(run, cfg, summary, kind="online" if reuse else "reference")
        member["input_channels"] = cfg["input_channels"]
        if reuse and member != original:
            raise ValueError(f"{run}: online checkpoint differs from the frozen selection")
        history = run / ("online_history.csv" if reuse else "history.csv")
        with history.open(newline="", encoding="utf-8") as stream:
            row = next(r for r in csv.DictReader(stream) if int(r["epoch"]) == member["epoch"])
        log = run.parent / f"{cfg['run_id']}.log"
        if not log.is_file() or not log.stat().st_size:
            raise ValueError(f"Missing training log: {log}")
        members.append((member, cfg, row, log))
    if tuple(m[0]["seed"] for m in members) != (42, 43, 44):
        raise ValueError("Expected one checkpoint for each seed 42, 43, 44")
    return reference_path, expected, members


def audit_new_members(root, seeds):
    """Validate new runs against each other and the loader that produced them."""
    shared = None
    members = []
    for seed in seeds:
        run = root / f"{root.name}-seed{seed}"
        cfg = load_json(run / "config.json")
        if (
            cfg["seed"] != seed
            or cfg["run_id"] != run.name
            or cfg["input_channels"] != 11
            or cfg["head"] != "a3"
            or cfg["train_split"] != "train"
            or cfg["val_split"] != "validation"
            or cfg["val_samples"] != 1000
            or cfg["loader_sha256"] != evaluation_code_hashes()["dataset_kuro.py"]
        ):
            raise ValueError(f"{run}: expected a completed A3 run with the installed loader")
        averaged = cfg.get("averaging") == "sma"
        recipe = {
            key: value
            for key, value in cfg.items()
            if key not in {"run_id", "seed", "gpu", "train_sample_ids_sha256"}
        }
        cfg, summary, manifest = check_run(
            run,
            {
                "training": recipe,
                "preprocess_hash": json_hash(CONFIG),
                "augmentation": {"d4": True, "sar_noise": False},
            },
            averaged=averaged,
        )
        if shared is None:
            shared = (recipe, manifest)
        elif shared != (recipe, manifest):
            raise ValueError(f"{run}: training recipe or dataset manifest differs across seeds")
        member = freeze_member(run, cfg, summary, kind="online" if averaged else "reference")
        member["input_channels"] = cfg["input_channels"]
        member["training_config_sha256"] = digest(run / "config.json")
        history = run / ("online_history.csv" if averaged else "history.csv")
        with history.open(newline="", encoding="utf-8") as stream:
            saved = next(
                row for row in csv.DictReader(stream) if int(row["epoch"]) == member["epoch"]
            )
        log = root / f"{run.name}.log"
        if not log.is_file() or not log.stat().st_size:
            raise ValueError(f"Missing training log: {log}")
        members.append((member, cfg, saved, log))
    return shared[0], members


def validation_summary(by_event, score_groups):
    if not by_event:
        raise ValueError("Validation contains no scored pixels")
    events = {event: flood_event_scores(cm) for event, cm in sorted(by_event.items())}
    ious = [r["flood_iou"] for r in events.values() if r["flood_iou"] is not None]
    if not ious:
        raise ValueError("No defined flood IoU on validation events")
    pooled = sum(by_event.values())
    _, _, _, ap = pr_curve(rank_pooled(score_groups))
    return dict(
        **scores(pooled),
        pooled_flood_ap=ap,
        event_macro_flood_iou=float(np.mean(ious)),
        event_flood_iou_std=float(np.std(ious, ddof=0)),
        n_events=len(events),
        n_scored_events=len(ious),
    ), events


def score_group(logits, target):
    # One-vs-rest flood margin, grouping exact ties for non-interpolated AP.
    margin = logits[:, FLOOD] - logits[:, :FLOOD].amax(dim=1)
    valid = target != IGNORE
    margin = margin[valid]
    if not margin.numel():
        return None
    if not torch.isfinite(margin).all():
        raise ValueError("Nonfinite validation flood margin")
    values, inverse, totals = np.unique(
        margin.cpu().numpy(), return_inverse=True, return_counts=True
    )
    positive = (target[valid] == FLOOD).cpu().numpy()
    positives = np.bincount(inverse[positive], minlength=len(values))
    return values, positives, totals


@torch.inference_mode()
def evaluate(model, loader, device):
    by_event, groups = {}, []
    model.eval()
    for batch in loader:
        x, target = move(batch, device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(pre_variability_inputs(x)[0])
        pred = logits.argmax(dim=1)
        group = score_group(logits.float(), target)
        if group is not None:
            groups.append(group)
        for i, raw_event in enumerate(batch["event_id"]):
            event = str(raw_event.item() if torch.is_tensor(raw_event) else raw_event)
            valid = target[i] != IGNORE
            code = target[i][valid] * N_CLASSES + pred[i][valid]
            cm = torch.bincount(code, minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES).cpu()
            by_event[event] = by_event.get(event, torch.zeros_like(cm)) + cm
    return validation_summary(by_event, groups)


def verify_metrics(metrics, saved):
    for key in (*METRICS, "n_events", "n_scored_events"):
        if key == "pooled_flood_ap":
            continue
        if not math.isclose(metrics[key], float(saved[key]), rel_tol=0, abs_tol=1e-9):
            raise ValueError(
                f"Recomputed {key}={metrics[key]} differs from checkpoint history ({saved[key]})"
            )


def evaluate_members(out, reference_path, expected, members, reuse):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the validation AMP protocol")
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    archive = RawArchive(expected["raw"])
    validation = KuroDataset(archive, "validation")
    frozen = {
        "run_id": out.name,
        "split": "validation",
        "selection": "validation_pooled_miou",
        "method": "vanilla_erm",
        "reference_selection": str(reference_path) if reference_path else None,
        "reference_selection_sha256": digest(reference_path) if reference_path else None,
        "weights_origin": "reused_online_erm_trajectory"
        if reuse
        else "standalone_vanilla_erm_training",
        "training": expected,
        "preprocessing": CONFIG,
        "evaluation_code_sha256": evaluation_code_hashes(),
        "augmentation": {"d4": True, "sar_noise": False},
        "sma": False,
        "eoa": False,
        "online_ensemble": False,
        "tta": False,
        "flood_logit_bias": 0.0,
        "dg": False,
        "ap": "pooled non-interpolated AP of float32 flood-minus-max-other logit margin",
        "std_ddof": 0,
        "evaluation_batch_size": expected["batch_size"],
        "evaluation_amp": True,
        "evaluator_sha256": digest(__file__),
        "members": [member for member, *_ in members],
    }
    write_json(out / "frozen_config.json", frozen)
    rows = []
    for member, cfg, saved, log in members:
        seed, epoch = member["seed"], member["epoch"]
        run_id = f"{out.name}-seed{seed}"
        seed_everything(seed)
        loader = DataLoader(
            validation,
            batch_size=cfg["batch_size"],
            num_workers=cfg["workers"],
            pin_memory=True,
            shuffle=False,
            generator=torch.Generator().manual_seed(seed),
        )
        model = load_model(member, device)
        metrics, events = evaluate(model, loader, device)
        verify_metrics(metrics, saved)
        seed_out = out / run_id
        seed_out.mkdir()
        seed_config = {
            key: value
            for key, value in cfg.items()
            if not key.startswith("sma_") and key != "averaging"
        }
        seed_config.update(
            run_id=run_id,
            averaging="none",
            source=member,
            source_training_log=str(log),
            source_training_log_sha256=digest(log),
        )
        checkpoint = seed_out / "best.pt"
        torch.save(
            {
                "model": model.cpu().state_dict(),
                "epoch": epoch,
                "config": seed_config,
                "validation": metrics,
            },
            checkpoint,
        )
        del model
        write_json(seed_out / "frozen_config.json", seed_config)
        shutil.copyfile(log, seed_out / "training.log")
        row = dict(
            run_id=run_id,
            seed=seed,
            epoch=epoch,
            split="validation",
            checkpoint=str(checkpoint),
            checkpoint_sha256=digest(checkpoint),
            **{key: metrics[key] for key in METRICS},
            n_events=metrics["n_events"],
            n_scored_events=metrics["n_scored_events"],
        )
        write_csv(seed_out / "metrics.csv", [row])
        write_csv(
            seed_out / "validation_events.csv",
            [dict(event_id=event, **values) for event, values in events.items()],
        )
        rows.append(row)
        print(
            f"seed={seed} epoch={epoch} Val mIoU={metrics['pooled_miou']:.6f} "
            f"Flood AP={metrics['pooled_flood_ap']:.6f}",
            flush=True,
        )
    write_csv(out / "metrics_by_seed.csv", rows)
    summary = []
    for key in METRICS:
        values = [row[key] for row in rows]
        summary.append(
            dict(
                metric=key,
                mean=float(np.mean(values)),
                std=float(np.std(values, ddof=0)),
                n_seeds=len(rows),
                std_ddof=0,
            )
        )
    write_csv(out / "mean_std.csv", summary)
    print(f"Saved validation metrics: {out}", flush=True)


def individual_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "evaluate"):
        child = sub.add_parser(command)
        child.add_argument("--fresh-root", type=Path, help="Use completed new training runs")
        child.add_argument("--seeds", nargs="+", type=int, help="Select a subset for a smoke run")
        if command == "evaluate":
            child.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    fresh = args.fresh_root.resolve() if args.fresh_root else None
    if args.seeds and (fresh is None or len(set(args.seeds)) != len(args.seeds)):
        parser.error("--seeds requires --fresh-root and unique seeds")
    if fresh is None:
        reference, expected, members = audit_members()
    else:
        reference = None
        expected, members = audit_new_members(fresh, args.seeds or (42, 43, 44))
    if args.command == "audit":
        print(json.dumps([member for member, *_ in members], indent=2))
    else:
        evaluate_members(
            args.out.resolve(),
            reference,
            expected,
            members,
            reuse=members[0][0]["weights_key"] == "online_model",
        )


def freeze(selection_path):
    recipe = load_json(FLIP_TTA_BASELINE)
    selection = load_calibrated_selection(recipe, selection_path)
    members = selection["online"]
    if [member["seed"] for member in members] != [42, 43, 44]:
        raise ValueError("Expected the three validation-selected online seeds")
    for member in members:
        if (member["input_channels"], member["weights_key"], member["head"]) != (
            11,
            "online_model",
            "a3",
        ):
            raise ValueError("Expected online weights for an 11-channel A3 member")
        if digest(member["checkpoint"]) != member["sha256"]:
            raise ValueError(f"Frozen online checkpoint changed: {member['checkpoint']}")
    return selection, {
        "selection_sha256": digest(selection_path),
        "members": members,
        "flip_axes": [list(axes) for axes in FLIPS],
        "bias_grid": BIASES.tolist(),
        "bias_selection": "validation pooled Flood IoU; ties nearest zero, then lower bias",
        "code_sha256": {
            **evaluation_code_hashes(),
            **{
                name: digest(source_path(name))
                for name in (Path(__file__).name, "evaluate_unet_eoa_flip_tta.py")
            },
        },
    }


def locked_bias(directory, protocol):
    protocol_path = directory / "protocol.json"
    lock = load_json(directory / "bias_selection.json")
    if (
        load_json(protocol_path) != protocol
        or lock["split"] != "validation"
        or lock["protocol_sha256"] != digest(protocol_path)
        or lock["bias"] not in BIASES
    ):
        raise ValueError("Validation bias lock differs from the frozen online ensemble")
    return lock["bias"]


def metric_row(case, bias, curve, index):
    return {
        "case": case,
        "bias": float(bias),
        **{key: float(curve[key][index]) for key in ONLINE_METRICS},
    }


def verify_original(path, protocol, split, row):
    saved = load_json(path)
    if saved["split"] != split or saved["selection_sha256"] != protocol["selection_sha256"]:
        raise ValueError(f"Unexpected reference metrics: {path}")
    (original,) = (entry for entry in saved["rows"] if entry["case"] == "erm_online_ensemble")
    if original["checkpoints"] != " | ".join(
        member["checkpoint"] for member in protocol["members"]
    ):
        raise ValueError(f"Reference metrics use different online checkpoints: {path}")
    for key in ONLINE_METRICS:
        np.testing.assert_allclose(row[key], original[key], rtol=0, atol=1e-12, err_msg=key)


def ensemble_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.split == "test") != (args.validation_dir is not None):
        parser.error("test requires --validation-dir with a completed validation sweep")
    if args.out.exists():
        parser.error("--out must be a new directory")
    selection, protocol = freeze(args.selection)
    bias = locked_bias(args.validation_dir, protocol) if args.split == "test" else None
    seed_everything(42)
    device = torch.device("cuda")
    settings = selection["protocol"]["training"]
    archive = RawArchive(settings["raw"])
    loader = DataLoader(
        KuroDataset(archive, args.split),
        batch_size=settings["batch_size"],
        num_workers=settings["workers"],
        shuffle=False,
        pin_memory=True,
    )
    models = [load_model(member, device) for member in protocol["members"]]
    biases = None if bias is None else {"eoa": 0.0, "eoa_flip_tta": bias}
    if biases is not None:
        print(f"Locked online Flip TTA bias: {bias:+.2f}", flush=True)
    events = collect(models, loader, device, split=args.split, locked_biases=biases)
    archive.check_unchanged()
    if any(len(group) != (6 if bias is None else 10) for group in events.values()):
        raise ValueError(f"Unexpected {args.split} event count")
    original, flipped = (metrics(events[case]) for case in ("eoa", "eoa_flip_tta"))
    rows = [metric_row("online_ensemble_no_tta", 0, original, ZERO if bias is None else 0)]
    reference = "validation_metrics.json" if bias is None else "test/test_metrics.json"
    verify_original(args.selection.parent / reference, protocol, args.split, rows[0])
    args.out.mkdir(parents=True, exist_ok=False)
    if bias is None:
        best = best_bias(flipped)
        bias = float(BIASES[best])
        rows.append(metric_row("online_ensemble_flip_tta_b_zero", 0, flipped, ZERO))
        rows.append(metric_row("online_ensemble_flip_tta", bias, flipped, best))
        save_csv(
            args.out / "validation_bias_sweep.csv",
            [metric_row("online_ensemble_flip_tta", b, flipped, i) for i, b in enumerate(BIASES)],
        )
        write_json(args.out / "protocol.json", protocol)
        write_json(
            args.out / "bias_selection.json",
            {
                "split": "validation",
                "bias": bias,
                "protocol_sha256": digest(args.out / "protocol.json"),
            },
        )
    else:
        rows.append(metric_row("online_ensemble_flip_tta", bias, flipped, 0))
        write_json(
            args.out / "test_metrics.json",
            {
                "split": "test",
                "rows": rows,
                "bias_lock_sha256": digest(args.validation_dir / "bias_selection.json"),
            },
        )
    save_csv(args.out / f"{args.split}_comparison.csv", rows)
    print(json.dumps(rows, indent=2))
    print(f"Saved: {args.out}")


def main():
    return dispatch_cli({"individual": individual_main, "ensemble": ensemble_main}, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
