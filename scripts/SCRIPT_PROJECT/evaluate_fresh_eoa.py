"""Calibrate EoA and Flip TTA on official validation from newly trained SMA runs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.SCRIPT_PROJECT.check_reproduction import SEEDS
from scripts.SCRIPT_PROJECT.evaluate_eoa import (
    digest,
    evaluation_code_hashes,
    freeze_member,
    load_json,
    load_model,
    write_json,
)
from scripts.SCRIPT_PROJECT.evaluate_eoa_flip_tta import (
    BIASES,
    CASES,
    FLIPS,
    ZERO,
    best_bias,
    collect,
    metrics,
    save_csv,
)
from scripts.SCRIPT_PROJECT.evaluate_erm import audit_new_members
from scripts.SCRIPT_PROJECT.train_model import seed_everything
from scripts.shared.dataset_kuro import KuroDataset, RawArchive


def evaluate(runs, out):
    if out.exists():
        raise FileExistsError(out)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the validation AMP protocol")
    settings, online = audit_new_members(runs, SEEDS)
    if settings.get("averaging") != "sma":
        raise ValueError("EoA requires three completed SMA runs")
    members = []
    for online_member, cfg, _, _ in online:
        run = Path(online_member["checkpoint"]).parent
        member = freeze_member(run, cfg, load_json(run / "summary.json"), kind="sma")
        members.append({**member, "input_channels": cfg["input_channels"]})

    seed_everything(SEEDS[0])
    device = torch.device("cuda")
    archive = RawArchive(settings["raw"])
    loader = DataLoader(
        KuroDataset(archive, "validation"),
        batch_size=settings["batch_size"],
        num_workers=settings["workers"],
        shuffle=False,
        pin_memory=True,
    )
    events = collect([load_model(member, device) for member in members], loader, device)
    archive.check_unchanged()
    if any(len(events[case]) != 6 for case in CASES):
        raise ValueError("Expected six official validation events")
    out.mkdir(parents=True, exist_ok=False)
    selection = out / "selection.json"
    write_json(
        selection,
        {
            "training": settings,
            "online": [member for member, *_ in online],
            "sma": members,
            "selection_metric": "validation_pooled_miou",
            "evaluation_code_sha256": evaluation_code_hashes()
            | {Path(__file__).name: digest(__file__)},
        },
    )
    rows = []
    biases = {}
    confusion_hashes = {}
    for case in CASES:
        curves = metrics(events[case])
        best = best_bias(curves)
        biases[case] = float(BIASES[best])
        for operating_point, index in (("zero", ZERO), ("validation_optimal", best)):
            rows.append(
                {
                    "case": case,
                    "operating_point": operating_point,
                    "bias": float(BIASES[index]),
                    **{name: float(values[index]) for name, values in curves.items()},
                }
            )
        path = out / f"validation_confusion_{case}.npz"
        np.savez_compressed(path, biases=BIASES, **events[case])
        confusion_hashes[path.name] = digest(path)
    save_csv(out / "validation_comparison.csv", rows)
    write_json(
        out / "bias_selection.json",
        {
            "split": "validation",
            "selection_sha256": digest(selection),
            "validation_confusion_sha256": confusion_hashes,
            "flip_axes": FLIPS,
            "bias_grid": BIASES.tolist(),
            "metric": "validation pooled Flood IoU",
            "tie_break": "nearest zero, then lower bias",
            "biases": biases,
        },
    )
    print(f"Saved validation-selected EoA biases: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.runs.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
