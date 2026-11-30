"""Frozen LOEO and train-only cross-fit rules using the same footprint audit."""

import hashlib
from pathlib import Path

import numpy as np

from scripts.shared.dataset_kuro import RAW_SHA256, REVISION

SETTINGS = {
    "epochs": 20,
    "batch_size": 2,
    "workers": 2,
    "encoder_lr": 3e-5,
    "decoder_lr": 1e-4,
    "weight_decay": 0.01,
    "optimizer": "adamw",
    "loss": "ce_dice",
    "head": "a3",
    "sar_delta": True,
    "sar_pre_variability": True,
    "sampling": "event_sqrt",
    "averaging": "sma",
    "selection": "pooled_miou",
}


SEEDS = (42, 43, 44)


DRAWS = 4000


def development(frame):
    column = "tortilla:data_split"
    events = {
        split: set(frame.loc[frame[column] == split, "actid"].astype(int))
        for split in ("train", "validation", "test")
    }
    if tuple(map(len, events.values())) != (27, 6, 10) or len(set.union(*events.values())) != 43:
        raise ValueError("Expected disjoint 27 train, 6 validation and 10 test events")
    rows = frame[frame[column].isin(("train", "validation"))].reset_index(drop=True)
    if len(rows) != 5000 or rows["tortilla:id"].astype(str).duplicated().any():
        raise ValueError("Expected 5000 unique development patches")
    return rows, events


def footprint_neighbors(rows):
    affine = np.stack(rows["stac:geotransform"])
    if (
        not rows["stac:crs"].eq("EPSG:3857").all()
        or not np.all(affine[:, [1, 2, 4, 5]] == [10, 0, 0, -10])
        or any(tuple(shape) != (224, 224) for shape in rows["stac:raster_shape"])
    ):
        raise ValueError("Unexpected patch grid for the footprint audit")
    corner = affine[:, [0, 3]]
    event = rows.actid.to_numpy()
    return [
        np.flatnonzero((event != event[i]) & (np.abs(corner - xy) < 2240 - 1e-6).all(1))
        for i, xy in enumerate(corner)
    ]


def replacement_key(target, candidate):
    return hashlib.sha256(f"kuro-loeo-inner-v1:{target}:{candidate}".encode()).digest()


def make_fold(rows, events, neighbors, target):
    if target not in events["train"] | events["validation"]:
        raise ValueError(f"Target {target} is not a development event")
    inner = events["validation"] - {target}
    if len(inner) < 6:
        inner.add(min(events["train"], key=lambda e: replacement_key(target, e)))
    train = (events["train"] | events["validation"]) - inner - {target}
    target_idx = set(np.flatnonzero(rows.actid.to_numpy() == target))
    target_overlap = set().union(*(set(neighbors[i]) for i in target_idx))
    inner_idx = set(np.flatnonzero(rows.actid.isin(inner).to_numpy()))
    retained_inner = inner_idx - target_overlap
    inner_overlap = set().union(*(set(neighbors[i]) for i in retained_inner))
    train_idx = set(np.flatnonzero(rows.actid.isin(train).to_numpy()))
    retained_train = train_idx - target_overlap - inner_overlap
    masks = {
        "source_train": retained_train,
        "inner_validation": retained_inner,
        "target": target_idx,
        "excluded_target_overlap": (train_idx | inner_idx) & target_overlap,
        "excluded_inner_overlap": (train_idx - target_overlap) & inner_overlap,
    }
    if [
        len(set(rows.iloc[sorted(ids)].actid))
        for ids in (retained_train, retained_inner, target_idx)
    ] != [26, 6, 1]:
        raise ValueError("Footprint purge removed an entire event")
    assert sum(map(len, masks.values())) == len(rows) == len(set.union(*masks.values()))
    for first, second in (
        (retained_train, retained_inner),
        (retained_train, target_idx),
        (retained_inner, target_idx),
    ):
        if any(second.intersection(neighbors[i]) for i in first):
            raise ValueError("Cross-role footprint leakage")
    patch_ids = rows["tortilla:id"].astype(str).to_numpy()
    return {
        "schema": 1,
        "dataset_revision": REVISION,
        "dataset_sha256": RAW_SHA256,
        "target_event": int(target),
        "source_train_events": sorted(train),
        "inner_validation_events": sorted(inner),
        "original_test_events_excluded": sorted(events["test"]),
        "sample_ids": {name: patch_ids[sorted(ids)].tolist() for name, ids in masks.items()},
        "train_draws_per_epoch": DRAWS,
    }


def verified_fold(frame, manifest):
    rows, events = development(frame)
    expected = make_fold(rows, events, footprint_neighbors(rows), manifest["target_event"])
    if manifest != expected:
        raise ValueError("Fold manifest disagrees with the deterministic leakage audit")
    return rows


CROSSFIT_SETTINGS = SETTINGS | {"seed": 42}


FOLDS = (1, 2, 3)


GLOBAL_BIAS = 0.95


REPO = Path(__file__).resolve().parents[2]


def split_rows(frame, split):
    return frame.loc[frame["tortilla:data_split"] == split].reset_index(drop=True)


def select_rows(rows, ids):
    wanted = list(ids)
    if len(wanted) != len(set(wanted)):
        raise ValueError("Duplicate patch ID in split manifest")
    indexed = rows.set_index(rows["tortilla:id"].astype(str), drop=False)
    return indexed.loc[wanted].reset_index(drop=True)


def verify_training_fold(frame, fold, neighbors=None):
    train = split_rows(frame, "train")
    if (fold["dataset_sha256"], fold["dataset_revision"], fold["train_draws_per_epoch"]) != (
        RAW_SHA256,
        REVISION,
        DRAWS,
    ):
        raise ValueError("Unexpected cross-fit dataset or draw budget")
    a, b, c = [
        fold[name]
        for name in ("source_patch_ids", "holdout_patch_ids", "excluded_overlap_patch_ids")
    ]
    source, target, purged = map(set, (a, b, c))
    all_ids = train["tortilla:id"].astype(str).to_numpy()
    if (
        fold["fold"] not in FOLDS
        or len(train) != 4000
        or len(set(train.actid)) != 27
        or source | target | purged != set(all_ids)
        or source & target
        or source & purged
        or target & purged
        or any(len(ids) != len(set(ids)) for ids in (a, b, c))
    ):
        raise ValueError("Incomplete or overlapping cross-fit patch roles")
    src = select_rows(train, a)
    held = select_rows(train, b)
    src_ids, held_ids = set(src.actid.astype(int)), set(held.actid.astype(int))
    if (
        len(src_ids) != 18
        or len(held_ids) != 9
        or src_ids & held_ids
        or src_ids != set(fold["source_events"])
        or held_ids != set(fold["holdout_events"])
    ):
        raise ValueError("Manifest is not an 18/9 event-disjoint fold")
    if set(b) != set(train.loc[train.actid.astype(int).isin(held_ids), "tortilla:id"].astype(str)):
        raise ValueError("Held-out events must be covered in full")
    nearby = footprint_neighbors(train) if neighbors is None else neighbors
    targets = np.flatnonzero(np.isin(all_ids, b))
    overlap = {str(all_ids[j]) for i in targets for j in nearby[i]} - target
    if purged != overlap:
        raise ValueError("Source exclusions disagree with the held-out footprint audit")
    return src


def verify_plan(frame, plan, scope):
    if (plan["dataset_sha256"], plan["dataset_revision"], plan["split"]) != (
        RAW_SHA256,
        REVISION,
        "official train only",
    ):
        raise ValueError("Expected the audited official-training plan")
    if [f["fold"] for f in plan["folds"]] != list(FOLDS):
        raise ValueError("Expected exactly three ordered folds")
    train = split_rows(frame, "train")
    validation = split_rows(frame, "validation")
    nearby = footprint_neighbors(train)
    records = []
    all_oof = []
    for row in plan["folds"]:
        fold = row | dict(
            dataset_sha256=RAW_SHA256, dataset_revision=REVISION, train_draws_per_epoch=DRAWS
        )
        verify_training_fold(frame, fold, nearby)
        all_oof.extend(fold["holdout_patch_ids"])
        records.append(fold)
    if len(all_oof) != 4000 or len(set(all_oof)) != 4000:
        raise ValueError("OOF folds must cover all 4000 train patches exactly once")
    dev = frame[frame["tortilla:data_split"].isin(("train", "validation"))].reset_index(drop=True)
    roles = dev["tortilla:data_split"].to_numpy()
    ids = dev["tortilla:id"].astype(str).to_numpy()
    overlapping = {
        ids[i]
        for i, near in enumerate(footprint_neighbors(dev))
        if roles[i] == "validation" and np.any(roles[near] == "train")
    }
    selected = scope["retain_full_train"]["primary_validation_patch_ids"]
    if (
        len(validation) != 1000
        or len(overlapping) != 41
        or len(selected) != 959
        or len(set(selected)) != 959
        or set(selected) != set(validation["tortilla:id"].astype(str)) - overlapping
        or len(set(select_rows(validation, selected).actid)) != 6
    ):
        raise ValueError("Validation scope is not the audited 959-patch footprint-clean subset")
    return records, selected
