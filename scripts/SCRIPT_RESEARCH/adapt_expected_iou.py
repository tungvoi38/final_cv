"""Original and conservative source-calibrated Expected IoU on frozen predictions."""

import matplotlib

matplotlib.use("Agg")
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.SCRIPT_PROJECT.analyze_eoa import pr_curve, rank_event, rank_pooled
from scripts.SCRIPT_RESEARCH.adapt_event_bias import (
    FLOOD,
    IGNORE,
    SEED,
    digest,
    flood_margin,
    load_json,
    oracle_from_ranks,
    predict_confusion,
    reference,
    scores,
    write_json,
)
from scripts.SCRIPT_RESEARCH.audit_bias_failures import (
    archived_inputs,
    checked,
    operating_points,
    read_csv,
    save_csv,
)
from scripts.shared.dataset_kuro import KuroDataset, RawArchive

MARGIN = "expected_iou_margin"


SAR = "expected_iou_margin_sar"


FEATURES = {
    MARGIN: ("flood_margin",),
    SAR: ("flood_margin", "post_vv_db", "delta_vv_db", "delta_vh_db"),
}


SOURCE_CAP = 100_000


CHUNK = 250_000


ECE_BINS = 15


def sar_features(sar_db, input_valid):
    sar = sar_db[:, :, input_valid]
    post = sar[2]
    delta = post - (sar[0] + sar[1]) * 0.5
    return np.column_stack((post[0], delta[0], delta[1]))


def align_sar(raw, inputs):
    ds = KuroDataset(RawArchive(raw), "validation")
    if set(ds.rows.actid.astype(str)) != set(inputs):
        raise ValueError("Official validation event IDs differ from the logit cache")
    result = {e: np.empty((len(z), 3), dtype=np.float32) for e, z in inputs.items()}
    offsets = dict.fromkeys(inputs, 0)
    for index in range(len(ds)):
        sample = ds.physical(index)
        event = sample["event_id"]
        features = sar_features(sample["sar_db"], sample["input_valid"])
        start, stop = offsets[event], offsets[event] + len(features)
        if stop > len(result[event]) or not np.isfinite(features).all():
            raise ValueError(f"SAR/logit size or support mismatch: {event}")
        result[event][start:stop] = features
        offsets[event] = stop
        if (index + 1) % 250 == 0 or index + 1 == len(ds):
            print(f"Aligned validation SAR: {index + 1}/{len(ds)} patches", flush=True)
    if any(offsets[e] != len(inputs[e]) for e in inputs):
        raise ValueError("Incomplete SAR alignment to the input-valid logit order")
    return result


def design(logits, sar=None):
    margin = flood_margin(logits)
    return margin[:, None] if sar is None else np.column_stack((margin, sar))


def source_samples(inputs, sar, labels):
    result = {}
    for event in inputs:
        eligible = np.flatnonzero(labels[event] != IGNORE)
        if not len(eligible):
            raise ValueError(f"No scored source pixels in {event}")
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(event)]))
        chosen = (
            np.sort(rng.choice(eligible, SOURCE_CAP, replace=False))
            if len(eligible) > SOURCE_CAP
            else eligible
        )
        y = labels[event][chosen] == FLOOD
        result[event] = (
            design(inputs[event][chosen], sar[event][chosen]),
            y,
            np.full(len(chosen), len(eligible) / len(chosen)),
        )
    return result


def fit_calibrator(source, width):
    x, y, w = (np.concatenate(parts) for parts in zip(*source, strict=True))
    if np.unique(y).size != 2:
        raise ValueError("Logistic calibration requires both source classes")
    w /= w.mean()
    x = x[:, :width].astype(np.float64)
    scaler = StandardScaler().fit(x, sample_weight=w)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-8)
    model.fit(scaler.transform(x), y, sample_weight=w)
    if model.n_iter_[0] >= model.max_iter:
        raise RuntimeError("Source logistic regression did not converge")
    return (
        scaler,
        model,
        dict(
            source_sampled_pixels=len(y),
            source_weighted_prevalence=float(np.average(y, weights=w)),
            fit_iterations=int(model.n_iter_[0]),
            scaler_mean=scaler.mean_.tolist(),
            scaler_scale=scaler.scale_.tolist(),
            coefficients=model.coef_[0].tolist(),
            intercept=float(model.intercept_[0]),
        ),
    )


def predict_q(logits, sar, scaler, calibrator):
    """No target annotations or annotation-derived masks enter this function."""
    output = np.empty(len(logits), dtype=np.float64)
    for start in range(0, len(output), CHUNK):
        sl = slice(start, start + CHUNK)
        x = design(logits[sl], None if sar is None else sar[sl]).astype(np.float64)
        output[sl] = calibrator.predict_proba(scaler.transform(x))[:, 1]
    if not np.isfinite(output).all() or not len(output):
        raise ValueError("Invalid target probabilities")
    return output


def expected_curve(margin, q, grid):
    if (
        len(margin) != len(q)
        or not len(q)
        or np.any((q < 0) | (q > 1))
        or not np.isfinite(q).all()
        or not np.isfinite(margin).all()
        or not np.all(grid[:-1] < grid[1:])
    ):
        raise ValueError("Invalid expected-IoU inputs")
    # For each pixel, count it at the first candidate bias satisfying margin > -b.
    # The last bin represents pixels predicted nonflood for every grid candidate.
    nb = len(grid) + 1
    hit = np.zeros(nb, dtype=np.int64)
    hit_q = np.zeros(nb, dtype=np.float64)
    miss_q = np.zeros(nb, dtype=np.float64)
    for start in range(0, len(q), CHUNK):
        sl = slice(start, start + CHUNK)
        ids = np.searchsorted(grid, -margin[sl].astype(np.float64), side="right")
        hit += np.bincount(ids, minlength=nb)
        hit_q += np.bincount(ids, weights=q[sl], minlength=nb)
        miss_q += np.bincount(ids, weights=1 - q[sl], minlength=nb)
    pred = np.cumsum(hit)[:-1]
    tp = np.cumsum(hit_q)[:-1]
    fp = np.cumsum(miss_q)[:-1]
    fn = np.cumsum(hit_q[::-1])[::-1][1:]
    denom = tp + fp + fn
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    winners = np.flatnonzero(np.isclose(iou, iou.max(), atol=1e-12, rtol=0))
    winner = min(winners, key=lambda index: (abs(grid[index]), grid[index]))
    return dict(tp=tp, fp=fp, fn=fn, predicted=pred, iou=iou), int(winner)


def calibration_sums(q, labels):
    bins = np.minimum((q * ECE_BINS).astype(int), ECE_BINS - 1)
    clipped = np.clip(q, 1e-15, 1 - 1e-15)
    return (
        len(q),
        float(np.sum((q - labels) ** 2)),
        float(-np.where(labels, np.log(clipped), np.log1p(-clipped)).sum()),
        np.bincount(bins, minlength=ECE_BINS),
        np.bincount(bins, weights=q, minlength=ECE_BINS),
        np.bincount(bins, weights=labels, minlength=ECE_BINS),
    )


def calibration_metrics(stat):
    n, brier, nll, _, sum_q, sum_y = stat
    return dict(
        n_scored_pixels=int(n),
        brier=float(brier / n),
        nll=float(nll / n),
        ece_15_equal_width=float(np.abs(sum_q - sum_y).sum() / n),
        mean_calibrated_probability=float(sum_q.sum() / n),
        actual_flood_prevalence=float(sum_y.sum() / n),
    )


def add_oracle_comparison(summary, rows):
    oracle = {r["event_id"]: r for r in rows if r["method"] == "oracle_DIAGNOSTIC_ONLY"}
    for item in summary:
        group = [r for r in rows if r["method"] == item["method"]]
        if len(group) != len(oracle) or not group:
            raise ValueError(f"Missing oracle comparison coverage for {item['method']}")
        item["mean_absolute_bias_error"] = float(
            np.mean([abs(float(r["bias"]) - float(oracle[r["event_id"]]["bias"])) for r in group])
        )
        item["mean_oracle_gap_pp"] = 100 * float(
            np.mean(
                [float(oracle[r["event_id"]]["flood_iou"]) - float(r["flood_iou"]) for r in group]
            )
        )


def plot(out, events, curves):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, event in zip(axes.flat, events, strict=True):
        for method, color, label in (
            (MARGIN, "#2c638b", "Margin only"),
            (SAR, "#2e885f", "Margin + SAR"),
        ):
            rows = [r for r in curves if (r["event_id"], r["method"]) == (event, method)]
            ax.plot(
                [r["bias"] for r in rows],
                [100 * r["estimated_iou"] for r in rows],
                color=color,
                label=label,
            )
            selected = next(r for r in rows if r["selected"])
            ax.scatter(
                selected["bias"], 100 * selected["actual_iou"], color=color, marker="x", zorder=5
            )
        ax.plot(
            [r["bias"] for r in rows],
            [100 * r["actual_iou"] for r in rows],
            color=".35",
            ls="--",
            label="Actual IoU",
        )
        ax.set(title=f"Event {event}", xlabel="Flood bias", ylabel="IoU (%)")
        ax.grid(alpha=0.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Validation exploratory · crosses show actual IoU at label-free selected bias")
    fig.savefig(out / "estimated_vs_actual_iou.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", required=True, type=Path, help="Saved adaptation study with results/ and views/"
    )
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--conservative", action="store_true", help="Run event-balanced and robust ablations"
    )
    parser.add_argument(
        "--original-expected-iou",
        type=Path,
        help="Saved original Expected IoU results for comparison",
    )
    parser.add_argument(
        "--sar-cache", type=Path, help="Optional reusable input-aligned SAR feature cache"
    )
    args = parser.parse_args()
    if args.conservative and args.original_expected_iou is None:
        parser.error("--conservative requires --original-expected-iou")
    if not args.conservative and args.original_expected_iou is not None:
        parser.error("--original-expected-iou is only used with --conservative")
    if args.out.exists():
        parser.error("--out must be a new directory")
    study, cache, out = (p.resolve() for p in (args.study, args.cache, args.out))
    sar_cache = args.sar_cache.resolve() if args.sar_cache is not None else None
    if args.conservative:
        run(study, cache, out, args.original_expected_iou.resolve(), sar_cache)
        return
    old = study / "results"
    events, x, y, original, _, grid, _, _, _ = archived_inputs(old, cache, study / "views")
    # Follow the selection pinned to the same saved cache, rather than accepting a new dataset.
    recipe, selection, _, _ = reference()
    raw = selection["protocol"]["training"]["raw"]
    if sar_cache is None:
        sar = align_sar(raw, x)
    else:
        sar = get_sar(raw, x, cache, sar_cache)
    source = source_samples(x, sar, y)
    locked, probabilities, expected = {}, {}, {}
    for target in events:
        source_ids = [event for event in events if event != target]
        locked[target] = {"source_events": source_ids, "methods": {}}
        margin = flood_margin(x[target])
        for method, names in FEATURES.items():
            scaler, model, info = fit_calibrator([source[e] for e in source_ids], len(names))
            q = predict_q(x[target], sar[target] if method == SAR else None, scaler, model)
            curve, best = expected_curve(margin, q, grid)
            probabilities[target, method] = q
            expected[target, method] = curve
            locked[target]["methods"][method] = dict(
                bias=float(grid[best]),
                index=best,
                estimated_iou=float(curve["iou"][best]),
                mean_q_input_valid=float(q.mean()),
                predicted_prevalence_input_valid=float(curve["predicted"][best] / len(q)),
                features=list(names),
                **info,
            )
            print(
                f"Locked {target} {method}: b={grid[best]:+.2f}, "
                f"estimated IoU={curve['iou'][best]:.4f}",
                flush=True,
            )
    out.mkdir(parents=True, exist_ok=False)
    lock_path = out / "bias_lock.json"
    write_json(
        lock_path,
        dict(
            scope="exploratory validation only",
            event_biases=locked,
            source_policy=(
                "other five validation events; logits from frozen pre-existing "
                "training, all six were involved in historical checkpoint selection"
            ),
            sampling=(
                "uniform without replacement among annotation-valid source pixels per "
                "event; inverse sample weights"
            ),
            source_cap=SOURCE_CAP,
            seed=SEED,
            grid=grid.tolist(),
            candidate_tie="nearest zero then lower bias",
            method="maximize ratio of expected counts with fixed q, not exact Bayes expected IoU",
            logistic=dict(C=1.0, solver="lbfgs", standardizer="weighted, fit on source only"),
            sar=(
                "post VV dB; delta VV/VH is post minus mean of both pre-event "
                "acquisitions in dB, joined in cache order on input_valid"
            ),
            input_scope=(
                "target input-valid without target annotation IGNORE; target labels "
                "used for evaluation only"
            ),
            mean_cache_sha256=digest(cache / "manifest.json"),
            original_bias_lock_sha256=digest(old / "bias_lock.json"),
            checkpoint_selection_sha256=recipe["selection_sha256"],
        ),
    )

    event_metrics, calibration, curves = [], [], []
    matrix = {method: [] for method in FEATURES}
    ap = {method: [] for method in FEATURES}
    stats = {method: [] for method in FEATURES}
    for target in events:
        keep = y[target] != IGNORE
        labels = y[target][keep]
        scored = x[target][keep]
        flood = labels == FLOOD
        ranked = rank_event([(flood_margin(scored), flood)])
        _, _, _, actual, _ = operating_points(ranked, grid, len(labels))
        oracle = original[target, "oracle_DIAGNOSTIC_ONLY"]
        for method in FEATURES:
            q = probabilities.pop((target, method))
            details = locked[target]["methods"][method]
            c = expected[target, method]
            selected = details["index"]
            bias = details["bias"]
            cm = predict_confusion(scored, labels, bias)
            metrics = scores(cm)
            checked(metrics["flood_iou"], actual[selected], f"{target} {method}")
            cm_cal = calibration_sums(q[keep], flood)
            calibration.append(
                dict(scope="event", event_id=target, method=method, **calibration_metrics(cm_cal))
            )
            stats[method].append(cm_cal)
            matrix[method].append(cm)
            ap[method].append((ranked[0].astype(np.float64) + bias, *ranked[1:]))
            corr = (
                None
                if np.ptp(c["iou"]) == 0 or np.ptp(actual) == 0
                else float(spearmanr(c["iou"], actual).statistic)
            )
            event_metrics.append(
                dict(
                    event_id=target,
                    method=method,
                    bias=bias,
                    estimated_iou=details["estimated_iou"],
                    oracle_bias=oracle["bias"],
                    bias_minus_oracle=bias - oracle["bias"],
                    oracle_flood_iou=oracle["flood_iou"],
                    oracle_gap_pp=100 * (oracle["flood_iou"] - actual[selected]),
                    iou_prediction_error_pp=100 * (details["estimated_iou"] - actual[selected]),
                    expected_actual_curve_spearman=corr,
                    predicted_prevalence_input_valid=details["predicted_prevalence_input_valid"],
                    mean_q_input_valid=details["mean_q_input_valid"],
                    flood_ap=oracle["flood_ap"],
                    predicted_prevalence_scored=float(cm[:, FLOOD].sum() / len(labels)),
                    actual_flood_prevalence=float(flood.mean()),
                    **metrics,
                )
            )
            curves.extend(
                dict(
                    event_id=target,
                    method=method,
                    bias=float(b),
                    selected=i == selected,
                    estimated_tp=float(c["tp"][i]),
                    estimated_fp=float(c["fp"][i]),
                    estimated_fn=float(c["fn"][i]),
                    estimated_iou=float(c["iou"][i]),
                    actual_iou=float(actual[i]),
                )
                for i, b in enumerate(grid)
            )
    summary = read_csv(old / "summary.csv")
    for method in FEATURES:
        metrics = scores(sum(matrix[method]))
        rows = [r for r in event_metrics if r["method"] == method]
        iou = [r["flood_iou"] for r in rows]
        summary.append(
            dict(
                method=method,
                n_events=len(rows),
                **metrics,
                pooled_flood_ap=pr_curve(rank_pooled(ap[method]))[-1],
                event_macro_flood_ap=float(np.mean([r["flood_ap"] for r in rows])),
                event_macro_flood_iou=float(np.mean(iou)),
                event_flood_iou_std=float(np.std(iou, ddof=0)),
            )
        )
        pooled = [sum(value) for value in zip(*stats[method], strict=True)]
        calibration.append(
            dict(
                scope="pooled_held_out", event_id=None, method=method, **calibration_metrics(pooled)
            )
        )
    old_events = read_csv(old / "event_metrics.csv")
    all_events = old_events + event_metrics
    add_oracle_comparison(summary, all_events)
    save_csv(out / "event_metrics.csv", all_events)
    save_csv(out / "calibration_metrics.csv", calibration)
    save_csv(out / "estimated_actual_iou_curves.csv", curves)
    save_csv(out / "summary.csv", summary)
    plot(out, events, curves)
    write_json(
        out / "evaluation_config.json",
        dict(
            scope="exploratory six held-out calibration folds; validation only",
            bias_lock_sha256=digest(lock_path),
            code_sha256=digest(Path(__file__)),
            calibration_metrics=(
                "binary NLL, Brier, 15 equal-width ECE on held-out annotation-valid events"
            ),
            oracle_and_actual_curves="diagnostic only after bias lock; never used for selection",
            metrics_sources=str(old),
            cache=str(cache),
        ),
    )
    print(f"Saved expected-IoU validation comparison: {out}", flush=True)


BALANCED = "event_balanced_expected_iou"


ROBUST = "conservative_multi_domain"


REF = "source_macro_iou_reference"


ORACLE = "oracle_DIAGNOSTIC_ONLY"


METHODS = (SAR, BALANCED, ROBUST, REF, ORACLE)


GAIN_TOL = 1e-12


def get_sar(raw, inputs, logits_cache, directory):
    """Reuse physically aligned SAR features tied to the immutable cache order."""
    if directory is None:
        return align_sar(raw, inputs)
    cache_hash = digest(logits_cache / "manifest.json")
    counts = {e: len(values) for e, values in inputs.items()}
    from scripts.shared.dataset_kuro import RAW_SHA256

    identity = dict(
        split="validation",
        raw_sha256=RAW_SHA256,
        mean_cache_sha256=cache_hash,
        features=list(FEATURES[SAR][1:]),
        event_counts=counts,
    )
    if not directory.exists():
        arrays = align_sar(raw, inputs)
        directory.mkdir(parents=True, exist_ok=False)
        file_hashes = {}
        for event, array in arrays.items():
            path = directory / f"{event}.npy"
            np.save(path, array, allow_pickle=False)
            file_hashes[event] = digest(path)
        write_json(directory / "manifest.json", identity | {"file_sha256": file_hashes})
        del arrays
    manifest = load_json(directory / "manifest.json")
    if any(manifest.get(k) != v for k, v in identity.items()):
        raise ValueError("SAR feature cache provenance does not match the validation logit cache")
    result = {}
    for event, size in counts.items():
        path = directory / f"{event}.npy"
        if digest(path) != manifest["file_sha256"][event]:
            raise ValueError(f"Changed SAR features: {path}")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.shape != (size, 3) or values.dtype != np.float32:
            raise ValueError(f"Invalid SAR feature dimensions: {path}")
        result[event] = values
    return result


def best_index(values, grid, *, anchor=0.0):
    best = np.max(values)
    tied = np.flatnonzero(np.isclose(values, best, atol=GAIN_TOL, rtol=0))
    return int(min(tied, key=lambda i: (abs(grid[i] - anchor), abs(grid[i]), grid[i])))


def reference_from_sources(source_ids, archived_confusions, grid):
    """Original 3-class confusion order is true label by prediction."""
    event_ious = []
    for event in source_ids:
        cm = archived_confusions[event]
        tp = cm[:, 2, 2]
        union = cm[:, 2, :].sum(-1) + cm[:, :, 2].sum(-1) - tp
        if np.any(union <= 0):
            raise ValueError(f"Undefined Flood IoU on source grid: {event}")
        event_ious.append(tp / union)
    curve = np.mean(event_ious, axis=0)
    return best_index(curve, grid), curve


def fit_balanced(samples, source_ids):
    # Equal weight per event. Uniform within event sampling preserves its prevalence.
    parts = [
        (samples[e][0], samples[e][1], np.full(len(samples[e][1]), 1 / len(samples[e][1])))
        for e in source_ids
    ]
    scaler, model, metadata = fit_calibrator(parts, 4)
    coef = model.coef_[0] / scaler.scale_
    intercept = float(model.intercept_[0] - coef @ scaler.mean_)
    return coef, intercept, {"events": source_ids, **metadata}


def multi_curves(logits, sar, grid, coefficients, intercepts):
    """Compute six expected-IoU curves without keeping per-pixel posteriors."""
    if len(logits) != len(sar) or not len(logits):
        raise ValueError("Mismatched or empty input-valid feature arrays")
    columns = coefficients.shape[0]
    bins = len(grid) + 1
    pred_count = np.zeros(bins, dtype=np.int64)
    mass = np.zeros((columns, bins), dtype=np.float64)
    nonflood_mass = np.zeros_like(mass)
    for start in range(0, len(logits), CHUNK):
        sl = slice(start, start + CHUNK)
        x = design(logits[sl], sar[sl]).astype(np.float64)
        index = np.searchsorted(grid, -x[:, 0], side="right")
        q = expit(x @ coefficients.T + intercepts)
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite multi-domain calibrated probabilities")
        pred_count += np.bincount(index, minlength=bins)
        for k in range(columns):
            mass[k] += np.bincount(index, weights=q[:, k], minlength=bins)
            nonflood_mass[k] += np.bincount(index, weights=1 - q[:, k], minlength=bins)
    tp = mass.cumsum(axis=1)[:, :-1]
    fp = nonflood_mass.cumsum(axis=1)[:, :-1]
    fn = mass[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
    union = tp + fp + fn
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    return iou, pred_count.cumsum()[:-1]


def choose_conservative(curves, ref, grid):
    gains = curves - curves[:, ref, None]
    minimum = gains.min(axis=0)
    candidate = best_index(minimum, grid, anchor=grid[ref])
    fallback = bool(minimum[candidate] <= GAIN_TOL)
    return (ref if fallback else candidate), fallback, gains, minimum


def lock_target(target, inputs, sar, source, confusions, grid):
    source_ids = [e for e in sorted(source, key=int) if e != target]
    if len(source_ids) != 5:
        raise ValueError("Expected five source events after excluding the held-out event")
    ref, source_curve = reference_from_sources(source_ids, confusions, grid)
    domains = [source_ids, *[[e for e in source_ids if e != omitted] for omitted in source_ids]]
    fitted = [fit_balanced(source, domain) for domain in domains]
    coefficients = np.stack([fit[0] for fit in fitted])
    intercepts = np.array([fit[1] for fit in fitted])
    curves, pred = multi_curves(inputs, sar, grid, coefficients, intercepts)
    balanced = best_index(curves[0], grid)
    robust, fallback, gains, minimum = choose_conservative(curves, ref, grid)
    metadata = dict(
        source_events=source_ids,
        reference_bias=float(grid[ref]),
        source_macro_iou_at_reference=float(source_curve[ref]),
        balanced_bias=float(grid[balanced]),
        robust_bias=float(grid[robust]),
        robust_fallback=fallback,
        min_gain_at_robust=float(minimum[robust]),
        min_gain_at_balanced=float(minimum[balanced]),
        calibrators={
            key: fit[2]
            for key, fit in zip(
                ["all_sources", *[f"omit_{e}" for e in source_ids]], fitted, strict=True
            )
        },
    )
    return metadata, (ref, balanced, robust, curves, pred, gains, minimum, source_curve)


def verify_original(results, study_results, cache, recipe):
    lock_path = results / "bias_lock.json"
    config = load_json(results / "evaluation_config.json")
    lock = load_json(lock_path)
    if (
        config["bias_lock_sha256"] != digest(lock_path)
        or lock["checkpoint_selection_sha256"] != recipe["selection_sha256"]
        or lock["mean_cache_sha256"] != digest(cache / "manifest.json")
        or lock["original_bias_lock_sha256"] != digest(study_results / "bias_lock.json")
    ):
        raise ValueError(
            "Original Expected IoU artifacts do not match frozen validation provenance"
        )
    rows = [r for r in read_csv(results / "event_metrics.csv") if r["method"] == SAR]
    by_event = {r["event_id"]: r for r in rows}
    if len(rows) != 6 or set(by_event) != set(lock["event_biases"]):
        raise ValueError("Incomplete historical margin + SAR comparison")
    for event, row in by_event.items():
        checked(float(row["bias"]), lock["event_biases"][event]["methods"][SAR]["bias"], event)
    return by_event, np.array(lock["grid"])


def summarize(rows):
    result = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        tp, fp, fn = [sum(r[key] for r in group) for key in ("tp", "fp", "fn")]
        ious = [r["flood_iou"] for r in group]
        result.append(
            dict(
                method=method,
                events=len(group),
                pooled_flood_f1=2 * tp / max(2 * tp + fp + fn, 1),
                event_macro_flood_iou=float(np.mean(ious)),
                event_flood_iou_std=float(np.std(ious, ddof=0)),
                worst_event_iou=float(min(ious)),
                worst_event_id=min(group, key=lambda r: r["flood_iou"])["event_id"],
                mean_exact_oracle_gap_pp=float(np.mean([r["exact_oracle_gap_pp"] for r in group])),
                mean_grid_oracle_gap_pp=(
                    float(np.mean([r["grid_oracle_gap_pp"] for r in group]))
                    if method != ORACLE
                    else None
                ),
                fallback_events=sum(r["fallback"] for r in group) if method == ROBUST else None,
                fallback_rate=float(np.mean([r["fallback"] for r in group]))
                if method == ROBUST
                else None,
            )
        )
    return result


def run(study, cache, out, original_results, sar_cache):
    if out.exists():
        raise FileExistsError(out)
    saved = study / "results"
    events, x, y, saved_metrics, _, grid, confusions, _, _ = archived_inputs(
        saved, cache, study / "views"
    )
    recipe, selection, _, _ = reference()
    previous, old_grid = verify_original(original_results, saved, cache, recipe)
    if not np.array_equal(grid, old_grid):
        raise ValueError("Original and conservative Expected IoU have different candidate grids")
    sar = get_sar(selection["protocol"]["training"]["raw"], x, cache, sar_cache)
    source = source_samples(x, sar, y)
    locked, inputs = {}, {}

    for target in events:
        locked[target], inputs[target] = lock_target(
            target, x[target], sar[target], source, confusions, grid
        )
        print(
            f"Locked {target}: ref={locked[target]['reference_bias']:+.2f} "
            f"balanced={locked[target]['balanced_bias']:+.2f} "
            f"robust={locked[target]['robust_bias']:+.2f} "
            f"fallback={locked[target]['robust_fallback']}",
            flush=True,
        )

    out.mkdir(parents=True, exist_ok=False)
    lock_path = out / "bias_lock.json"
    write_json(
        lock_path,
        dict(
            scope="exploratory official validation only",
            dataset_alignment="frozen mean logit cache, source SAR in original input-valid order",
            cache_sha256=digest(cache / "manifest.json"),
            sar_cache=str(sar_cache) if sar_cache else None,
            sar_cache_sha256=digest(sar_cache / "manifest.json") if sar_cache else None,
            candidate_grid=grid.tolist(),
            C=1.0,
            solver="lbfgs",
            sample_cap=SOURCE_CAP,
            weighting=(
                "equal total weight per source event, source-only standardization, mean"
                " sample weight one"
            ),
            reference="macro Flood IoU across the five source events, ties nearest zero then lower",
            objective=(
                "max over candidate bias of min across calibrators of the expected IoU "
                "increase vs source reference"
            ),
            fallback=f"no worst-calibrator gain above {GAIN_TOL}; keep source reference",
            robust_tie="nearest reference, then nearest zero, then lower bias",
            evaluation="target annotations and oracles only after lock",
            original_expected_iou=str(original_results),
            events=locked,
        ),
    )

    rows, curves, oracle_checks = [], [], []
    for event in events:
        keep = y[event] != IGNORE
        labels = y[event][keep]
        z = x[event][keep]
        ranked = rank_event([(flood_margin(z), labels == FLOOD)])
        _, _, _, actual, _ = operating_points(ranked, grid, len(labels))
        grid_best, exact = best_index(actual, grid), oracle_from_ranks(ranked)
        exact_bias, exact_iou = exact
        historical_oracle = saved_metrics[event, ORACLE]
        checked(
            [exact_bias, exact_iou],
            [historical_oracle["bias"], historical_oracle["flood_iou"]],
            f"{event} exact oracle",
        )
        checked(
            [exact_bias, exact_iou],
            [float(previous[event]["oracle_bias"]), float(previous[event]["oracle_flood_iou"])],
            f"{event} original Expected IoU oracle",
        )
        oracle_checks.append(
            dict(
                event_id=event,
                exact_oracle_bias=exact_bias,
                exact_oracle_iou=exact_iou,
                grid_oracle_bias=float(grid[grid_best]),
                grid_oracle_iou=float(actual[grid_best]),
                exact_bias_outside_grid=not grid[0] <= exact_bias <= grid[-1],
                exact_minus_grid_iou_pp=100 * (exact_iou - actual[grid_best]),
                matches_historical=True,
            )
        )
        ref, balanced, robust, estimated, pred, gains, minimum, source_curve = inputs[event]
        biases = {
            SAR: float(previous[event]["bias"]),
            BALANCED: float(grid[balanced]),
            ROBUST: float(grid[robust]),
            REF: float(grid[ref]),
            ORACLE: exact_bias,
        }
        for method, bias in biases.items():
            cm = predict_confusion(z, labels, bias)
            values = scores(cm)
            iou = values["flood_iou"]
            if method == SAR:
                checked(iou, float(previous[event]["flood_iou"]), f"{event} historical candidate")
            if method == ORACLE:
                checked(iou, exact_iou, f"{event} exact oracle operating point")
            i = int(np.searchsorted(grid, bias)) if method != ORACLE else None
            if i is not None:
                checked(grid[i], bias, f"{event} bias on agreed grid")
                checked(iou, actual[i], f"{event} candidate IoU")
            tp = int(cm[2, 2])
            rows.append(
                dict(
                    event_id=event,
                    method=method,
                    bias=bias,
                    reference_bias=float(grid[ref]),
                    fallback=locked[event]["robust_fallback"] if method == ROBUST else None,
                    estimated_iou_all_sources=float(estimated[0, i]) if i is not None else None,
                    worst_estimated_gain_vs_reference=float(minimum[i]) if i is not None else None,
                    exact_oracle_bias=exact_bias,
                    exact_oracle_gap_pp=100 * (exact_iou - iou),
                    grid_oracle_bias=float(grid[grid_best]),
                    grid_oracle_gap_pp=None
                    if method == ORACLE
                    else 100 * (actual[grid_best] - iou),
                    actual_flood_prevalence=float(np.mean(labels == FLOOD)),
                    predicted_prevalence_scored=float(cm[:, 2].sum() / len(labels)),
                    tp=tp,
                    fp=int(cm[:, 2].sum()) - tp,
                    fn=int(cm[2].sum()) - tp,
                    **values,
                )
            )
        names = list(locked[event]["calibrators"])
        for k, bias in enumerate(grid):
            curves.append(
                dict(
                    event_id=event,
                    bias=float(bias),
                    source_macro_iou=float(source_curve[k]),
                    actual_target_iou=float(actual[k]),
                    min_gain=float(minimum[k]),
                    predicted_input_valid=int(pred[k]),
                    reference=k == ref,
                    balanced=k == balanced,
                    robust=k == robust,
                    **{
                        f"estimated_iou_{name}": float(estimated[j, k])
                        for j, name in enumerate(names)
                    },
                    **{
                        f"estimated_gain_{name}": float(gains[j, k]) for j, name in enumerate(names)
                    },
                )
            )
    save_csv(out / "summary.csv", summarize(rows))
    save_csv(out / "event_metrics.csv", rows)
    save_csv(out / "event_279.csv", [r for r in rows if r["event_id"] == "279"])
    save_csv(out / "curves.csv", curves)
    save_csv(out / "oracle_audit.csv", oracle_checks)
    write_json(
        out / "evaluation_config.json",
        dict(
            scope="six exploratory official validation event folds; no model inference",
            bias_lock_sha256=digest(lock_path),
            original_expected_iou=str(original_results),
            exact_oracle=(
                "all attainable thresholds on scored target margins; matches historical diagnostic"
            ),
            grid_oracle="maximum actual IoU on same grid as original Expected IoU, diagnostic only",
            historical_selection_caveat=(
                "frozen checkpoints were selected on all six events; this is not full LOEO"
            ),
            code_sha256=digest(Path(__file__)),
        ),
    )
    print(f"Saved Conservative Expected IoU comparison: {out}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
