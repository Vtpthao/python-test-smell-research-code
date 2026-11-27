"""Replay paired method bootstrap from saved predictions only; never trains models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

LABELS = ("AR", "CTL", "MNT", "ET")
ROOT = Path(__file__).resolve().parents[1]
RUNS = {"R1": ("r1_tfidf", "r1"), "R2": ("r2_ast", "r2"),
        "R3": ("r3_unixcoder", "r3"), "H12": ("h12", "h12")}
SEED = 20261006
REPLICATES = 10000


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_predictions(root):
    identifiers = None
    truth = None
    predictions = []
    hashes = {}
    for model, (directory, prefix) in RUNS.items():
        path = root / directory / f"{prefix}_v2_oop_predictions.csv"
        rows = read_csv(path)
        ids = [row["sample_id"] for row in rows]
        actual = np.asarray([[int(row[f"y_true_{label}"]) for label in LABELS] for row in rows], dtype=np.int64)
        predicted = np.asarray([[int(row[f"y_pred_{label}"]) for label in LABELS] for row in rows], dtype=np.int64)
        if len(ids) != 14755 or len(set(ids)) != 14755:
            raise ValueError(f"Invalid frozen population: {model}")
        if not np.isin(actual, (0, 1)).all() or not np.isin(predicted, (0, 1)).all():
            raise ValueError(f"Nonbinary predictions: {model}")
        if identifiers is None:
            identifiers, truth = ids, actual
        elif ids != identifiers or not np.array_equal(actual, truth):
            raise ValueError(f"Sample order/ground truth mismatch: {model}")
        predictions.append(predicted)
        hashes[model] = hashlib.sha256(path.read_bytes()).hexdigest()
    return truth, np.stack(predictions, axis=1), hashes


def contributions(truth, predicted):
    actual = truth[:, None, :]
    true_positive = ((actual == 1) & (predicted == 1)).astype(np.int64)
    false_positive = ((actual == 0) & (predicted == 1)).astype(np.int64)
    false_negative = ((actual == 1) & (predicted == 0)).astype(np.int64)
    errors = (actual != predicted).sum(axis=2)
    exact = (actual == predicted).all(axis=2).astype(np.int64)
    return np.concatenate([block.reshape(len(truth), -1) for block in (true_positive, false_positive, false_negative)] + [errors, exact], axis=1)


def metrics(totals, population):
    counts = totals[:, :48].reshape(-1, 3, 4, 4)
    true_positive, false_positive, false_negative = (counts[:, index] for index in range(3))
    denominator = 2 * true_positive + false_positive + false_negative
    per_label = np.divide(2 * true_positive, denominator, out=np.zeros_like(denominator, dtype=np.float64), where=denominator != 0)
    numerator = 2 * true_positive.sum(axis=2)
    micro_denominator = denominator.sum(axis=2)
    return {
        "micro_f1": np.divide(numerator, micro_denominator, out=np.zeros_like(numerator, dtype=np.float64), where=micro_denominator != 0),
        "macro_f1": per_label.mean(axis=2),
        "hamming_loss": totals[:, 48:52] / (population * 4),
        "exact_match": totals[:, 52:56] / population,
        **{label: per_label[:, :, index] for index, label in enumerate(LABELS)},
    }


def replay(truth, predicted, replicates=REPLICATES, seed=SEED):
    values = contributions(truth, predicted)
    unique, group = np.unique(values, axis=0, return_inverse=True)
    observed = metrics(values.sum(axis=0, keepdims=True), len(truth))
    draws = {metric: np.empty((replicates, 4), dtype=np.float64) for metric in observed}
    random = np.random.default_rng(seed)
    for start in range(0, replicates, 64):
        stop = min(start + 64, replicates)
        indices = random.integers(0, len(truth), size=(stop - start, len(truth)), dtype=np.int32)
        weights = np.stack([np.bincount(group[sample], minlength=len(unique)) for sample in indices])
        computed = metrics(weights @ unique, len(truth))
        for metric in draws:
            draws[metric][start:stop] = computed[metric]
    output = []
    for baseline_index, baseline in enumerate(("R1", "R2", "R3")):
        for metric in observed:
            direction = -1 if metric == "hamming_loss" else 1
            delta = direction * (draws[metric][:, 3] - draws[metric][:, baseline_index])
            low, high = np.percentile(delta, [2.5, 97.5], method="linear")
            point = direction * (observed[metric][0, 3] - observed[metric][0, baseline_index])
            output.append({"comparison": f"H12_vs_{baseline}", "metric": metric,
                           "observed_delta": float(point), "CI_low": float(low), "CI_high": float(high)})
    return output


def compare_references(rows, path):
    stored = read_csv(path)
    reference = {(row["comparison"], row["metric"]): row for row in stored}
    expected_keys = {(row["comparison"], row["metric"]) for row in rows}
    if len(reference) != len(stored) or set(reference) != expected_keys:
        raise ValueError("Bootstrap result keys are missing, extra, or duplicated")
    largest_error = 0.0
    for row in rows:
        saved = reference[(row["comparison"], row["metric"])]
        errors = [abs(row[field] - float(saved[field])) for field in ("observed_delta", "CI_low", "CI_high")]
        if not all(np.isfinite(value) for value in errors):
            raise ValueError(f"Non-finite bootstrap result: {saved}")
        error = max(errors)
        largest_error = max(largest_error, error)
        if error > 1e-12:
            raise ValueError(f"Bootstrap discrepancy: {row}; stored={saved}")
    return largest_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="Write recalculated CSV to stdout instead of comparing it")
    args = parser.parse_args()
    truth, predicted, hashes = load_predictions(ROOT / "experiments/v2")
    print(f"B={REPLICATES}; seed={SEED}; RNG=PCG64; sample unit=method; shared int32 draws; percentile=linear [2.5,97.5]", file=sys.stderr)
    print(f"Prediction SHA-256: {hashes}", file=sys.stderr)
    rows = replay(truth, predicted)
    if args.emit:
        writer = csv.DictWriter(sys.stdout, fieldnames=("comparison", "metric", "observed_delta", "CI_low", "CI_high"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        error = compare_references(rows, ROOT / "results/paired_bootstrap_results.csv")
        print(f"PASS: {len(rows)} intervals; maximum absolute point/endpoint error={error:.3g}")


if __name__ == "__main__":
    main()