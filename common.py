
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

METRIC_KEYS = ["slice_acc", "slice_bacc", "slice_auc", "pat_acc", "pat_bacc", "pat_auc"]
TEST_FOLD = -1  # fold id that marks the held-out test patients


def load_slices(path):
    """Load the arrays written by preprocess_brats.py: X, y (1 = HGG), patient ids, fold ids."""
    with np.load(path, allow_pickle=False) as d:
        X, y, patient, fold = d["X"], d["y"], d["patient"], d["fold"]
    if X.ndim < 2 or not len(X) or any(a.shape != (len(X),) for a in (y, patient, fold)):
        raise ValueError(f"Inconsistent or empty data arrays in {path}")
    if not np.isin(y, (0, 1)).all() or fold.dtype.kind not in "iu" or (fold < TEST_FOLD).any():
        raise ValueError(f"Invalid grade labels or fold IDs in {path}")
    return X, y.astype(np.int64), patient.astype(str), fold.astype(int)


def aggregate_by_patient(prob, y, patients):
    """Mean slice probability per patient, with each patient's (single) label."""
    _, first, inverse, counts = np.unique(
        patients, return_index=True, return_inverse=True, return_counts=True
    )
    return np.bincount(inverse, weights=prob) / counts, y[first]


def evaluate(prob, y, patients, *, patient_only=False):
    """Accuracy, balanced accuracy and AUC at slice level and at patient level."""
    out = {}
    if patient_only:
        patient_prob, patient_label = prob, y
    else:
        pred = prob >= 0.5
        out["slice_acc"] = accuracy_score(y, pred)
        out["slice_bacc"] = balanced_accuracy_score(y, pred)
        out["slice_auc"] = roc_auc_score(y, prob)
        patient_prob, patient_label = aggregate_by_patient(prob, y, patients)
    patient_pred = (patient_prob >= 0.5).astype(int)
    out["pat_acc"] = accuracy_score(patient_label, patient_pred)
    out["pat_bacc"] = balanced_accuracy_score(patient_label, patient_pred)
    out["pat_auc"] = roc_auc_score(patient_label, patient_prob)
    return out


def _format(metrics):
    return "  ".join(f"{k}={metrics[k]:.3f}" for k in METRIC_KEYS if k in metrics)


def cross_validate(fit_predict, X, y, patients, fold, n_seeds, *, patient_only=False):
    """Patient-level k-fold CV (folds come from preprocess_brats.py). The test fold is never used."""
    rows, n_params = [], None
    for k in np.unique(fold[fold != TEST_FOLD]):
        train, val = (fold != k) & (fold != TEST_FOLD), fold == k
        X_train, y_train, X_val, y_val = X[train], y[train], X[val], y[val]
        for seed in range(n_seeds):
            prob, n_params = fit_predict(X_train, y_train, X_val, seed)
            row = evaluate(prob, y_val, patients[val], patient_only=patient_only)
            row.update(seed=seed, fold=int(k))
            rows.append(row)
            print(f"seed {seed} fold {k}: {_format(row)}")
    return sorted(rows, key=lambda row: (row["seed"], row["fold"])), n_params


def summarise(rows):
    """Print and return mean and std of every metric over folds x seeds."""
    print("\n=== CV summary (mean +- std over folds x seeds) ===")
    summary = {}
    for key in METRIC_KEYS:
        if key not in rows[0]:
            continue
        values = np.array([r[key] for r in rows])
        summary[key] = (float(values.mean()), float(values.std()))
        print(f"{key:10s} {values.mean():.4f} +- {values.std():.4f}")
    return summary


def run_experiment(fit_predict, args, tag, *, data=None, patient_only=False):
    """CV, optional single scoring of the held-out test set, and a JSON dump of everything."""
    X, y, patients, fold = load_slices(args.data) if data is None else data
    ids, first, inverse = np.unique(patients, return_index=True, return_inverse=True)
    if (y != y[first][inverse]).any() or (fold != fold[first][inverse]).any():
        raise ValueError("Each patient must have a single grade and a single fold")
    if patient_only and len(ids) != len(patients):
        raise ValueError("Patient-level inputs must contain exactly one row per patient")
    cv_folds = set(fold.tolist()) - {TEST_FOLD}
    if args.seeds < 1 or len(cv_folds) < 2:
        raise ValueError("At least one seed and two cross-validation folds are required")
    evaluation_folds = cv_folds | ({TEST_FOLD} if args.eval_test else set())
    for k in sorted(evaluation_folds):
        if np.unique(y[fold == k]).size != 2:
            raise ValueError(f"Fold {k} needs both grade classes for AUC")
    t0 = time.perf_counter()

    rows, n_params = cross_validate(fit_predict, X, y, patients, fold, args.seeds, patient_only=patient_only)
    result = {"args": vars(args), "cv_rows": rows, "cv_summary": summarise(rows)}
    if n_params is not None:
        result["n_params"] = n_params
        print(f"trainable params: {n_params:,}")

    if args.eval_test:
        # Train on every non-test patient and score the held-out patients once (seed 0).
        train, test = fold != TEST_FOLD, fold == TEST_FOLD
        prob, _ = fit_predict(X[train], y[train], X[test], 0)
        result["test"] = evaluate(prob, y[test], patients[test], patient_only=patient_only)
        print("\n=== HELD-OUT TEST ===")
        print(_format(result["test"]))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.json"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_dir, delete=False) as fh:
        temp_path = Path(fh.name)
        try:
            json.dump(result, fh, indent=2, allow_nan=False)
            fh.close()
            os.replace(temp_path, path)
        finally:
            fh.close()
            temp_path.unlink(missing_ok=True)
    print(f"\nSaved {path}  ({time.perf_counter() - t0:.1f}s)")
