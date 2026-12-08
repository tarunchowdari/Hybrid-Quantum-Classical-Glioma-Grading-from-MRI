"""Blend patient-level MRI crop and morphology predictions on the same held-out fold."""
import argparse

import numpy as np

from classical_ml import build_model, patient_data
from common import aggregate_by_patient, load_slices, run_experiment
from quantum_hybrid import make_fit_predict
from torch_utils import get_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slices", default="data_64/slices.npz")
    parser.add_argument("--data", default="data_64/features.npz")
    parser.add_argument("--brats-root", required=True)
    parser.add_argument("--regional-mri", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--out", default="results")
    parser.set_defaults(encoder="cnn", core="classical", epochs=2, qubits=6, layers=3,
                        hidden=0, qft=False, bs=64, lr=0.002, qlr=0.05, trees=500)
    args = parser.parse_args()
    features, labels, patients, folds = patient_data(args)
    images, slice_labels, slice_patients, slice_folds = load_slices(args.slices)
    expected = np.ones(len(images), dtype=bool) if args.eval_test else slice_folds >= 0
    if not np.array_equal(patients, np.unique(slice_patients[expected])):
        raise ValueError("Slice and feature archives cover different patients")
    included = np.isin(slice_patients, patients)
    indices = np.searchsorted(patients, slice_patients[included])
    if (labels[indices] != slice_labels[included]).any() or (folds[indices] != slice_folds[included]).any():
        raise ValueError("Slice and feature archives disagree on grades or folds")
    cnn = make_fit_predict(args, get_device())

    def fit_predict(train, y_train, val, seed):
        train_rows, val_rows = train.ravel(), val.ravel()
        train_slices = np.isin(slice_patients, patients[train_rows])
        val_slices = np.isin(slice_patients, patients[val_rows])
        scores, _ = cnn(images[train_slices], slice_labels[train_slices], images[val_slices], seed)
        cnn_scores, _ = aggregate_by_patient(scores, slice_labels[val_slices], slice_patients[val_slices])
        order = np.searchsorted(np.unique(slice_patients[val_slices]), patients[val_rows])
        forest = build_model("extra_trees", args, seed, y_train).fit(features[train_rows], y_train)
        return (cnn_scores[order] + forest.predict_proba(features[val_rows])[:, 1]) / 2, None

    rows = np.arange(len(patients))[:, None]
    tag = "ensemble_cnn_extra_trees" + ("_regional" if args.regional_mri else "")
    run_experiment(fit_predict, args, tag, data=(rows, labels, patients, folds), patient_only=True)


if __name__ == "__main__":
    main()
