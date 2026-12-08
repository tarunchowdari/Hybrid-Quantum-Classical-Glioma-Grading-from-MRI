"""Classical machine learning (no deep learning) for HGG-vs-LGG on hand-crafted slice features.

Models (class weights are enabled; all reported classifications use a fixed threshold of 0.5)
  logreg        : standardise -> logistic regression
  ridge_logreg  : patient-level logistic regression with L2 regularization selected by inner CV
  svm_rbf       : standardise -> RBF-kernel SVM; slice score = sigmoid(decision function)
  random_forest : random forest with balanced sub-sampling
  extra_trees   : extremely randomized trees with class weights
  hist_gb       : histogram gradient boosting
  xgboost       : XGBoost (optional dependency: pip install xgboost)

Evaluation is identical to the other scripts: patient-level cross-validation with the folds assigned in
preprocess_brats.py, slice probabilities averaged per patient, and the held-out test patients only scored
with --eval-test. For ridge_logreg the four inner folds use training patients only.

Usage
  python extract_features.py --data data_64/slices.npz --out data_64/features.npz
  python classical_ml.py --model random_forest --seeds 3
  python classical_ml.py --model svm_rbf
  python classical_ml.py --model random_forest --importance     # also print the most informative features
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit

from common import TEST_FOLD, load_slices, run_experiment

MODEL_CHOICES = ["logreg", "svm_rbf", "random_forest", "extra_trees", "hist_gb", "xgboost", "ridge_logreg"]


def build_model(name, args, seed, y_train):
    """A fresh, unfitted model with class balancing."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "ridge_logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        pipeline = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        inner = StratifiedKFold(4, shuffle=True, random_state=seed)
        return GridSearchCV(pipeline, {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]},
                            scoring="balanced_accuracy", cv=inner)

    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=args.C, max_iter=5000, class_weight="balanced"))
    if name == "svm_rbf":
        from sklearn.svm import SVC
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=args.C, gamma="scale", class_weight="balanced"))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=args.trees, min_samples_leaf=3, max_features="sqrt",
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=args.trees, min_samples_leaf=2, max_features="sqrt",
                                    class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "hist_gb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, class_weight="balanced",
                                              early_stopping=False, random_state=seed)
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise SystemExit("xgboost is not installed: pip install xgboost")
        return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", n_jobs=-1,
                             scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()),
                             random_state=seed)
    raise ValueError(name)


def make_fit_predict(args):
    def fit_predict(X_train, y_train, X_val, seed):
        model = build_model(args.model, args, seed, y_train).fit(X_train, y_train)
        if args.model == "svm_rbf":  # no probability calibration: 0 on the decision function <-> 0.5
            return expit(model.decision_function(X_val)), None
        return model.predict_proba(X_val)[:, 1], None

    return fit_predict


def mask_features(path, images=None):
    """Summarise native-space tumour geometry and optional within-region MRI intensities."""
    import nibabel as nib

    image = nib.load(path)
    seg = np.asanyarray(image.dataobj)
    tumour = seg > 0
    total = np.count_nonzero(tumour)
    voxel_volume = abs(np.linalg.det(image.affine[:3, :3]))
    axial_area = tumour.sum(axis=(0, 1))
    spans = [np.count_nonzero(tumour.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    values = [
        np.log1p(total * voxel_volume),
        np.log1p(axial_area.max()),
        *np.log1p(np.array(spans) * image.header.get_zooms()[:3]),
        *(np.count_nonzero(seg == label) / max(total, 1) for label in (1, 2, 4)),
    ]
    if images is not None:
        # Sample the reference tissue on a fixed grid and retain native resolution inside the lesion.
        indices = np.where(tumour)
        regions = seg[indices]
        for modality in ("t1", "t1ce", "t2", "flair"):
            scan = nib.load(images[modality])
            if scan.shape != seg.shape or not np.allclose(scan.affine, image.affine, atol=1e-4):
                raise ValueError(f"Image and mask grids differ for {images[modality]}")
            volume = np.asanyarray(scan.dataobj)
            sample = volume[::3, ::3, ::3]
            reference = sample[(sample != 0) & ~tumour[::3, ::3, ::3]]
            if not reference.size:
                raise ValueError(f"No reference brain voxels in {images[modality]}")
            intensity = (volume[indices].astype(np.float32) - reference.mean()) / max(reference.std(), 1e-6)
            for label in (1, 2, 4):
                region = intensity[regions == label]
                values.extend(np.percentile(region, [10, 50, 90]) if region.size else (0., 0., 0.))
    return values


def patient_data(args):
    """Pool slice radiomics for each patient before fitting any model."""
    X, y, patients, fold = load_slices(args.data)
    order = np.argsort(patients, kind="stable")
    ids, starts = np.unique(patients[order], return_index=True)
    groups = np.split(order, starts[1:])
    first = order[starts]
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("Patient pooling expects a table from extract_features.py")
    cases = {}
    if args.brats_root:
        from preprocess_brats import find_cases

        root = Path(args.brats_root)
        train_root = root / "BraTS2020_TrainingData"
        cases = find_cases(train_root if train_root.is_dir() else root)
    pooled = []
    kept = []
    for patient, rows, index in zip(ids, groups, first):
        if (y[rows] != y[index]).any() or (fold[rows] != fold[index]).any():
            raise ValueError(f"Conflicting grades or folds for {patient}")
        if fold[index] == TEST_FOLD and not args.eval_test:
            continue
        features = X[rows]
        values = [features.mean(axis=0), features.std(axis=0)]
        if args.brats_root:
            if patient not in cases:
                raise ValueError(f"Could not find the BraTS case for {patient} under {root}")
            images = cases[patient] if args.regional_mri else None
            values.append(mask_features(cases[patient]["seg"], images))
        pooled.append(np.concatenate(values))
        kept.append(index)
    if not pooled:
        raise ValueError("No patients are available for evaluation")
    return np.stack(pooled), y[kept], patients[kept], fold[kept]


def report_importance(args, top=20):
    """Fit one random forest on all non-test patients and list the most informative features."""
    from sklearn.ensemble import RandomForestClassifier

    with np.load(args.data, allow_pickle=False) as d:
        if "feature_names" not in d.files:
            print("No feature names stored in the data file; skipping the importance report.")
            return
        names = d["feature_names"]
    X, y, _, fold = load_slices(args.data)
    use = fold != TEST_FOLD
    forest = RandomForestClassifier(n_estimators=args.trees, min_samples_leaf=3, max_features="sqrt",
                                    class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    forest.fit(X[use], y[use])
    order = np.argsort(-forest.feature_importances_)
    print(f"\n=== Top {top} features (random-forest importance, all non-test patients) ===")
    for rank, i in enumerate(order[:top], 1):
        print(f"{rank:2d}. {names[i]:32s} {forest.feature_importances_[i]:.4f}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "classical_feature_importance.csv", "w") as fh:
        fh.write("feature,importance\n")
        for i in order:
            fh.write(f"{names[i]},{forest.feature_importances_[i]:.6f}\n")
    print(f"Saved {out / 'classical_feature_importance.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_64/features.npz", help="output of extract_features.py")
    ap.add_argument("--model", choices=MODEL_CHOICES, required=True)
    ap.add_argument("--C", type=float, default=1.0, help="logreg / svm_rbf: inverse regularisation strength")
    ap.add_argument("--trees", type=int, default=500, help="random_forest: number of trees")
    ap.add_argument("--seeds", type=int, default=1, help="repeat the whole CV with this many seeds")
    ap.add_argument("--eval-test", action="store_true",
                    help="train on all CV patients and score the held-out test patients (use ONCE)")
    ap.add_argument("--importance", action="store_true", help="also print the most informative features")
    ap.add_argument("--patient-level", action="store_true", help="fit on one pooled feature vector per patient")
    ap.add_argument("--brats-root", help="include tumour morphology from annotated masks in a patient-level run")
    ap.add_argument("--regional-mri", action="store_true", help="include MRI intensity percentiles in each annotated 3D subregion")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.brats_root and not args.patient_level:
        ap.error("--brats-root requires --patient-level")
    if args.regional_mri and not args.brats_root:
        ap.error("--regional-mri requires --brats-root")
    if args.model == "ridge_logreg" and not args.patient_level:
        ap.error("ridge_logreg requires one independent row per patient for inner cross-validation")
    if args.importance and args.patient_level:
        ap.error("--importance currently applies to slice-level features")
    data = patient_data(args) if args.patient_level else None
    suffix = "_patient_mask" if args.brats_root else "_patient" if args.patient_level else ""
    if args.regional_mri:
        suffix += "_regional"
    run_experiment(make_fit_predict(args), args, f"classical_{args.model}{suffix}",
                   data=data, patient_only=args.patient_level)
    if args.importance:
        report_importance(args)


if __name__ == "__main__":
    main()
