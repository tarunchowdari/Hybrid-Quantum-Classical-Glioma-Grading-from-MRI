"""Classical machine learning (no deep learning) for HGG-vs-LGG on hand-crafted slice features.

Models (all class-balanced, so a probability of 0.5 is the balanced operating point, like the other models)
  logreg        : standardise -> logistic regression
  svm_rbf       : standardise -> RBF-kernel SVM; slice score = sigmoid(decision function)
  random_forest : random forest with balanced sub-sampling
  hist_gb       : histogram gradient boosting
  xgboost       : XGBoost (optional dependency: pip install xgboost)

Evaluation is identical to the other scripts: patient-level cross-validation with the folds assigned in
preprocess_brats.py, slice probabilities averaged per patient, and the held-out test patients only scored
with --eval-test (once, at the very end). No hyper-parameter search is done; the defaults are fixed up front.

Usage
  python extract_features.py --data data_64/slices.npz --out data_64/features.npz
  python classical_ml.py --model random_forest --seeds 3
  python classical_ml.py --model svm_rbf
  python classical_ml.py --model random_forest --importance     # also print the most informative features
"""
import argparse
from pathlib import Path

import numpy as np

from common import TEST_FOLD, load_slices, run_experiment

MODEL_CHOICES = ["logreg", "svm_rbf", "random_forest", "hist_gb", "xgboost"]


def build_model(name, args, seed, y_train):
    """A fresh, unfitted model with class balancing."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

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
            return 1.0 / (1.0 + np.exp(-model.decision_function(X_val))), None
        return model.predict_proba(X_val)[:, 1], None

    return fit_predict


def report_importance(args, top=20):
    """Fit one random forest on all non-test patients and list the most informative features."""
    from sklearn.ensemble import RandomForestClassifier

    d = np.load(args.data, allow_pickle=True)
    if "feature_names" not in d.files:
        print("No feature names stored in the data file; skipping the importance report.")
        return
    X, y, _, fold = load_slices(args.data)
    names = d["feature_names"]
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
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    run_experiment(make_fit_predict(args), args, f"classical_{args.model}")
    if args.importance:
        report_importance(args)


if __name__ == "__main__":
    main()
