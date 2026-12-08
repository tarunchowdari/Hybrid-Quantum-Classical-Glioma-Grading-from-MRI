"""Hand-crafted features for classical (non deep learning) machine learning on the BraTS crops.

Reads the slices written by preprocess_brats.py (X of shape (N, 4, S, S), channels T1, T1ce, T2, FLAIR)
and writes one row of features per slice, keeping the same labels, patient ids and fold assignment, so
every classical model is evaluated on exactly the same patient-level splits as the neural and hybrid ones.

Features per modality (20 each):
  intensity (12)  mean, std, skewness, kurtosis, 5/25/50/75/95th percentiles, histogram entropy,
                  fraction of bright pixels (z > 1) and of dark pixels (z < -1)
  gradient  (3)   mean, std and 90th percentile of the Sobel gradient magnitude (edge sharpness)
  texture   (5)   grey-level co-occurrence matrix (GLCM): contrast, dissimilarity, homogeneity, energy,
                  correlation, averaged over distances 1-2 and four directions
Cross-modality (3): T1ce - T1 mean, FLAIR - T2 mean, T1ce - T1 bright fraction (a crude "enhancement" signal).

Note: the crops were resized to a fixed size during preprocessing, so absolute tumour size is not available
to these features.

Usage
  python extract_features.py --data data_64/slices.npz --out data_64/features.npz
"""
import argparse
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy import ndimage, stats
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm

MODALITIES = ["t1", "t1ce", "t2", "flair"]
GLCM_LEVELS = 32
Z_RANGE = (-3.0, 8.0)  # fixed z-score window used for histogram entropy and GLCM quantisation
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
PERCENTILES = (5, 25, 50, 75, 95)


def image_features(img):
    """Features of one 2-D image: returns (names, values)."""
    img = img.astype(np.float32)
    names, values = [], []

    def add(name, value):
        names.append(name)
        values.append(float(value))

    # --- intensity statistics
    add("mean", img.mean())
    std = img.std()
    add("std", std)
    add("skew", stats.skew(img, axis=None) if std else 0.0)
    add("kurtosis", stats.kurtosis(img, axis=None) if std else 0.0)
    for p, v in zip(PERCENTILES, np.percentile(img, PERCENTILES)):
        add(f"p{p:02d}", v)
    hist, _ = np.histogram(img, bins=GLCM_LEVELS, range=Z_RANGE)
    prob = hist / max(hist.sum(), 1)
    add("entropy", -(prob[prob > 0] * np.log2(prob[prob > 0])).sum())
    add("frac_bright", (img > 1.0).mean())
    add("frac_dark", (img < -1.0).mean())

    # --- gradient magnitude
    grad = np.hypot(ndimage.sobel(img, axis=0), ndimage.sobel(img, axis=1))
    add("grad_mean", grad.mean())
    add("grad_std", grad.std())
    add("grad_p90", np.percentile(grad, 90))

    # --- GLCM texture on a 32-level quantisation of the fixed z-score window
    lo, hi = Z_RANGE
    quantised = np.floor(np.clip((img - lo) / (hi - lo), 0, 1 - 1e-6) * GLCM_LEVELS).astype(np.uint8)
    glcm = graycomatrix(quantised, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=GLCM_LEVELS, symmetric=True)
    for prop in GLCM_PROPS:
        add(f"glcm_{prop}", graycoprops(glcm, prop).mean())
    return names, values


def slice_features(slice_4ch):
    """All features of one (4, S, S) slice: returns (names, values) with modality prefixes."""
    names, values = [], []
    per_modality = {}
    for m, img in zip(MODALITIES, slice_4ch):
        n, v = image_features(img)
        names += [f"{m}_{k}" for k in n]
        values += v
        per_modality[m] = dict(zip(n, v))
    for name, value in [
        ("x_t1ce_minus_t1_mean", per_modality["t1ce"]["mean"] - per_modality["t1"]["mean"]),
        ("x_flair_minus_t2_mean", per_modality["flair"]["mean"] - per_modality["t2"]["mean"]),
        ("x_t1ce_minus_t1_frac_bright", per_modality["t1ce"]["frac_bright"] - per_modality["t1"]["frac_bright"]),
    ]:
        names.append(name)
        values.append(value)
    return names, np.nan_to_num(np.array(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _chunk_features(chunk):
    return np.stack([slice_features(s)[1] for s in chunk])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_64/slices.npz", help="output of preprocess_brats.py")
    ap.add_argument("--out", default="data_64/features.npz")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers (-1 = all cores, 1 = no parallelism)")
    args = ap.parse_args()

    with np.load(args.data, allow_pickle=False) as d:
        X = d["X"]
        metadata = {key: d[key] for key in ("y", "patient", "z", "fold")}
    if X.ndim != 4 or X.shape[1] != len(MODALITIES) or not len(X):
        ap.error("expected a nonempty array of four-channel crops")
    names = slice_features(X[0])[0]
    print(f"{len(X)} slices -> {len(names)} features each")

    starts = range(0, len(X), 64)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=args.jobs, return_as="generator")(
            delayed(_chunk_features)(X[start:start + 64]) for start in starts
        )
        F = np.concatenate(list(tqdm(parts, total=len(starts), desc="features")))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=F, feature_names=np.array(names), **metadata)
    print(f"Saved {F.shape} features to {out}")


if __name__ == "__main__":
    main()
