#!/usr/bin/env python3
"""Development-only diagnostic of coordinate-preserving nonlinear experts.

The input audit found no verified APK/variant identifiers.  This runner therefore
does *not* concatenate Drebin, APIGraph, and MaMaDroid rows.  It reconstructs the
normal-vs-adversarial detector rows for one representation at a time using the
same seed-42 normal sampling rule as ``detection_hagDe.py``.

Instead, each raw representation is encoded as two label-free modalities from
the *same row*: (1) a distribution/occupancy view based on block pooling and
global statistics, and (2) a structural/relational view based on local block
transitions plus row/column statistics for matrix-valued representations.  The
two views are fused only after this within-row derivation, so this is a
single-source two-view multimodal design, not an unverified cross-source APK
alignment.

Experiments:
    R  Raw_pool_RF              distribution/occupancy modality baseline
    H  HSDI_two_view_multimodal two-view fusion (distribution + structure)
    S  SPRC_pool                pooled modality + cross-fitted risk calibration
    T  HSDI_SPRC_two_view       two-view multimodal HSDI + risk calibration
    U  Sparse_linear_branch     sparse-preserving linear risk branch
    V  HSDI_SPRC_sparse_adaptive cross-fitted adaptive dense/sparse fusion
    W  HSDI_sparse_no_SPRC      same adaptive fusion with calibration disabled
    X  Raw_normalized_RBF      normalized raw coordinates + calibrated RBF SVM
    Y  Selected_coordinate_ET  training-only coordinate selection + ExtraTrees
    Z  HSDI_expert_pool        inner-OOF expert choice and coarse fusion; no SPRC
    Q  HSDI_expert_pool_thresholded  same fixed expert menu plus inner-OOF threshold selection
    V2 sample-level HSDI/sparse/coordinate expert router with inner-OOF threshold
    V3 same router with robust minimum-metric threshold selection
    V5 multi-objective router: simplex expert fusion with a five-metric
       inner-OOF objective (Accuracy, F1, Precision, Recall, ROC-AUC)

X/Y/Z are exploratory capacity probes, not established novel methods. Only
wide representations use the new experts; low-width rows use paired HSDI.
All 15 tasks stay in the evaluation. Z has a fixed 13-candidate fusion menu,
and never selects parameters using outer validation labels or paper values.

SPRC here means single-task cross-fitted risk calibration.  It deliberately does
not claim cross-attack APK sharing because the required parent/variant IDs are
missing.  All calibration decisions use training-fold inner OOF predictions;
the locked final-test partition is never used during development-cv.

Compatible with the old Python 3.8 / NumPy / SciPy / scikit-learn environment
used by the original HagDe reproduction.
"""

from __future__ import division, absolute_import, print_function

import argparse
import csv
import hashlib
import json
import math
import random
import inspect
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler, Normalizer


METRICS = ["accuracy", "f1", "precision", "recall", "roc_auc"]
PAPER_METRICS = ["accuracy", "f1", "precision", "recall"]
EXPERIMENTS = {
    "R": ("Raw_pool_RF", "distribution/occupancy modality baseline"),
    "H": ("HSDI_two_view_multimodal", "within-row distribution + structural modalities"),
    "S": ("SPRC_pool", "pooled modality + cross-fitted risk calibration"),
    "T": ("HSDI_SPRC_two_view", "two-view multimodal HSDI + risk calibration"),
    "U": ("Sparse_linear_branch", "sparse-preserving linear branch for high-dimensional views"),
    "V": ("HSDI_SPRC_sparse_adaptive", "cross-fitted adaptive fusion of dense HSDI and sparse linear views"),
    "W": ("HSDI_sparse_no_SPRC", "paired adaptive fusion without risk calibration"),
    "X": ("Raw_normalized_RBF", "wide raw coordinates with calibrated normalized RBF SVM; H fallback for narrow inputs"),
    "Y": ("Selected_coordinate_ET", "training-only Fisher coordinate selection and ExtraTrees; H fallback for narrow inputs"),
    "Z": ("HSDI_expert_pool", "training-OOF choice of raw expert and coarse HSDI fusion, without SPRC"),
    "Q": ("HSDI_expert_pool_thresholded", "fixed expert pool with threshold selected only on outer-training inner OOF"),
    "V2": ("HSDI_SPRC_sample_router", "sample-level router over HSDI, sparse linear, and selected-coordinate experts"),
    "V3": ("HSDI_SPRC_robust_router", "same sample router with inner-OOF worst-metric threshold selection"),
    "V5": ("HSDI_SPRC_multiobjective_router", "sample router with inner-OOF five-metric simplex optimization"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--locked-splits-dir", required=True)
    parser.add_argument("--project-root", required=True,
                        help="Original HagDe root containing dataset/<attacker>/...")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--evaluation-scope", choices=["development-cv", "final-test"],
                        default="development-cv")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--experiments", nargs="+", default=["H", "U", "W", "V", "X", "Y", "Z"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--bins", type=int, default=64,
                        help="Number of label-free feature blocks (32--128 recommended).")
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--calibration-c", type=float, default=0.25)
    parser.add_argument("--sparse-c", type=float, default=0.5,
                        help="L2 regularization strength for the sparse linear branch.")
    parser.add_argument("--linear-max-iter", type=int, default=1000)
    parser.add_argument("--sparse-width-threshold", type=int, default=2048,
                        help="Only raw views at least this wide use the sparse-preserving branch.")
    parser.add_argument("--blend-step", type=float, default=0.05,
                        help="Grid step for inner-OOF dense/sparse probability blending.")
    parser.add_argument("--threshold-low", type=float, default=0.35)
    parser.add_argument("--threshold-high", type=float, default=0.65)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--v5-weight-step", type=float, default=0.10,
                        help="Simplex step for V5 H/U/Y/router probability fusion.")
    parser.add_argument("--min-gain", type=float, default=0.0005,
                        help="Minimum mean gain over the uncalibrated branch to activate SPRC.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--coordinate-k", type=int, default=512)
    parser.add_argument("--expert-trees", type=int, default=300)
    parser.add_argument("--expert-min-leaf", type=int, default=2)
    parser.add_argument("--rbf-c", type=float, default=4.0)
    parser.add_argument("--rbf-gamma", type=float, default=1.0)
    parser.add_argument("--expert-calibration-folds", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate raw paths, seed-42 row reconstruction, labels, and locked splits without training.")
    return parser.parse_args()


def sha256_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_path(value, base):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Manifest is empty: %s" % path)
    required = {"dataset", "labels"}
    missing = required.difference(rows[0].keys())
    if missing:
        raise ValueError("Manifest missing columns: %s" % sorted(missing))
    for row in rows:
        row["dataset"] = str(row["dataset"])
        row["labels_path"] = resolve_path(row["labels"], path.parent)
    return rows


def _pick_key(keys, names):
    keys = set(keys)
    for name in names:
        if name in keys:
            return name
    return None


def load_locked_indices(path, n):
    if not path.exists():
        raise FileNotFoundError(str(path))
    with np.load(str(path), allow_pickle=False) as data:
        dev_key = _pick_key(data.files, ["development_idx", "development_indices", "dev_idx", "dev_indices"])
        final_key = _pick_key(data.files, ["final_test_idx", "final_test_indices", "test_idx", "test_indices"])
        if dev_key is None or final_key is None:
            raise ValueError("%s has no development_idx/final_test_idx" % path)
        development = np.asarray(data[dev_key], dtype=np.int64).reshape(-1)
        final_test = np.asarray(data[final_key], dtype=np.int64).reshape(-1)
    if np.any(development < 0) or np.any(final_test < 0):
        raise ValueError("Negative split index in %s" % path)
    if np.any(development >= n) or np.any(final_test >= n):
        raise ValueError("Out-of-range split index in %s" % path)
    if np.intersect1d(development, final_test).size:
        raise ValueError("Development/final-test overlap in %s" % path)
    if np.union1d(development, final_test).size != n:
        raise ValueError("Split does not cover all rows in %s" % path)
    return np.sort(development), np.sort(final_test)


def dataset_spec(name):
    """Return attacker, subdirectory, stem, extension, and view name."""
    if name == "AdvDroidZero-MaF":
        return ("AdvDroidZero", "mamadroid", "mamadroid_rf", ".npy", "MaMaDroid")
    if name == "AdvDroidZero-Drebin":
        return ("AdvDroidZero", "drebin", "drebin_svm", ".npz", "Drebin")
    if name == "AdvDroidZero-Drebin-Api":
        return ("AdvDroidZero", "apigraph", "apigraph_svm", ".npz", "APIGraph")

    if name.startswith("BagAmmo-"):
        attacker = "BagAmmo"
    elif name.startswith("HIV-CW-"):
        attacker = "HIV_CW"
    elif name.startswith("HIV-JSMA-"):
        attacker = "HIV_JSMA"
    else:
        raise ValueError("Unknown dataset name: %s" % name)

    # HIV attacker names themselves contain a hyphen, so split from the
    # dataset-specific prefix rather than at the first hyphen.
    if name.startswith("HIV-CW-"):
        suffix = name[len("HIV-CW-"):]
    elif name.startswith("HIV-JSMA-"):
        suffix = name[len("HIV-JSMA-"):]
    else:
        suffix = name.split("-", 1)[1]
    if suffix == "MaF":
        return (attacker, "mamadroid_family", "mamadroid_RF", ".npy", "MaF")
    if suffix == "MaF-Api":
        return (attacker, "mamadroid_family", "mamadroid_RF_APIGraph", ".npy", "MaF+APIGraph")
    if suffix == "MaP":
        return (attacker, "mamadroid_package", "mamadroid_RF", ".npy", "MaP")
    if suffix == "MaP-Api":
        return (attacker, "mamadroid_package", "mamadroid_RF_APIGraph", ".npy", "MaP+APIGraph")
    raise ValueError("Unknown representation in dataset name: %s" % name)


def load_raw_array(path):
    if path.suffix == ".npz":
        return sparse.load_npz(str(path))
    array = np.load(str(path), mmap_mode="r", allow_pickle=False)
    if getattr(array, "dtype", None) is not None and array.dtype == object:
        raise ValueError("Refusing object array: %s" % path)
    return array


def reconstruct_detection_rows(dataset, project_root, expected_labels):
    attacker, subdir, stem, extension, representation = dataset_spec(dataset)
    base = Path(project_root) / "dataset" / attacker
    test_path = base / "test_sample" / subdir / (stem + "_test" + extension)
    attack_path = base / "attack_sample" / subdir / (stem + "_attack" + extension)
    if not test_path.exists() or not attack_path.exists():
        raise FileNotFoundError("%s: test=%s attack=%s" % (dataset, test_path, attack_path))

    test = load_raw_array(test_path)
    attack = load_raw_array(attack_path)
    n_test = int(test.shape[0])
    n_attack = int(attack.shape[0])
    if n_attack <= 0 or n_attack > n_test:
        raise ValueError("Invalid test/attack counts for %s: %d/%d" % (dataset, n_test, n_attack))

    # This is exactly detection_hagDe.py's Random_sample rule.
    rng = random.Random(42)
    normal_positions = rng.sample(list(range(n_test)), n_attack)
    if sparse.issparse(test):
        normal = test[normal_positions]
        attack_part = attack
        features = sparse.vstack((normal, attack_part), format="csr")
    else:
        normal = np.asarray(test[normal_positions]).reshape(n_attack, -1)
        attack_part = np.asarray(attack).reshape(n_attack, -1)
        if normal.shape[1] != attack_part.shape[1]:
            raise ValueError("Feature width mismatch for %s: %s vs %s" %
                             (dataset, normal.shape, attack_part.shape))
        features = np.vstack((normal, attack_part))

    labels = np.asarray(np.load(str(expected_labels), allow_pickle=False)).reshape(-1).astype(np.int64)
    expected = np.concatenate((np.zeros(n_attack, dtype=np.int64), np.ones(n_attack, dtype=np.int64)))
    if labels.shape != expected.shape or not np.array_equal(labels, expected):
        raise ValueError(
            "%s: manifest detector labels do not match the seed-42 reconstruction "
            "(expected %s, got %s)" % (dataset, expected.shape, labels.shape)
        )
    return features, labels, {
        "dataset": dataset,
        "attacker": attacker,
        "representation": representation,
        "test_path": str(test_path),
        "attack_path": str(attack_path),
        "test_rows": n_test,
        "attack_rows": n_attack,
        "detector_row_rule": "seed-42 random test rows followed by attack rows",
    }


def _edges(width, bins):
    bins = max(2, min(int(bins), int(width)))
    return np.linspace(0, width, bins + 1, dtype=np.int64)


def _pool_dense(array, bins):
    width = int(array.shape[1])
    edges = _edges(width, bins)
    means = []
    stds = []
    for start, end in zip(edges[:-1], edges[1:]):
        block = np.asarray(array[:, int(start):int(end)], dtype=np.float64)
        means.append(block.mean(axis=1))
        stds.append(block.std(axis=1))
    return np.column_stack(means + stds)


def _pool_sparse(array, bins):
    width = int(array.shape[1])
    edges = _edges(width, bins)
    means = []
    stds = []
    for start, end in zip(edges[:-1], edges[1:]):
        block = array[:, int(start):int(end)]
        count = float(max(1, int(end - start)))
        sums = np.asarray(block.sum(axis=1)).reshape(-1).astype(np.float64)
        squares = np.asarray(block.multiply(block).sum(axis=1)).reshape(-1).astype(np.float64)
        means.append(sums / count)
        stds.append(np.sqrt(np.maximum(squares / count - (sums / count) ** 2, 0.0)))
    return np.column_stack(means + stds)


def _dense_global(array):
    array = np.asarray(array, dtype=np.float64)
    absolute = np.abs(array)
    return np.column_stack((
        array.mean(axis=1), array.std(axis=1), array.min(axis=1), array.max(axis=1),
        absolute.mean(axis=1), np.sqrt(np.square(array).mean(axis=1)),
        np.count_nonzero(array, axis=1) / float(max(1, array.shape[1])),
    ))


def _sparse_global(array):
    width = float(max(1, array.shape[1]))
    sums = np.asarray(array.sum(axis=1)).reshape(-1).astype(np.float64)
    squares = np.asarray(array.multiply(array).sum(axis=1)).reshape(-1).astype(np.float64)
    maximum = np.asarray(array.max(axis=1).toarray()).reshape(-1).astype(np.float64)
    minimum = np.asarray(array.min(axis=1).toarray()).reshape(-1).astype(np.float64)
    return np.column_stack((
        sums / width, np.sqrt(np.maximum(squares / width, 0.0)), minimum, maximum,
        np.asarray(np.abs(array).sum(axis=1)).reshape(-1) / width,
        np.sqrt(np.maximum(squares, 0.0)), array.getnnz(axis=1) / width,
    ))


def _pool_axis(array, bins):
    return _pool_dense(array, min(int(bins), int(array.shape[1])))


def build_views(features, bins):
    """Return two label-free feature views: pooled and structural."""
    bins = int(max(8, min(128, bins)))
    if sparse.issparse(features):
        pooled = _pool_sparse(features, bins)
        global_part = _sparse_global(features)
        block_means = pooled[:, :pooled.shape[1] // 2]
        differences = np.diff(block_means, axis=1)
        structural = np.column_stack((
            differences, np.abs(differences), global_part,
        ))
    else:
        array = np.asarray(features, dtype=np.float64)
        pooled = _pool_dense(array, bins)
        global_part = _dense_global(array)
        block_means = pooled[:, :pooled.shape[1] // 2]
        differences = np.diff(block_means, axis=1)
        structural_parts = [differences, np.abs(differences), global_part]
        width = int(array.shape[1])
        side = int(round(math.sqrt(width)))
        if side * side == width and side <= 512:
            matrix = array.reshape(array.shape[0], side, side)
            row_mean = matrix.mean(axis=2)
            col_mean = matrix.mean(axis=1)
            row_std = matrix.std(axis=2)
            col_std = matrix.std(axis=1)
            structural_parts.extend([
                _pool_axis(row_mean, min(bins, side)),
                _pool_axis(col_mean, min(bins, side)),
                _pool_axis(row_std, min(bins, side)),
                _pool_axis(col_std, min(bins, side)),
                np.diagonal(matrix, axis1=1, axis2=2).mean(axis=1)[:, None],
                np.fliplr(matrix).diagonal(axis1=1, axis2=2).mean(axis=1)[:, None],
            ])
        structural = np.column_stack(structural_parts)

    pooled = np.nan_to_num(np.asarray(pooled, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    structural = np.nan_to_num(np.asarray(structural, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return pooled, structural


def build_sparse_view(features, width_threshold):
    """Keep wide raw rows sparse instead of destroying their feature identity.

    Drebin/APIGraph and MaP can have tens of thousands of columns.  The normal
    HSDI branch intentionally pools these columns into a compact dense view, but
    that pooling can erase a few highly discriminative sparse coordinates.  This
    branch preserves the original columns and is used only when the raw width is
    above ``width_threshold``.  It still uses the same row order and locked split,
    so no cross-source APK pairing is introduced.
    """
    width = int(features.shape[1])
    if width < int(width_threshold):
        return None
    if sparse.issparse(features):
        result = features.tocsr().astype(np.float32)
    else:
        array = np.asarray(features, dtype=np.float32)
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
        result = sparse.csr_matrix(array)
    result.eliminate_zeros()
    return result


def metric_row(labels, probability, threshold=0.5):
    labels = np.asarray(labels, dtype=np.int64)
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    prediction = (probability >= float(threshold)).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "recall": float(recall_score(labels, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probability)) if np.unique(labels).size == 2 else float("nan"),
    }


def risk_from_probability(probability):
    """Construct a four-column risk representation for non-forest branches."""
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    entropy = -(probability * np.log(probability) +
                (1.0 - probability) * np.log(1.0 - probability))
    # A linear model has no tree disagreement estimate; use zero uncertainty
    # while retaining the same risk dimensionality expected by SPRC.
    return np.column_stack((probability, np.zeros_like(probability),
                            np.abs(probability - 0.5), entropy))


def fit_linear(features, labels, seed, args):
    """Fit a sparse-preserving linear probability model."""
    model = Pipeline([
        ("scale", MaxAbsScaler()),
        ("linear", LogisticRegression(
            C=float(args.sparse_c), solver="liblinear", class_weight="balanced",
            max_iter=int(args.linear_max_iter), random_state=int(seed),
        )),
    ])
    model.fit(features, labels)
    return model


def predict_linear(model, features):
    probability = np.asarray(model.predict_proba(features)[:, 1], dtype=np.float64)
    return probability, risk_from_probability(probability)


def fit_oof_linear_branch(features, labels, seed, args):
    counts = np.bincount(labels, minlength=2)
    n_splits = min(int(args.inner_folds), int(counts.min()))
    if n_splits < 2:
        raise ValueError("Not enough samples per class for inner sparse calibration")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    oof_probability = np.full(len(labels), np.nan, dtype=np.float64)
    oof_risk = np.full((len(labels), 4), np.nan, dtype=np.float64)
    for inner_no, (fit_pos, valid_pos) in enumerate(splitter.split(features, labels), 1):
        model = fit_linear(features[fit_pos], labels[fit_pos], seed + inner_no * 131, args)
        probability, risk = predict_linear(model, features[valid_pos])
        oof_probability[valid_pos] = probability
        oof_risk[valid_pos] = risk
    if not np.all(np.isfinite(oof_probability)) or not np.all(np.isfinite(oof_risk)):
        raise RuntimeError("Incomplete sparse inner OOF predictions")
    return oof_probability, oof_risk, n_splits


def select_adaptive_weight(labels, dense_probability, sparse_probability, args):
    """Select a dense/sparse blend using only outer-training OOF predictions."""
    step = float(args.blend_step)
    if not (0.0 < step <= 1.0):
        raise ValueError("--blend-step must be in (0, 1]")
    best = None
    weights = np.unique(np.append(np.arange(0.0, 1.0, step), 1.0))
    for weight in weights:
        probability = (1.0 - float(weight)) * dense_probability + float(weight) * sparse_probability
        candidate = metric_row(labels, probability, 0.5)
        score = (
            float(np.mean([candidate[m] for m in PAPER_METRICS])),
            float(candidate["roc_auc"]),
            -abs(float(weight) - 0.5),
        )
        if best is None or score > best[0]:
            best = (score, float(weight), candidate)
    return best[1], best[2]


def fit_forest(features, labels, seed, args):
    model = RandomForestClassifier(
        n_estimators=int(args.trees),
        max_features="sqrt",
        min_samples_leaf=int(args.min_samples_leaf),
        class_weight="balanced_subsample",
        random_state=int(seed),
        n_jobs=int(args.n_jobs),
    )
    model.fit(features, labels)
    return model


def predict_risk(model, features):
    tree_probabilities = np.column_stack([
        tree.predict_proba(features)[:, 1] for tree in model.estimators_
    ])
    probability = np.mean(tree_probabilities, axis=1)
    uncertainty = np.std(tree_probabilities, axis=1)
    entropy = -(np.clip(probability, 1e-7, 1.0 - 1e-7) * np.log(np.clip(probability, 1e-7, 1.0 - 1e-7)) +
                np.clip(1.0 - probability, 1e-7, 1.0) * np.log(np.clip(1.0 - probability, 1e-7, 1.0)))
    return probability, np.column_stack((probability, uncertainty, np.abs(probability - 0.5), entropy))


def fit_oof_branch(features, labels, seed, args):
    counts = np.bincount(labels, minlength=2)
    n_splits = min(int(args.inner_folds), int(counts.min()))
    if n_splits < 2:
        raise ValueError("Not enough samples per class for inner calibration")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    oof_probability = np.full(len(labels), np.nan, dtype=np.float64)
    oof_risk = np.full((len(labels), 4), np.nan, dtype=np.float64)
    for inner_no, (fit_pos, valid_pos) in enumerate(splitter.split(features, labels), 1):
        model = fit_forest(features[fit_pos], labels[fit_pos], seed + inner_no * 101, args)
        probability, risk = predict_risk(model, features[valid_pos])
        oof_probability[valid_pos] = probability
        oof_risk[valid_pos] = risk
    if not np.all(np.isfinite(oof_probability)) or not np.all(np.isfinite(oof_risk)):
        raise RuntimeError("Incomplete inner OOF predictions")
    return oof_probability, oof_risk, n_splits


def fit_calibrator(risk, labels, seed, args):
    return Pipeline([
        ("scale", StandardScaler()),
        ("cal", LogisticRegression(C=float(args.calibration_c), solver="liblinear",
                                    max_iter=1000, random_state=int(seed))),
    ]).fit(risk, labels)


def select_sprc(labels, base_probability, risk, seed, args):
    base_metrics = metric_row(labels, base_probability, 0.5)
    counts = np.bincount(labels, minlength=2)
    n_splits = min(int(args.inner_folds), int(counts.min()))
    calibrated_oof = np.full(len(labels), np.nan, dtype=np.float64)
    splitter = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=int(seed + 9001))
    for fold_no, (fit_pos, valid_pos) in enumerate(splitter.split(risk, labels), 1):
        calibrator = fit_calibrator(risk[fit_pos], labels[fit_pos], seed + fold_no * 173, args)
        calibrated_oof[valid_pos] = calibrator.predict_proba(risk[valid_pos])[:, 1]
    if not np.all(np.isfinite(calibrated_oof)):
        return False, 0.5, base_metrics, {"reason": "incomplete calibrator OOF"}

    best = None
    thresholds = np.arange(float(args.threshold_low), float(args.threshold_high) + 0.5 * float(args.threshold_step),
                           float(args.threshold_step))
    for threshold in thresholds:
        candidate = metric_row(labels, calibrated_oof, float(threshold))
        deltas = np.array([candidate[m] - base_metrics[m] for m in PAPER_METRICS], dtype=np.float64)
        if all(d >= -1e-12 for d in deltas) and candidate["roc_auc"] >= base_metrics["roc_auc"] - 1e-12:
            score = (float(np.mean(deltas)), float(np.mean([candidate[m] for m in PAPER_METRICS])),
                     -abs(float(threshold) - 0.5))
            if best is None or score > best[0]:
                best = (score, float(threshold), candidate, deltas)
    if best is None or best[0][0] < float(args.min_gain):
        return False, 0.5, base_metrics, {
            "reason": "no stable non-inferior threshold",
            "base_mean4": float(np.mean([base_metrics[m] for m in PAPER_METRICS])),
        }
    return True, best[1], best[2], {
        "reason": "activated",
        "mean_gain": best[0][0],
        "deltas": dict((m, float(v)) for m, v in zip(PAPER_METRICS, best[3])),
    }


def evaluate_branch(pool, structural, labels, train_idx, eval_idx, seed, args, use_structural, use_sprc):
    if use_structural:
        train_features = np.column_stack((pool[train_idx], structural[train_idx]))
        eval_features = np.column_stack((pool[eval_idx], structural[eval_idx]))
    else:
        train_features = pool[train_idx]
        eval_features = pool[eval_idx]

    train_labels = labels[train_idx]
    decisions = {
        "gate_on": 0,
        "threshold": 0.5,
        "inner_base_mean4": "",
        "inner_selected_mean4": "",
        "message": "SPRC disabled",
    }
    if use_sprc:
        oof_probability, oof_risk, inner_folds = fit_oof_branch(train_features, train_labels, seed + 17, args)
        activated, threshold, selected_metrics, selection = select_sprc(
            train_labels, oof_probability, oof_risk, seed + 23, args
        )
        decisions.update({
            "gate_on": int(activated),
            "threshold": float(threshold),
            "inner_folds": int(inner_folds),
            "inner_base_mean4": float(np.mean([metric_row(train_labels, oof_probability)[m] for m in PAPER_METRICS])),
            "inner_selected_mean4": float(np.mean([selected_metrics[m] for m in PAPER_METRICS])),
            "message": json.dumps(selection, sort_keys=True),
        })

    model = fit_forest(train_features, train_labels, seed, args)
    base_probability, eval_risk = predict_risk(model, eval_features)
    if use_sprc and decisions["gate_on"]:
        # Calibrator is fitted only on training-fold OOF risks.
        calibrator = fit_calibrator(oof_risk, train_labels, seed + 37, args)
        probability = calibrator.predict_proba(eval_risk)[:, 1]
    else:
        probability = base_probability
    return probability, decisions


def evaluate_sparse_branch(sparse_view, pool, structural, labels, train_idx, eval_idx, seed, args, use_sprc):
    """Evaluate the sparse-preserving branch with optional cross-fitted SPRC."""
    if sparse_view is None:
        probability, decisions = evaluate_branch(
            pool, structural, labels, train_idx, eval_idx, seed, args, True, use_sprc
        )
        decisions["message"] = "sparse_fallback=" + str(decisions.get("message", "HSDI"))
        return probability, decisions

    train_features = sparse_view[train_idx]
    eval_features = sparse_view[eval_idx]
    train_labels = labels[train_idx]
    decisions = {
        "gate_on": 0,
        "threshold": 0.5,
        "inner_folds": "",
        "inner_base_mean4": "",
        "inner_selected_mean4": "",
        "message": "SPRC disabled; sparse linear branch",
    }
    oof_probability = None
    oof_risk = None
    if use_sprc:
        oof_probability, oof_risk, inner_folds = fit_oof_linear_branch(
            train_features, train_labels, seed + 17, args
        )
        activated, threshold, selected_metrics, selection = select_sprc(
            train_labels, oof_probability, oof_risk, seed + 23, args
        )
        decisions.update({
            "gate_on": int(activated),
            "threshold": float(threshold),
            "inner_folds": int(inner_folds),
            "inner_base_mean4": float(np.mean([
                metric_row(train_labels, oof_probability)[m] for m in PAPER_METRICS
            ])),
            "inner_selected_mean4": float(np.mean([
                selected_metrics[m] for m in PAPER_METRICS
            ])),
            "message": json.dumps(dict(selection, branch="sparse_linear"), sort_keys=True),
        })

    model = fit_linear(train_features, train_labels, seed, args)
    base_probability, eval_risk = predict_linear(model, eval_features)
    if use_sprc and decisions["gate_on"]:
        if oof_probability is None or oof_risk is None:
            oof_probability, oof_risk, _ = fit_oof_linear_branch(
                train_features, train_labels, seed + 17, args
            )
        calibrator = fit_calibrator(oof_risk, train_labels, seed + 37, args)
        probability = calibrator.predict_proba(eval_risk)[:, 1]
    else:
        probability = base_probability
    return probability, decisions


def evaluate_adaptive_branch(pool, structural, sparse_view, labels, train_idx, eval_idx, seed, args, use_sprc=True):
    """Select a blend inside outer training; outer evaluation labels are unused."""
    if sparse_view is None:
        probability, decisions = evaluate_branch(
            pool, structural, labels, train_idx, eval_idx, seed, args, True, use_sprc
        )
        decisions["message"] = "sparse_fallback=" + str(decisions.get("message", "HSDI_SPRC"))
        return probability, decisions

    dense_train = np.column_stack((pool[train_idx], structural[train_idx]))
    dense_eval = np.column_stack((pool[eval_idx], structural[eval_idx]))
    sparse_train = sparse_view[train_idx]
    sparse_eval = sparse_view[eval_idx]
    train_labels = labels[train_idx]

    # Both OOF predictions are made strictly inside the outer training fold.
    dense_oof, _, inner_folds = fit_oof_branch(dense_train, train_labels, seed + 17, args)
    sparse_oof, _, sparse_inner_folds = fit_oof_linear_branch(
        sparse_train, train_labels, seed + 17, args
    )
    if int(inner_folds) != int(sparse_inner_folds):
        raise RuntimeError("Dense and sparse OOF fold counts differ")
    sparse_weight, blend_metrics = select_adaptive_weight(
        train_labels, dense_oof, sparse_oof, args
    )
    blended_oof = (1.0 - sparse_weight) * dense_oof + sparse_weight * sparse_oof
    blended_risk = risk_from_probability(blended_oof)
    if use_sprc:
        activated, threshold, selected_metrics, selection = select_sprc(
            train_labels, blended_oof, blended_risk, seed + 23, args
        )
    else:
        activated, threshold = False, 0.5
        selected_metrics = blend_metrics
        selection = {"reason": "SPRC disabled in paired ablation"}

    dense_model = fit_forest(dense_train, train_labels, seed, args)
    dense_eval, _ = predict_risk(dense_model, dense_eval)
    sparse_model = fit_linear(sparse_train, train_labels, seed, args)
    sparse_eval, _ = predict_linear(sparse_model, sparse_eval)
    blended_eval = (1.0 - sparse_weight) * dense_eval + sparse_weight * sparse_eval

    decisions = {
        "gate_on": int(activated),
        "threshold": float(threshold if activated else 0.5),
        "inner_folds": int(inner_folds),
        "inner_base_mean4": float(np.mean([
            metric_row(train_labels, dense_oof)[m] for m in PAPER_METRICS
        ])),
        "inner_selected_mean4": float(np.mean([
            selected_metrics[m] for m in PAPER_METRICS
        ])),
        "message": json.dumps({
            "branch": "dense_sparse_adaptive",
            "sparse_weight": float(sparse_weight),
            "inner_blend_mean4": float(np.mean([
                blend_metrics[m] for m in PAPER_METRICS
            ])),
            "selection": selection,
        }, sort_keys=True),
    }
    if activated:
        calibrator = fit_calibrator(blended_risk, train_labels, seed + 37, args)
        probability = calibrator.predict_proba(risk_from_probability(blended_eval))[:, 1]
    else:
        probability = blended_eval
    return probability, decisions


class TrainOnlyCoordinateSelector(BaseEstimator, TransformerMixin):
    """Retain top coordinates by a class-separation score, fit on training only.

    Scores use squared class-mean gaps divided by within-class variance.
    This is a conventional Fisher-style selector, not a new algorithm. No
    full high-dimensional dense copy is needed for CSR inputs.
    """
    def __init__(self, k=512):
        self.k = k

    def fit(self, features, labels):
        labels = np.asarray(labels, dtype=np.int64)
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError("Coordinate selection requires both binary classes")
        moments = []
        for cls in (0, 1):
            block = features[labels == cls].astype(np.float64)
            if sparse.issparse(block):
                mean = np.asarray(block.mean(axis=0)).ravel()
                second = np.asarray(block.multiply(block).mean(axis=0)).ravel()
            else:
                mean = np.mean(block, axis=0)
                second = np.mean(np.square(block), axis=0)
            moments.append((mean, np.maximum(second - mean * mean, 0.0)))
        (mu0, var0), (mu1, var1) = moments
        gap = np.square(mu1 - mu0)
        denominator = var0 + var1
        self.scores_ = gap / np.maximum(denominator, 1e-12)
        if not np.all(np.isfinite(self.scores_)):
            raise ValueError("Non-finite coordinate-selection scores")
        k = min(max(int(self.k), 1), features.shape[1])
        order = np.lexsort((np.arange(features.shape[1]), -self.scores_))
        self.indices_ = np.sort(order[:k])
        self.n_features_in_ = features.shape[1]
        return self

    def transform(self, features):
        if features.shape[1] != self.n_features_in_:
            raise ValueError("Raw coordinate width changed between fit and evaluation")
        return features[:, self.indices_]


def fit_raw_expert(code, features, labels, seed, args):
    if code == "U":
        return fit_linear(features, labels, seed, args)
    if code == "X":
        pipeline = Pipeline([
            ("scale", MaxAbsScaler()),
            ("normalize", Normalizer(norm="l2")),
            ("svm", SVC(C=float(args.rbf_c), gamma=float(args.rbf_gamma),
                        kernel="rbf", class_weight="balanced", cache_size=256,
                        probability=False, random_state=int(seed))),
        ])
        folds = min(int(args.expert_calibration_folds),
                    int(np.bincount(labels, minlength=2).min()))
        if folds < 2:
            raise ValueError("Insufficient training samples for RBF probability calibration")
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed + 701))
        # Compatibility with sklearn 1.0.2 and current sklearn. Scaling is
        # inside the calibrated estimator: calibration rows cannot fit it.
        keyword = ("estimator" if "estimator" in inspect.signature(
            CalibratedClassifierCV).parameters else "base_estimator")
        model = CalibratedClassifierCV(**{keyword: pipeline}, method="sigmoid", cv=cv)
    elif code == "Y":
        model = Pipeline([
            ("coordinates", TrainOnlyCoordinateSelector(k=int(args.coordinate_k))),
            ("forest", ExtraTreesClassifier(
                n_estimators=int(args.expert_trees),
                min_samples_leaf=int(args.expert_min_leaf), max_features="sqrt",
                class_weight="balanced", random_state=int(seed), n_jobs=int(args.n_jobs))),
        ])
    else:
        raise ValueError("Unknown raw expert: %s" % code)
    return model.fit(features, labels)


def expert_probability(model, features):
    position = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
    probability = np.asarray(model.predict_proba(features)[:, position], dtype=np.float64)
    if not np.all(np.isfinite(probability)):
        raise RuntimeError("Non-finite raw expert predictions")
    return probability


def fit_oof_raw_expert(code, features, labels, seed, args):
    if code == "U":
        probability, _, _ = fit_oof_linear_branch(features, labels, seed, args)
        return probability
    folds = min(int(args.inner_folds), int(np.bincount(labels, minlength=2).min()))
    if folds < 2:
        raise ValueError("Insufficient samples for raw-expert inner OOF")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed))
    probability = np.full(len(labels), np.nan, dtype=np.float64)
    for no, (fit_pos, valid_pos) in enumerate(splitter.split(features, labels), 1):
        model = fit_raw_expert(code, features[fit_pos], labels[fit_pos], seed + no * 131, args)
        probability[valid_pos] = expert_probability(model, features[valid_pos])
    if not np.all(np.isfinite(probability)):
        raise RuntimeError("Incomplete raw-expert inner OOF")
    return probability


def evaluate_raw_expert(code, raw, pool, structural, labels, train_idx, eval_idx, seed, args):
    if raw is None:
        p, decision = evaluate_branch(pool, structural, labels, train_idx, eval_idx,
                                      seed, args, True, False)
        decision["message"] = json.dumps({"branch": code, "fallback": "paired_HSDI",
                                          "reason": "width_below_threshold"})
        return p, decision
    model = fit_raw_expert(code, raw[train_idx], labels[train_idx], seed, args)
    decision = {"gate_on": 0, "threshold": 0.5, "inner_base_mean4": "",
                "inner_selected_mean4": "", "message": json.dumps({"branch": code,
                "selector_fit_scope": "outer_training_only"})}
    return expert_probability(model, raw[eval_idx]), decision



def router_meta_features(probabilities):
    """Build small probability/uncertainty features for the train-only router."""
    parts = []
    for probability in probabilities:
        p = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        parts.extend((p, np.abs(p - 0.5), entropy))
    return np.column_stack(parts)


def select_router_threshold(labels, probability, args):
    """Select a classification threshold from outer-training inner OOF only."""
    best = None
    thresholds = np.arange(float(args.threshold_low),
                           float(args.threshold_high) + 0.5 * float(args.threshold_step),
                           float(args.threshold_step))
    for threshold in thresholds:
        candidate = metric_row(labels, probability, float(threshold))
        score = (float(np.mean([candidate[m] for m in PAPER_METRICS])),
                 float(candidate["roc_auc"]), -abs(float(threshold) - 0.5))
        if best is None or score > best[0]:
            best = (score, float(threshold), candidate)
    if best is None:
        return 0.5, metric_row(labels, probability, 0.5)
    return best[1], best[2]



def select_router_threshold_robust(labels, probability, args):
    """Choose threshold by the worst of Accuracy/F1/Precision/Recall."""
    best = None
    thresholds = np.arange(float(args.threshold_low),
                           float(args.threshold_high) + 0.5 * float(args.threshold_step),
                           float(args.threshold_step))
    for threshold in thresholds:
        candidate = metric_row(labels, probability, float(threshold))
        score = (float(min(candidate[m] for m in PAPER_METRICS)),
                 float(np.mean([candidate[m] for m in PAPER_METRICS])),
                 float(candidate["roc_auc"]), -abs(float(threshold) - 0.5))
        if best is None or score > best[0]:
            best = (score, float(threshold), candidate)
    if best is None:
        return 0.5, metric_row(labels, probability, 0.5)
    return best[1], best[2]


def _simplex_weights(dimension, step):
    """Enumerate a deterministic simplex grid without using validation labels."""
    if not (0.0 < float(step) <= 1.0):
        raise ValueError("--v5-weight-step must be in (0, 1]")
    divisions = max(1, int(round(1.0 / float(step))))
    weights = []

    def visit(prefix, remaining, slots):
        if slots == 1:
            weights.append(tuple(prefix + [remaining / float(divisions)]))
            return
        for value in range(remaining + 1):
            visit(prefix + [value / float(divisions)], remaining - value, slots - 1)

    visit([], divisions, int(dimension))
    return weights


def select_router_multiobjective(labels, probabilities, args):
    """Select a probability fusion and threshold using inner-OOF only.

    The candidate space is a simplex over HSDI, sparse-linear, selected-
    coordinate, and learned-router probabilities.  The first objective is the
    minimum of Accuracy, F1, Precision, Recall, and ROC-AUC; mean performance
    and the four primary metrics are deterministic tie-breakers.  ROC-AUC is
    included explicitly because threshold-only tuning cannot change ranking.
    """
    thresholds = np.arange(
        float(args.threshold_low),
        float(args.threshold_high) + 0.5 * float(args.threshold_step),
        float(args.threshold_step),
    )
    probability_blocks = [
        np.asarray(item, dtype=np.float64) for item in probabilities
    ]
    best = None
    for weights in _simplex_weights(len(probability_blocks), args.v5_weight_step):
        fused = np.zeros_like(probability_blocks[0], dtype=np.float64)
        for weight, block in zip(weights, probability_blocks):
            fused += float(weight) * block
        for threshold in thresholds:
            candidate = metric_row(labels, fused, float(threshold))
            all_values = [candidate[m] for m in METRICS]
            primary_values = [candidate[m] for m in PAPER_METRICS]
            score = (
                float(min(all_values)),
                float(np.mean(all_values)),
                float(min(primary_values)),
                float(np.mean(primary_values)),
                float(candidate["roc_auc"]),
                -abs(float(threshold) - 0.5),
            )
            if best is None or score > best[0]:
                best = (score, fused.copy(), float(threshold), candidate, tuple(weights))
    if best is None:
        fallback = np.asarray(probability_blocks[-1], dtype=np.float64)
        return fallback, 0.5, metric_row(labels, fallback, 0.5), (0.0,) * len(probability_blocks)
    return best[1], best[2], best[3], best[4]


def evaluate_sample_router(pool, structural, sparse_view, labels, train_idx, eval_idx, seed, args, robust_threshold=False):
    """Train a small sample-level router only from outer-training inner OOF.

    The router receives probabilities and uncertainty summaries from HSDI,
    sparse logistic, and selected-coordinate ExtraTrees experts.  The outer
    validation labels are never used to select the router, experts, or threshold.
    """
    if sparse_view is None:
        probability, decision = evaluate_branch(
            pool, structural, labels, train_idx, eval_idx, seed, args, True, False
        )
        decision["message"] = json.dumps({"branch": "sample_router", "fallback": "paired_HSDI",
                                          "reason": "width_below_threshold"}, sort_keys=True)
        return probability, decision

    dense_train = np.column_stack((pool[train_idx], structural[train_idx]))
    dense_eval = np.column_stack((pool[eval_idx], structural[eval_idx]))
    sparse_train = sparse_view[train_idx]
    sparse_eval = sparse_view[eval_idx]
    train_labels = labels[train_idx]

    # Inner OOF experts: every router input is out-of-fold relative to the
    # router training labels.
    h_oof, _, inner_folds = fit_oof_branch(dense_train, train_labels, seed + 17, args)
    u_oof, _, u_folds = fit_oof_linear_branch(sparse_train, train_labels, seed + 17, args)
    y_oof = fit_oof_raw_expert("Y", sparse_train, train_labels, seed + 17, args)
    if int(inner_folds) != int(u_folds):
        raise RuntimeError("Router expert OOF fold counts differ")
    meta_oof = router_meta_features((h_oof, u_oof, y_oof))
    router = Pipeline([
        ("scale", StandardScaler()),
        ("router", LogisticRegression(C=0.25, solver="liblinear",
                                       class_weight="balanced", max_iter=1000,
                                       random_state=int(seed + 811))),
    ]).fit(meta_oof, train_labels)
    router_oof = router.predict_proba(meta_oof)[:, 1]
    threshold_selector = select_router_threshold_robust if robust_threshold else select_router_threshold
    threshold, selected_metrics = threshold_selector(train_labels, router_oof, args)

    h_model = fit_forest(dense_train, train_labels, seed, args)
    h_eval, _ = predict_risk(h_model, dense_eval)
    u_model = fit_linear(sparse_train, train_labels, seed, args)
    u_eval, _ = predict_linear(u_model, sparse_eval)
    y_model = fit_raw_expert("Y", sparse_train, train_labels, seed, args)
    y_eval = expert_probability(y_model, sparse_eval)
    router_eval = router.predict_proba(router_meta_features((h_eval, u_eval, y_eval)))[:, 1]

    decision = {
        "gate_on": 0,
        "threshold": float(threshold),
        "inner_folds": int(inner_folds),
        "inner_base_mean4": float(np.mean([metric_row(train_labels, h_oof)[m] for m in PAPER_METRICS])),
        "inner_selected_mean4": float(np.mean([selected_metrics[m] for m in PAPER_METRICS])),
        "message": json.dumps({
            "branch": "sample_router",
            "experts": ["H", "U", "Y"],
            "router_fit_scope": "outer_training_inner_OOF",
            "threshold_selection_scope": "outer_training_inner_OOF",
            "threshold": float(threshold),
            "router_c": 0.25,
        }, sort_keys=True),
    }
    return router_eval, decision


def evaluate_multiobjective_router(pool, structural, sparse_view, labels,
                                   train_idx, eval_idx, seed, args):
    """V5 router with five-metric inner-OOF simplex selection.

    All expert probabilities, the router, the fusion weights, and the
    threshold are fitted/selected inside the outer training fold.  The outer
    validation labels and the locked final-test partition are never used.
    """
    if sparse_view is None:
        probability, decision = evaluate_branch(
            pool, structural, labels, train_idx, eval_idx, seed, args, True, True
        )
        decision["message"] = json.dumps({
            "branch": "multiobjective_router",
            "fallback": "paired_HSDI_SPRC",
            "reason": "width_below_threshold",
        }, sort_keys=True)
        return probability, decision

    dense_train = np.column_stack((pool[train_idx], structural[train_idx]))
    dense_eval = np.column_stack((pool[eval_idx], structural[eval_idx]))
    sparse_train = sparse_view[train_idx]
    sparse_eval = sparse_view[eval_idx]
    train_labels = labels[train_idx]

    h_oof, _, inner_folds = fit_oof_branch(dense_train, train_labels, seed + 17, args)
    u_oof, _, u_folds = fit_oof_linear_branch(sparse_train, train_labels, seed + 17, args)
    y_oof = fit_oof_raw_expert("Y", sparse_train, train_labels, seed + 17, args)
    if int(inner_folds) != int(u_folds):
        raise RuntimeError("V5 expert OOF fold counts differ")

    # The router itself is trained on OOF expert summaries, never on in-fold
    # probabilities.  Its output is another candidate in the simplex.
    meta_oof = router_meta_features((h_oof, u_oof, y_oof))
    router = Pipeline([
        ("scale", StandardScaler()),
        ("router", LogisticRegression(
            C=0.25, solver="liblinear", class_weight="balanced",
            max_iter=1000, random_state=int(seed + 811),
        )),
    ]).fit(meta_oof, train_labels)
    router_oof = router.predict_proba(meta_oof)[:, 1]

    selected_oof, threshold, selected_metrics, weights = select_router_multiobjective(
        train_labels, (h_oof, u_oof, y_oof, router_oof), args
    )

    h_model = fit_forest(dense_train, train_labels, seed, args)
    h_eval, _ = predict_risk(h_model, dense_eval)
    u_model = fit_linear(sparse_train, train_labels, seed, args)
    u_eval, _ = predict_linear(u_model, sparse_eval)
    y_model = fit_raw_expert("Y", sparse_train, train_labels, seed, args)
    y_eval = expert_probability(y_model, sparse_eval)
    router_eval = router.predict_proba(
        router_meta_features((h_eval, u_eval, y_eval))
    )[:, 1]

    eval_probability = np.zeros_like(router_eval, dtype=np.float64)
    for weight, block in zip(weights, (h_eval, u_eval, y_eval, router_eval)):
        eval_probability += float(weight) * block

    decision = {
        "gate_on": 0,
        "threshold": float(threshold),
        "inner_folds": int(inner_folds),
        "inner_base_mean4": float(np.mean([
            metric_row(train_labels, h_oof)[m] for m in PAPER_METRICS
        ])),
        "inner_selected_mean4": float(np.mean([
            selected_metrics[m] for m in PAPER_METRICS
        ])),
        "message": json.dumps({
            "branch": "multiobjective_router",
            "experts": ["H", "U", "Y", "router"],
            "weights": [float(v) for v in weights],
            "objective_metrics": list(METRICS),
            "inner_selected_metrics": selected_metrics,
            "inner_selected_min5": float(min(selected_metrics[m] for m in METRICS)),
            "router_fit_scope": "outer_training_inner_OOF",
            "threshold_selection_scope": "outer_training_inner_OOF",
            "router_c": 0.25,
        }, sort_keys=True),
    }
    return eval_probability, decision


def evaluate_expert_pool(pool, structural, raw, labels, train_idx, eval_idx, seed, args,
                         fitted_predictions=None, tune_threshold=False):
    """Probe representation capacity with a bounded training-only selection.

    This has no SPRC stage and no threshold tuning. The inner CV selection
    score is descriptive, not an unbiased performance estimate. Only the
    untouched outer-fold predictions contribute to reported metrics.
    """
    if raw is None:
        p, decision = evaluate_branch(pool, structural, labels, train_idx, eval_idx,
                                      seed, args, True, False)
        decision["message"] = json.dumps({"branch": "Z", "fallback": "paired_HSDI",
                                          "reason": "width_below_threshold"})
        return p, decision
    train_labels = labels[train_idx]
    dense_train = np.column_stack((pool[train_idx], structural[train_idx]))
    dense_eval = np.column_stack((pool[eval_idx], structural[eval_idx]))
    raw_train, raw_eval = raw[train_idx], raw[eval_idx]
    dense_oof, _, folds = fit_oof_branch(dense_train, train_labels, seed + 17, args)
    expert_oof = {code: fit_oof_raw_expert(code, raw_train, train_labels, seed + 17, args)
                  for code in ("U", "X", "Y")}
    base_metrics = metric_row(train_labels, dense_oof)
    candidates = []
    candidate_probabilities = []

    def add_candidate(code, weight, probability):
        metrics = metric_row(train_labels, probability)
        mean4 = float(np.mean([metrics[m] for m in PAPER_METRICS]))
        # Exact ties prefer less intervention; candidate menu is fixed globally.
        score = (mean4, metrics["roc_auc"], -float(weight))
        candidates.append((score, code, float(weight), metrics))
        candidate_probabilities.append((code, float(weight), np.asarray(probability, dtype=np.float64)))

    add_candidate("H", 0.0, dense_oof)
    for code in ("U", "X", "Y"):
        for weight in (0.25, 0.5, 0.75, 1.0):
            add_candidate(code, weight, (1.0 - weight) * dense_oof + weight * expert_oof[code])
    best = max(candidates, key=lambda item: item[0])
    _, code, weight, selected_metrics = best
    selected_oof = next(probability for c, w, probability in candidate_probabilities
                         if c == code and abs(w - weight) < 1e-12)
    threshold = 0.5
    threshold_metrics = selected_metrics
    threshold_info = {"threshold_tuned": False, "threshold_reason": "disabled"}
    if tune_threshold:
        best_threshold = None
        thresholds = np.arange(float(args.threshold_low),
                               float(args.threshold_high) + 0.5 * float(args.threshold_step),
                               float(args.threshold_step))
        for candidate_threshold in thresholds:
            candidate_threshold_metrics = metric_row(train_labels, selected_oof,
                                                     float(candidate_threshold))
            score = (float(np.mean([candidate_threshold_metrics[m] for m in PAPER_METRICS])),
                     float(candidate_threshold_metrics["roc_auc"]),
                     -abs(float(candidate_threshold) - 0.5))
            if best_threshold is None or score > best_threshold[0]:
                best_threshold = (score, float(candidate_threshold), candidate_threshold_metrics)
        if best_threshold is not None:
            _, threshold, threshold_metrics = best_threshold
            threshold_info = {
                "threshold_tuned": True,
                "threshold_selection_scope": "outer_training_inner_OOF",
                "threshold": float(threshold),
                "threshold_mean4": float(np.mean([threshold_metrics[m] for m in PAPER_METRICS])),
            }
    available = {} if fitted_predictions is None else fitted_predictions
    if "H" in available:
        dense_probability = available["H"]
    else:
        dense_model = fit_forest(dense_train, train_labels, seed, args)
        dense_probability, _ = predict_risk(dense_model, dense_eval)
    if weight == 0.0:
        probability = dense_probability.copy()
    else:
        if code in available:
            selected_probability = available[code]
        else:
            model = fit_raw_expert(code, raw_train, train_labels, seed, args)
            selected_probability = expert_probability(model, raw_eval)
        probability = (1.0 - weight) * dense_probability + weight * selected_probability
    table = [{"expert": c, "expert_weight": w, "metrics": m,
              "mean4": s[0]} for s, c, w, m in candidates]
    decision = {"gate_on": 0, "threshold": float(threshold), "inner_folds": folds,
                "inner_base_mean4": float(np.mean([base_metrics[m] for m in PAPER_METRICS])),
                "inner_selected_mean4": float(np.mean([threshold_metrics[m] for m in PAPER_METRICS])),
                "message": json.dumps(dict({"branch": "expert_pool_thresholded" if tune_threshold else "expert_pool_no_SPRC", "expert": code,
                    "expert_weight": weight, "candidate_count": len(table), "candidate_table": table,
                    "selection_scope": "outer_training_inner_OOF"}, **threshold_info), sort_keys=True)}
    return probability, decision


def fold_pairs(labels, development, final_test, seed, args):
    if args.evaluation_scope == "final-test":
        return [(development, final_test)]
    local_labels = labels[development]
    splitter = StratifiedKFold(n_splits=int(args.folds), shuffle=True, random_state=int(seed))
    return [(development[tr], development[va]) for tr, va in splitter.split(np.zeros(len(development)), local_labels)]


def main():
    args = parse_args()
    # This revision is for development comparisons only. Freeze and audit the
    # final evaluation separately after model selection is complete.
    if args.evaluation_scope != "development-cv":
        raise SystemExit("This paired-comparison revision supports development-cv only")
    requested = list(dict.fromkeys(args.experiments))
    unknown = [code for code in requested if code not in EXPERIMENTS]
    if unknown:
        raise SystemExit("Unknown experiments: %s" % unknown)
    if args.evaluation_scope == "final-test" and not args.confirm_final_test:
        raise SystemExit("final-test requires --confirm-final-test")
    if args.evaluation_scope == "development-cv" and args.folds < 2:
        raise SystemExit("--folds must be >=2")
    if args.trees < 1 or args.bins < 8 or args.bins > 128:
        raise SystemExit("Use trees>=1 and 8<=bins<=128")
    if args.sparse_width_threshold < 1 or args.linear_max_iter < 1:
        raise SystemExit("sparse-width-threshold and linear-max-iter must be positive")
    if min(args.coordinate_k, args.expert_trees, args.expert_min_leaf) < 1:
        raise SystemExit("Coordinate count, expert trees and leaf size must be positive")
    if args.rbf_c <= 0 or args.rbf_gamma <= 0 or args.expert_calibration_folds < 2:
        raise SystemExit("RBF parameters must be positive; calibration requires >=2 folds")

    manifest_path = Path(args.manifest).expanduser().resolve()
    split_dir = Path(args.locked_splits_dir).expanduser().resolve()
    project_root = Path(args.project_root).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise SystemExit("Output directory is non-empty; add --overwrite or choose another directory")
    output.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(manifest_path)
    if len({row["dataset"] for row in rows}) != len(rows):
        raise SystemExit("Manifest contains duplicate dataset names")
    print("START development-only expert probe: datasets=%d experiments=%s" %
          (len(rows), ",".join(requested)), flush=True)
    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    if not seeds:
        raise SystemExit("No seeds supplied")

    all_fold_rows = []
    all_decisions = []
    provenance = []

    for row in rows:
        dataset = row["dataset"]
        print("LOAD %s" % dataset, flush=True)
        raw, labels, source = reconstruct_detection_rows(dataset, project_root, row["labels_path"])
        development, final_test = load_locked_indices(split_dir / (dataset + ".npz"), len(labels))
        if sparse.issparse(raw):
            source["raw_shape"] = list(raw.shape)
        else:
            source["raw_shape"] = list(np.asarray(raw).shape)
        if args.dry_run:
            source["pool_shape"] = "not built"
            source["structural_shape"] = "not built"
            source["sparse_shape"] = "not built"
            source["sparse_branch_enabled"] = int(
                int(source["raw_shape"][1]) >= int(args.sparse_width_threshold)
            )
            source["development_rows"] = int(len(development))
            source["final_test_rows"] = int(len(final_test))
            source["labels_sha256"] = sha256_array(labels)
            provenance.append(source)
            print("CHECKED %s raw=%s dev=%d final=%d" %
                  (dataset, source["raw_shape"], len(development), len(final_test)), flush=True)
            del raw
            continue
        pool, structural = build_views(raw, args.bins)
        sparse_view = build_sparse_view(raw, args.sparse_width_threshold)
        source["pool_shape"] = list(pool.shape)
        source["structural_shape"] = list(structural.shape)
        source["sparse_shape"] = (
            list(sparse_view.shape) if sparse_view is not None
            else "disabled_width_below_threshold"
        )
        source["sparse_branch_enabled"] = int(sparse_view is not None)
        source["labels_sha256"] = sha256_array(labels)
        provenance.append(source)

        for seed in seeds:
            for fold_no, (train_idx, eval_idx) in enumerate(fold_pairs(labels, development, final_test, seed, args), 1):
                print("START %s seed=%d fold=%d" % (dataset, seed, fold_no), flush=True)
                predictions = {}
                decisions = {}
                if "R" in requested:
                    predictions["R"], decisions["R"] = evaluate_branch(
                        pool, structural, labels, train_idx, eval_idx, seed + fold_no, args, False, False)
                if "H" in requested:
                    predictions["H"], decisions["H"] = evaluate_branch(
                        pool, structural, labels, train_idx, eval_idx, seed + fold_no, args, True, False)
                if "S" in requested:
                    predictions["S"], decisions["S"] = evaluate_branch(
                        pool, structural, labels, train_idx, eval_idx, seed + fold_no, args, False, True)
                if "T" in requested:
                    predictions["T"], decisions["T"] = evaluate_branch(
                        pool, structural, labels, train_idx, eval_idx, seed + fold_no, args, True, True)
                if "U" in requested:
                    predictions["U"], decisions["U"] = evaluate_sparse_branch(
                        sparse_view, pool, structural, labels, train_idx, eval_idx,
                        seed + fold_no, args, False)
                if "W" in requested:
                    predictions["W"], decisions["W"] = evaluate_adaptive_branch(
                        pool, structural, sparse_view, labels, train_idx, eval_idx,
                        seed + fold_no, args, use_sprc=False)
                if "V" in requested:
                    predictions["V"], decisions["V"] = evaluate_adaptive_branch(
                        pool, structural, sparse_view, labels, train_idx, eval_idx,
                        seed + fold_no, args)
                for code in ("X", "Y"):
                    if code in requested:
                        predictions[code], decisions[code] = evaluate_raw_expert(
                            code, sparse_view, pool, structural, labels, train_idx, eval_idx,
                            seed + fold_no, args)
                if "Z" in requested:
                    predictions["Z"], decisions["Z"] = evaluate_expert_pool(
                        pool, structural, sparse_view, labels, train_idx, eval_idx,
                        seed + fold_no, args, fitted_predictions=predictions,
                        tune_threshold=False)
                if "Q" in requested:
                    predictions["Q"], decisions["Q"] = evaluate_expert_pool(
                        pool, structural, sparse_view, labels, train_idx, eval_idx,
                        seed + fold_no, args, fitted_predictions=predictions,
                        tune_threshold=True)
                if "V2" in requested:
                    predictions["V2"], decisions["V2"] = evaluate_sample_router(
                        pool, structural, sparse_view, labels, train_idx, eval_idx,
                        seed + fold_no, args)
                if "V3" in requested:
                    predictions["V3"], decisions["V3"] = evaluate_sample_router(
                        pool, structural, sparse_view, labels, train_idx, eval_idx,
                        seed + fold_no, args, robust_threshold=True)
                if "V5" in requested:
                    predictions["V5"], decisions["V5"] = evaluate_multiobjective_router(
                        pool, structural, sparse_view, labels, train_idx, eval_idx,
                        seed + fold_no, args)

                for code, probability in predictions.items():
                    metric = metric_row(labels[eval_idx], probability, decisions[code].get("threshold", 0.5))
                    all_fold_rows.append({
                        "dataset": dataset,
                        "experiment": code,
                        "experiment_name": EXPERIMENTS[code][0],
                        "seed": int(seed),
                        "fold": int(fold_no),
                        "scope": args.evaluation_scope,
                        **metric,
                    })
                    for local_no, sample_index in enumerate(eval_idx):
                        threshold = float(decisions[code].get("threshold", 0.5))
                        all_decisions.append({
                            "dataset": dataset,
                            "experiment": code,
                            "seed": int(seed),
                            "fold": int(fold_no),
                            "scope": args.evaluation_scope,
                            "sample_index": int(sample_index),
                            "y_true": int(labels[sample_index]),
                            "y_score": float(probability[local_no]),
                            "y_pred": int(probability[local_no] >= threshold),
                            "threshold": threshold,
                            "gate_on": int(decisions[code].get("gate_on", 0)),
                        })
                    decisions[code].update({"dataset": dataset, "experiment": code,
                                            "seed": int(seed), "fold": int(fold_no),
                                            "scope": args.evaluation_scope})
                    all_decisions.append(decisions[code])
                print("DONE %s seed=%s fold=%s (%s)" % (dataset, seed, fold_no, args.evaluation_scope), flush=True)

        del raw, pool, structural, sparse_view

    if args.dry_run:
        preflight_fields = [
            "dataset", "attacker", "representation", "test_path", "attack_path", "test_rows",
            "attack_rows", "detector_row_rule", "raw_shape", "development_rows", "final_test_rows",
            "pool_shape", "structural_shape", "sparse_shape", "sparse_branch_enabled", "labels_sha256",
        ]
        write_csv(output / "preflight.csv", provenance, preflight_fields)
        print("Preflight passed for %d datasets; no model was trained." % len(provenance), flush=True)
        return

    fold_fields = ["dataset", "experiment", "experiment_name", "seed", "fold", "scope"] + METRICS
    write_csv(output / "fold_metrics.csv", all_fold_rows, fold_fields)
    write_csv(output / "provenance.csv", provenance, [
        "dataset", "attacker", "representation", "test_path", "attack_path", "test_rows",
        "attack_rows", "detector_row_rule", "raw_shape", "pool_shape", "structural_shape",
        "sparse_shape", "sparse_branch_enabled", "labels_sha256",
    ])
    decision_fields = ["dataset", "experiment", "seed", "fold", "scope", "sample_index", "y_true",
                      "y_score", "y_pred", "threshold", "gate_on", "inner_folds", "inner_base_mean4",
                      "inner_selected_mean4", "message"]
    sample_rows = [r for r in all_decisions if "sample_index" in r]
    gate_rows = [r for r in all_decisions if "sample_index" not in r]
    write_csv(output / "oof_predictions.csv", sample_rows, decision_fields[:11])
    write_csv(output / "gate_decisions.csv", gate_rows, [
        "dataset", "experiment", "seed", "fold", "scope", "gate_on", "threshold",
        "inner_folds", "inner_base_mean4", "inner_selected_mean4", "message",
    ])
    write_csv(output / "experiment_definitions.csv", [
        {"experiment": code, "experiment_name": EXPERIMENTS[code][0], "description": EXPERIMENTS[code][1]}
        for code in requested
    ], ["experiment", "experiment_name", "description"])

    by_dataset = []
    for dataset in sorted(set(r["dataset"] for r in all_fold_rows)):
        for code in requested:
            subset = [r for r in all_fold_rows if r["dataset"] == dataset and r["experiment"] == code]
            if not subset:
                continue
            item = {"dataset": dataset, "experiment": code, "experiment_name": EXPERIMENTS[code][0]}
            for metric in METRICS:
                values = np.asarray([float(r[metric]) for r in subset], dtype=np.float64)
                item[metric + "_mean"] = float(np.mean(values))
                item[metric + "_std"] = float(np.std(values))
            by_dataset.append(item)
    by_fields = ["dataset", "experiment", "experiment_name"] + [metric + "_" + suffix for metric in METRICS for suffix in ("mean", "std")]
    write_csv(output / "summary_by_dataset.csv", by_dataset, by_fields)

    overall = []
    for code in requested:
        subset = [r for r in by_dataset if r["experiment"] == code]
        item = {"experiment": code, "experiment_name": EXPERIMENTS[code][0], "n_datasets": len(subset)}
        for metric in METRICS:
            values = np.asarray([float(r[metric + "_mean"]) for r in subset], dtype=np.float64)
            item[metric + "_macro_mean"] = float(np.mean(values))
            item[metric + "_across_dataset_std"] = float(np.std(values))
        overall.append(item)
    overall_fields = ["experiment", "experiment_name", "n_datasets"] + [metric + "_" + suffix for metric in METRICS for suffix in ("macro_mean", "across_dataset_std")]
    write_csv(output / "summary_overall.csv", overall, overall_fields)

    metadata = {
        "script": "innovation_hsdi_router_v5_multiobjective",
        "revision": "five-metric-inner-oof-simplex-router-v5",
        "purpose": "development-only multi-objective router comparison; final-test not run",
        "Z_uses_SPRC": False,
        "Z_candidate_count": 13,
        "Z_weights": [0.0, 0.25, 0.5, 0.75, 1.0],
        "Z_threshold": 0.5,
        "Z_raw_experts": ["U", "X", "Y"],
        "paper_reference_used_for_fitting": False,
        "raw_to_legacy_sample_identity_verified": False,
        "shared_estimator_seed": "outer_seed + fold_number for all experiments",
        "shared_inner_splits": True,
        "arguments": vars(args),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "method_scope": "single-source two-view multimodal",
        "modality_definitions": {
            "distribution_occupancy": "block pooling and global statistics from each raw row",
            "structural_relational": "local block transitions plus matrix row/column statistics from the same raw row",
            "fusion": "within-row feature concatenation after independent view construction",
            "sparse_preserving": "wide raw rows retained as CSR and fitted with MaxAbsScaler + balanced logistic regression",
            "adaptive_fusion": "dense/sparse probability weight selected from outer-training inner OOF only",
        },
        "evaluation_scope": args.evaluation_scope,
        "confirm_final_test": bool(args.confirm_final_test),
        "manifest": str(manifest_path),
        "locked_splits_dir": str(split_dir),
        "project_root": str(project_root),
        "seeds": seeds,
        "folds": int(args.folds),
        "inner_folds": int(args.inner_folds),
        "trees": int(args.trees),
        "bins": int(args.bins),
        "sparse_width_threshold": int(args.sparse_width_threshold),
        "sparse_c": float(args.sparse_c),
        "linear_max_iter": int(args.linear_max_iter),
        "blend_step": float(args.blend_step),
        "experiments": requested,
        "within_row_two_view_derived": True,
        "cross_view_pairing_verified": False,
        "cross_attack_parent_ids_verified": False,
        "detector_labels_reconstructed_from_seed42_test_attack_rule": True,
        "final_test_evaluated": args.evaluation_scope == "final-test",
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Results written to: %s" % output, flush=True)


if __name__ == "__main__":
    main()
