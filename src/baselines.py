"""Baseline classifiers and evaluation metrics for music genre classification.

Implemented with pure NumPy so the baseline suite runs cleanly with minimal
dependencies and deterministic behavior across platforms.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance feature scaler fitted strictly on training data."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std < 1e-8] = 1.0
        self.std_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform().")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class MajorityClassBaseline:
    """ZeroR dummy baseline that always predicts the most frequent training genre."""

    name = "Majority Class (ZeroR)"

    def __init__(self) -> None:
        self.classes_: list[str] = []
        self.majority_class_: str = ""
        self.priors_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: list[str]) -> "MajorityClassBaseline":
        counts = Counter(y)
        self.classes_ = sorted(counts.keys())
        # Deterministic tie-breaking by alphabetical order
        self.majority_class_ = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        total = len(y)
        self.priors_ = np.array([counts[c] / total for c in self.classes_], dtype=np.float64)
        return self

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.majority_class_ for _ in range(len(X))]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile(self.priors_, (len(X), 1))


class NearestCentroidBaseline:
    """Euclidean nearest-centroid classifier in z-score standardized feature space."""

    def __init__(self, name: str = "Nearest Centroid") -> None:
        self.name = name
        self.scaler_ = StandardScaler()
        self.classes_: list[str] = []
        self.centroids_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "NearestCentroidBaseline":
        Xs = self.scaler_.fit_transform(X)
        y_arr = np.asarray(y)
        self.classes_ = sorted(set(y))
        self.centroids_ = np.vstack(
            [Xs[y_arr == cls].mean(axis=0) for cls in self.classes_]
        )
        return self

    def _distances(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        Xs = self.scaler_.transform(X)
        diff = Xs[:, None, :] - self.centroids_[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))

    def predict(self, X: np.ndarray) -> list[str]:
        dists = self._distances(X)
        indices = np.argmin(dists, axis=1)
        return [self.classes_[int(i)] for i in indices]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dists = self._distances(X)
        logits = -dists
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / np.sum(exps, axis=1, keepdims=True)


class KNNBaseline:
    """Euclidean k-Nearest Neighbors baseline with inverse-distance tie-breaking."""

    def __init__(self, k: int = 1, name: str | None = None) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.name = name or f"{k}-NN (Euclidean)"
        self.scaler_ = StandardScaler()
        self.X_train_: np.ndarray | None = None
        self.y_train_: list[str] = []
        self.classes_: list[str] = []

    def fit(self, X: np.ndarray, y: list[str]) -> "KNNBaseline":
        self.X_train_ = self.scaler_.fit_transform(X)
        self.y_train_ = list(y)
        self.classes_ = sorted(set(y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        Xs = self.scaler_.transform(X)
        diff = Xs[:, None, :] - self.X_train_[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2))
        eff_k = min(self.k, len(self.y_train_))

        probs = np.zeros((len(Xs), len(self.classes_)), dtype=np.float64)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}

        for row_i in range(len(Xs)):
            order = np.argsort(dists[row_i])[:eff_k]
            weights = 1.0 / (dists[row_i, order] + 1e-6)
            for idx, w in zip(order, weights):
                probs[row_i, cls_to_idx[self.y_train_[int(idx)]]] += w
            probs[row_i] /= np.sum(probs[row_i])
        return probs

    def predict(self, X: np.ndarray) -> list[str]:
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=1)
        return [self.classes_[int(i)] for i in indices]


class GaussianNBBaseline:
    """Diagonal Gaussian Naive Bayes baseline with variance smoothing."""

    def __init__(self, var_smoothing: float = 0.1, name: str = "Gaussian Naive Bayes") -> None:
        self.var_smoothing = var_smoothing
        self.name = name
        self.scaler_ = StandardScaler()
        self.classes_: list[str] = []
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.log_priors_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "GaussianNBBaseline":
        Xs = self.scaler_.fit_transform(X)
        y_arr = np.asarray(y)
        self.classes_ = sorted(set(y))
        n_total = len(y)
        global_var = np.var(Xs, axis=0) + 1e-6

        means = []
        variances = []
        log_priors = []
        for cls in self.classes_:
            subset = Xs[y_arr == cls]
            means.append(subset.mean(axis=0))
            if len(subset) > 1:
                var = subset.var(axis=0) + self.var_smoothing * global_var
            else:
                # Singleton class fallback: use smoothed global variance
                var = global_var * (1.0 + self.var_smoothing)
            variances.append(var)
            log_priors.append(np.log(len(subset) / n_total))

        self.means_ = np.vstack(means)
        self.vars_ = np.vstack(variances)
        self.log_priors_ = np.asarray(log_priors, dtype=np.float64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.vars_ is None or self.log_priors_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        Xs = self.scaler_.transform(X)
        # Log-likelihood per class
        diff = Xs[:, None, :] - self.means_[None, :, :]
        log_det = -0.5 * np.sum(np.log(2.0 * np.pi * self.vars_), axis=1)
        quad = -0.5 * np.sum((diff * diff) / self.vars_[None, :, :], axis=2)
        log_post = self.log_priors_[None, :] + log_det[None, :] + quad
        log_post -= np.max(log_post, axis=1, keepdims=True)
        probs = np.exp(log_post)
        return probs / np.sum(probs, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> list[str]:
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=1)
        return [self.classes_[int(i)] for i in indices]


@dataclass
class ClassificationMetrics:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    correct: int
    total: int
    labels: list[str]
    per_class: dict[str, dict[str, float | int]]
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict[str, object]:
        return {
            "accuracy": round(self.accuracy, 4),
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "macro_f1": round(self.macro_f1, 4),
            "correct": self.correct,
            "total": self.total,
            "labels": self.labels,
            "per_class": self.per_class,
            "confusion_matrix": self.confusion_matrix,
        }


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str] | None = None,
) -> ClassificationMetrics:
    """Compute Accuracy, Macro Precision/Recall/F1, per-class metrics, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")

    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    n_cls = len(labels)
    cm = np.zeros((n_cls, n_cls), dtype=int)

    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
        if yt in label_to_idx and yp in label_to_idx:
            cm[label_to_idx[yt], label_to_idx[yp]] += 1

    total = len(y_true)
    accuracy = correct / total if total else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for i, lbl in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        # Macro averages over labels present in y_true (support > 0)
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    return ClassificationMetrics(
        accuracy=accuracy,
        macro_precision=float(np.mean(precisions)) if precisions else 0.0,
        macro_recall=float(np.mean(recalls)) if recalls else 0.0,
        macro_f1=float(np.mean(f1s)) if f1s else 0.0,
        correct=correct,
        total=total,
        labels=labels,
        per_class=per_class,
        confusion_matrix=cm.tolist(),
    )
