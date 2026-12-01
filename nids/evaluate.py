"""Test-set evaluation: metrics, confusion matrix, FPR, timing, complexity."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .config import BENIGN_LABEL

NAN = float("nan")


def get_scores(model, X):
    """Continuous attack score (probability if available, else decision function)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def n_nodes(model):
    if isinstance(model, RandomForestClassifier):
        return int(sum(e.tree_.node_count for e in model.estimators_))
    if hasattr(model, "tree_"):
        return int(model.tree_.node_count)
    return None


def basic_metrics(y, pred) -> dict:
    """Metrics that stay defined when a class is absent (NaN instead of errors)."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "n_attack": int(tp + fn),
        "accuracy": float((tp + tn) / len(y)) if len(y) else NAN,
        "precision": float(tp / (tp + fp)) if (tp + fp) else NAN,
        "recall": float(tp / (tp + fn)) if (tp + fn) else NAN,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else NAN,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else NAN,
    }


def evaluate(model, X, y, train_time_s: float):
    t0 = time.perf_counter()
    pred = model.predict(X)
    predict_s = time.perf_counter() - t0
    score = get_scores(model, X)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,   # benign flagged as malicious
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,   # attacks missed
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "train_time_s": train_time_s,
        "predict_time_s": predict_s,
        "predict_time_per_1000_flows_ms": predict_s / len(X) * 1000 * 1000,
        "total_tree_nodes": n_nodes(model),
    }
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in metrics.items()}, pred, score


def per_attack_detection(labels: pd.Series, pred: np.ndarray) -> pd.Series:
    """Detection rate (recall) for each original attack label."""
    df = pd.DataFrame({"label": labels.values, "pred": pred})
    df = df[df["label"].str.upper() != BENIGN_LABEL]
    return df.groupby("label")["pred"].agg(["mean", "size"]).rename(
        columns={"mean": "detection_rate", "size": "n_test_flows"})
