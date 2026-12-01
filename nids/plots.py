"""All figures (saved as PNG; headless-safe)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
from sklearn.tree import plot_tree

COLORS = {"Decision Tree": "#4C72B0", "Random Forest": "#DD8452",
          "Logistic Regression": "#55A868", "Linear SVM": "#C44E52",
          "Dummy (all benign)": "#8C8C8C"}


def _c(model, i=0):
    return COLORS.get(model, plt.get_cmap("tab10")(i % 10))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_distribution(label_counts: pd.Series, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    label_counts.sort_values().plot.barh(ax=ax, color="#55A868")
    ax.set_xscale("log")
    ax.set_xlabel("Number of flows (log scale)")
    ax.set_title("Class distribution after cleaning")
    for i, v in enumerate(label_counts.sort_values().values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8)
    _save(fig, path)


def plot_confusion_matrices(metrics: dict, path):
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, metrics.items()):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ConfusionMatrixDisplay(cm, display_labels=["Benign", "Malicious"]).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"{name}\nFPR={m['fpr']:.4%}  recall={m['recall']:.4%}", fontsize=10)
    _save(fig, path)


def plot_metric_comparison(metrics: dict, path):
    names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(names))
    n = len(metrics)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(9, 1.8 * n + 5), 4.8))
    for i, (model, m) in enumerate(metrics.items()):
        vals = [m[k] for k in names]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=model, color=_c(model, i))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}",
                    ha="center", fontsize=6, rotation=90, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    lo = min(min(m[k] for k in names) for m in metrics.values())
    ax.set_ylim(max(0.0, lo - 0.05), 1.05)
    ax.set_title("Test-set performance")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)


def plot_fpr_fnr(metrics: dict, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(2)
    n = len(metrics)
    w = 0.8 / n
    for i, (model, m) in enumerate(metrics.items()):
        vals = [m["fpr"] * 100, m["fnr"] * 100]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=model, color=_c(model, i))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["False positive rate\n(benign flagged)", "False negative rate\n(attacks missed)"])
    ax.set_ylabel("%")
    ax.set_title("Error rates on the test set (lower is better)")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_roc(scores: dict, y_true, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, (model, sc) in enumerate(scores.items()):
        fpr, tpr, _ = roc_curve(y_true, sc)
        ax.plot(fpr, tpr, label=model, color=_c(model, i))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)")
    ax.legend(loc="lower right")
    _save(fig, path)


def plot_feature_importances(importances: dict, path, top_k=15):
    fig, axes = plt.subplots(1, len(importances), figsize=(7 * len(importances), 5.5))
    axes = np.atleast_1d(axes)
    for ax, (model, s) in zip(axes, importances.items()):
        top = s.sort_values(ascending=False).head(top_k).sort_values()
        top.plot.barh(ax=ax, color=COLORS.get(model))
        ax.set_title(f"{model}: top {top_k} features")
        ax.set_xlabel("Importance (mean decrease in impurity)")
    _save(fig, path)


def plot_per_attack(detection: dict, path):
    df = pd.DataFrame({m: d["detection_rate"] for m, d in detection.items()})
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    df.plot.bar(ax=ax, color=[COLORS.get(c) for c in df.columns])
    ax.set_ylabel("Detection rate (recall)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_title("Detection rate per attack type (test set)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, path)


def plot_decision_tree(model, feature_names, path, max_depth=3):
    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(model, max_depth=max_depth, feature_names=list(feature_names),
              class_names=["Benign", "Malicious"], filled=True, rounded=True,
              fontsize=8, ax=ax)
    ax.set_title(f"Decision Tree (first {max_depth} levels shown)")
    _save(fig, path)
