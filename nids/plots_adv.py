"""Figures for the advanced experiments."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from .plots import _c, _save


def plot_pr_curves(y_true, scores: dict, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (name, s) in enumerate(scores.items()):
        p, r, _ = precision_recall_curve(y_true, s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(y_true, s):.3f})", color=_c(name, i))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves (test set)")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, path)


def plot_recall_at_fpr(table: pd.DataFrame, path):
    models = list(dict.fromkeys(table["model"]))
    targets = sorted(table["target_fpr"].unique())
    x = np.arange(len(targets))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate(models):
        sub = table[table.model == m].set_index("target_fpr").loc[targets]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, sub["test_recall"], w, label=m, color=_c(m, i))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.1%}" for t in targets])
    ax.set_xlabel("Target false-positive rate (threshold chosen on validation set)")
    ax.set_ylabel("Test recall (attacks detected)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Detection rate at a fixed false-alarm budget")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_cv(cv_df: pd.DataFrame, path):
    metrics = ["f1", "recall", "fpr"]
    models = list(dict.fromkeys(cv_df["model"]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, m in zip(axes, metrics):
        mean = [cv_df[cv_df.model == k][m].mean() for k in models]
        std = [cv_df[cv_df.model == k][m].std(ddof=1) for k in models]
        ax.bar(range(len(models)), mean, yerr=std, capsize=4, color=[_c(k, i) for i, k in enumerate(models)])
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([k.replace(" (all benign)", "") for k in models], rotation=25, ha="right", fontsize=8)
        ax.set_title(f"CV {m.upper()} (mean ± std)")
    _save(fig, path)


def plot_temporal(comp: pd.DataFrame, path):
    metrics = ["recall", "f1", "fpr"]
    models = list(dict.fromkeys(comp["model"]))
    scen = list(dict.fromkeys(comp["scenario"]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    w = 0.8 / len(scen)
    for ax, m in zip(axes, metrics):
        for j, sc in enumerate(scen):
            vals = [comp[(comp.model == k) & (comp.scenario == sc)][m].mean() for k in models]
            ax.bar(np.arange(len(models)) + (j - (len(scen) - 1) / 2) * w, vals, w, label=sc)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=8)
        ax.set_title(m.upper())
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=len(scen), fontsize=8)
    fig.suptitle("Random split vs day-based split (generalisation to unseen days)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lodo(lodo: pd.DataFrame, path):
    days = list(dict.fromkeys(lodo["held_out_day"]))
    models = list(dict.fromkeys(lodo["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    w = 0.8 / len(models)
    for ax, m in zip(axes, ["recall", "fpr"]):
        for i, k in enumerate(models):
            sub = lodo[lodo.model == k].set_index("held_out_day").reindex(days)
            ax.bar(np.arange(len(days)) + (i - (len(models) - 1) / 2) * w, sub[m].fillna(0), w,
                   label=k, color=_c(k, i))
        ax.set_xticks(range(len(days)))
        ax.set_xticklabels(days, rotation=20, ha="right", fontsize=8)
        ax.set_title(("Recall" if m == "recall" else "False-positive rate") + " on the held-out day")
    axes[0].legend(fontsize=8)
    fig.suptitle("Leave-one-day-out (train on all other days)")
    _save(fig, path)


def plot_multiclass_cm(cm, classes, title, path):
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * n + 2), max(5, 0.8 * n + 1.5)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    if n <= 14:
        for i in range(n):
            for j in range(n):
                if cm[i, j] >= 0.005:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


def plot_imbalance(table: pd.DataFrame, path):
    models = list(dict.fromkeys(table["model"]))
    strategies = list(dict.fromkeys(table["strategy"]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    w = 0.8 / len(models)
    for ax, m in zip(axes, ["test_recall", "test_fpr", "test_f1"]):
        for i, k in enumerate(models):
            sub = table[table.model == k].set_index("strategy").loc[strategies]
            ax.bar(np.arange(len(strategies)) + (i - (len(models) - 1) / 2) * w, sub[m], w,
                   label=k, color=_c(k, i))
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(strategies, rotation=20, ha="right", fontsize=8)
        ax.set_title(m.replace("test_", "test ").upper())
    axes[0].legend(fontsize=8)
    fig.suptitle("Imbalance-handling strategies (applied to training data only)")
    _save(fig, path)


def plot_importance_methods(rank: pd.DataFrame, path, top_k=12):
    cols = [("rf_impurity", "RF impurity"), ("perm_rf", "RF permutation (val F1 drop)"),
            ("mutual_info", "Mutual information")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, (c, title) in zip(axes, cols):
        rank[c].sort_values(ascending=False).head(top_k).sort_values().plot.barh(ax=ax, color="#4C72B0")
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=8)
    _save(fig, path)


def plot_selection_curve(sel: pd.DataFrame, path):
    models = list(dict.fromkeys(sel["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, mod in zip(axes, models):
        for method, g in sel[sel.model == mod].groupby("method", sort=False):
            g = g.sort_values("k")
            ax.plot(g["k"], g["test_f1"], marker="o", label=method)
        ax.set_xlabel("Number of features / PCA components (k)")
        ax.set_title(mod)
        ax.set_xscale("log")
    axes[0].set_ylabel("Test F1")
    axes[0].legend(fontsize=8)
    fig.suptitle("Performance vs number of features by selection method")
    _save(fig, path)


def plot_validation_curves(vc: pd.DataFrame, path):
    curves = list(dict.fromkeys(vc["curve"]))
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 4.2))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, curves):
        g = vc[vc.curve == c].sort_values("value")
        ax.plot(g["value"], g["train_f1"], marker="o", label="train F1", color="#4C72B0")
        ax.plot(g["value"], g["val_f1"], marker="s", label="validation F1", color="#DD8452")
        ax.set_xscale("log" if g["value"].max() / max(g["value"].min(), 1) > 20 else "linear")
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("complexity setting")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("F1")
    axes[0].legend(fontsize=8)
    fig.suptitle("Validation curves: bias-variance trade-off and regularisation")
    _save(fig, path)


def plot_learning_curves(lc: pd.DataFrame, path):
    models = list(dict.fromkeys(lc["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        g = lc[lc.model == m].sort_values("train_rows")
        ax.plot(g["train_rows"], g["train_f1"], marker="o", label="train F1", color="#4C72B0")
        ax.plot(g["train_rows"], g["val_f1"], marker="s", label="validation F1", color="#DD8452")
        ax.set_xscale("log")
        ax.set_xlabel("Training rows")
        ax.set_title(m)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("F1")
    axes[0].legend(fontsize=8)
    fig.suptitle("Learning curves")
    _save(fig, path)


def plot_bias_variance(bv: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(bv))
    ax.bar(x, bv["bias_sq"], label="bias² (incl. noise)", color="#4C72B0")
    ax.bar(x, bv["variance"], bottom=bv["bias_sq"], label="variance", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(bv["model"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Expected squared error of P(attack)")
    ax.set_title("Empirical bias-variance decomposition (bootstrap, validation set)")
    ax.legend()
    _save(fig, path)


def plot_reliability(curves: dict, path):
    names = list(dict.fromkeys(k[0] for k in curves))
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.6))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
        for (m, v), (mp, fp) in curves.items():
            if m == n and len(mp):
                ax.plot(mp, fp, marker="o", ms=3, label=v)
        ax.set_title(n)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed attack fraction")
    axes[0].legend(fontsize=8)
    fig.suptitle("Reliability diagrams (test set)")
    _save(fig, path)
