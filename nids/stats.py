"""Item 2: cross-validation with variance + significance tests."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate


def fpr_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else 0.0


SCORING = {
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "fpr": make_scorer(fpr_score),
}


def cv_all(models: dict, X, y, folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Stratified k-fold CV on the TRAINING data for every (already tuned) model.
    The same folds are used for all models, so fold results are paired."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        print(f"  [CV] {name} ({folds} folds) ...")
        res = cross_validate(clone(model), X, y, cv=cv, scoring=SCORING, n_jobs=1)
        for i in range(folds):
            rows.append({"model": name, "fold": i + 1,
                         **{m: float(res[f"test_{m}"][i]) for m in SCORING}})
    return pd.DataFrame(rows)


def cv_summary(cv_df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for model, g in cv_df.groupby("model", sort=False):
        row = {"model": model}
        for m in SCORING:
            row[m] = f"{g[m].mean():.4f} ± {g[m].std(ddof=1):.4f}"
        out.append(row)
    return pd.DataFrame(out)


def paired_tests(cv_df: pd.DataFrame, a: str, b: str, metrics=("f1", "recall", "fpr")):
    """Paired t-test over CV folds (b - a). Only k folds, so treat as indicative."""
    rows = []
    for m in metrics:
        xa = cv_df[cv_df.model == a].sort_values("fold")[m].to_numpy()
        xb = cv_df[cv_df.model == b].sort_values("fold")[m].to_numpy()
        diff = xb - xa
        if np.allclose(diff, diff[0]):
            t, p = float("nan"), float("nan")
        else:
            t, p = stats.ttest_rel(xb, xa)
        rows.append({"metric": m, f"{a} mean": xa.mean(), f"{b} mean": xb.mean(),
                     "mean diff (b-a)": diff.mean(), "t": float(t), "p_value": float(p)})
    return pd.DataFrame(rows)


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on the paired test-set predictions of two models."""
    y, a, b = (np.asarray(v) for v in (y, pred_a, pred_b))
    a_ok, b_ok = a == y, b == y
    only_a = int((a_ok & ~b_ok).sum())   # A right, B wrong
    only_b = int((~a_ok & b_ok).sum())   # B right, A wrong
    n = only_a + only_b
    p = float(stats.binomtest(min(only_a, only_b), n, 0.5).pvalue) if n else 1.0
    return {"only_A_correct": only_a, "only_B_correct": only_b, "p_value": p}


def _metrics_from_cells(draws: np.ndarray, which: str) -> dict:
    cells = np.arange(8)
    yy, aa, bb = cells // 4, (cells // 2) % 2, cells % 2
    pred = aa if which == "a" else bb
    tp = draws[:, (yy == 1) & (pred == 1)].sum(1).astype(float)
    fp = draws[:, (yy == 0) & (pred == 1)].sum(1).astype(float)
    fn = draws[:, (yy == 1) & (pred == 0)].sum(1).astype(float)
    tn = draws[:, (yy == 0) & (pred == 0)].sum(1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"f1": 2 * tp / (2 * tp + fp + fn), "recall": tp / (tp + fn),
                "precision": tp / (tp + fp), "fpr": fp / (fp + tn)}


def bootstrap_difference(y, pred_a, pred_b, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Bootstrap 95 % CI of metric(B) - metric(A) on the test set.

    Resampling rows is equivalent to a multinomial draw over the 8 cells
    (true class x A's prediction x B's prediction), which is very fast."""
    y, a, b = (np.asarray(v).astype(int) for v in (y, pred_a, pred_b))
    counts = np.bincount(y * 4 + a * 2 + b, minlength=8)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(y), counts / counts.sum(), size=n_boot)
    ma, mb = _metrics_from_cells(draws, "a"), _metrics_from_cells(draws, "b")
    rows = []
    for m in ("f1", "recall", "precision", "fpr"):
        d = mb[m] - ma[m]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append({"metric": m, "mean diff (B-A)": float(np.nanmean(d)),
                     "ci95_low": float(lo), "ci95_high": float(hi),
                     "significant": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)
