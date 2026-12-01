"""Item 6: multi-class attack-type classification (macro-F1 and per-class metrics)."""
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split

from .config import LABEL_COL
from .preprocessing import cap_xy, feature_columns


def run_multiclass(df, factories: dict, seed: int, min_count: int, cap: int):
    feats = feature_columns(df)
    y = df[LABEL_COL].copy()
    counts = y.value_counts()
    rare = list(counts[counts < min_count].index)
    if rare:  # too few examples to learn or evaluate reliably -> pooled class
        y = y.where(~y.isin(rare), "Other-Rare")
    c = y.value_counts()
    keep = y.map(c) >= 5
    X, y = df.loc[keep, feats], y[keep]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    Xtr, ytr = cap_xy(Xtr, ytr, cap, seed)
    cols = [f for f in feats if Xtr[f].nunique() > 1]
    classes = sorted(y.unique())

    summary, per_class, cms = [], {}, {}
    for name, factory in factories.items():
        print(f"  [multiclass] {name} ({len(classes)} classes)")
        model = factory()
        model.fit(Xtr[cols], ytr)
        pred = model.predict(Xte[cols])
        summary.append({
            "model": name, "accuracy": accuracy_score(yte, pred),
            "macro_precision": precision_score(yte, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(yte, pred, average="macro", zero_division=0),
            "macro_f1": f1_score(yte, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(yte, pred, average="weighted", zero_division=0)})
        rep = classification_report(yte, pred, labels=classes, output_dict=True, zero_division=0)
        per_class[name] = pd.DataFrame(rep).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
        cms[name] = confusion_matrix(yte, pred, labels=classes, normalize="true")

    f1_table = pd.DataFrame({f"{n} F1": d["f1-score"] for n, d in per_class.items()})
    f1_table.insert(0, "support", next(iter(per_class.values()))["support"].astype(int))
    f1_table.insert(0, "class", f1_table.index)
    return pd.DataFrame(summary), f1_table.reset_index(drop=True), per_class, cms, classes, rare
