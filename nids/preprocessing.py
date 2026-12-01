"""Cleaning, binary labelling, stratified splitting and sampling helpers."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import BENIGN_LABEL, GROUP_COL, ID_COLUMNS, LABEL_COL, TARGET_COL

META_COLS = (LABEL_COL, TARGET_COL, GROUP_COL)


def feature_columns(df: pd.DataFrame):
    return [c for c in df.columns if c not in META_COLS]


def clean(df: pd.DataFrame, drop_dest_port: bool = False):
    """Remove identifiers, inf/NaN rows and duplicates; add the binary target.

    Duplicates are removed BEFORE splitting so identical flows cannot end up in
    both the training and test sets (a classic source of leakage).
    """
    report = {"rows_raw": int(len(df))}
    df = df.copy()

    drop = [c for c in ID_COLUMNS if c in df.columns]
    if drop_dest_port and "Destination Port" in df.columns:
        drop.append("Destination Port")
    df = df.drop(columns=drop)
    report["dropped_columns"] = drop

    feats = [c for c in df.columns if c not in (LABEL_COL, GROUP_COL)]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)

    n = len(df)
    df = df.dropna()
    report["rows_dropped_missing_or_inf"] = int(n - len(df))

    n = len(df)
    df = df.drop_duplicates(subset=feats + [LABEL_COL])
    report["rows_dropped_duplicates"] = int(n - len(df))

    df[feats] = df[feats].astype("float32")
    df[TARGET_COL] = (df[LABEL_COL].str.upper() != BENIGN_LABEL).astype(int)
    df = df.reset_index(drop=True)

    report["rows_clean"] = int(len(df))
    report["n_features"] = len(feats)
    report["benign_rows"] = int((df[TARGET_COL] == 0).sum())
    report["malicious_rows"] = int((df[TARGET_COL] == 1).sum())
    return df, report


def split_data(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2,
               val_size: float = 0.2):
    """Stratified train / validation / test split (default 60 / 20 / 20).

    Also fits the only data-dependent preprocessing step (removal of constant
    columns) on the TRAINING portion only and applies it to val/test.
    """
    X = df[feature_columns(df)]
    y = df[TARGET_COL]
    labels = df[LABEL_COL]

    X_tmp, X_test, y_tmp, y_test, l_tmp, l_test = train_test_split(
        X, y, labels, test_size=test_size, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val, l_train, l_val = train_test_split(
        X_tmp, y_tmp, l_tmp, test_size=val_size / (1 - test_size),
        stratify=y_tmp, random_state=seed)

    constant = X_train.columns[X_train.nunique() <= 1].tolist()  # fit on train only
    if constant:
        X_train, X_val, X_test = (d.drop(columns=constant) for d in (X_train, X_val, X_test))

    return {
        "X_train": X_train, "y_train": y_train, "labels_train": l_train,
        "X_val": X_val, "y_val": y_val, "labels_val": l_val,
        "X_test": X_test, "y_test": y_test, "labels_test": l_test,
        "constant_columns_removed": constant,
    }


def cap_xy(X, y, n: int, seed: int = 42):
    """Stratified subsample of (X, y) down to at most n rows (keeps class ratio)."""
    if len(X) <= n:
        return X, y
    X2, _, y2, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X2, y2


def stratified_cap(df: pd.DataFrame, n: int, seed: int = 42, min_per_class: int = 50):
    """Subsample a labelled DataFrame to ~n rows, keeping every label represented."""
    if len(df) <= n:
        return df
    frac = n / len(df)
    parts = []
    for _, g in df.groupby(LABEL_COL):
        k = min(len(g), max(int(round(len(g) * frac)), min_per_class))
        parts.append(g.sample(n=k, random_state=seed))
    return pd.concat(parts)
