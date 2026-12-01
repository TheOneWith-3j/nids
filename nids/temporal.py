"""Item 5: realistic generalisation - train on some capture days, test on others.

CIC-IDS2017 is split over 5 days; each attack type lives on specific days, so a
day-based split tests detection of traffic (and attack families) the model has
never seen, which a random split cannot.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import GROUP_COL, LABEL_COL, TARGET_COL
from .evaluate import basic_metrics
from .preprocessing import feature_columns, stratified_cap

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def group_of(fname: str) -> str:
    low = str(fname).lower()
    for d in WEEKDAYS:
        if d in low:
            return d.capitalize()
    return Path(str(fname)).stem


def order_groups(groups):
    groups = list(groups)
    wd = [g for g in (d.capitalize() for d in WEEKDAYS) if g in groups]
    return wd + sorted(g for g in groups if g not in wd)


def _fit_predict(df, feats, tr_mask, te_mask, factory, cap, seed):
    tr = stratified_cap(df[tr_mask], cap, seed)
    te = df[te_mask]
    if tr[TARGET_COL].nunique() < 2 or len(te) == 0:
        return None
    cols = [c for c in feats if tr[c].nunique() > 1]
    model = factory()
    model.fit(tr[cols], tr[TARGET_COL])
    return model.predict(te[cols]), te, tr


def run_temporal(df, factories: dict, seed: int, train_groups, cap: int, random_split: dict):
    feats = feature_columns(df)
    day = df[GROUP_COL].map(group_of)
    groups = order_groups(day.unique())
    if len(groups) < 2:
        raise ValueError("Need CSVs from at least two different days/files.")
    if train_groups:
        tg = [g.strip().capitalize() if g.strip().lower() in WEEKDAYS else g.strip() for g in train_groups]
        missing = [g for g in tg if g not in groups]
        if missing:
            raise ValueError(f"Unknown train day(s) {missing}; available: {groups}")
    else:
        tg = groups[:max(1, round(0.6 * len(groups)))]
    test_g = [g for g in groups if g not in tg]
    if not test_g:
        raise ValueError("All days were chosen for training; nothing left to test on.")
    tr_mask, te_mask = day.isin(tg), day.isin(test_g)
    scenario = f"train {'+'.join(tg)} -> test {'+'.join(test_g)}"

    comp, per_attack = [], []
    for name, factory in factories.items():
        print(f"  [temporal] {name}: {scenario}")
        r = _fit_predict(df, feats, tr_mask, te_mask, factory, cap, seed)
        if r is None:
            continue
        pred, te, tr = r
        m = basic_metrics(te[TARGET_COL].to_numpy(), pred)
        comp.append({"scenario": "temporal split", "model": name, **m})
        if name in random_split:
            rs = random_split[name]
            comp.append({"scenario": "random split (main)", "model": name,
                         "n": np.nan, "n_attack": np.nan, "accuracy": rs["accuracy"],
                         "precision": rs["precision"], "recall": rs["recall"],
                         "f1": rs["f1"], "fpr": rs["fpr"]})
        seen = set(tr[LABEL_COL].unique())
        t = te.assign(_pred=pred)
        t = t[t[TARGET_COL] == 1]
        for lab, g in t.groupby(LABEL_COL):
            per_attack.append({"model": name, "attack": lab, "n_test_flows": len(g),
                               "detection_rate": float(g["_pred"].mean()),
                               "seen_in_training": lab in seen})
    comp = pd.DataFrame(comp)
    per_attack = pd.DataFrame(per_attack)

    lodo = []
    for g in groups:
        for name, factory in factories.items():
            print(f"  [LODO] hold out {g}: {name}")
            r = _fit_predict(df, feats, ~(day == g), day == g, factory, cap, seed)
            if r is None:
                continue
            pred, te, _ = r
            m = basic_metrics(te[TARGET_COL].to_numpy(), pred)
            lodo.append({"held_out_day": g, "model": name, "n_flows": m["n"],
                         "n_attack_flows": m["n_attack"], "recall": m["recall"],
                         "fpr": m["fpr"], "f1": m["f1"]})
    return scenario, comp, per_attack, pd.DataFrame(lodo)
