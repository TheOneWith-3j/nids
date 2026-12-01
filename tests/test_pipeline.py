"""Smoke tests: run with `pytest -q` from the project root."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nids.data import load_raw
from nids.pipeline import run
from nids.preprocessing import clean, split_data
from nids.synthetic import generate_synthetic


def test_cleaning_and_split(tmp_path):
    generate_synthetic(tmp_path, n_rows=4000, seed=1)
    df, rep = clean(load_raw(tmp_path))
    assert rep["rows_dropped_missing_or_inf"] > 0          # inf/NaN were present and removed
    assert rep["rows_dropped_duplicates"] > 0
    assert "Source IP" in rep["dropped_columns"] and "Timestamp" in rep["dropped_columns"]
    s = split_data(df)
    total = len(s["X_train"]) + len(s["X_val"]) + len(s["X_test"])
    assert total == len(df)
    # stratified: malicious share is (almost) identical in every split
    shares = [s[f"y_{k}"].mean() for k in ("train", "val", "test")]
    assert max(shares) - min(shares) < 0.01
    # no row index shared across splits (no leakage)
    assert not set(s["X_train"].index) & set(s["X_test"].index)


def test_end_to_end(tmp_path):
    args = SimpleNamespace(data_dir=None, sample_frac=1.0, output_dir=str(tmp_path / "out"),
                           synthetic=True, n_synthetic=6000, quick=True, drop_dest_port=False,
                           n_jobs=1, seed=0)
    res = run(args)
    for m in res["metrics"].values():
        assert 0.5 < m["accuracy"] <= 1.0
    assert (tmp_path / "out" / "results_summary.md").exists()
    assert (tmp_path / "out" / "figures" / "confusion_matrices.png").exists()


def test_advanced_quick(tmp_path):
    from nids.advanced_pipeline import run_advanced
    args = SimpleNamespace(
        data_dir=None, sample_frac=1.0, output_dir=str(tmp_path / "adv"), synthetic=True,
        n_synthetic=5000, quick=True, drop_dest_port=False, n_jobs=1, seed=0, skip="features",
        cv_folds=3, n_boot=100, cap=20000, target_fprs=[0.01, 0.05], train_days="",
        min_class_count=20)
    res = run_advanced(args)
    assert res["failures"] == []
    out = tmp_path / "adv"
    for f in ("results_summary.md", "cv_results.csv", "leave_one_day_out.csv",
              "multiclass_summary.csv", "imbalance_strategies.csv",
              "threshold_operating_points.csv"):
        assert (out / f).exists(), f


def test_smote_and_undersample():
    import numpy as np
    from nids.imbalance import random_undersample, smote
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 6)).astype("float32")
    y = np.zeros(1000, dtype=int)
    y[:100] = 1
    Xs, ys = smote(X, y, 1.0, seed=0, pool=100)
    assert abs(ys.mean() - 0.5) < 0.01 and Xs.shape[1] == 6
    Xu, yu = random_undersample(X, y, 1.0, seed=0)
    assert yu.sum() == 100 and len(yu) == 200
