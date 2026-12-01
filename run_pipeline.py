#!/usr/bin/env python3
"""CLI entry point.

Examples
--------
  python run_pipeline.py --synthetic --quick          # 1-minute smoke test
  python run_pipeline.py --sample-frac 0.1            # real data, 10 % subset
  python run_pipeline.py --sample-frac 0.25 --drop-dest-port
"""
import argparse

from nids.config import DEFAULT_DATA_DIR, RANDOM_STATE, RESULTS_DIR
from nids.pipeline import run


def parse_args():
    p = argparse.ArgumentParser(description="Decision Tree vs Random Forest on CIC-IDS2017")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                   help="folder with the CIC-IDS2017 CSV files (default: data/raw)")
    p.add_argument("--sample-frac", type=float, default=0.1,
                   help="stratified fraction of each file to keep (default 0.1; use 1.0 for all rows)")
    p.add_argument("--output-dir", default=None,
                   help="where to write results (default: results/real or results/synthetic_demo)")
    p.add_argument("--synthetic", action="store_true",
                   help="generate and use a small synthetic stand-in dataset (demo/testing only)")
    p.add_argument("--n-synthetic", type=int, default=40000, help="rows for --synthetic")
    p.add_argument("--quick", action="store_true", help="use a much smaller hyper-parameter grid")
    p.add_argument("--drop-dest-port", action="store_true",
                   help="also drop 'Destination Port' (removes a possible shortcut feature)")
    p.add_argument("--n-jobs", type=int, default=-1, help="CPU cores for Random Forest (-1 = all)")
    p.add_argument("--seed", type=int, default=RANDOM_STATE)
    a = p.parse_args()
    if a.output_dir is None:
        a.output_dir = str(RESULTS_DIR / ("synthetic_demo" if a.synthetic else "real"))
    return a


if __name__ == "__main__":
    run(parse_args())
