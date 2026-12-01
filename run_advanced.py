#!/usr/bin/env python3
"""Full advanced suite (items 1-8). Examples:

  python run_advanced.py --synthetic --quick            # ~3-5 min smoke test
  python run_advanced.py --sample-frac 0.05 --quick     # real data, fast
  python run_advanced.py --sample-frac 0.1              # real data, full grids (long)
  python run_advanced.py --skip features,imbalance      # leave out slow sections
"""
import argparse

from nids.advanced_pipeline import SECTIONS, run_advanced
from nids.config import DEFAULT_DATA_DIR, RANDOM_STATE, RESULTS_DIR


def parse_args():
    p = argparse.ArgumentParser(description="Advanced NIDS experiments on CIC-IDS2017")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--sample-frac", type=float, default=0.1, help="stratified fraction per file (default 0.1)")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--synthetic", action="store_true", help="use synthetic demo data (testing only)")
    p.add_argument("--n-synthetic", type=int, default=40000)
    p.add_argument("--quick", action="store_true", help="small grids / fewer folds / smaller caps")
    p.add_argument("--drop-dest-port", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=RANDOM_STATE)
    p.add_argument("--skip", default="", help=f"comma list of sections to skip: {','.join(SECTIONS)}")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for CIs")
    p.add_argument("--cap", type=int, default=150000,
                   help="max training rows for the heavy sub-experiments (temporal, multi-class, imbalance)")
    p.add_argument("--target-fprs", type=float, nargs="+", default=[0.001, 0.005, 0.01, 0.05],
                   help="false-positive-rate budgets for threshold tuning")
    p.add_argument("--train-days", default="",
                   help="comma list of days for the day-based split, e.g. Monday,Tuesday,Wednesday "
                        "(default: first 60%% of the days)")
    p.add_argument("--min-class-count", type=int, default=20,
                   help="attack classes with fewer flows are pooled into 'Other-Rare' for multi-class")
    a = p.parse_args()
    if a.output_dir is None:
        a.output_dir = str(RESULTS_DIR / ("advanced_synthetic" if a.synthetic else "advanced_real"))
    return a


if __name__ == "__main__":
    run_advanced(parse_args())
