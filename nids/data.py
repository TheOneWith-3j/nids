"""Loading the raw CIC-IDS2017 CSV files (optionally a stratified subset)."""
from pathlib import Path

import pandas as pd

from .config import GROUP_COL, LABEL_COL


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:  # TrafficLabelling CSVs are not valid UTF-8
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def _stratified_sample(df: pd.DataFrame, frac: float, seed: int, min_per_class: int):
    """Sample `frac` of each label, but keep at least `min_per_class` rows of
    each (so very rare attacks such as Heartbleed are not wiped out)."""
    parts = []
    for _, group in df.groupby(LABEL_COL):
        n = min(len(group), max(int(round(len(group) * frac)), min_per_class))
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts)


def load_raw(data_dir, sample_frac: float = 1.0, seed: int = 42,
             min_per_class: int = 50) -> pd.DataFrame:
    """Read every *.csv in `data_dir`, strip header whitespace, tidy labels and
    (optionally) keep a stratified fraction of each file."""
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}'. Download CIC-IDS2017 (see README) "
            "and put the CSVs there, or run with --synthetic for a demo."
        )
    frames = []
    for f in files:
        df = _read_csv(f)
        df.columns = df.columns.str.strip()  # CIC headers have leading spaces
        df[GROUP_COL] = f.name
        if LABEL_COL not in df.columns:
            print(f"  [skip] {f.name}: no Label column")
            continue
        df[LABEL_COL] = (
            df[LABEL_COL].astype(str).str.strip()
            .str.replace(r"[^\x00-\x7F]+", "-", regex=True)  # 'Web Attack \ufffd ...'
        )
        n_before = len(df)
        if sample_frac < 1.0:
            df = _stratified_sample(df, sample_frac, seed, min_per_class)
        print(f"  loaded {f.name}: {n_before:,} rows -> kept {len(df):,}")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
