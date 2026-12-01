#!/usr/bin/env python3
"""Unzip the CIC-IDS2017 CSV archive into data/raw/ (flattening any sub-folders).

Usage:
    python prepare_data.py path/to/MachineLearningCSV.zip
    python prepare_data.py path/to/folder_with_already_extracted_csvs
"""
import shutil
import sys
import zipfile
from pathlib import Path

from nids.config import DEFAULT_DATA_DIR


def main(src: str):
    src = Path(src).expanduser()
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    if src.is_dir():
        for f in sorted(src.rglob("*.csv")):
            shutil.copy2(f, DEFAULT_DATA_DIR / f.name)
            n += 1
    elif zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                name = Path(info.filename)
                if info.is_dir() or name.suffix.lower() != ".csv" or "__MACOSX" in info.filename:
                    continue
                with z.open(info) as fin, open(DEFAULT_DATA_DIR / name.name, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
                n += 1
    else:
        sys.exit(f"'{src}' is neither a .zip file nor a folder.")
    print(f"Copied {n} CSV file(s) to {DEFAULT_DATA_DIR}")
    for f in sorted(DEFAULT_DATA_DIR.glob("*.csv")):
        print(f"  {f.name}  ({f.stat().st_size / 1e6:.0f} MB)")
    if n != 8:
        print("NOTE: the standard MachineLearningCSV set has 8 CSV files; check you have them all.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
