"""Central configuration shared by all modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "raw"
SYNTHETIC_DATA_DIR = ROOT / "data" / "synthetic"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42

LABEL_COL = "Label"
BENIGN_LABEL = "BENIGN"
TARGET_COL = "is_attack"  # 0 = benign, 1 = malicious

# Identifier-style columns (present in the "TrafficLabelling" version of
# CIC-IDS2017). Removed to avoid leakage / memorising specific hosts or times.
ID_COLUMNS = [
    "Flow ID", "Source IP", "Src IP", "Source Port", "Src Port",
    "Destination IP", "Dst IP", "Timestamp",
]

# Column that remembers which CSV file (= capture day) a flow came from.
# It is metadata only and is NEVER used as a model feature.
GROUP_COL = "source_file"
