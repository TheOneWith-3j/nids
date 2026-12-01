"""Small, testable helpers for reading saved experiment artifacts."""

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd


def available_runs(results_root: Path) -> list[Path]:
    """Return result directories containing the advanced metrics table."""
    if not results_root.is_dir():
        return []
    return sorted(
        path
        for path in results_root.iterdir()
        if path.is_dir() and (path / "metrics_all_models.csv").is_file()
    )


def csv_files(run_dir: Path) -> list[str]:
    """Return CSV filenames available in a result directory."""
    return sorted(path.name for path in run_dir.glob("*.csv") if path.is_file())


def load_config(run_dir: Path) -> Optional[dict[str, Any]]:
    """Read optional run metadata; configs may be omitted from published results."""
    config_path = run_dir / "run_config.json"
    if not config_path.is_file():
        return None
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Run configuration must contain a JSON object: {config_path}")
    return config


def is_synthetic(config: dict[str, Any]) -> bool:
    """Interpret synthetic flags saved as either JSON booleans or CLI strings."""
    args = config.get("args", {})
    if not isinstance(args, dict):
        return False
    value = args.get("synthetic", False)
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_csv(run_dir: Path, filename: str) -> pd.DataFrame:
    """Read a CSV directly inside a selected run directory."""
    if Path(filename).name != filename or not filename.endswith(".csv"):
        raise ValueError("Only CSV filenames from the selected run directory are allowed")
    csv_path = run_dir / filename
    if not csv_path.is_file():
        raise FileNotFoundError(f"Experiment output is missing: {csv_path}")
    return pd.read_csv(csv_path)
