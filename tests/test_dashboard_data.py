import json

import pytest

from apps.results_dashboard.dashboard_data import (
    available_runs,
    csv_files,
    is_synthetic,
    load_config,
    load_csv,
)


def test_available_runs_requires_model_metrics_file(tmp_path):
    results = tmp_path / "results"
    valid_run = results / "advanced_synthetic"
    invalid_run = results / "incomplete"
    valid_run.mkdir(parents=True)
    invalid_run.mkdir()
    (valid_run / "metrics_all_models.csv").write_text("model,f1\nDT,0.9\n", encoding="utf-8")
    (invalid_run / "run_config.json").write_text("{}", encoding="utf-8")

    assert available_runs(results) == [valid_run]
    assert available_runs(tmp_path / "missing") == []


def test_reading_tables_and_config_with_cli_string_boolean(tmp_path):
    run_dir = tmp_path / "advanced_real"
    run_dir.mkdir()
    (run_dir / "metrics_all_models.csv").write_text("model,f1\nDT,0.9\n", encoding="utf-8")
    (run_dir / "run_config.json").write_text(
        json.dumps({"args": {"synthetic": "False"}}), encoding="utf-8"
    )

    assert csv_files(run_dir) == ["metrics_all_models.csv"]
    assert load_csv(run_dir, "metrics_all_models.csv").loc[0, "f1"] == pytest.approx(0.9)
    assert is_synthetic(load_config(run_dir)) is False


def test_csv_reader_rejects_paths_outside_run_directory(tmp_path):
    with pytest.raises(ValueError, match="Only CSV filenames"):
        load_csv(tmp_path, "../private.csv")


def test_synthetic_flag_accepts_json_boolean():
    assert is_synthetic({"args": {"synthetic": True}})
