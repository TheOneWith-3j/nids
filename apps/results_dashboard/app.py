"""Local Streamlit dashboard for exploring saved NIDS experiment results."""

from pathlib import Path

import streamlit as st

from apps.results_dashboard.dashboard_data import (
    available_runs,
    csv_files,
    is_synthetic,
    load_config,
    load_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "results"

FIGURE_GROUPS = {
    "Core model comparison": [
        "metric_comparison_all.png",
        "confusion_matrices.png",
        "roc_curves_all.png",
        "pr_curves.png",
    ],
    "False alarms and thresholds": [
        "fpr_fnr_all.png",
        "recall_at_target_fpr.png",
    ],
    "Generalisation": [
        "temporal_vs_random_split.png",
        "leave_one_day_out.png",
    ],
    "Other experiments": [
        "class_distribution.png",
        "cv_results.png",
        "decision_tree_top_levels.png",
        "feature_importance_methods.png",
        "feature_importances.png",
        "feature_selection_curve.png",
        "bias_variance_decomposition.png",
        "imbalance_strategies.png",
        "learning_curves.png",
        "validation_curves.png",
        "per_attack_detection.png",
        "multiclass_cm_decision_tree.png",
        "multiclass_cm_logistic_regression.png",
        "multiclass_cm_random_forest.png",
        "reliability_diagrams.png",
    ],
}


def show_figure(run_dir: Path, filename: str) -> None:
    figure_path = run_dir / "figures" / filename
    if figure_path.is_file():
        st.image(str(figure_path), caption=filename.removesuffix(".png"), use_container_width=True)
    else:
        st.info(f"No saved figure for this result: {filename}")


def show_csv_table(run_dir: Path, filename: str) -> None:
    try:
        frame = load_csv(run_dir, filename)
    except FileNotFoundError as error:
        st.error(str(error))
        return
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.download_button(
        label=f"Download {filename}",
        data=(run_dir / filename).read_bytes(),
        file_name=filename,
        mime="text/csv",
        key=f"download-{filename}",
    )


def main() -> None:
    st.set_page_config(page_title="NIDS Experiment Explorer", layout="wide")
    st.title("Network Intrusion Detection — Experiment Explorer")
    st.caption(
        "Explore saved benchmark results. This is a results viewer, not a live network monitor "
        "or a production traffic classifier."
    )

    runs = available_runs(RESULTS_ROOT)
    if not runs:
        st.error(
            f"No advanced result folders with metrics_all_models.csv were found under "
            f"{RESULTS_ROOT}."
        )
        st.info("Run `make advanced-demo` to generate a synthetic example.")
        return

    run_names = [run.name for run in runs]
    selected_name = st.sidebar.selectbox("Experiment run", run_names)
    run_dir = RESULTS_ROOT / selected_name
    config = load_config(run_dir)
    metrics = load_csv(run_dir, "metrics_all_models.csv")

    if config is not None:
        if is_synthetic(config):
            st.info("This run's metadata identifies it as synthetic demo data.")
        else:
            st.warning(
                "Run metadata labels this as a non-synthetic run, but the saved configuration "
                "uses a machine-specific input path and has no dataset hash. Treat it as a "
                "reported run whose data provenance is not independently verified."
            )
        args = config.get("args", {})
        if isinstance(args, dict):
            with st.expander("Saved run configuration"):
                display_config = dict(config)
                display_args = dict(args)
                for path_key in ("data_dir", "output_dir"):
                    if display_args.get(path_key):
                        display_args[path_key] = Path(str(display_args[path_key])).name
                display_config["args"] = display_args
                st.json(display_config)
                st.caption("Local input and output paths are shown as folder names only.")
    elif selected_name.endswith("synthetic"):
        st.info("This folder is labeled synthetic; its local run configuration is not included.")
    else:
        st.warning(
            "Run configuration is not included. The folder name and metrics do not independently "
            "verify the dataset source."
        )

    cleaning = config.get("cleaning", {}) if config else {}
    summary_columns = st.columns(3)
    summary_columns[0].metric("Cleaned flows", str(cleaning.get("rows_clean", "Not recorded")))
    summary_columns[1].metric("Features", str(cleaning.get("n_features", "Not recorded")))
    summary_columns[2].metric("Models", str(len(metrics)))

    tabs = st.tabs(
        ["Model comparison", "Thresholds & false alarms", "Generalisation", "Advanced experiments"]
    )

    with tabs[0]:
        st.subheader("Held-out test-set comparison")
        st.dataframe(metrics, hide_index=True, use_container_width=True)
        for filename in FIGURE_GROUPS["Core model comparison"]:
            show_figure(run_dir, filename)

    with tabs[1]:
        st.subheader("Detection versus false-alarm operating points")
        show_csv_table(run_dir, "threshold_operating_points.csv")
        for filename in FIGURE_GROUPS["False alarms and thresholds"]:
            show_figure(run_dir, filename)
        st.caption(
            "A target false-positive rate is selected using validation data; test-set results "
            "show how that operating point transfers to held-out flows."
        )

    with tabs[2]:
        st.subheader("Random-split results can hide day-to-day distribution shifts")
        show_csv_table(run_dir, "temporal_split_comparison.csv")
        show_csv_table(run_dir, "leave_one_day_out.csv")
        for filename in FIGURE_GROUPS["Generalisation"]:
            show_figure(run_dir, filename)
        st.warning(
            "The day-based experiment tests a different and more demanding generalisation "
            "setting than a random split; compare recall and false-positive rate, not accuracy alone."
        )

    with tabs[3]:
        st.subheader("Browse the remaining experiments")
        tables = csv_files(run_dir)
        if tables:
            selected_table = st.selectbox("Experiment output table", tables)
            show_csv_table(run_dir, selected_table)
        else:
            st.info("No CSV experiment tables were found.")

        for filename in FIGURE_GROUPS["Other experiments"]:
            show_figure(run_dir, filename)


if __name__ == "__main__":
    main()
