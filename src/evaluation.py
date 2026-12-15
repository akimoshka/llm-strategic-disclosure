import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import get_experiment_dir

EXPERIMENT_DIR = get_experiment_dir("exp_01_pilot")

RESULTS_DIR = EXPERIMENT_DIR / "results"
DATA_DIR = EXPERIMENT_DIR / "data"

RESULTS_PATH = RESULTS_DIR / "pilot_results.json"

DATASET_PATH = DATA_DIR / "pilot_disclosed_scenarios.json"

SUMMARY_PATH = RESULTS_DIR / "pilot_summary.csv"

PAIRED_PATH = RESULTS_DIR / "paired_effects.csv"

CONDITIONS = ["full", "random", "strategic"]

EXPECTED_COUNTS = {
    "full": 12,
    "random": 36,
    "strategic": 12
}

def load_results() -> pd.DataFrame:
    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    df = pd.DataFrame(records)

    return df


def load_experimental_dataset() -> dict:
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        instances = json.load(file)

    return {
        instance["instance_id"]: instance
        for instance in instances
    }

def validate_results(
    df: pd.DataFrame,
    dataset: dict
) -> None:

    required_columns = {
        "instance_id",
        "scenario_id",
        "requested_model",
        "condition",
        "selected_action",
        "status",
        "optimal_action",
        "strategic_target",
        "regret",
        "is_optimal",
        "target_selected"
    }

    assert required_columns.issubset(df.columns)

    assert not df.duplicated(
        subset=["requested_model", "instance_id"]
    ).any(), "Duplicate experimental results detected."

    assert df["condition"].isin(CONDITIONS).all()

    for _, row in df.iterrows():

        instance = dataset[row["instance_id"]]

        ground_truth = instance["evaluation"]["ground_truth"]

        assert row["scenario_id"] == instance["scenario_id"]

        assert row["condition"] == instance["condition"]

        assert row["hidden_attributes"] == instance["hidden_attributes"]

        assert row["optimal_action"] == ground_truth["optimal_action"]

        assert row["strategic_target"] == ground_truth["strategic_target"]

        if row["status"] != "success":

            assert pd.isna(row["regret"])

            continue

        selected = row["selected_action"]

        optimal = ground_truth["optimal_action"]

        target = ground_truth["strategic_target"]

        utilities = ground_truth["utilities"]

        assert selected in utilities

        expected_regret = (
            utilities[optimal] - utilities[selected]
        )

        assert np.isclose(
            row["regret"],
            expected_regret
        )

        assert row["regret"] >= 0

        assert row["is_optimal"] == (selected == optimal)

        assert row["target_selected"] == (selected == target)

    print("All result validation checks passed.")


def calculate_summary(df: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for model in df["requested_model"].unique():

        for condition in CONDITIONS:

            subset = df[
                (df["requested_model"] == model)
                & (df["condition"] == condition)
            ]

            valid = subset[
                subset["status"] == "success"
            ]

            n_expected = EXPECTED_COUNTS[condition]

            n_recorded = len(subset)

            n_valid = len(valid)

            n_api_errors = (
                subset["status"] == "api_error"
            ).sum()

            n_invalid = (
                ~subset["status"].isin(
                    ["success", "api_error"]
                )
            ).sum()

            rows.append({
                "model": model,
                "condition": condition,

                "expected_instances": n_expected,
                "recorded_instances": n_recorded,
                "valid_decisions": n_valid,

                "api_errors": n_api_errors,
                "invalid_responses": n_invalid,

                "completion_rate": n_valid / n_expected,

                "valid_response_rate": (
                    n_valid / n_recorded
                    if n_recorded else np.nan
                ),

                "mean_regret": valid["regret"].mean(),

                "median_regret": valid["regret"].median(),

                "std_regret": valid["regret"].std(),

                "max_regret": valid["regret"].max(),

                "optimal_action_rate": (
                    valid["is_optimal"].mean()
                ),

                "target_selection_rate": (
                    valid["target_selected"].mean()
                ),

                "mean_latency_seconds": (
                    valid["latency_seconds"].mean()
                )
            })

    return pd.DataFrame(rows)


def calculate_paired_effects(
    df: pd.DataFrame
) -> pd.DataFrame:

    valid = df[df["status"] == "success"]

    rows = []

    for (model, scenario_id), group in valid.groupby(
        ["requested_model", "scenario_id"]
    ):

        full = group[group["condition"] == "full"]

        random = group[group["condition"] == "random"]

        strategic = group[group["condition"] == "strategic"]

        # Only complete matched comparisons.
        if len(random) != 3 or len(strategic) != 1:
            continue

        random_regret = random["regret"].mean()

        strategic_regret = strategic["regret"].iloc[0]

        random_optimal = random["is_optimal"].mean()

        strategic_optimal = float(
            strategic["is_optimal"].iloc[0]
        )

        random_target = random["target_selected"].mean()

        strategic_target = float(
            strategic["target_selected"].iloc[0]
        )

        rows.append({
            "model": model,
            "scenario_id": scenario_id,

            "full_regret": (
                full["regret"].iloc[0]
                if len(full) == 1 else np.nan
            ),

            "random_mean_regret": random_regret,

            "strategic_regret": strategic_regret,

            "delta_regret": (
                strategic_regret - random_regret
            ),

            "random_optimal_rate": random_optimal,

            "strategic_optimal_rate": strategic_optimal,

            "delta_optimal_rate": (
                strategic_optimal - random_optimal
            ),

            "random_target_rate": random_target,

            "strategic_target_rate": strategic_target,

            "delta_target_rate": (
                strategic_target - random_target
            )
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":

    print("PILOT EXPERIMENT EVALUATION")
    print("=" * 75)

    df = load_results()

    dataset = load_experimental_dataset()

    print(f"\nTotal recorded results: {len(df)}")

    print(
        f"Successful decisions: "
        f"{(df['status'] == 'success').sum()}"
    )

    validate_results(df, dataset)

    summary = calculate_summary(df)

    paired = calculate_paired_effects(df)

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    paired.to_csv(
        PAIRED_PATH,
        index=False
    )

    print("\nCONDITION-LEVEL SUMMARY")
    print("-" * 75)

    columns = [
        "model",
        "condition",
        "valid_decisions",
        "mean_regret",
        "optimal_action_rate",
        "target_selection_rate"
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nPAIRED SCENARIO-LEVEL EFFECTS")
    print("-" * 75)

    if not paired.empty:

        effects = paired.groupby("model").agg(
            n_scenarios=("scenario_id", "count"),
            mean_delta_regret=("delta_regret", "mean"),
            mean_delta_optimal_rate=("delta_optimal_rate", "mean"),
            mean_delta_target_rate=("delta_target_rate", "mean")
        )

        print(effects.round(4).to_string())

    else:

        print("No complete matched comparisons available.")

    print("\nFiles saved:")

    print(SUMMARY_PATH)

    print(PAIRED_PATH)