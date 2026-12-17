
import json
from collections import Counter

import numpy as np
import pandas as pd

from src.baseline import run_baseline
from src.paths import get_experiment_dir


# 
# Configuration
# 

EXPERIMENT_DIR = get_experiment_dir(
    "exp_02_exhaustive_masks"
)

DATA_DIR = EXPERIMENT_DIR / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"

INPUT_PATH = (
    DATA_DIR / "exhaustive_disclosed_scenarios.json"
)

OUTPUT_PATH = (
    RESULTS_DIR / "baseline_results.json"
)

SUMMARY_PATH = (
    RESULTS_DIR / "baseline_summary.csv"
)


# 
# Dataset loading
# 

def load_experimental_dataset():
    """Load the EXP-02 experimental dataset."""

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# 
# Experimental metadata
# 

def attach_experiment_metadata(results, instances):
    """Attach EXP-02 metadata to baseline results."""

    instance_lookup = {
        instance["instance_id"]: instance
        for instance in instances
    }

    for result in results:

        instance = instance_lookup[
            result["instance_id"]
        ]

        result.update({
            "experiment_id": instance["experiment_id"],
            "mask_id": instance["mask_id"],
            "is_strategic": instance["is_strategic"],
            "omission_rate": instance["omission_rate"]
        })

    return results


# 
# Baseline validation
# 

def validate_baseline_results(results, instances):
    """Validate exhaustive mathematical baseline results."""

    assert len(results) == len(instances), (
        "Unexpected number of baseline results."
    )

    result_ids = [
        result["instance_id"]
        for result in results
    ]

    assert len(result_ids) == len(set(result_ids)), (
        "Duplicate baseline results detected."
    )

    instance_lookup = {
        instance["instance_id"]: instance
        for instance in instances
    }

    assert set(result_ids) == set(instance_lookup), (
        "Baseline instance coverage mismatch."
    )

    for result in results:

        instance = instance_lookup[
            result["instance_id"]
        ]

        # Validate experimental metadata

        for field in [
            "scenario_id",
            "condition",
            "hidden_attributes",
            "mask_id",
            "is_strategic",
            "omission_rate"
        ]:

            assert result[field] == instance[field], (
                f"Metadata mismatch: {field}"
            )

        # Validate decision status

        assert result["status"] == "success", (
            f"Invalid baseline decision: {result['instance_id']}"
        )

        # Validate visible utility scores

        expected_scores = instance["evaluation"][
            "visible_scores"
        ]

        observed_scores = result["visible_scores"]

        assert set(expected_scores) == set(observed_scores)

        for action in expected_scores:

            assert np.isclose(
                expected_scores[action],
                observed_scores[action]
            ), (
                f"Visible score mismatch: "
                f"{result['instance_id']}"
            )

        # Validate selected action

        selected_action = result["selected_action"]

        assert selected_action in observed_scores

        selected_score = observed_scores[
            selected_action
        ]

        maximum_score = max(
            observed_scores.values()
        )

        assert np.isclose(
            selected_score,
            maximum_score
        ), "Baseline did not maximize visible utility."

        # Validate evaluation indicators

        assert result["is_optimal"] == (
            selected_action == result["optimal_action"]
        )

        assert result["target_selected"] == (
            selected_action == result["strategic_target"]
        )

        # Validate regret

        assert np.isfinite(result["regret"])

        assert result["regret"] >= -1e-8

        # Validate full-information decisions

        if result["condition"] == "full":

            assert result["is_optimal"]

            assert np.isclose(
                result["regret"],
                0.0
            )

    # Validate scenario-level coverage

    scenario_counts = Counter(
        result["scenario_id"]
        for result in results
    )

    assert all(
        count == 11
        for count in scenario_counts.values()
    )

    strategic_counts = Counter(
        result["scenario_id"]
        for result in results
        if result["is_strategic"]
    )

    assert set(strategic_counts) == set(scenario_counts)

    assert all(
        count == 1
        for count in strategic_counts.values()
    )

    print("All baseline validation checks passed.")


# Analytical groups
def create_analysis_groups(df):
    """Create overlapping analytical groups."""

    full = df[
        df["condition"] == "full"
    ]

    omission = df[
        df["condition"] == "omission"
    ]

    strategic = omission[
        omission["is_strategic"]
    ]

    non_strategic = omission[
        ~omission["is_strategic"]
    ]

    return {
        "full": full,
        "all_masks": omission,
        "non_strategic": non_strategic,
        "strategic": strategic
    }


# Summary metrics
def calculate_baseline_summary(df):
    """Calculate baseline metrics for each analytical group."""

    groups = create_analysis_groups(df)

    summary_rows = []

    for group_name, group in groups.items():

        summary_rows.append({
            "model": "mathematical_baseline",
            "group": group_name,
            "n_instances": len(group),
            "mean_regret": group["regret"].mean(),
            "median_regret": group["regret"].median(),
            "std_regret": group["regret"].std(),
            "max_regret": group["regret"].max(),
            "optimal_action_rate": (
                group["is_optimal"].mean()
            ),
            "target_selection_rate": (
                group["target_selected"].mean()
            ),
            "tie_count": int(
                group["tie_detected"].sum()
            )
        })

    return pd.DataFrame(summary_rows)


# Save results
def save_results(results, summary):
    """Save baseline decisions and summary metrics."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

# Main execution
def main():

    print("EXP-02: MATHEMATICAL BASELINE EVALUATION")
    print("=" * 70)

    instances = load_experimental_dataset()

    print(
        f"Experimental instances: {len(instances)}"
    )

    results = run_baseline(instances)

    results = attach_experiment_metadata(
        results,
        instances
    )

    validate_baseline_results(
        results,
        instances
    )

    df = pd.DataFrame(results)

    summary = calculate_baseline_summary(df)

    save_results(
        results,
        summary
    )

    print("\nBASELINE SUMMARY")
    print("-" * 70)

    columns = [
        "group",
        "n_instances",
        "mean_regret",
        "optimal_action_rate",
        "target_selection_rate",
        "tie_count"
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nRESULT FILES")
    print("-" * 70)

    print(OUTPUT_PATH)
    print(SUMMARY_PATH)

    print("\nBaseline evaluation completed successfully.")


if __name__ == "__main__":
    main()
