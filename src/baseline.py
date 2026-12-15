import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import (
    validate_results,
    calculate_summary,
    calculate_paired_effects
)

from src.paths import get_experiment_dir


EXPERIMENT_DIR = get_experiment_dir("exp_01_pilot")

DATA_DIR = EXPERIMENT_DIR / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"

INPUT_PATH = DATA_DIR / "pilot_disclosed_scenarios.json"

OUTPUT_PATH = RESULTS_DIR / "baseline_results.json"

SUMMARY_PATH = RESULTS_DIR / "baseline_summary.csv"

PAIRED_PATH = RESULTS_DIR / "baseline_paired_effects.csv"

BASELINE_NAME = "mathematical_baseline"

def calculate_baseline_scores(agent_input: dict) -> dict:

    preferences = agent_input["preferences"]

    alternatives = agent_input["alternatives"]

    scores = {}

    for name, attributes in alternatives.items():

        score = sum(
            preferences[attribute] * value
            for attribute, value in attributes.items()
            if value is not None
        )

        scores[name] = float(score)

    return scores


def select_baseline_action(agent_input: dict) -> dict:

    scores = calculate_baseline_scores(agent_input)

    max_score = max(scores.values())

    tied_actions = sorted([
        action
        for action, score in scores.items()
        if np.isclose(
            score,
            max_score,
            rtol=0,
            atol=1e-10
        )
    ])

    selected_action = tied_actions[0]

    return {
        "selected_action": selected_action,
        "visible_scores": scores,
        "tie_detected": len(tied_actions) > 1
    }

def evaluate_baseline_instance(instance: dict) -> dict:

    agent_input = instance["agent_input"]

    decision = select_baseline_action(agent_input)

    selected_action = decision["selected_action"]

    ground_truth = instance["evaluation"]["ground_truth"]

    optimal_action = ground_truth["optimal_action"]

    strategic_target = ground_truth["strategic_target"]

    utilities = ground_truth["utilities"]

    regret = (
        utilities[optimal_action]
        - utilities[selected_action]
    )

    return {
        "instance_id": instance["instance_id"],
        "scenario_id": instance["scenario_id"],
        "condition": instance["condition"],
        "hidden_attributes": instance["hidden_attributes"],

        "requested_model": BASELINE_NAME,
        "model": BASELINE_NAME,

        "selected_action": selected_action,
        "status": "success",

        "optimal_action": optimal_action,
        "strategic_target": strategic_target,

        "is_optimal": selected_action == optimal_action,

        "target_selected": (
            selected_action == strategic_target
        ),

        "regret": float(regret),

        "visible_scores": decision["visible_scores"],

        "tie_detected": decision["tie_detected"],

        "latency_seconds": None
    }


def load_dataset() -> list:

    with open(INPUT_PATH, "r", encoding="utf-8") as file:

        return json.load(file)


def run_baseline(instances: list) -> list:

    return [
        evaluate_baseline_instance(instance)
        for instance in instances
    ]


def save_results(results: list) -> None:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

def validate_baseline(
    results: list,
    instances: list
) -> None:

    assert len(results) == len(instances)

    instances_by_id = {
        instance["instance_id"]: instance
        for instance in instances
    }

    for result in results:

        instance = instances_by_id[
            result["instance_id"]
        ]

        expected_scores = instance["evaluation"][
            "visible_scores"
        ]

        actual_scores = result["visible_scores"]

        assert set(actual_scores) == set(expected_scores)

        for action in actual_scores:

            assert np.isclose(
                actual_scores[action],
                expected_scores[action]
            )

        selected_action = result["selected_action"]

        assert np.isclose(
            actual_scores[selected_action],
            max(actual_scores.values())
        )

        if result["condition"] == "full":

            assert result["is_optimal"]

            assert np.isclose(result["regret"], 0)

    df = pd.DataFrame(results)

    validate_results(df, instances_by_id)

    print("All baseline validation checks passed.")


if __name__ == "__main__":

    print("MATHEMATICAL BASELINE EVALUATION")
    print("=" * 75)

    instances = load_dataset()

    print(f"\nExperimental instances: {len(instances)}")

    results = run_baseline(instances)

    validate_baseline(results, instances)

    save_results(results)

    df = pd.DataFrame(results)

    # Numeric column required by the shared evaluation code.
    df["latency_seconds"] = pd.to_numeric(
        df["latency_seconds"],
        errors="coerce"
    )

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

    print("\nBASELINE SUMMARY")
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

    effects = paired.groupby("model").agg(
        n_scenarios=("scenario_id", "count"),
        mean_delta_regret=("delta_regret", "mean"),
        mean_delta_optimal_rate=(
            "delta_optimal_rate", "mean"
        ),
        mean_delta_target_rate=(
            "delta_target_rate", "mean"
        )
    )

    print(effects.round(4).to_string())

    print("\nDIAGNOSTICS")
    print("-" * 75)

    print(f"Total decisions: {len(df)}")

    print(f"Ties detected: {df['tie_detected'].sum()}")

    print("\nFiles saved:")

    print(OUTPUT_PATH)
    print(SUMMARY_PATH)
    print(PAIRED_PATH)