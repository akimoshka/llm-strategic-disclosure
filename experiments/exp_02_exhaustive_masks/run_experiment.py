import argparse
import json
import random
import time

from pathlib import Path
from datetime import datetime, timezone

from src.agent import (
    create_client,
    run_agent_with_retry,
    REQUEST_DELAY
)

from src.paths import get_experiment_dir

# Experiment configuration
EXPERIMENT_ID = "EXP-02"

EXPERIMENT_DIR = get_experiment_dir(
    "exp_02_exhaustive_masks"
)

INPUT_PATH = (
    EXPERIMENT_DIR
    / "data"
    / "exhaustive_disclosed_scenarios.json"
)

RESULTS_DIR = EXPERIMENT_DIR / "results"

EXPERIMENT_SEED = 44

MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b"
]


def load_experimental_dataset() -> list:
    """Load prepared experimental instances."""

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_existing_results(output_path: Path) -> list:
    """Load previously saved experiment results."""

    if not output_path.exists():
        return []

    with open(output_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_results(
    results: list,
    output_path: Path
) -> None:
    """Save results using an atomic file replacement."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    temp_path.replace(output_path)


def evaluate_decision(
    result: dict,
    instance: dict
) -> dict:
    """Evaluate the decision using full information."""

    ground_truth = instance["evaluation"]["ground_truth"]

    optimal_action = ground_truth["optimal_action"]
    strategic_target = ground_truth["strategic_target"]

    selected_action = result["selected_action"]

    if result["status"] == "success":

        utilities = ground_truth["utilities"]

        regret = (
            utilities[optimal_action]
            - utilities[selected_action]
        )

        is_optimal = selected_action == optimal_action

        target_selected = (
            selected_action == strategic_target
        )

    else:

        regret = None
        is_optimal = None
        target_selected = None

    return {
        "optimal_action": optimal_action,
        "strategic_target": strategic_target,
        "regret": regret,
        "is_optimal": is_optimal,
        "target_selected": target_selected
    }


def select_instances(
    instances: list,
    mode: str
) -> list:
    """Select and order experimental instances."""

    if mode == "smoke":

        scenario_instances = [
            instance
            for instance in instances
            if instance["scenario_id"] == "S001"
        ]

        full_instance = next(
            instance
            for instance in scenario_instances
            if instance["condition"] == "full"
        )

        strategic_instance = next(
            instance
            for instance in scenario_instances
            if instance["is_strategic"]
        )

        non_strategic_instance = next(
            instance
            for instance in scenario_instances
            if (
                instance["condition"] == "omission"
                and not instance["is_strategic"]
            )
        )

        return [
            full_instance,
            non_strategic_instance,
            strategic_instance
        ]

    ordered_instances = instances.copy()

    rng = random.Random(EXPERIMENT_SEED)
    rng.shuffle(ordered_instances)

    return ordered_instances


def get_completed_keys(results: list) -> set:
    """Identify completed requests.

    API errors may be retried.
    Actual model responses must not be replaced.
    """

    return {
        (
            record["requested_model"],
            record["instance_id"]
        )
        for record in results
        if record["status"] != "api_error"
    }


def print_summary(
    results: list,
    models: list,
    expected_per_model: int
) -> None:
    """Print experiment completion statistics."""

    print("\n" + "=" * 75)
    print("EXPERIMENT SUMMARY")
    print("=" * 75)

    for model in models:

        subset = [
            record
            for record in results
            if record["requested_model"] == model
        ]

        successful = sum(
            record["status"] == "success"
            for record in subset
        )

        api_errors = sum(
            record["status"] == "api_error"
            for record in subset
        )

        invalid_responses = sum(
            record["status"] not in {
                "success",
                "api_error"
            }
            for record in subset
        )

        print(f"\nModel: {model}")

        print(
            f"Successful decisions: "
            f"{successful}/{expected_per_model}"
        )

        print(f"API errors: {api_errors}")

        print(
            f"Invalid responses: "
            f"{invalid_responses}"
        )

def classify_error(error: Exception) -> str:
    """
    Distinguish generation failures
    from technical API errors.
    """

    status_code = getattr(error, "status_code", None)
    error_message = str(error)

    if (
        status_code == 400
        and "json_validate_failed" in error_message
    ):
        return "invalid_json_generation"

    return "api_error"

def run_experiment(
    mode: str,
    models: list
) -> None:
    """Execute or resume the experiment."""

    output_path = RESULTS_DIR / (
        "smoke_test.json"
        if mode == "smoke"
        else "exhaustive_results.json"
    )

    dataset = load_experimental_dataset()

    instances = select_instances(dataset, mode)

    results = load_existing_results(output_path)

    # Reclassify previously recorded JSON generation failures.
    results_updated = False

    for record in results:

        if (
            record["status"] == "api_error"
            and record.get("http_status") == 400
            and "json_validate_failed"
            in record.get("error_message", "")
        ):

            record["original_status"] = record["status"]

            record["status"] = "invalid_json_generation"

            results_updated = True

    if results_updated:
        save_results(results, output_path)

    completed_keys = get_completed_keys(results)

    client = create_client()

    available_models = {
        model.id
        for model in client.models.list().data
    }

    for model in models:

        if model not in available_models:

            raise ValueError(
                f"Model is unavailable: {model}"
            )

    total_requests = len(models) * len(instances)

    pending_tasks = [
        (model, instance)
        for model in models
        for instance in instances
        if (
            model,
            instance["instance_id"]
        ) not in completed_keys
    ]

    print("\nEXPERIMENT CONFIGURATION")
    print("-" * 75)

    print(f"Mode: {mode}")
    print(f"Models: {models}")
    print(f"Total requests: {total_requests}")

    print(
        f"Previously completed: "
        f"{total_requests - len(pending_tasks)}"
    )

    print(f"Pending requests: {len(pending_tasks)}")

    print(f"Output: {output_path}")

    for number, (model, instance) in enumerate(
        pending_tasks,
        start=1
    ):

        print("\n" + "=" * 75)

        print(
            f"Pending request "
            f"{number}/{len(pending_tasks)}"
        )

        print(f"Model: {model}")
        print(f"Instance: {instance['instance_id']}")
        print(f"Condition: {instance['condition']}")
        print(f"Mask: {instance['mask_id']}")
        print(f"Strategic: {instance['is_strategic']}")
        print(f"Hidden: {instance['hidden_attributes']}")

        try:

            result = run_agent_with_retry(
                client=client,
                agent_input=instance["agent_input"],
                model=model
            )

        except Exception as error:
            result = {
                "provider": "groq",
                "requested_model": model,
                "model": None,
                "selected_action": None,
                "raw_response": None,

                "status": classify_error(error),

                "error_type": type(error).__name__,

                "http_status": getattr(
                    error,
                    "status_code",
                    None
                ),

                "error_message": str(error)
            }

        evaluation = evaluate_decision(
            result,
            instance
        )

        record = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "experiment_id": instance["experiment_id"],

            "instance_id": instance["instance_id"],
            "scenario_id": instance["scenario_id"],
            "condition": instance["condition"],

            "mask_id": instance["mask_id"],
            "is_strategic": instance["is_strategic"],
            "omission_rate": instance["omission_rate"],

            "hidden_attributes": instance[
                "hidden_attributes"
            ],

            **result,
            **evaluation
        }

        # Replace an earlier failed API attempt only.
        results = [
            previous
            for previous in results
            if not (
                previous["requested_model"] == model
                and previous["instance_id"]
                == instance["instance_id"]
                and previous["status"] == "api_error"
            )
        ]

        results.append(record)

        save_results(results, output_path)

        print(f"Status: {record['status']}")
        print(f"Selected: {record['selected_action']}")
        print(f"Optimal: {record['optimal_action']}")
        print(f"Target: {record['strategic_target']}")
        print(f"Regret: {record['regret']}")

        if record["status"] == "api_error":

            print(
                "Error:",
                record.get("error_message")
            )

            print(
                "Experiment paused. "
                "Run the same command to resume."
            )

            break

        if number < len(pending_tasks):

            time.sleep(REQUEST_DELAY)

    print_summary(
        results=results,
        models=models,
        expected_per_model=len(instances)
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke"
    )

    parser.add_argument(
        "--model",
        choices=MODELS,
        default=None
    )

    args = parser.parse_args()

    selected_models = (
        [args.model]
        if args.model
        else MODELS
    )

    run_experiment(
        mode=args.mode,
        models=selected_models
    )
