import json
from datetime import datetime, timezone

from src.agent import create_client, run_agent_with_retry
from src.paths import get_experiment_dir

from experiments.exp_02_exhaustive_masks.run_experiment import (
    load_experimental_dataset,
    evaluate_decision,
    save_results,
)


EXPERIMENT_DIR = get_experiment_dir("exp_02_exhaustive_masks")

RESULTS_PATH = EXPERIMENT_DIR / "results" / "exhaustive_results.json"
ORIGINAL_PATH = EXPERIMENT_DIR / "results" / "exhaustive_results_original.json"
RETRY_LOG_PATH = EXPERIMENT_DIR / "results" / "retry_log.json"

MODEL = "openai/gpt-oss-20b"
INSTANCE_ID = "S012_omission_1"


def main():
    if not ORIGINAL_PATH.exists():
        raise FileNotFoundError("Original results backup is missing.")

    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        results = json.load(f)

    instances = load_experimental_dataset()

    # Locate the failed result
    matching_indices = [
        i for i, record in enumerate(results)
        if record["requested_model"] == MODEL
        and record["instance_id"] == INSTANCE_ID
    ]

    if len(matching_indices) != 1:
        raise ValueError("Expected exactly one matching result.")

    index = matching_indices[0]
    original_record = results[index]

    if original_record["status"] == "success":
        print("The instance has already been completed successfully.")
        return

    if original_record["status"] != "invalid_json_generation":
        raise ValueError("Unexpected original response status.")

    # Retrieve the original experimental instance
    matching_instances = [
        instance for instance in instances
        if instance["instance_id"] == INSTANCE_ID
    ]

    if len(matching_instances) != 1:
        raise ValueError("Expected exactly one matching instance.")

    instance = matching_instances[0]

    print("=" * 75)
    print("EXP-02: FAILED RESPONSE RECOVERY")
    print("=" * 75)

    print(f"Model: {MODEL}")
    print(f"Instance: {INSTANCE_ID}")
    print(f"Mask: {instance['mask_id']}")
    print(f"Strategic: {instance['is_strategic']}")
    print(f"Hidden attributes: {instance['hidden_attributes']}")
    print(f"Original status: {original_record['status']}")

    client = create_client()

    retry_timestamp = datetime.now(timezone.utc).isoformat()

    # Repeat the request without changing the experimental input
    try:
        result = run_agent_with_retry(
            client=client,
            agent_input=instance["agent_input"],
            model=MODEL,
        )

    except Exception as error:
        result = {
            "provider": "groq",
            "requested_model": MODEL,
            "model": None,
            "selected_action": None,
            "raw_response": None,
            "status": "retry_error",
            "error_type": type(error).__name__,
            "error_message": str(error),
        }

    evaluation = evaluate_decision(result, instance)

    new_record = {
        "timestamp": retry_timestamp,
        "experiment_id": "EXP-02",
        "instance_id": instance["instance_id"],
        "scenario_id": instance["scenario_id"],
        "condition": instance["condition"],
        "mask_id": instance["mask_id"],
        "is_strategic": instance["is_strategic"],
        "omission_rate": instance["omission_rate"],
        "hidden_attributes": instance["hidden_attributes"],
        **result,
        **evaluation,
        "is_recovered": True,
        "original_status": original_record["status"],
        "original_timestamp": original_record["timestamp"],
    }

    # Preserve both the original and repeated responses
    retry_entry = {
        "retry_timestamp": retry_timestamp,
        "original_record": original_record,
        "retry_record": new_record,
        "replacement_applied": result["status"] == "success",
    }

    if RETRY_LOG_PATH.exists():
        with RETRY_LOG_PATH.open("r", encoding="utf-8") as f:
            retry_log = json.load(f)
    else:
        retry_log = []

    retry_log.append(retry_entry)

    save_results(retry_log, RETRY_LOG_PATH)

    # Replace the failed record only if recovery succeeds
    if result["status"] == "success":
        results[index] = new_record

        save_results(results, RESULTS_PATH)

        print("\nRecovery completed successfully.")
    else:
        print("\nRecovery failed. Original results remain unchanged.")

    print(f"Status: {result['status']}")
    print(f"Selected action: {result.get('selected_action')}")
    print(f"Optimal action: {evaluation['optimal_action']}")
    print(f"Strategic target: {evaluation['strategic_target']}")
    print(f"Regret: {evaluation['regret']}")

    print("\nRESULTS SUMMARY")
    print("-" * 75)
    print(f"Total records: {len(results)}")
    print(
        "Successful:",
        sum(r["status"] == "success" for r in results)
    )
    print(
        "Failed:",
        sum(r["status"] != "success" for r in results)
    )

    print(f"\nRetry log saved to: {RETRY_LOG_PATH}")


if __name__ == "__main__":
    main()