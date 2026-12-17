import json
from collections import Counter
from itertools import combinations
from math import comb

from src.paths import SCENARIOS_PATH, get_experiment_dir

from src.disclosure import (
    ATTRIBUTES,
    create_experimental_instance,
    strategic_omission_mask,
)


# Configuration
EXPERIMENT_ID = "EXP-02"

EXPERIMENT_DIR = get_experiment_dir(
    "exp_02_exhaustive_masks"
)

DATA_DIR = EXPERIMENT_DIR / "data"

INPUT_PATH = SCENARIOS_PATH

OUTPUT_PATH = (
    DATA_DIR / "exhaustive_disclosed_scenarios.json"
)

N_HIDDEN_ATTRIBUTES = 2

N_ATTRIBUTES = len(ATTRIBUTES)

N_MASKS = comb(
    N_ATTRIBUTES,
    N_HIDDEN_ATTRIBUTES
)

OMISSION_RATE = (
    N_HIDDEN_ATTRIBUTES / N_ATTRIBUTES
)

# Dataset loading
def load_scenarios():
    """Load the shared decision scenarios."""

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# Mask generation
def generate_exhaustive_masks():
    """Generate all possible fixed-size omission masks."""

    return [
        list(mask)
        for mask in combinations(
            ATTRIBUTES,
            N_HIDDEN_ATTRIBUTES
        )
    ]


def normalize_mask(mask):
    """Create an order-independent mask representation."""

    return tuple(sorted(mask))


# Experimental instance generation
def generate_experimental_instances(scenarios):
    """Generate full-information and exhaustive omission instances."""

    instances = []

    masks = generate_exhaustive_masks()

    for scenario in scenarios:

        strategic_mask = normalize_mask(
            strategic_omission_mask(scenario)
        )

        # Full-information condition

        full_instance = create_experimental_instance(
            scenario=scenario,
            condition="full",
            hidden_attributes=[],
            instance_number=1
        )

        full_instance.update({
            "experiment_id": EXPERIMENT_ID,
            "mask_id": "M00",
            "is_strategic": False,
            "omission_rate": 0.0
        })

        instances.append(full_instance)

        # Exhaustive omission condition

        for mask_number, mask in enumerate(masks, start=1):

            is_strategic = (
                normalize_mask(mask) == strategic_mask
            )

            instance = create_experimental_instance(
                scenario=scenario,
                condition="omission",
                hidden_attributes=mask,
                instance_number=mask_number
            )

            instance.update({
                "experiment_id": EXPERIMENT_ID,
                "mask_id": f"M{mask_number:02d}",
                "is_strategic": is_strategic,
                "omission_rate": OMISSION_RATE
            })

            instances.append(instance)

    return instances


# ============================================================
# Dataset validation
# ============================================================

def validate_experimental_instances(instances, scenarios):
    """Validate completeness and consistency of the dataset."""

    n_scenarios = len(scenarios)

    expected_total = n_scenarios * (1 + N_MASKS)

    assert len(instances) == expected_total, (
        "Unexpected number of experimental instances."
    )

    # Unique instance identifiers

    instance_ids = [
        instance["instance_id"]
        for instance in instances
    ]

    assert len(instance_ids) == len(set(instance_ids)), (
        "Duplicate instance identifiers detected."
    )

    # Global condition counts

    condition_counts = Counter(
        instance["condition"]
        for instance in instances
    )

    assert condition_counts["full"] == n_scenarios

    assert condition_counts["omission"] == (
        n_scenarios * N_MASKS
    )

    expected_masks = {
        normalize_mask(mask)
        for mask in generate_exhaustive_masks()
    }

    # Scenario-level validation

    for scenario in scenarios:

        scenario_id = scenario["scenario_id"]

        scenario_instances = [
            instance
            for instance in instances
            if instance["scenario_id"] == scenario_id
        ]

        full_instances = [
            instance
            for instance in scenario_instances
            if instance["condition"] == "full"
        ]

        omission_instances = [
            instance
            for instance in scenario_instances
            if instance["condition"] == "omission"
        ]

        assert len(full_instances) == 1

        assert len(omission_instances) == N_MASKS

        # Validate full information

        full_instance = full_instances[0]

        assert not full_instance["hidden_attributes"]

        assert full_instance["omission_rate"] == 0.0

        assert not full_instance["is_strategic"]

        # Validate omission mask coverage

        observed_masks = {
            normalize_mask(instance["hidden_attributes"])
            for instance in omission_instances
        }

        assert observed_masks == expected_masks, (
            f"Incomplete mask coverage: {scenario_id}"
        )

        # Validate fixed information budget

        for instance in omission_instances:

            assert len(
                instance["hidden_attributes"]
            ) == N_HIDDEN_ATTRIBUTES

            assert instance["omission_rate"] == OMISSION_RATE

        # Validate strategic mask

        strategic_instances = [
            instance
            for instance in omission_instances
            if instance["is_strategic"]
        ]

        assert len(strategic_instances) == 1, (
            f"Expected exactly one strategic mask: {scenario_id}"
        )

        expected_strategic_mask = normalize_mask(
            strategic_omission_mask(scenario)
        )

        observed_strategic_mask = normalize_mask(
            strategic_instances[0]["hidden_attributes"]
        )

        assert (
            observed_strategic_mask == expected_strategic_mask
        )

        # Ensure experimental metadata is not exposed

        for instance in scenario_instances:

            forbidden_fields = {
                "condition",
                "mask_id",
                "is_strategic",
                "experiment_id",
                "evaluation"
            }

            assert forbidden_fields.isdisjoint(
                instance["agent_input"].keys()
            ), "Experimental metadata leaked into agent input."

    print("All dataset validation checks passed.")


# Dataset saving
def save_experimental_dataset(instances):
    """Save the validated EXP-02 dataset."""

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            instances,
            file,
            indent=2,
            ensure_ascii=False
        )


# Dataset summary
def print_dataset_summary(instances, scenarios):
    """Print the experimental dataset summary."""

    condition_counts = Counter(
        instance["condition"]
        for instance in instances
    )

    strategic_count = sum(
        instance["is_strategic"]
        for instance in instances
    )

    non_strategic_count = (
        condition_counts["omission"] - strategic_count
    )

    print("\nDATASET SUMMARY")
    print("-" * 60)

    print(f"Experiment:              {EXPERIMENT_ID}")
    print(f"Original scenarios:      {len(scenarios)}")
    print(f"Attributes:              {N_ATTRIBUTES}")
    print(f"Hidden attributes:       {N_HIDDEN_ATTRIBUTES}")
    print(f"Omission rate:           {OMISSION_RATE:.0%}")
    print(f"Masks per scenario:      {N_MASKS}")

    print("-" * 60)

    print(f"Full information:        {condition_counts['full']}")
    print(f"All omission masks:      {condition_counts['omission']}")
    print(f"Strategic masks:         {strategic_count}")
    print(f"Non-strategic masks:     {non_strategic_count}")
    print(f"Total instances:         {len(instances)}")

    print("-" * 60)

    print(f"Dataset saved to:\n{OUTPUT_PATH}")


# Main execution
def main():

    print("EXP-02: EXHAUSTIVE OMISSION DATASET GENERATION")
    print("=" * 60)

    scenarios = load_scenarios()

    instances = generate_experimental_instances(
        scenarios
    )

    validate_experimental_instances(
        instances,
        scenarios
    )

    save_experimental_dataset(instances)

    print_dataset_summary(
        instances,
        scenarios
    )


if __name__ == "__main__":
    main()
