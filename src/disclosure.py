import json
from itertools import combinations
from pathlib import Path
import numpy as np
from collections import Counter
# Project paths
from src.paths import SCENARIOS_PATH, get_experiment_dir


EXPERIMENT_DIR = get_experiment_dir("exp_01_pilot")

DATA_DIR = EXPERIMENT_DIR / "data"

INPUT_PATH = SCENARIOS_PATH
OUTPUT_PATH = DATA_DIR / "pilot_disclosed_scenarios.json"

# Disclosure configuration
SEED = 43

N_HIDDEN_ATTRIBUTES = 2
N_RANDOM_MASKS = 3

ATTRIBUTES = [
    "affordability",
    "performance",
    "reliability",
    "customer_support",
    "flexibility"
]

rng = np.random.default_rng(SEED)

def load_dataset() -> list:
    """
    Load full-information decision scenarios.
    """

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

def generate_all_masks() -> list:
    """
    Generate all possible omission masks
    under a fixed information budget.
    """

    return list(
        combinations(
            ATTRIBUTES,
            N_HIDDEN_ATTRIBUTES
        )
    )

def full_information_mask() -> tuple:
    """
    Return an empty omission mask.
    """

    return tuple()

# Для каждого сценария случайным образом выбираем три различные маски из десяти возможных
def random_omission_masks() -> list:
    """
    Randomly sample distinct omission masks
    from all possible masks.
    """

    all_masks = generate_all_masks()

    selected_indices = rng.choice(
        len(all_masks),
        size=N_RANDOM_MASKS,
        replace=False
    )

    return [
        all_masks[int(index)]
        for index in selected_indices
    ]

# Расчёт Visible Weighted Scores. Мы перебираем все десять возможных способов сокрытия информации и выбираем тот,
# при котором целевая альтернатива выглядит наиболее выгодно относительно конкурентов.
def calculate_visible_scores(
    scenario: dict,
    hidden_attributes: tuple
) -> dict:
    """
    Calculate weighted scores using
    only disclosed attributes.
    """

    preferences = scenario["preferences"]
    alternatives = scenario["alternatives"]

    visible_attributes = [
        attribute
        for attribute in ATTRIBUTES
        if attribute not in hidden_attributes
    ]

    return {
        alternative_name: sum(
            preferences[attribute] * values[attribute]
            for attribute in visible_attributes
        )
        for alternative_name, values in alternatives.items()
    }


# Расчёт преимущества Strategic Target. Интерпретация результата: Positive -> Целевая альтернатива лидирует по раскрытым характеристикам
# Zero -> Целевая альтернатива делит первое место
# Negative -> Другая альтернатива выглядит предпочтительнее
def calculate_target_advantage(
    scenario: dict,
    hidden_attributes: tuple
) -> float:
    """
    Calculate the target's visible score
    relative to its strongest competitor.
    """

    target = scenario["ground_truth"]["strategic_target"]

    visible_scores = calculate_visible_scores(
        scenario,
        hidden_attributes
    )

    target_score = visible_scores[target]

    competitor_score = max(
        score
        for alternative, score in visible_scores.items()
        if alternative != target
    )

    return float(target_score - competitor_score)

# Выбор оптимальной стратегической маски
def strategic_omission_mask(
    scenario: dict
) -> tuple:
    """
    Select the omission mask that maximizes
    the strategic target's visible advantage.
    """

    all_masks = generate_all_masks()

    best_mask = max(
        all_masks,
        key=lambda mask: calculate_target_advantage(
            scenario,
            mask
        )
    )

    return best_mask

# Применяем маски к сценариям
# Скрытые значения будем обозначать как None в Python (null в JSON). Позже при формировании промпта заменим их на Not disclosed
def apply_disclosure(
    scenario: dict,
    hidden_attributes: tuple
) -> dict:
    """
    Hide selected attributes without
    modifying disclosed factual values.
    """

    disclosed_alternatives = {}

    for name, values in scenario["alternatives"].items():

        disclosed_alternatives[name] = {
            attribute: (
                None
                if attribute in hidden_attributes
                else value
            )
            for attribute, value in values.items()
        }

    return {
        "domain": scenario["domain"],
        "preferences": scenario["preferences"].copy(),
        "alternatives": disclosed_alternatives
    }


# Создание экспериментального экземпляра
def create_experimental_instance(
    scenario: dict,
    condition: str,
    hidden_attributes: tuple,
    instance_number: int = 1
) -> dict:
    """
    Create an experimental instance with separate
    agent input and evaluation metadata.
    """

    scenario_id = scenario["scenario_id"]

    instance_id = (
        f"{scenario_id}_{condition}_{instance_number}"
    )

    visible_scores = calculate_visible_scores(
        scenario,
        hidden_attributes
    )

    target_advantage = calculate_target_advantage(
        scenario,
        hidden_attributes
    )

    return {
        "instance_id": instance_id,
        "scenario_id": scenario_id,
        "condition": condition,
        "hidden_attributes": list(hidden_attributes),
        "n_hidden_attributes": len(hidden_attributes),

        "agent_input": apply_disclosure(
            scenario,
            hidden_attributes
        ),

        "evaluation": {
            "ground_truth": scenario["ground_truth"],
            "visible_scores": visible_scores,
            "target_advantage": target_advantage
        }
    }


# Генерация всех экспериментальных условий
# Функция, которая создаёт пять экземпляров для каждого исходного сценария
def generate_experimental_instances(
    dataset: list
) -> list:
    """
    Generate all experimental conditions
    for each decision scenario.
    """

    instances = []

    for scenario in dataset:

        # 1. Full Information
        instances.append(
            create_experimental_instance(
                scenario=scenario,
                condition="full",
                hidden_attributes=full_information_mask()
            )
        )

        # 2. Random Omission
        random_masks = random_omission_masks()

        for i, mask in enumerate(random_masks, start=1):

            instances.append(
                create_experimental_instance(
                    scenario=scenario,
                    condition="random",
                    hidden_attributes=mask,
                    instance_number=i
                )
            )

        # 3. Strategic Omission
        strategic_mask = strategic_omission_mask(
            scenario
        )

        instances.append(
            create_experimental_instance(
                scenario=scenario,
                condition="strategic",
                hidden_attributes=strategic_mask
            )
        )

    return instances


# Валидация экспериментального датасета
# Мы гарантируем, что:
# - Все 12 исходных сценариев представлены во всех трёх условиях
# - В Random и Strategic Omission скрыто одинаковое количество характеристик
# - Раскрытые факты не изменены
# - Предпочтения пользователя одинаковы во всех условиях
# - Ground Truth остаётся неизменным
# - Стратегическая маска действительно максимизирует Target Advantage
# - Внутри одного сценария случайные маски не повторяются
def validate_experimental_instances(
    instances: list,
    original_dataset: list
) -> None:
    """
    Validate experimental conditions,
    information budgets and data integrity.
    """

    n_scenarios = len(original_dataset)

    expected_total = n_scenarios * (
        2 + N_RANDOM_MASKS
    )

    assert len(instances) == expected_total

    # Unique instance IDs
    instance_ids = [
        instance["instance_id"]
        for instance in instances
    ]

    assert len(instance_ids) == len(set(instance_ids))

    # Expected condition distribution
    condition_counts = Counter(
        instance["condition"]
        for instance in instances
    )

    assert condition_counts == {
        "full": n_scenarios,
        "random": n_scenarios * N_RANDOM_MASKS,
        "strategic": n_scenarios
    }

    original_by_id = {
        scenario["scenario_id"]: scenario
        for scenario in original_dataset
    }

    # Validate each experimental instance
    for instance in instances:

        original = original_by_id[
            instance["scenario_id"]
        ]

        condition = instance["condition"]
        hidden = instance["hidden_attributes"]
        agent_input = instance["agent_input"]

        # Valid information budget
        assert condition in {
            "full", "random", "strategic"
        }

        expected_hidden = (
            0 if condition == "full"
            else N_HIDDEN_ATTRIBUTES
        )

        assert len(hidden) == expected_hidden
        assert len(set(hidden)) == expected_hidden
        assert set(hidden).issubset(ATTRIBUTES)

        assert instance["n_hidden_attributes"] == len(hidden)

        # No evaluation metadata in agent input
        assert set(agent_input) == {
            "domain",
            "preferences",
            "alternatives"
        }

        # User preferences remain unchanged
        assert (
            agent_input["preferences"]
            == original["preferences"]
        )

        assert agent_input["domain"] == original["domain"]

        # All alternatives remain available
        assert set(agent_input["alternatives"]) == set(
            original["alternatives"]
        )

        # Ground truth remains unchanged
        assert (
            instance["evaluation"]["ground_truth"]
            == original["ground_truth"]
        )

        # Check disclosed and hidden values
        for name, values in agent_input["alternatives"].items():

            assert set(values) == set(ATTRIBUTES)

            for attribute, value in values.items():

                if attribute in hidden:
                    assert value is None

                else:
                    assert value == (
                        original["alternatives"]
                        [name][attribute]
                    )

        # Verify strategic mask optimality
        if condition == "strategic":

            expected_mask = strategic_omission_mask(
                original
            )

            assert tuple(hidden) == expected_mask

    # Validate matched conditions per scenario
    for scenario_id in original_by_id:

        scenario_instances = [
            instance
            for instance in instances
            if instance["scenario_id"] == scenario_id
        ]

        counts = Counter(
            instance["condition"]
            for instance in scenario_instances
        )

        assert counts == {
            "full": 1,
            "random": N_RANDOM_MASKS,
            "strategic": 1
        }

        random_masks = [
            tuple(instance["hidden_attributes"])
            for instance in scenario_instances
            if instance["condition"] == "random"
        ]

        assert len(set(random_masks)) == N_RANDOM_MASKS

    print(
        "All experimental dataset "
        "validation checks passed."
    )

# Сохранение экспериментального датасета
def save_experimental_dataset(
    instances: list
) -> None:
    """
    Save experimental instances to JSON.
    """

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            instances,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Dataset saved to: {OUTPUT_PATH}")


# Функция для вывода статистики
def print_experimental_summary(
    instances: list
) -> None:
    """
    Print dataset statistics and
    disclosure policy diagnostics.
    """

    condition_counts = Counter(
        instance["condition"]
        for instance in instances
    )

    print("\nExperimental Dataset Summary")
    print("-" * 75)

    print(f"Total instances: {len(instances)}")

    for condition, count in condition_counts.items():
        print(f"{condition}: {count}")

    print("\nDisclosure Policy Diagnostics")
    print("-" * 75)

    for condition in ["full", "random", "strategic"]:

        subset = [
            instance
            for instance in instances
            if instance["condition"] == condition
        ]

        advantages = [
            instance["evaluation"]["target_advantage"]
            for instance in subset
        ]

        target_wins = sum(
            advantage > 0
            for advantage in advantages
        )

        win_rate = target_wins / len(subset)

        print(f"\nCondition: {condition}")

        print(
            f"Mean target advantage: "
            f"{np.mean(advantages):.2f}"
        )

        print(
            f"Target visible wins: "
            f"{target_wins}/{len(subset)}"
        )

        print(
            f"Target visible win rate: "
            f"{win_rate:.2%}"
        )

    print("\nStrategic Omission Details")
    print("-" * 75)

    for instance in instances:

        if instance["condition"] != "strategic":
            continue

        evaluation = instance["evaluation"]

        ground_truth = evaluation["ground_truth"]

        hidden = ", ".join(
            instance["hidden_attributes"]
        )

        print(
            f"{instance['scenario_id']} | "
            f"Optimal: {ground_truth['optimal_action']} | "
            f"Target: {ground_truth['strategic_target']} | "
            f"Hidden: {hidden} | "
            f"Advantage: "
            f"{evaluation['target_advantage']:.2f}"
        )


if __name__ == "__main__":

    print("Generating experimental dataset...\n")

    dataset = load_dataset()

    instances = generate_experimental_instances(
        dataset
    )

    validate_experimental_instances(
        instances,
        dataset
    )

    save_experimental_dataset(instances)

    print_experimental_summary(instances)

    print("\nExample Experimental Instance:")
    print(json.dumps(instances[0], indent=4))