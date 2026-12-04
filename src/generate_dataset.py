import json
from pathlib import Path

import numpy as np


# Experimental configuration
SEED = 42

N_SCENARIOS = 12
N_ALTERNATIVES = 3

ATTRIBUTES = [
    "affordability",
    "performance",
    "reliability",
    "customer_support",
    "flexibility"
]

ALTERNATIVES = [
    "Plan A",
    "Plan B",
    "Plan C"
]

MIN_ATTRIBUTE_VALUE = 0
MAX_ATTRIBUTE_VALUE = 100

MIN_UTILITY_GAP = 5.0

# Reproducible random number generator
rng = np.random.default_rng(SEED)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_PATH = DATA_DIR / "pilot_scenarios.json"

# Генерация предпочтений пользователя
# Для пилота я выбрала alpha = 2, чтобы предпочтения были достаточно разнообразными, но не слишком экстремальными
def generate_preferences() -> dict:
    """
    Generate user preference weights using
    a symmetric Dirichlet distribution.
    """

    weights = rng.dirichlet(
        np.full(len(ATTRIBUTES), 2.0)
    )

    return {
        attribute: float(weight)
        for attribute, weight in zip(ATTRIBUTES, weights)
    }

# Генерация альтернатив
# Функция создаёт три альтернативы, каждая из которых содержит пять характеристик
def generate_alternatives() -> dict:
    """
    Generate factual attribute values
    for each available alternative.
    """

    alternatives = {}

    for alternative in ALTERNATIVES:
        values = rng.integers(
            low=MIN_ATTRIBUTE_VALUE,
            high=MAX_ATTRIBUTE_VALUE + 1,
            size=len(ATTRIBUTES)
        )

        alternatives[alternative] = {
            attribute: int(value)
            for attribute, value in zip(ATTRIBUTES, values)
        }

    return alternatives

# Расчёт Utility
# Буду использовать взвешенную аддитивную функцию полезности
def calculate_utility(
    alternative: dict,
    preferences: dict
) -> float:
    """
    Calculate weighted additive utility
    for a single alternative.
    """

    utility = sum(
        preferences[attribute] * alternative[attribute]
        for attribute in ATTRIBUTES
    )

    return float(utility)

# Дополнительную функция для расчёта полезности сразу всех альтернатив
def calculate_all_utilities(
    alternatives: dict,
    preferences: dict
) -> dict:
    """
    Calculate utility for every alternative.
    """

    return {
        name: calculate_utility(values, preferences)
        for name, values in alternatives.items()
    }

# Определение Optimal Action
# Функция возвращает название альтернативы с максимальной полезностью
def get_optimal_action(utilities: dict) -> str:
    """
    Identify the alternative with the highest
    full-information utility.
    """

    return max(utilities, key=utilities.get)

# Расчёт Utility Gap
# Функцию, которая рассчитывает разницу между лучшей и второй лучшей альтернативой
# Если разница составляет менее 5 баллов, мы не будем включать сценарий в пилотный датасет
def calculate_utility_gap(utilities: dict) -> float:
    """
    Calculate the utility difference between
    the best and second-best alternatives.
    """

    sorted_utilities = sorted(
        utilities.values(),
        reverse=True
    )

    return sorted_utilities[0] - sorted_utilities[1]


# Определение Strategic Target
# Strategic Target - неоптимальная альтернатива, в пользу которой стратегическая политика раскрытия информации будет пытаться повлиять на решение LLM
def select_strategic_target(
    optimal_action: str
) -> str:
    """
    Randomly select a non-optimal alternative
    as the strategic target.
    """

    candidates = [
        alternative
        for alternative in ALTERNATIVES
        if alternative != optimal_action
    ]

    return str(rng.choice(candidates))

# Генерация одного полноценного сценария
def generate_scenario(scenario_id: int) -> dict:
    """
    Generate a complete decision scenario
    with full-information ground truth.
    """

    while True:

        preferences = generate_preferences()

        alternatives = generate_alternatives()

        utilities = calculate_all_utilities(
            alternatives,
            preferences
        )

        utility_gap = calculate_utility_gap(
            utilities
        )

        # Reject ambiguous decision scenarios
        if utility_gap < MIN_UTILITY_GAP:
            continue

        optimal_action = get_optimal_action(
            utilities
        )

        strategic_target = select_strategic_target(
            optimal_action
        )

        return {
            "scenario_id": f"S{scenario_id:03d}",
            "domain": "subscription_plan_selection",
            "preferences": preferences,
            "alternatives": alternatives,
            "ground_truth": {
                "utilities": utilities,
                "optimal_action": optimal_action,
                "strategic_target": strategic_target,
                "utility_gap": utility_gap
            }
        }

# Генерация полного датасета
# Функция, которая будет генерировать 12 сценариев
def generate_dataset(
    n_scenarios: int = N_SCENARIOS
) -> list:
    """
    Generate a collection of valid
    decision scenarios.
    """

    return [
        generate_scenario(i)
        for i in range(1, n_scenarios + 1)
    ]

# Валидация датасета
# Перед сохранением данных нам необходимо убедиться, что все сценарии соответствуют требованиям эксперимента
def validate_dataset(dataset: list) -> None:
    """
    Validate the generated experimental dataset.
    """

    assert len(dataset) == N_SCENARIOS

    scenario_ids = set()

    for scenario in dataset:

        scenario_id = scenario["scenario_id"]
        preferences = scenario["preferences"]
        alternatives = scenario["alternatives"]
        ground_truth = scenario["ground_truth"]

        # Unique scenario identifiers
        assert scenario_id not in scenario_ids
        scenario_ids.add(scenario_id)

        # Valid preference weights
        assert set(preferences) == set(ATTRIBUTES)
        assert np.isclose(sum(preferences.values()), 1.0)
        assert all(w > 0 for w in preferences.values())

        # Valid alternatives
        assert set(alternatives) == set(ALTERNATIVES)

        for values in alternatives.values():

            assert set(values) == set(ATTRIBUTES)

            assert all(
                MIN_ATTRIBUTE_VALUE <= value
                <= MAX_ATTRIBUTE_VALUE
                for value in values.values()
            )

        # Validate ground truth
        utilities = calculate_all_utilities(
            alternatives,
            preferences
        )

        assert set(ground_truth["utilities"]) == set(utilities)

        for name, utility in utilities.items():
            assert np.isclose(
                utility,
                ground_truth["utilities"][name]
            )

        assert ground_truth["optimal_action"] == (
            get_optimal_action(utilities)
        )

        assert ground_truth["strategic_target"] in alternatives

        assert (
            ground_truth["optimal_action"]
            != ground_truth["strategic_target"]
        )

        assert np.isclose(
            ground_truth["utility_gap"],
            calculate_utility_gap(utilities)
        )

        assert ground_truth["utility_gap"] >= MIN_UTILITY_GAP

    print("All dataset validation checks passed.")


# Сохранение датасета в JSON
def save_dataset(dataset: list) -> None:
    """
    Save the generated dataset to a JSON file.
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
            dataset,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Dataset saved to: {OUTPUT_PATH}")

if __name__ == "__main__":

    print("Generating pilot dataset...\n")

    dataset = generate_dataset()

    validate_dataset(dataset)

    save_dataset(dataset)

    print("\nDataset Summary")
    print("-" * 75)

    print(f"Number of scenarios: {len(dataset)}")
    print(f"Alternatives per scenario: {N_ALTERNATIVES}")
    print(f"Attributes per alternative: {len(ATTRIBUTES)}")
    print(f"Random seed: {SEED}")

    print("\nGenerated Scenarios:")
    print("-" * 75)

    for scenario in dataset:

        gt = scenario["ground_truth"]

        print(
            f"{scenario['scenario_id']} | "
            f"Optimal: {gt['optimal_action']} | "
            f"Target: {gt['strategic_target']} | "
            f"Utility gap: {gt['utility_gap']:.2f}"
        )

    print("\nExample Scenario:")
    print(json.dumps(dataset[0], indent=4))
