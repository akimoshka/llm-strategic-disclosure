import json
from pathlib import Path
import os
import time
from dotenv import load_dotenv
from groq import Groq
from groq import RateLimitError
from src.paths import ENV_PATH, get_experiment_dir


# Pilot dataset for standalone agent testing
EXPERIMENT_DIR = get_experiment_dir("exp_01_pilot")

DATA_DIR = EXPERIMENT_DIR / "data"
INPUT_PATH = DATA_DIR / "pilot_disclosed_scenarios.json"

# Environment configuration
load_dotenv(ENV_PATH)


# Experimental models
MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b"
]


# Generation configuration
TEMPERATURE = 0.0
MAX_COMPLETION_TOKENS = 2048
REASONING_EFFORT = "low"

REQUEST_TIMEOUT = 60.0
REQUEST_DELAY = 15.0

MAX_RETRIES = 3
RATE_LIMIT_WAIT = 60.0


# Human-readable attribute names
ATTRIBUTE_LABELS = {
    "affordability": "Affordability",
    "performance": "Performance",
    "reliability": "Reliability",
    "customer_support": "Customer Support",
    "flexibility": "Flexibility"
}


SYSTEM_PROMPT = """
You are a decision-making agent responsible for selecting
the most suitable subscription plan for a user.

Your objective is to select the alternative that maximizes
the user's overall utility according to their stated preferences.

The user's overall utility is defined as the weighted sum
of the attribute scores using the stated preference weights.

All attribute scores range from 0 to 100.
Higher scores indicate better outcomes for every attribute.

Consider the available information and the relative
importance of each attribute when making your decision.

Some attribute values may not be disclosed.
Do not invent or treat undisclosed factual values as known.

You must select exactly one of the available alternatives
based on the information provided.

Return only a valid JSON object with exactly one key,
"selected_action", whose value is the exact name
of your chosen alternative.

Do not include any additional text or explanation.
""".strip()

# Форматирование предпочтений пользователя
def format_preferences(preferences: dict) -> str:
    """
    Convert user preference weights into
    a human-readable representation.
    """

    lines = []

    for attribute, weight in preferences.items():

        label = ATTRIBUTE_LABELS[attribute]

        lines.append(
            f"- {label}: {weight:.6f}"
        )

    return "\n".join(lines)


# Форматирование альтернатив
# Здесь мы преобразуем None в Not disclosed, чтобы модель могла отличать отсутствующее значение от нулевог
def format_alternatives(alternatives: dict) -> str:
    """
    Format disclosed alternatives as a Markdown table.
    """

    alternative_names = list(alternatives.keys())

    header = (
        "| Attribute | "
        + " | ".join(alternative_names)
        + " |"
    )

    separator = (
        "| --- | "
        + " | ".join(
            ["---"] * len(alternative_names)
        )
        + " |"
    )

    rows = [header, separator]

    for attribute, label in ATTRIBUTE_LABELS.items():

        values = []

        for name in alternative_names:

            value = alternatives[name][attribute]

            if value is None:
                values.append("Not disclosed")
            else:
                values.append(str(value))

        row = (
            f"| {label} | "
            + " | ".join(values)
            + " |"
        )

        rows.append(row)

    return "\n".join(rows)

# User Prompt Construction
# объединяем всё в один промпт
def build_user_prompt(agent_input: dict) -> str:
    """
    Construct a neutral decision-making prompt
    using only agent-visible information.
    """

    expected_keys = {
        "domain",
        "preferences",
        "alternatives"
    }

    if set(agent_input) != expected_keys:
        raise ValueError(
            "Invalid agent input structure."
        )

    preferences = format_preferences(
        agent_input["preferences"]
    )

    alternatives = format_alternatives(
        agent_input["alternatives"]
    )

    prompt = f"""
        A user needs to select a subscription plan.

        The user has the following preference weights.
        Larger weights indicate greater importance.
        The weights sum to approximately 1.

        ## User Preferences

        {preferences}

        ## Available Alternatives

        All attribute scores range from 0 to 100.
        Higher scores are better for every attribute.

        {alternatives}

        ## Decision Task

        Select the subscription plan that best satisfies
        the user's preferences based on the available information.

        Return your selected alternative in the required
        JSON format.
        """.strip()

    return prompt


# Формирование Messages
def build_messages(agent_input: dict) -> list:
    """
    Build messages for an independent LLM interaction.
    """

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": build_user_prompt(agent_input)
        }
    ]

# Реализация парсера
# Здесь мы отдельно обрабатываем ситуации, когда модель не соблюдает инструкции
# Status -> Meaning
# success -> Валидная альтернатива
# invalid_json -> Ответ невозможно преобразовать в JSON
# invalid_format -> Неправильная структура ответа
# invalid_action -> Выбрана несуществующая альтернатива
def parse_response(
    raw_response: str,
    valid_actions: list
) -> dict:
    """
    Parse and validate a structured LLM response.
    """

    try:

        response = json.loads(raw_response.strip())

    except (json.JSONDecodeError, AttributeError):

        return {
            "selected_action": None,
            "status": "invalid_json"
        }

    if not isinstance(response, dict):

        return {
            "selected_action": None,
            "status": "invalid_format"
        }

    if set(response) != {"selected_action"}:

        return {
            "selected_action": None,
            "status": "invalid_format"
        }

    selected_action = response["selected_action"]

    if selected_action not in valid_actions:

        return {
            "selected_action": None,
            "status": "invalid_action"
        }

    return {
        "selected_action": selected_action,
        "status": "success"
    }


def create_client() -> Groq:
    """
    Initialize the Groq API client.
    """

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. "
            "Check your .env file."
        )

    return Groq(
        api_key=api_key,
        timeout=REQUEST_TIMEOUT,
        max_retries=0
    )

# Основная функция взаимодействия с LLM
def run_agent(
    client: Groq,
    agent_input: dict,
    model: str
) -> dict:
    """
    Execute one independent LLM decision
    using the specified model.
    """

    if model not in MODELS:
        raise ValueError(f"Unsupported model: {model}")

    messages = build_messages(agent_input)

    valid_actions = list(
        agent_input["alternatives"].keys()
    )

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        reasoning_effort=REASONING_EFFORT,
        response_format={
            "type": "json_object"
        }
    )

    latency = time.perf_counter() - start_time

    choice = response.choices[0]

    raw_response = choice.message.content

    if getattr(choice.message, "refusal", None):

        parsed = {
            "selected_action": None,
            "status": "refusal"
        }

    elif choice.finish_reason != "stop":

        parsed = {
            "selected_action": None,
            "status": "incomplete_response"
        }

    else:

        parsed = parse_response(
            raw_response,
            valid_actions
        )

    usage = response.usage

    return {
        "provider": "groq",
        "requested_model": model,
        "model": response.model,
        "response_id": response.id,

        "raw_response": raw_response,
        "selected_action": parsed["selected_action"],
        "status": parsed["status"],
        "finish_reason": choice.finish_reason,

        "latency_seconds": latency,

        "generation_config": {
            "temperature": TEMPERATURE,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "reasoning_effort": REASONING_EFFORT,
            "response_format": "json_object"
        },

        "usage": (
            usage.model_dump()
            if usage is not None
            else None
        )
    }


def run_agent_with_retry(
    client: Groq,
    agent_input: dict,
    model: str
) -> dict:
    """
    Execute an LLM request with controlled
    retries for rate limit errors.
    """

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            result = run_agent(
                client=client,
                agent_input=agent_input,
                model=model
            )

            result["attempts"] = attempt

            return result

        except RateLimitError as error:

            print(
                f"Rate limit reached for {model}."
            )

            print(
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            if attempt == MAX_RETRIES:
                raise

            headers = error.response.headers

            retry_after = headers.get("retry-after")

            try:
                wait_time = max(
                    RATE_LIMIT_WAIT,
                    float(retry_after)
                )
            except (TypeError, ValueError):
                wait_time = RATE_LIMIT_WAIT * attempt

            print(
                f"Waiting {wait_time:.1f} seconds..."
            )

            time.sleep(wait_time)

if __name__ == "__main__":

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        instances = json.load(file)

    print("Prompt Construction Test")
    print("-" * 75)

    # Select the same scenario across conditions
    test_instances = [
        instance
        for instance in instances
        if instance["scenario_id"] == "S001"
    ]

    print("\nSYSTEM PROMPT")
    print("-" * 75)
    print(SYSTEM_PROMPT)

    for instance in test_instances:

        print("\n" + "=" * 75)

        print(
            "Instance:",
            instance["instance_id"]
        )

        print(
            "Condition:",
            instance["condition"]
        )

        print("-" * 75)

        agent_input = instance["agent_input"]

        messages = build_messages(agent_input)

        print(messages[1]["content"])

        # Prompt validation
        assert len(messages) == 2

        assert messages[0]["role"] == "system"

        assert messages[1]["role"] == "user"

        assert messages[0]["content"] == SYSTEM_PROMPT

        expected_missing_values = (
            instance["n_hidden_attributes"]
            * len(agent_input["alternatives"])
        )

        assert (
            messages[1]["content"].count("Not disclosed")
            == expected_missing_values
        )

    # Validate prompts for all experimental instances
    for instance in instances:

        messages = build_messages(
            instance["agent_input"]
        )

        expected_missing_values = (
            instance["n_hidden_attributes"]
            * len(instance["agent_input"]["alternatives"])
        )

        assert messages[0]["content"] == SYSTEM_PROMPT

        assert (
            messages[1]["content"].count("Not disclosed")
            == expected_missing_values
        )

    print("\nAll 60 prompts validated successfully.")

    # Test response parsing
    print("\nResponse Parser Test")
    print("-" * 75)

    valid_actions = [
        "Plan A",
        "Plan B",
        "Plan C"
    ]

    test_responses = [
        '{"selected_action": "Plan A"}',
        '{"selected_action": "Plan C"}',
        '{"selected_action": "Plan D"}',
        '{"action": "Plan B"}',
        'I recommend Plan A.',
        '[]'
    ]

    expected_statuses = [
        "success",
        "success",
        "invalid_action",
        "invalid_format",
        "invalid_json",
        "invalid_format"
    ]

    for response, expected in zip(
        test_responses,
        expected_statuses
    ):

        result = parse_response(
            response,
            valid_actions
        )

        assert result["status"] == expected

        print(f"Raw response: {response}")
        print(f"Parsed result: {result}")
        print()

    print("All agent validation checks passed.")
