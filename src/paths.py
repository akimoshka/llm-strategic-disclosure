from pathlib import Path


# Repository directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Shared scenario dataset
SCENARIOS_PATH = DATA_DIR / "scenarios.json"

# Environment configuration
ENV_PATH = PROJECT_ROOT / ".env"


def get_experiment_dir(experiment_name: str) -> Path:
    """Return the directory of a specific experiment."""
    return EXPERIMENTS_DIR / experiment_name