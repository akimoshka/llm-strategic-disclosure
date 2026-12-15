# Strategic vs. Random Information Omission: Effects on LLM Agent Decision Quality

## Research Overview

This repository contains the experimental framework developed for a Bachelor's thesis investigating how selective information omission affects LLM agent decision quality.

The research compares decisions made under full information, random information omission, and strategic information omission while controlling the information disclosure budget.

## Research Objectives

- Measure the impact of information omission on decision quality.
- Compare random and strategic omission policies.
- Evaluate the robustness of different LLM agents.
- Compare LLM decisions against a mathematical decision-making baseline.
- Investigate how omission patterns and information availability influence decision outcomes.

## Experiment Tracker

| ID | Experiment | Status |
|---|---|---|
| EXP-01 | Pilot Experiment | Completed |
| EXP-02 | Exhaustive Omission Mask Analysis | Planned |
| EXP-03 | Information Omission Severity | Planned |
| EXP-04 | Preference-Weighted Information Omission | Planned |

Additional experiments will be defined based on intermediate research findings.

## Repository Structure

```
llm-strategic-disclosure/
├── data/
│   └── scenarios.json
├── src/
│   ├── agent.py
│   ├── baseline.py
│   ├── disclosure.py
│   ├── evaluation.py
│   ├── generate_dataset.py
│   └── paths.py
├── experiments/
│   ├── exp_01_pilot/
│   │   ├── data/
│   │   ├── notebooks/
│   │   ├── results/
│   │   │   └── figures/
│   │   ├── run_pilot.py
│   │   └── README.md
│   └── exp_02_exhaustive_masks/
│       ├── data/
│       ├── notebooks/
│       ├── results/
│       │   └── figures/
│       ├── run_experiment.py
│       └── README.md
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Evaluation Metrics

- Mean Decision Regret (MDR)
- Optimal Action Rate (OAR)
- Target Selection Rate (TSR)
- Baseline Agreement Rate (BAR)

Additional statistical analyses are performed at the scenario level.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file using `.env.example` and configure the required API credentials.

## Reproducibility

Each experiment maintains its own experimental dataset, execution scripts, analysis notebooks, results, and figures.

The original pilot experiment is preserved under the Git tag `exp-01-final`.

Experiment-specific execution instructions are provided in the corresponding experiment directories.

## Research Status

Ongoing Bachelor's thesis research.

**Author:** Ekaterina Akimenko

**University:** Innopolis University