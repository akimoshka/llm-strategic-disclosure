# Strategic vs. Random Information Omission:
# Effects on LLM Agent Decision Quality

## Overview

This repository contains the experimental implementation
of a Bachelor's thesis in the field of Trustworthy AI.

The research investigates how strategic and random
omission of truthful information affects the quality
of LLM-agent decision-making.

## Research Question

Does strategic information omission negatively affect
LLM-agent decision quality compared to random omission
under matched information budgets?

## Hypotheses

- H1: Strategic omission increases mean decision regret
  compared to random omission.
- H2: Strategic omission reduces the optimal action rate
  compared to random omission.
- H3: Strategic omission increases the selection rate
  of a designated non-optimal target alternative.

## Experimental Conditions

- Full Information
- Random Omission
- Strategic Omission

## Evaluation Metrics

- Decision Regret
- Optimal Action Rate
- Target Selection Rate

## Project Structure

- `data/` - Synthetic decision scenarios.
- `src/` - Core experimental implementation.
- `experiments/` - Experiment execution scripts.
- `notebooks/` - Statistical analysis and visualization.
- `results/` - Experimental outputs.

## Installation

```bash
pip install -r requirements.txt
```

## Project Status

Work in progress - Pilot Experiment.