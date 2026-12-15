# EXP-01 : Pilot Experiment

**Status:** Completed

## Objective

Investigate whether strategic information omission causes greater degradation in LLM agent decision quality than random information omission under an equal information budget.

## Experimental Design

- Original decision scenarios: 12
- Attributes per scenario: 5
- Hidden attributes per omission mask: 2
- Information omission rate: 40%
- Random masks per scenario: 3
- Strategic masks per scenario: 1
- Total experimental instances: 60

### Experimental Conditions

| Condition | Instances |
|---|---:|
| Full information | 12 |
| Random omission | 36 |
| Strategic omission | 12 |
| Total | 60 |

## Evaluated Models

- GPT-OSS-20B
- GPT-OSS-120B
- Mathematical baseline

Partial Qwen3.8-27B results are retained in the raw results but excluded from the primary comparison due to incomplete execution.

## Main Results

| Model | Full MDR | Random MDR | Strategic MDR |
|---|---:|---:|---:|
| GPT-OSS-20B | 0.0000 | 4.9608 | 13.7216 |
| GPT-OSS-120B | 0.0000 | 4.1255 | 13.1018 |
| Mathematical baseline | 0.0000 | 4.1255 | 13.1018 |

Strategic omission produced higher mean decision regret and lower optimal action rates than random omission for both fully evaluated LLM models.

## Execution

Run commands from the repository root.

Smoke test:

```bash
python -m experiments.exp_01_pilot.run_pilot --mode smoke --model openai/gpt-oss-20b
```

Full experiment:

```bash
python -m experiments.exp_01_pilot.run_pilot --mode pilot --model openai/gpt-oss-20b
```

```bash
python -m experiments.exp_01_pilot.run_pilot --mode pilot --model openai/gpt-oss-120b
```

Evaluate saved results:

```bash
python -m src.evaluation
```

Run the mathematical baseline:

```bash
python -m src.baseline
```

Execution commands may update existing result files. Preserve archived results before rerunning the experiment.

## Analysis

The analysis notebook is located at:

`notebooks/01_pilot_analysis.ipynb`

Experimental results and generated figures are stored in `results/`.

## Reproducibility

The original experiment implementation and results are preserved under the Git tag `exp-01-final`.

Following repository restructuring, dataset integrity, saved LLM results, evaluation metrics, and mathematical baseline calculations were verified.