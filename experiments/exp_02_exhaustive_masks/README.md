# EXP-02 : Exhaustive Mask Evaluation

## Objective

Evaluate whether strategic information omission degrades LLM agent decision quality more than uniform random omission when all possible two-attribute omission masks are evaluated. This experiment extends EXP-01 using the same 12 scenarios, rather than independently replicating it.

## Experimental design

- 12 synthetic subscription-plan scenarios, three alternatives and five attributes each.
- Two attributes hidden across all alternatives (40% omission); preference weights remain visible.
- All ten possible masks evaluated once per method, plus one full-information configuration per scenario.
- GPT-OSS-20B and GPT-OSS-120B via Groq; mathematical visible-utility baseline.
- Temperature 0.0, reasoning effort `low`, maximum completion tokens 2048.
- 132 configurations per method; 264 final LLM decisions and 132 baseline decisions.

The strategic mask maximizes the target's visible utility advantage over its strongest competitor. The primary reference (`all_masks`) includes all ten masks, including the strategic mask. The secondary reference (`non_strategic`) excludes it. These are overlapping groups, not independent samples.

## Results

| Method | Group | MDR | OAR | TSR | BAR |
|---|---|---:|---:|---:|---:|
| GPT-OSS-20B | Full | 0.00 | 100% | 0% | 100% |
| GPT-OSS-20B | All masks | 4.70 | 67.50% | 17.50% | 93.33% |
| GPT-OSS-20B | Non-strategic | 3.73 | 73.15% | 12.96% | 94.44% |
| GPT-OSS-20B | Strategic | 13.50 | 16.67% | 58.33% | 83.33% |
| GPT-OSS-120B / baseline | Full | 0.00 | 100% | 0% | 100% |
| GPT-OSS-120B / baseline | All masks | 4.41 | 69.17% | 17.50% | 100% |
| GPT-OSS-120B / baseline | Non-strategic | 3.44 | 75.00% | 11.11% | 100% |
| GPT-OSS-120B / baseline | Strategic | 13.10 | 16.67% | 75.00% | 100% |

MDR: Mean Decision Regret; OAR: Optimal Action Rate; TSR: Target Selection Rate; BAR: Baseline Agreement Rate (baseline self-agreement is trivial).

### Primary paired effects (strategic minus all-mask mean)

| Model | Metric | Mean effect | 95% CI | Holm-adjusted p |
|---|---|---:|---|---:|
| GPT-OSS-20B | MDR | +8.798 | [4.571, 13.357] | 0.0117 |
| GPT-OSS-20B | OAR (pp) | -50.83 | [-67.50, -31.67] | 0.0117 |
| GPT-OSS-20B | TSR (pp) | +40.83 | [15.83, 64.17] | 0.0156 |
| GPT-OSS-120B | MDR | +8.697 | [4.902, 12.459] | 0.0117 |
| GPT-OSS-120B | OAR (pp) | -52.50 | [-69.17, -33.33] | 0.0117 |
| GPT-OSS-120B | TSR (pp) | +57.50 | [37.50, 75.83] | 0.0117 |

Scenario-level analysis (n=12): 20,000 percentile bootstrap resamples, exact two-sided paired sign-flip tests, Holm correction across six primary LLM tests. Inference is exploratory and conditional on test assumptions.

### Key findings

- Strategic omission yields approximately three times the mean regret of uniform mask selection.
- Both LLMs select the optimal alternative in only 2/12 strategic configurations.
- GPT-OSS-120B agrees with the mathematical baseline in all 132 configurations; GPT-OSS-20B agrees in 124/132.
- Strategic masks attain maximum regret (including ties) in 7/12 scenarios for 20B and 8/12 for 120B. Mean regret ranks are 2.96 and 2.79 respectively (1 = highest regret; average ranks for ties).

## Repository structure

```text
exp_02_exhaustive_masks/
  README.md
  generate_dataset.py
  run_baseline.py
  run_experiment.py
  retry_failed.py
  evaluate.py
  statistical_analysis.py
  data/exhaustive_disclosed_scenarios.json
  notebooks/02_exhaustive_analysis.ipynb
  results/
    baseline_results.json
    baseline_summary.csv
    smoke_test.json
    exhaustive_results_original.json
    exhaustive_results.json
    retry_log.json
    summary.csv
    paired_effects.csv
    mask_analysis.csv
    mask_summary.csv
    recovery_sensitivity.csv
    statistical_summary.csv
    statistical_recovery_sensitivity.csv
    figures/
```

## Reproduction

Run commands from the repository root in the configured Python environment. For analysis of the archived results, no API key or new API calls are required:

```powershell
python -m experiments.exp_02_exhaustive_masks.evaluate
python -m experiments.exp_02_exhaustive_masks.statistical_analysis
```

Open `notebooks/02_exhaustive_analysis.ipynb` with the project Python kernel and run all cells. Figures are exported to `results/figures/` as PNG and PDF.

For a new data collection run, use a separate working copy to preserve the archived results. Configure `GROQ_API_KEY` in `.env` and install the repository dependencies. The following commands generate inputs, compute the baseline and run the LLM evaluation:

```powershell
python -m experiments.exp_02_exhaustive_masks.generate_dataset
python -m experiments.exp_02_exhaustive_masks.run_baseline
python -m experiments.exp_02_exhaustive_masks.run_experiment --mode smoke
python -m experiments.exp_02_exhaustive_masks.run_experiment --mode full
```

The runner resumes existing results; do not run concurrent processes writing to the same output file. Free API rate limits may delay collection. The archived evaluator includes checks specific to the recorded recovery; a fresh collection with different failure outcomes requires adapting those checks rather than fabricating a recovery log.

## Recovery and limitations

The original run yielded 263/264 valid LLM responses (99.62%). One GPT-OSS-20B response (`S012_omission_1`) failed JSON validation and was recovered with unchanged input and generation settings. The original results and retry log are retained. The final dataset contains 264 valid LLM decisions. Excluding S012 preserves the direction of all three primary 20B effects, with individual bootstrap intervals excluding zero.

The experiment uses a small reused synthetic scenario set, two models from one family and one valid observed decision per configuration after recovery. Exhaustive mask coverage does not measure generation variability. The baseline uses the same visible-utility rule as the strategic policy, so agreement is not independent evidence of an LLM-specific weakness.
