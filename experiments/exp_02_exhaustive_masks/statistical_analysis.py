"""EXP-02: scenario-level statistical analysis (no API calls)."""
from itertools import product
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

MODELS = ['openai/gpt-oss-20b', 'openai/gpt-oss-120b']
METRICS = ['mdr', 'oar', 'tsr']
SEED = 44
N_BOOT = 20000


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def analyze(values, rng):
    x = np.asarray(values, dtype=float)
    assert np.isfinite(x).all()
    n = len(x)
    observed = x.mean()
    boot = x[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    signs = np.array(list(product([-1, 1], repeat=n)))
    null = (signs @ x) / n
    p = np.mean(np.abs(null) >= abs(observed) - 1e-12)
    return dict(n_scenarios=n, mean_delta=observed, median_delta=np.median(x),
                ci95_low=lo, ci95_high=hi, p_sign_flip=p,
                n_positive=int((x > 1e-12).sum()),
                n_negative=int((x < -1e-12).sum()),
                n_zero=int((np.abs(x) <= 1e-12).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'results')
    args = parser.parse_args()
    directory = args.results_dir
    df = pd.read_csv(directory / 'paired_effects.csv')
    assert len(df) == 72
    assert not df.duplicated(['model', 'scenario_id', 'reference']).any()
    rng = np.random.default_rng(SEED)
    rows = []
    for (model, reference), group in df.groupby(['model', 'reference']):
        assert len(group) == 12
        assert set(group.scenario_id) == {f'S{i:03d}' for i in range(1, 13)}
        for metric in METRICS:
            rows.append(dict(model=model, reference=reference, metric=metric,
                             **analyze(group[f'delta_{metric}'], rng)))
    out = pd.DataFrame(rows)
    primary = out.model.isin(MODELS) & out.reference.eq('all_masks')
    out['p_holm_primary'] = np.nan
    out.loc[primary, 'p_holm_primary'] = holm(out.loc[primary, 'p_sign_flip'])
    out['analysis_role'] = np.where(primary, 'primary', 'descriptive_secondary')
    out.to_csv(directory / 'statistical_summary.csv', index=False)
    # Sensitivity: omit the entire affected scenario from both sides of each pair.
    subset = df[(df.model == MODELS[0]) & (df.reference == 'all_masks') & (df.scenario_id != 'S012')]
    assert len(subset) == 11
    sensitivity = pd.DataFrame([dict(model=MODELS[0], metric=m,
        excluded_scenario='S012', **analyze(subset[f'delta_{m}'], rng)) for m in METRICS])
    sensitivity.to_csv(directory / 'statistical_recovery_sensitivity.csv', index=False)
    cols = ['model', 'metric', 'n_scenarios', 'mean_delta', 'ci95_low', 'ci95_high', 'p_sign_flip', 'p_holm_primary']
    print('PRIMARY SCENARIO-LEVEL ANALYSIS')
    print(out.loc[primary, cols].round(5).to_string(index=False))
    print('\nRECOVERY SENSITIVITY (S012 excluded)')
    print(sensitivity.round(5).to_string(index=False))
    print('\nSaved statistical_summary.csv and statistical_recovery_sensitivity.csv')
    print('Sign-flip tests assume independent, sign-symmetric scenario effects under the null.')
    print('Bootstrap intervals are pointwise and exploratory with 12 scenarios.')


if __name__ == '__main__':
    main()
