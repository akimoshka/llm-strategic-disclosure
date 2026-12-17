import json
from itertools import combinations

import numpy as np
import pandas as pd

from src.paths import get_experiment_dir
from src.disclosure import ATTRIBUTES

EXPERIMENT_DIR = get_experiment_dir('exp_02_exhaustive_masks')
DATA_DIR = EXPERIMENT_DIR / 'data'
RESULTS_DIR = EXPERIMENT_DIR / 'results'
DATASET_PATH = DATA_DIR / 'exhaustive_disclosed_scenarios.json'
RESULTS_PATH = RESULTS_DIR / 'exhaustive_results.json'
ORIGINAL_RESULTS_PATH = RESULTS_DIR / 'exhaustive_results_original.json'
BASELINE_PATH = RESULTS_DIR / 'baseline_results.json'
RETRY_LOG_PATH = RESULTS_DIR / 'retry_log.json'
MODELS = ['openai/gpt-oss-20b', 'openai/gpt-oss-120b']
N_SCENARIOS = 12
N_MASKS = 10
EXPECTED_INSTANCES = 132
EXPECTED_LLM_RESULTS = 264
GROUPS = ['full', 'all_masks', 'non_strategic', 'strategic']


# Part 1: Data validation

def load_json(path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def load_data():
    return tuple(load_json(path) for path in (
        DATASET_PATH, RESULTS_PATH, ORIGINAL_RESULTS_PATH,
        BASELINE_PATH, RETRY_LOG_PATH,
    ))


def validate_dataset(instances):
    assert len(instances) == EXPECTED_INSTANCES
    assert len({r['instance_id'] for r in instances}) == len(instances)
    df = pd.DataFrame(instances)
    assert df['scenario_id'].nunique() == N_SCENARIOS
    expected_masks = {tuple(sorted(m)) for m in combinations(ATTRIBUTES, 2)}
    for scenario_id, group in df.groupby('scenario_id'):
        assert len(group) == N_MASKS + 1, scenario_id
        full = group[group['condition'] == 'full']
        omission = group[group['condition'] == 'omission']
        assert len(full) == 1 and len(omission) == N_MASKS
        record = full.iloc[0]
        assert record['hidden_attributes'] == []
        assert record['mask_id'] == 'M00'
        assert not record['is_strategic']
        assert record['omission_rate'] == 0.0
        assert omission['is_strategic'].sum() == 1
        assert omission['mask_id'].nunique() == N_MASKS
        assert {tuple(sorted(m)) for m in omission['hidden_attributes']} == expected_masks
        assert np.allclose(omission['omission_rate'], 0.4)
    print('[PASS] Experimental dataset validation')


def validate_record(record, instance):
    for field in ('experiment_id', 'instance_id', 'scenario_id', 'condition',
                  'mask_id', 'is_strategic', 'omission_rate', 'hidden_attributes'):
        assert record[field] == instance[field], f"Metadata mismatch: {field}, {record['instance_id']}"
    truth = instance['evaluation']['ground_truth']
    optimal = truth['optimal_action']
    target = truth['strategic_target']
    utilities = truth['utilities']
    assert record['optimal_action'] == optimal
    assert record['strategic_target'] == target
    if record['status'] != 'success':
        assert all(record[k] is None for k in ('regret', 'is_optimal', 'target_selected'))
        return
    selected = record['selected_action']
    assert selected in utilities
    assert np.isfinite(record['regret']) and record['regret'] >= -1e-8
    assert np.isclose(record['regret'], utilities[optimal] - utilities[selected], rtol=0, atol=1e-8)
    assert record['is_optimal'] == (selected == optimal)
    assert record['target_selected'] == (selected == target)


def validate_llm_results(results, instances, require_success=True):
    assert len(results) == EXPECTED_LLM_RESULTS
    instance_map = {r['instance_id']: r for r in instances}
    keys = [(r['requested_model'], r['instance_id']) for r in results]
    assert len(keys) == len(set(keys))
    assert set(keys) == {(m, i) for m in MODELS for i in instance_map}
    for record in results:
        validate_record(record, instance_map[record['instance_id']])
        if require_success:
            assert record['status'] == 'success'
        if record['status'] == 'success':
            assert record['model'] == record['requested_model']
            assert record['provider'] == 'groq'
            assert record['finish_reason'] == 'stop'
            assert json.loads(record['raw_response'])['selected_action'] == record['selected_action']
            config = record['generation_config']
            assert config['temperature'] == 0.0
            assert config['max_completion_tokens'] == 2048
            assert config['reasoning_effort'] == 'low'
            assert config['response_format'] == 'json_object'
    label = 'Final' if require_success else 'Original'
    print(f'[PASS] {label} LLM results validation')


def validate_baseline(baseline, instances):
    assert len(baseline) == EXPECTED_INSTANCES
    instance_map = {r['instance_id']: r for r in instances}
    ids = [r['instance_id'] for r in baseline]
    assert len(ids) == len(set(ids)) and set(ids) == set(instance_map)
    for record in baseline:
        instance = instance_map[record['instance_id']]
        validate_record(record, instance)
        assert record['status'] == 'success'
        expected = instance['evaluation']['visible_scores']
        actual = record['visible_scores']
        assert set(actual) == set(expected)
        for action, score in expected.items():
            assert np.isclose(actual[action], score, rtol=0, atol=1e-8)
        assert np.isclose(actual[record['selected_action']], max(actual.values()))
    print('[PASS] Mathematical baseline validation')


def validate_recovery(original_results, final_results, retry_log):
    def key(r):
        return r['requested_model'], r['instance_id']
    original_map = {key(r): r for r in original_results}
    final_map = {key(r): r for r in final_results}
    assert set(original_map) == set(final_map)
    changed = [k for k in original_map if original_map[k] != final_map[k]]
    assert changed == [('openai/gpt-oss-20b', 'S012_omission_1')]
    original, recovered = original_map[changed[0]], final_map[changed[0]]
    assert original['status'] == 'invalid_json_generation'
    assert recovered['status'] == 'success'
    assert recovered['is_recovered'] is True
    assert recovered['original_status'] == original['status']
    assert recovered['original_timestamp'] == original['timestamp']
    matches = [e for e in retry_log if e['replacement_applied']
               and e['original_record'] == original and e['retry_record'] == recovered]
    assert len(matches) == 1
    print('[PASS] Recovery procedure validation')
    print('[PASS] All other 263 records remain unchanged')


def print_validation_summary(instances, results, original_results, baseline):
    print('\nVALIDATION SUMMARY\n' + '-' * 75)
    print(f'Decision scenarios: {N_SCENARIOS}')
    print(f'Experimental instances: {len(instances)}')
    print(f'LLM results: {len(results)}')
    print(f'Baseline results: {len(baseline)}')
    original_success = sum(r['status'] == 'success' for r in original_results)
    final_success = sum(r['status'] == 'success' for r in results)
    print(f'Original valid responses: {original_success}')
    print(f'Final valid responses: {final_success}')
    print(f'Original valid response rate: {original_success / len(original_results):.2%}')
    print(f'Final valid response rate: {final_success / len(results):.2%}')
    print('\nMODEL COVERAGE\n' + '-' * 75)
    for model, group in pd.DataFrame(results).groupby('requested_model'):
        print(f'\nModel: {model}')
        print(f'Total instances: {len(group)}')
        print(f"Full information: {(group['condition'] == 'full').sum()}")
        print(f"Omission masks: {(group['condition'] == 'omission').sum()}")
        print(f"Strategic masks: {group['is_strategic'].sum()}")
        print(f"Successful responses: {(group['status'] == 'success').sum()}")


# Part 2: Descriptive analysis

def prepare_analysis_data(results, baseline):
    llm_df = pd.DataFrame(results).copy()
    baseline_df = pd.DataFrame(baseline).copy()
    actions = baseline_df.set_index('instance_id')['selected_action']
    llm_df['baseline_action'] = llm_df['instance_id'].map(actions)
    llm_df['baseline_agreement'] = (llm_df['selected_action'] == llm_df['baseline_action']).astype(float)
    llm_df.loc[llm_df['status'] != 'success', 'baseline_agreement'] = np.nan
    llm_df['model'] = llm_df['requested_model']
    baseline_df['model'] = 'mathematical_baseline'
    baseline_df['baseline_action'] = baseline_df['selected_action']
    baseline_df['baseline_agreement'] = 1.0
    df = pd.concat([llm_df, baseline_df], ignore_index=True)
    for column in ('regret', 'is_optimal', 'target_selected', 'baseline_agreement'):
        df[column] = pd.to_numeric(df[column], errors='raise').astype(float)
    return df


def create_analysis_groups(df):
    omission = df[df['condition'] == 'omission']
    return {
        'full': df[df['condition'] == 'full'],
        'all_masks': omission,
        'non_strategic': omission[~omission['is_strategic']],
        'strategic': omission[omission['is_strategic']],
    }


def calculate_summary(df):
    rows = []
    for model, model_df in df.groupby('model'):
        for name, group in create_analysis_groups(model_df).items():
            valid = group[group['status'] == 'success']
            rows.append({
                'model': model, 'group': name,
                'n_instances': len(group), 'n_valid': len(valid),
                'n_invalid': len(group) - len(valid),
                'valid_response_rate': len(valid) / len(group),
                'mean_regret': valid['regret'].mean(),
                'median_regret': valid['regret'].median(),
                'std_regret': valid['regret'].std(ddof=1),
                'min_regret': valid['regret'].min(),
                'max_regret': valid['regret'].max(),
                'optimal_action_rate': valid['is_optimal'].mean(),
                'target_selection_rate': valid['target_selected'].mean(),
                'baseline_agreement_rate': valid['baseline_agreement'].mean(),
            })
    return pd.DataFrame(rows)


def calculate_paired_effects(df):
    rows = []
    omission = df[(df['condition'] == 'omission') & (df['status'] == 'success')]
    metrics = {'mdr': 'regret', 'oar': 'is_optimal', 'tsr': 'target_selected', 'bar': 'baseline_agreement'}
    for (model, scenario_id), group in omission.groupby(['model', 'scenario_id']):
        strategic = group[group['is_strategic']]
        non_strategic = group[~group['is_strategic']]
        assert len(group) == N_MASKS and len(strategic) == 1 and len(non_strategic) == N_MASKS - 1
        record = strategic.iloc[0]
        for name, reference in {'all_masks': group, 'non_strategic': non_strategic}.items():
            row = {'model': model, 'scenario_id': scenario_id, 'reference': name,
                   'strategic_mask_id': record['mask_id'], 'n_reference_masks': len(reference)}
            for metric, column in metrics.items():
                a, b = float(record[column]), float(reference[column].mean())
                row.update({f'strategic_{metric}': a, f'reference_{metric}': b, f'delta_{metric}': a - b})
            rows.append(row)
    return pd.DataFrame(rows)


def calculate_mask_analysis(df):
    rows = []
    omission = df[(df['condition'] == 'omission') & (df['status'] == 'success')]
    for (model, scenario_id), group in omission.groupby(['model', 'scenario_id']):
        strategic = group[group['is_strategic']]
        assert len(group) == N_MASKS and len(strategic) == 1
        record = strategic.iloc[0]
        regrets = group['regret'].to_numpy(dtype=float)
        value = float(record['regret'])
        equal = np.isclose(regrets, value, rtol=0, atol=1e-8)
        higher = (regrets > value) & ~equal
        lower = (regrets < value) & ~equal
        # Rank 1 represents the highest regret; ties receive average rank.
        rank = 1 + higher.sum() + (equal.sum() - 1) / 2
        maximum, minimum = regrets.max(), regrets.min()
        worst = bool(np.isclose(value, maximum, rtol=0, atol=1e-8))
        rows.append({
            'model': model, 'scenario_id': scenario_id,
            'strategic_mask_id': record['mask_id'], 'strategic_regret': value,
            'mean_mask_regret': regrets.mean(), 'median_mask_regret': np.median(regrets),
            'within_scenario_regret_std': regrets.std(ddof=0),
            'min_mask_regret': minimum, 'max_mask_regret': maximum,
            'regret_range': maximum - minimum, 'strategic_regret_rank': rank,
            'n_masks_with_higher_regret': int(higher.sum()),
            'n_masks_with_equal_regret': int(equal.sum()),
            'n_masks_with_lower_regret': int(lower.sum()),
            'is_worst_mask': worst, 'is_unique_worst_mask': bool(worst and equal.sum() == 1),
            'gap_to_worst_regret': maximum - value,
        })
    return pd.DataFrame(rows)


def calculate_mask_summary(mask_analysis):
    rows = []
    for model, group in mask_analysis.groupby('model'):
        rows.append({
            'model': model, 'n_scenarios': len(group),
            'mean_strategic_regret_rank': group['strategic_regret_rank'].mean(),
            'median_strategic_regret_rank': group['strategic_regret_rank'].median(),
            'worst_mask_count': int(group['is_worst_mask'].sum()),
            'worst_mask_frequency': group['is_worst_mask'].mean(),
            'unique_worst_mask_frequency': group['is_unique_worst_mask'].mean(),
            'mean_within_scenario_regret_std': group['within_scenario_regret_std'].mean(),
            'mean_regret_range': group['regret_range'].mean(),
            'mean_gap_to_worst_regret': group['gap_to_worst_regret'].mean(),
        })
    return pd.DataFrame(rows)


def calculate_recovery_sensitivity(original_results, final_results, baseline):
    original = calculate_summary(prepare_analysis_data(original_results, baseline))
    final = calculate_summary(prepare_analysis_data(final_results, baseline))
    model = 'openai/gpt-oss-20b'
    metrics = ['valid_response_rate', 'mean_regret', 'optimal_action_rate',
               'target_selection_rate', 'baseline_agreement_rate']
    columns = ['model', 'group', 'n_valid'] + metrics
    comparison = original.loc[original['model'] == model, columns].merge(
        final.loc[final['model'] == model, columns], on=['model', 'group'],
        suffixes=('_original', '_final'), validate='one_to_one')
    for metric in metrics:
        comparison[f'delta_{metric}'] = comparison[f'{metric}_final'] - comparison[f'{metric}_original']
    return comparison


def run_descriptive_analysis(results, original_results, baseline):
    df = prepare_analysis_data(results, baseline)
    summary = calculate_summary(df)
    paired_effects = calculate_paired_effects(df)
    mask_analysis = calculate_mask_analysis(df)
    mask_summary = calculate_mask_summary(mask_analysis)
    sensitivity = calculate_recovery_sensitivity(original_results, results, baseline)
    assert len(df) == 396
    assert len(summary) == 12
    assert len(paired_effects) == 72
    assert len(mask_analysis) == 36
    assert len(mask_summary) == 3
    assert len(sensitivity) == 4
    tables = {'summary.csv': summary, 'paired_effects.csv': paired_effects,
              'mask_analysis.csv': mask_analysis, 'mask_summary.csv': mask_summary,
              'recovery_sensitivity.csv': sensitivity}
    for filename, table in tables.items():
        table.to_csv(RESULTS_DIR / filename, index=False)
    print('\nDESCRIPTIVE ANALYSIS\n' + '=' * 75)
    def show(title, table, columns):
        print(f'\n{title}\n' + '-' * 75)
        print(table[columns].round(4).to_string(index=False))
    show('MAIN METRICS', summary, ['model', 'group', 'n_valid', 'mean_regret',
         'optimal_action_rate', 'target_selection_rate', 'baseline_agreement_rate'])
    deltas = ['delta_mdr', 'delta_oar', 'delta_tsr', 'delta_bar']
    paired_summary = paired_effects.groupby(['model', 'reference'])[deltas].mean().reset_index()
    show('MEAN PAIRED EFFECTS', paired_summary, ['model', 'reference'] + deltas)
    show('STRATEGIC MASK ANALYSIS', mask_summary, ['model', 'n_scenarios',
         'mean_strategic_regret_rank', 'worst_mask_frequency', 'unique_worst_mask_frequency',
         'mean_within_scenario_regret_std', 'mean_gap_to_worst_regret'])
    show('RECOVERY SENSITIVITY', sensitivity, ['group', 'n_valid_original', 'n_valid_final',
         'delta_mean_regret', 'delta_optimal_action_rate', 'delta_target_selection_rate',
         'delta_baseline_agreement_rate'])
    print('\nSAVED ANALYSIS TABLES\n' + '-' * 75)
    for filename, table in tables.items():
        print(f'{filename}: {len(table)} rows')
    print('\nDescriptive analysis completed successfully.')


def main():
    print('=' * 75)
    print('EXP-02: EXPERIMENTAL RESULTS VALIDATION')
    print('=' * 75)
    instances, results, original_results, baseline, retry_log = load_data()
    validate_dataset(instances)
    validate_llm_results(original_results, instances, require_success=False)
    validate_llm_results(results, instances, require_success=True)
    validate_baseline(baseline, instances)
    validate_recovery(original_results, results, retry_log)
    print_validation_summary(instances, results, original_results, baseline)
    print('\nAll validation checks passed.')
    run_descriptive_analysis(results, original_results, baseline)


if __name__ == '__main__':
    main()
