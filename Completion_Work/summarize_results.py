"""Summarize best frequencies, response strength, and significant cross-correlograms."""
from pathlib import Path

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'Completion_Work' / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)

step7_rows, pair_rows = [], []
for name in ['Set_25', 'Set_26']:
    r = ROOT / 'Corrected_Analysis' / 'results' / name
    u = pd.read_csv(r / 'unit_metrics.csv')
    resp = pd.read_csv(r / 'response_summary.csv')
    tune = pd.read_csv(r / 'frequency_tuning.csv')
    pairs = pd.read_csv(r / 'pairwise_correlations.csv')
    d = u.merge(resp, on='unit_id')
    # phase-locking index at each unit's best frequency (carrier vector strength; exploratory)
    bf_rows = tune.loc[tune.groupby('unit_id').evoked_rate_hz.idxmax(), ['unit_id', 'frequency_hz', 'carrier_vector_strength_exploratory', 'evoked_rate_hz', 'response_rate_hz', 'baseline_rate_hz']]
    d = d.merge(bf_rows.rename(columns={'frequency_hz': 'bf_hz', 'carrier_vector_strength_exploratory': 'vs_at_bf', 'evoked_rate_hz': 'evoked_at_bf_hz',
                                        'response_rate_hz': 'rate_at_bf_hz', 'baseline_rate_hz': 'baseline_hz'}), on='unit_id')
    d['dataset'] = name
    step7_rows.append(d[['dataset', 'unit_id', 'automated_screen_pass', 'y_um', 'firing_rate_hz', 'bf_hz',
                         'overall_evoked_rate_hz', 'evoked_at_bf_hz', 'baseline_hz', 'vs_at_bf', 'sound_response_q',
                         'sound_responsive_fdr05', 'frequency_selectivity_q', 'frequency_selective_fdr05',
                         'level_threshold', 'characteristic_frequency']])

    sig = pairs[pairs.significant_fdr05 == True]  # noqa: E712
    sig = sig.assign(dataset=name)
    sig = sig.merge(u[['unit_id', 'automated_screen_pass']].rename(columns={'unit_id': 'unit_a', 'automated_screen_pass': 'a_pass'}), on='unit_a')
    sig = sig.merge(u[['unit_id', 'automated_screen_pass']].rename(columns={'unit_id': 'unit_b', 'automated_screen_pass': 'b_pass'}), on='unit_b')
    pair_rows.append(sig[['dataset', 'unit_a', 'unit_b', 'a_pass', 'b_pass', 'peak_lag_ms', 'central_excess_spike_pairs',
                          'template_cosine_similarity', 'jitter_max_stat_q', 'mc_tail_exceedances', 'review_note']])

pd.concat(step7_rows).to_csv(OUT / 'step7_unit_summary.csv', index=False)
pd.concat(pair_rows).to_csv(OUT / 'step8_flagged_pairs.csv', index=False)
