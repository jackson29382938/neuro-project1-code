"""Sensitivity analysis that pools adjacent tone frequencies.

    python Completion_Work/pooled_band_tuning.py
The 41 frequencies (1/20 octave) are split into 8 contiguous ~1/4-octave bands, so each band point averages
50-60 trials instead of 10. Shuffle individual frequency labels within each repeat before pooling,
so each simulated band retains its original number of trials. Apply BH over the same 2N hypotheses
as the primary analysis (original sound-response p plus pooled-band selectivity p).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'Corrected_Analysis'))
from run_analysis import benjamini_hochberg  # noqa: E402


def pooled_selectivity(differences, band_weights, seed, n_resamples=19999):
    """Compare the observed band means with shuffles that preserve repeat and band size."""
    if not np.isfinite(differences).all():
        raise ValueError('Every repeat must include every frequency')
    centered = differences - differences.mean(axis=1, keepdims=True)
    observed = np.sum((centered.mean(axis=0) @ band_weights) ** 2)
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_resamples, 500):
        size = min(500, n_resamples - start)
        shuffled = rng.permuted(np.broadcast_to(centered, (size, *centered.shape)), axis=2)
        null = np.sum((shuffled.mean(axis=1) @ band_weights) ** 2, axis=1)
        exceed += np.count_nonzero(null >= observed - 1e-12)
    return (1 + exceed) / (n_resamples + 1)


N_BANDS = 8
rows = []
for s in ['Set_25', 'Set_26']:
    R = ROOT / 'Corrected_Analysis/results' / s
    tc = pd.read_csv(R / 'trial_spike_counts.csv')
    resp = pd.read_csv(R / 'response_summary.csv').set_index('unit_id')
    um = pd.read_csv(R / 'unit_metrics.csv').set_index('unit_id')
    freqs = np.sort(tc.frequency_hz.unique())
    assert len(freqs) == 41
    bands = np.array_split(freqs, N_BANDS)
    band_of = {f: b for b, fs in enumerate(bands) for f in fs}
    centres = [float(np.exp(np.log(fs).mean())) for fs in bands]
    band_weights = np.column_stack([np.isin(freqs, fs) / len(fs) for fs in bands])
    tc['band'] = tc.frequency_hz.map(band_of)
    tc['diff_hz'] = (tc.response_count - tc.baseline_count) / .2  # 200 ms windows, as in run_analysis.py
    for uid, g in tc.groupby('unit_id'):
        m = g.pivot(index='repetition', columns='frequency_hz', values='diff_hz').reindex(columns=freqs)
        assert m.shape == (10, 41)
        p_band = pooled_selectivity(m.to_numpy(), band_weights, seed=20000 + int(uid))
        per_band = g.groupby('band').diff_hz
        mean = per_band.mean()
        rows.append(dict(dataset=s, unit_id=int(uid), screen_pass=bool(um.loc[uid, 'automated_screen_pass']),
                         sound_response_p=resp.loc[uid, 'sound_response_p'],
                         original_selectivity_q=resp.loc[uid, 'frequency_selectivity_q'],
                         pooled_band_selectivity_p=p_band,
                         best_band_centre_hz=round(centres[int(mean.idxmax())]),
                         best_band_evoked_hz=round(float(mean.max()), 2),
                         trials_per_band_min=int(per_band.size().min())))

df = pd.DataFrame(rows)
for s, g in df.groupby('dataset'):
    q = benjamini_hochberg(g[['sound_response_p', 'pooled_band_selectivity_p']].to_numpy().ravel()).reshape(-1, 2)
    df.loc[g.index, 'pooled_band_selectivity_q'] = q[:, 1]
df['pooled_band_selective_fdr05'] = df.pooled_band_selectivity_q < .05
df['original_selective_fdr05'] = df.original_selectivity_q < .05
out = ROOT / 'Completion_Work/outputs/pooled_band_tuning.csv'
df.to_csv(out, index=False)
assert df.pooled_band_selectivity_p.between(0, 1).all() and (df.trials_per_band_min >= 50).all()

summary = df.groupby('dataset')[['original_selective_fdr05', 'pooled_band_selective_fdr05']].sum()
print(summary.to_string())
print(df[df.screen_pass | df.pooled_band_selective_fdr05 | df.original_selective_fdr05]
      [['dataset', 'unit_id', 'screen_pass', 'original_selectivity_q', 'pooled_band_selectivity_q',
        'best_band_centre_hz', 'best_band_evoked_hz']].to_string(index=False))

print('wrote', out.relative_to(ROOT))
