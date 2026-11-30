"""Cross-check the course analysis-tools loaders against both team pipelines.

Three independent readers of the same raw Open Ephys files:
  A. analysis-tools/NeuroData/Python3/OpenEphys.py  (loadContinuous, loadEvents, loadSpikes, readHeader)
  B. Corrected_Analysis/run_analysis.py              (read_records, parse_stimuli, chanMap via scipy)
  C. Corrected_Analysis/run_analysis.py              (Sriram’s independent alternate readers)
Plus the ChannelMap (`load`) and BehavioralData (`eval(stimuli)`) conventions.

Run:  python Completion_Work/crosscheck_analysis_tools.py
Writes Completion_Work/outputs/crosscheck_*.{json,csv}. Exits non-zero if any assertion fails.
"""
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as sio, stats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'Completion_Work' / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'analysis-tools/NeuroData/Python3'))
sys.path.insert(0, str(ROOT / 'Corrected_Analysis'))
import OpenEphys as OE  # noqa: E402  (A)
import run_analysis as RA  # noqa: E402  (B)

checks, notes = [], []


def check(cond, name):
    if not bool(cond):
        raise AssertionError(name)
    checks.append(name)


quiet = contextlib.redirect_stdout(io.StringIO())  # the upstream loaders print per call
online_rows = []
for s in ['Set 25', 'Set 26']:
    base = ROOT / 'Group 13' / s
    raw = base / 'Spike Data'
    meta = json.loads((ROOT / 'Corrected_Analysis/results' / s.replace(' ', '_') / 'metadata.json').read_text())
    chm = pd.read_csv(ROOT / 'Corrected_Analysis/results' / s.replace(' ', '_') / 'channel_metrics.csv')

    # --- channel map: ChannelMap README convention (x = load(file)) vs B metadata vs C table
    cm = sio.loadmat(base / 'chanMap.mat')
    conn = cm['connected'].ravel().astype(bool)
    chans = cm['chanMap'].ravel().astype(int)
    check(list(chans[conn]) == json.loads(meta['channel_ids']) if isinstance(meta['channel_ids'], str)
          else list(chans[conn]) == meta['channel_ids'], f'{s}: chanMap connected order == pipeline order')
    ct = RA.alternate_load_channel_map(base / 'chanMap.mat')
    check((ct.file_channel.to_numpy() == chans).all() and (ct.connected.to_numpy() == conn).all(),
          f'{s}: Sriram channel table == chanMap')
    notes.append(f'{s}: disconnected channels = {sorted(chans[~conn].tolist())}')

    # --- continuous data: A vs B vs C on three channels (first, a middle one, last)
    for ch in [chans[0], chans[31], chans[-1]]:
        p = raw / f'100_CH{ch}.continuous'
        with quiet:
            a = OE.loadContinuous(str(p), dtype=np.int16, ignore_last_record=False)
        b = RA.read_records(p, RA.CONTINUOUS_DTYPE)
        c_samples, c_ts, c_hdr = RA.alternate_read_continuous(p)
        check(np.array_equal(a['data'], b['samples'].ravel()), f'{s} CH{ch}: OpenEphys.loadContinuous == pipeline samples')
        check(np.array_equal(a['timestamps'], b['ts']), f'{s} CH{ch}: OpenEphys timestamps == pipeline timestamps')
        n = len(c_samples)
        check(np.array_equal(c_samples, b['samples'].ravel()[:n]), f'{s} CH{ch}: Sriram samples == pipeline prefix')
        check(a['header']['bitVolts'] == c_hdr['bitVolts'] == 0.195, f'{s} CH{ch}: 0.195 uV/count in all readers')
        if n != b['samples'].size:
            notes.append(f'{s} CH{ch}: Sriram drops the final irregular record ({b["samples"].size - n} samples); '
                         'the pipeline keeps it and records a 512-sample gap instead')

    # --- TTL events: A vs B vs C
    with quiet:
        ea = OE.loadEvents(str(raw / 'all_channels.events'))
    eb = RA.read_records(raw / 'all_channels.events', RA.EVENT_DTYPE)
    check(len(ea['timestamps']) == len(eb) and np.array_equal(ea['timestamps'].astype(np.int64), eb['ts']),
          f'{s}: OpenEphys.loadEvents == pipeline events ({len(eb)} records)')
    on_b = eb[(eb['type'] == 3) & (eb['id'] == 1)]['ts']
    on_c, off_c, _ = RA.alternate_load_events(raw / 'all_channels.events')
    check(np.array_equal(on_b, on_c) and len(on_c) == len(off_c) == 410, f'{s}: 410 TTL onsets identical in B and C')

    # --- stimuli: BehavioralData convention vs B vs C
    freq_b, trials_b = RA.parse_stimuli(base / 'stimuli.m')
    stim_c, order_c, params_c = RA.alternate_load_stimuli(base / 'stimuli.m')
    fmap = dict(zip(stim_c.stim_num, stim_c.freq_hz))
    check(np.array_equal(trials_b.stimulus_number.to_numpy(), order_c.stim_num.to_numpy()), f'{s}: trial order identical in B and C')
    check(np.allclose(trials_b.frequency_hz.to_numpy(), order_c.stim_num.map(fmap).to_numpy()), f'{s}: trial frequencies identical in B and C')
    txt = (base / 'stimuli.m').read_text(encoding='latin-1')
    att = set(re.search(r'x\.attenuation_ch1 = \[(.*?)\]', txt, re.S).group(1).split())
    check(att == {'40.00'}, f'{s}: single attenuation level (40 dB) for every stimulus')
    notes.append(f'{s}: {stim_c.freq_hz.nunique()} tone frequencies {stim_c.freq_hz.min():.0f}-{stim_c.freq_hz.max():.0f} Hz, '
                 f'one level (90 dB SPL @0 dB att - 40 dB = ~50 dB SPL)')

    # --- online Open Ephys spike detector (.spikes) vs offline detection counts
    for k in range(64):
        f = raw / f'SEp109.0n{k}.spikes'
        with quiet:
            d = OE.loadSpikes(str(f))
        ch = k + 1  # shortcut: assumes electrode n{k} = CH{k+1} (settings.xml lists subchannels in order); confirm if this matters
        row = chm.loc[chm.channel == ch].iloc[0]
        online_rows.append(dict(dataset=s, electrode=k, channel=ch, connected=bool(row.connected),
                                online_spikes=len(d['timestamps']), pre_car_amplitude=row.pre_amplitude_count,
                                post_car_amplitude=row.amplitude_count))

online = pd.DataFrame(online_rows)
online.to_csv(OUT / 'crosscheck_online_vs_offline_counts.csv', index=False)
summary = {}
for s, g in online[online.connected].groupby('dataset'):
    summary[s] = dict(online_total=int(g.online_spikes.sum()),
                      spearman_vs_pre_car=float(stats.spearmanr(g.online_spikes, g.pre_car_amplitude).statistic),
                      spearman_vs_post_car=float(stats.spearmanr(g.online_spikes, g.post_car_amplitude).statistic))
(OUT / 'crosscheck_results.json').write_text(json.dumps(dict(checks_passed=len(checks), checks=checks, notes=notes,
                                                             online_detector=summary), indent=2) + '\n')
print(f'{len(checks)} checks passed')
print('\n'.join(notes))
print(json.dumps(summary, indent=2))
