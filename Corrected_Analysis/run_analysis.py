#!/usr/bin/env python3
"""Run MountainSort5, Sriram’s GMM/K-means workflow and auditory-response analysis."""
import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import gettempdir

import numpy as np
import pandas as pd
from scipy import io, signal, stats
from scipy.ndimage import convolve1d
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from numba import njit

ANALYSIS_DIR = Path(__file__).resolve().parent
ROOT = ANALYSIS_DIR.parent
ALTERNATE_OUTPUT = ROOT / 'Completion_Work' / 'outputs' / 'sriram'
sys.path.insert(0, str(ROOT/'analysis-tools/NeuroData/Python3'))
from OpenEphys import readHeader
from analysis_statistics import (correlogram,jitter_test,jitter_support,draw_conditional_jitter,unit_omnibus_tests,local_isolation,count_spike_matches)

FS = 30000
EDGE = 300  # 10 ms on both sides of each continuous segment.
CONTINUOUS_DTYPE = np.dtype([('ts','<i8'),('N','<u2'),('rec','>u2'),
                            ('samples','>i2',(1024,)),('marker','u1',(10,))])
EVENT_DTYPE = np.dtype([('ts','<i8'),('sample','<u2'),('type','u1'),('node','u1'),
                       ('id','u1'),('channel','u1'),('rec','<u2')])
MARKER = np.array([0,1,2,3,4,5,6,7,8,255], dtype=np.uint8)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def read_records(path, dtype):
    size = Path(path).stat().st_size - 1024
    if size <= 0 or size % dtype.itemsize:
        raise ValueError(f'Truncated or empty binary records: {path}')
    return np.memmap(path, dtype=dtype, mode='r', offset=1024)


def continuous_regions(timestamps):
    """(stored start, stored end, elapsed start, elapsed end), all half-open."""
    ts = np.asarray(timestamps, dtype=np.int64)
    if len(ts) == 0 or np.any(np.diff(ts) < 1024):
        raise ValueError('Empty, overlapping, or reversed block timestamps')
    cuts = np.r_[0, np.where(np.diff(ts) != 1024)[0]+1, len(ts)]
    return [(int(a*1024), int(b*1024), int(ts[a]-ts[0]),
             int(ts[b-1]-ts[0]+1024)) for a,b in zip(cuts[:-1],cuts[1:])]


def valid_at(frames, regions, edge=EDGE):
    frames = np.asarray(frames)
    valid = np.zeros(frames.shape, dtype=bool)
    for _,_,lo,hi in regions:
        valid |= (frames >= lo+edge) & (frames < hi-edge)
    return valid


def refractory_stats(frames, fs=FS):
    frames = np.sort(np.asarray(frames))
    if len(frames) < 2: return 0, np.nan
    count = int(np.sum(np.diff(frames) < fs*.0015))
    return count, 100*count/(len(frames)-1)


def trial_counts(times, onsets, start, stop):
    times = np.sort(times)
    return np.searchsorted(times, onsets+stop, side='left') - np.searchsorted(times,onsets+start,side='left')


def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float); q = np.full(p.shape,np.nan)
    mask = np.isfinite(p); x = p[mask]; order = np.argsort(x)
    adj = np.minimum.accumulate((x[order]*len(x)/np.arange(1,len(x)+1))[::-1])[::-1]
    out = np.empty(len(x));out[order] = np.minimum(1,adj);q[mask] = out
    return q


def parse_stimuli(path):
    text = Path(path).read_text()
    stim = re.search(r'% BEGIN STIMULUS CH 1(.*?)% END STIMULUS CH 1',text,re.S).group(1)
    param = np.loadtxt(stim.splitlines())
    raw = re.search(r'% BEGIN DATA\s*(.*?)% END DATA',text,re.S).group(1)
    data = np.loadtxt(raw.splitlines())
    trials = data[data[:,2] == 1]
    if not np.array_equal(np.repeat(trials[:,:2],6,axis=0),data[:,:2]):
        raise ValueError('Stimulus log does not contain six matching channel rows per trial')
    frame = pd.DataFrame({'trial':np.arange(len(trials))+1,
                          'stimulus_number':trials[:,0].astype(int),
                          'repetition':trials[:,1].astype(int)})
    lookup = dict(zip(param[:,0].astype(int),param[:,7]))
    frame['frequency_hz'] = frame.stimulus_number.map(lookup)
    if frame.frequency_hz.isna().any() or frame.duplicated(['stimulus_number','repetition']).any():
        raise ValueError('Invalid or duplicate stimulus identity')
    return param[:,7], frame


@njit(cache=True)
def _lockout(candidates, x):
    keep = np.empty(len(candidates),dtype=np.int64); n = 0;i = 0
    while i < len(candidates):
        best = candidates[i];j = i+1
        while j < len(candidates) and candidates[j]-candidates[i] < 30:
            if x[candidates[j]] < x[best]: best = candidates[j]
            j += 1
        keep[n] = best;n += 1
        while i < len(candidates) and candidates[i] < best+30: i += 1
    return keep[:n]


def amplitude_peaks(x, sigma):
    cand = np.flatnonzero((x[1:-1] < -4.5*sigma) & (x[1:-1] < x[:-2]) & (x[1:-1] <= x[2:]))+1
    return _lockout(cand,x)


def segment_filter(x, regions, b, a):
    out = np.zeros(regions[-1][3],dtype=np.float32)
    for start,stop,lo,hi in regions:
        out[lo:hi] = signal.filtfilt(b,a,np.asarray(x[start:stop],dtype=np.float64),padlen=18).astype(np.float32)
    return out


def sampled_valid(x, regions, stride):
    return np.concatenate([x[lo+EDGE:hi-EDGE:stride] for _,_,lo,hi in regions])


def load_recording(folder):
    import spikeinterface as si
    meta = json.loads((folder/'metadata.json').read_text())
    rec = si.read_binary(file_paths=str(folder/'filtered_uV.bin'), sampling_frequency=FS,
                         num_channels=meta['connected_channels'],dtype='float32',time_axis=0,
                         channel_ids=meta['channel_ids'])
    rec.set_dummy_probe_from_locations(np.asarray(meta['locations_um']))
    rec.set_channel_gains(np.ones(rec.get_num_channels()))
    rec.set_channel_offsets(np.zeros(rec.get_num_channels()))
    rec.annotate(is_filtered=True)
    return rec,meta


def preprocess(set_name, folder):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metadata.json').exists():
        cached=json.loads((folder/'metadata.json').read_text())
        for source in cached['source_hashes']:
            with (ROOT/source['file']).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=source['sha256']:raise ValueError('Raw sources changed; move stale results aside before rebuilding')
        for filename,expected_hash in cached['parameter_file_hashes'].items():
            source=ROOT/'Group 13'/set_name/('Spike Data' if filename=='all_channels.events' else '')/filename
            if hashlib.sha256(source.read_bytes()).hexdigest()!=expected_hash:raise ValueError('Recording metadata changed; move stale results aside')
        binary=folder/'filtered_uV.bin'
        if binary.exists() and binary.stat().st_size==cached['elapsed_samples']*cached['connected_channels']*4:
            print(set_name, 'using source-verified completed preprocessing',flush=True);return
        print(set_name,'rebuilding omitted or incomplete voltage cache',flush=True)
    base = ROOT/'Group 13'/set_name;rawdir = base/'Spike Data'
    cm = io.loadmat(base/'chanMap.mat')
    channels = cm['chanMap'].ravel().astype(int)
    connected = cm['connected'].ravel().astype(bool)
    locations = np.column_stack([cm['xcoords'].ravel(),cm['ycoords'].ravel()]).astype(float)
    if len(channels)!=64 or len(np.unique(channels))!=64 or connected.sum()<2:
        raise ValueError('Invalid channel map')
    files = [rawdir/f'100_CH{ch}.continuous' for ch in channels]
    records = read_records(files[0],CONTINUOUS_DTYPE)
    ts = records['ts'].copy();regions = continuous_regions(ts)
    nstored = len(records)*1024;nelapsed = regions[-1][3]
    car = np.zeros(nstored,dtype=np.float32);hashes=[];calibration=[]
    for i,p in enumerate(files):
        r = read_records(p,CONTINUOUS_DTYPE)
        with p.open('rb') as f: hdr = {k.strip():str(v).strip(" '") for k,v in readHeader(f).items()}
        fs = float(hdr['sampleRate']);scale = float(hdr['bitVolts']);calibration.append(scale)
        if fs != FS or scale <= 0 or not np.array_equal(r['ts'],ts): raise ValueError(f'Channel time/calibration mismatch: {p}')
        if not np.all(r['N']==1024) or not np.all(r['marker']==MARKER): raise ValueError(f'Invalid block record: {p}')
        hashes.append({'file':str(p.relative_to(ROOT)),'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()})
        if connected[i]: car += r['samples'].ravel().astype(np.float32)*np.float32(scale)
    car /= np.float32(connected.sum())
    # All channel gains must match for the pooled-reference interpretation.
    assert np.allclose(calibration,calibration[0],rtol=0,atol=0)
    b,a = signal.butter(3,[300,3000],btype='bandpass',fs=FS)
    fcar = segment_filter(car,regions,b,a)
    out = np.memmap(folder/'filtered_uV.build.bin',dtype='float32',mode='w+',shape=(nelapsed,int(connected.sum())))
    noise_rows=[];all_times=[];all_ch=[];all_amp=[];nactive=0;snippets={}
    for i,p in enumerate(files):
        if not connected[i]:
            noise_rows.append(dict(site=i+1,channel=int(channels[i]),connected=False,x_um=locations[i,0],y_um=locations[i,1],amplitude_count=0,neo_count=0));continue
        raw = read_records(p,CONTINUOUS_DTYPE)['samples'].ravel().astype(np.float32)*np.float32(calibration[i])
        before = segment_filter(raw,regions,b,a)
        xf = segment_filter(raw-car,regions,b,a)
        sub = sampled_valid(xf,regions,10);before_sub = sampled_valid(before,regions,10)
        sigma = float(np.median(np.abs(sub))/.6745)
        pre_sigma = float(np.median(np.abs(before_sub))/.6745)
        pre_peaks = amplitude_peaks(before,pre_sigma);pre_peaks=pre_peaks[valid_at(pre_peaks,regions)]
        peaks = amplitude_peaks(xf,sigma);peaks=peaks[valid_at(peaks,regions)]
        sampleidx = np.concatenate([np.arange(lo+EDGE,hi-EDGE,20) for _,_,lo,hi in regions])
        psi = xf[sampleidx]**2-xf[sampleidx+1]*xf[sampleidx-1]
        neo_threshold = float(8*np.median(np.abs(psi))/.6745)
        ppsi = xf[peaks]**2-xf[peaks+1]*xf[peaks-1]
        neo = peaks[ppsi >= neo_threshold]
        out[:,nactive] = xf
        noise_rows.append(dict(site=i+1,channel=int(channels[i]),connected=True,x_um=locations[i,0],y_um=locations[i,1],
          noise_mad_uv=sigma,pre_noise_mad_uv=pre_sigma,pre_rms_uv=float(np.sqrt(np.mean(before_sub.astype(float)**2))),
          post_rms_uv=float(np.sqrt(np.mean(sub.astype(float)**2))),min_trough_uv=min(float(xf[lo+EDGE:hi-EDGE].min()) for _,_,lo,hi in regions),
          pre_amplitude_count=len(pre_peaks),amplitude_count=len(peaks),neo_count=len(neo),
          neo_threshold_uv2=neo_threshold,adc_rail_samples=int(np.sum((raw/calibration[i]<=-32768)|(raw/calibration[i]>=32767)))))
        all_times.append(neo);all_ch.append(np.full(len(neo),channels[i],dtype=np.int16));all_amp.append(xf[neo])
        if nactive in [0, int(connected.sum())//2, int(connected.sum())-1]:
            lo=FS*10;hi=lo+FS
            snippets[f'ch{channels[i]}_raw']=raw[lo:hi];snippets[f'ch{channels[i]}_before']=before[lo:hi];snippets[f'ch{channels[i]}_after']=xf[lo:hi]
        nactive += 1
        if nactive%8==0: print(set_name,f'filtered {nactive}/{connected.sum()} channels',flush=True)
    out.flush();del out
    (folder/'filtered_uV.build.bin').replace(folder/'filtered_uV.bin')
    df=pd.DataFrame(noise_rows);df.to_csv(folder/'channel_metrics.csv',index=False)
    np.savez_compressed(folder/'neo_channel_events.npz',elapsed_frame=np.concatenate(all_times),channel=np.concatenate(all_ch),amplitude_uv=np.concatenate(all_amp))
    np.savez_compressed(folder/'signal_examples.npz',**snippets)
    np.save(folder/'block_timestamps.npy',ts)
    freq,trials=parse_stimuli(base/'stimuli.m')
    ev=read_records(rawdir/'all_channels.events',EVENT_DTYPE)
    onset=ev[(ev['type']==3)&(ev['id']==1)]['ts'].copy();offset=ev[(ev['type']==3)&(ev['id']==0)]['ts'].copy()
    if len(onset)!=len(trials) or len(offset)!=len(onset) or np.any(offset<=onset) or np.any(np.diff(onset)<=0): raise ValueError('TTL/trial mismatch')
    duration=(offset-onset)/FS
    if np.any(np.abs(duration-.2)>2/FS):raise ValueError('Unexpected stimulus duration')
    trials['onset_frame']=onset-ts[0];trials['offset_frame']=offset-ts[0]
    trials['onset_s']=trials.onset_frame/FS;trials['offset_s']=trials.offset_frame/FS
    trials['ttl_channel']=ev[(ev['type']==3)&(ev['id']==1)]['channel']
    trials['valid_analysis_window']=valid_at(np.rint((trials.onset_s-.2)*FS).astype(int),regions)&valid_at(np.rint((trials.onset_s+.3)*FS).astype(int),regions)
    trials.to_csv(folder/'trials.csv',index=False)
    valid_samples=sum(max(0,hi-lo-2*EDGE) for _,_,lo,hi in regions)
    meta=dict(dataset=set_name,fs_hz=FS,channel_ids=channels[connected].tolist(),locations_um=locations[connected].tolist(),
      binary_time_axis=0,connected_channels=int(connected.sum()),stored_samples=nstored,elapsed_samples=nelapsed,first_hardware_timestamp=int(ts[0]),
      stored_duration_s=nstored/FS,elapsed_duration_s=nelapsed/FS,valid_exposure_s=valid_samples/FS,
      continuous_regions=regions,excluded_boundary_samples=EDGE,gap_samples=nelapsed-nstored,
      filter=dict(type='Butterworth',prototype_order=3,band_hz=[300,3000],phase='zero-phase forward-backward',padlen=18),
      reference='arithmetic mean of connected channels in microvolts',
      amplitude_count=int(df.amplitude_count.sum()),neo_count=int(df.neo_count.sum()),pre_amplitude_count=int(df.pre_amplitude_count.sum()),
      median_noise_mad_uv=float(df.loc[df.connected,'noise_mad_uv'].median()),ttl_onsets=len(onset),ttl_offsets=len(offset),
      all_trial_windows_valid=bool(trials.valid_analysis_window.all()),
      source_hashes=hashes,
      parameter_file_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'chanMap.mat',base/'stimuli.m',rawdir/'all_channels.events']})
    write_json(folder/'metadata.json',meta)
    print(set_name,'PREPROCESS COMPLETE',meta['amplitude_count'],meta['neo_count'],flush=True)


def sort_recording(folder):
    import spikeinterface as si
    import spikeinterface.preprocessing as spre
    import mountainsort5 as ms5
    rec,meta=load_recording(folder)
    if (folder/'sorting'/'numpysorting_info.json').exists():
        print(meta['dataset'],'using completed sorting',flush=True);return
    # Source: https://github.com/flatironinstitute/mountainsort5/tree/main/examples/scheme2
    if (folder/'whitened'/'binary.json').exists():white=si.load(folder/'whitened')
    else:
        white=spre.whiten(rec,dtype='float32',seed=42,apply_mean=True,regularize=True,regularize_kwargs={'method':'LedoitWolf'})
        white=white.save(folder=folder/'whitened',n_jobs=1,chunk_duration='1s',progress_bar=True)
    params=ms5.Scheme2SortingParameters(phase1_detect_channel_radius=85,detect_channel_radius=50,
           phase1_detect_threshold=5.5,detect_threshold=5.5,phase1_detect_time_radius_msec=1.0,
           detect_time_radius_msec=.5,snippet_T1=30,snippet_T2=60,snippet_mask_radius=85,
           training_duration_sec=120,training_recording_sampling_mode='uniform',classification_chunk_sec=10)
    write_json(folder/'sorter_parameters.json',asdict(params))
    np.random.seed(42)
    started=time.time();sorting=ms5.sorting_scheme2(recording=white,sorting_parameters=params)
    sorting.save(folder=folder/'sorting_raw')
    arrays={};excluded={}
    for uid in sorting.unit_ids:
        frames=sorting.get_unit_spike_train(uid)
        valid=valid_at(frames,meta['continuous_regions'])
        arrays[int(uid)]=np.unique(frames[valid]);excluded[str(uid)]=int(np.sum(~valid))
    arrays={uid:f for uid,f in arrays.items() if len(f)>0}
    cleaned=si.NumpySorting.from_unit_dict(arrays,sampling_frequency=FS)
    cleaned.save(folder=folder/'sorting')
    write_json(folder/'sorting_run.json',dict(elapsed_s=time.time()-started,units=len(arrays),
       spikes=sum(len(x) for x in arrays.values()),excluded_boundary_events=excluded))
    print(meta['dataset'],'SORT COMPLETE',len(arrays),'clusters',flush=True)


def paired_permutation(d):
    d=np.asarray(d,dtype=float);n=len(d)
    if n==0:return np.nan
    signs=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
    null=np.abs(signs@d);obs=abs(d.sum())
    return float(np.mean(null>=obs-1e-12))


def quality_screen(qm):
    return (qm.spike_count>=200)&(qm.snr_trough_noise>=4)&(qm.snr_p2p_residual>=4)&(qm.isi_rpv_pct<1)&(qm.presence_ratio>=.8)&(qm.local_nn_isolation>=.95)&(qm.amplitude_drift_fraction<=.5)


def analyze(folder, quality_only=False):
    import spikeinterface as si
    rec,meta=load_recording(folder);sorting=si.load(folder/'sorting')
    locations=np.asarray(meta['locations_um']);chs=np.asarray(meta['channel_ids']);regions=meta['continuous_regions']
    data=np.memmap(folder/'filtered_uV.bin',dtype='float32',mode='r',shape=(meta['elapsed_samples'],len(chs))).T
    metrics=pd.read_csv(folder/'channel_metrics.csv').query('connected').set_index('channel').loc[chs]
    noise=metrics.noise_mad_uv.to_numpy();rng=np.random.default_rng(42)
    rows=[];sample_wfs=[];sample_labels=[];templates=[];stdevs=[];spikes=[];amplitude_rows=[]
    offsets=np.arange(-30,60);nt=len(offsets)
    unitdir=folder/'units';unitdir.mkdir(exist_ok=True)
    for uid in sorting.unit_ids:
        f=np.sort(sorting.get_unit_spike_train(uid));uid=int(uid)
        assert len(f)>0 and np.all(np.diff(f)>0) and valid_at(f,regions).all()
        np.save(unitdir/f'unit_{uid}_elapsed_frames.npy',f)
        # Uniform random sampling avoids selecting just the start of the recording.
        selected=np.sort(rng.choice(f,min(500,len(f)),replace=False))
        wf=np.asarray(data[:,selected[:,None]+offsets].transpose(1,2,0))
        mean=wf.mean(axis=0);sd=wf.std(axis=0,ddof=1) if len(wf)>1 else np.zeros_like(mean)
        primary=int(np.argmin(mean.min(axis=0)));trough=int(np.argmin(mean[:,primary]))
        peak=trough+int(np.argmax(mean[trough:,primary]));p2p=float(np.ptp(mean[:,primary]))
        residual=float(np.std(wf[:,:,primary]-mean[:,primary],ddof=1)) if len(wf)>1 else np.nan
        v,p=refractory_stats(f);amp=-data[primary,f]
        # Extract amplitude at the template trough offset, not always the sorter frame.
        amp=-data[primary,np.clip(f+offsets[trough],0,meta['elapsed_samples']-1)]
        bins=np.linspace(0,meta['elapsed_samples'],11);h,_=np.histogram(f,bins)
        bin_amp=[float(np.median(amp[(f>=a)&(f<b)])) if np.any((f>=a)&(f<b)) else np.nan for a,b in zip(bins[:-1],bins[1:])]
        footprint=np.ptp(mean,axis=0)**2;com=(footprint[:,None]*locations).sum(axis=0)/footprint.sum()
        row=dict(unit_id=uid,spike_count=len(f),firing_rate_hz=len(f)/meta['valid_exposure_s'],primary_channel=int(chs[primary]),
          x_um=float(com[0]),y_um=float(com[1]),trough_uv=float(mean[trough,primary]),p2p_uv=p2p,
          trough_to_peak_ms=(peak-trough)/FS*1000,snr_trough_noise=float(-mean[trough,primary]/noise[primary]),
          snr_p2p_residual=p2p/(2*residual) if residual>0 else np.nan,isi_violations=v,isi_denominator=len(f)-1,isi_rpv_pct=p,
          presence_ratio=float(np.mean(h>0)),amplitude_drift_fraction=float((np.nanmax(bin_amp)-np.nanmin(bin_amp))/max(abs(np.nanmedian(bin_amp)),1e-6)),
          waveform_samples=len(selected))
        rows.append(row);templates.append(mean);stdevs.append(sd)
        # Same physical contacts and time samples for every unit's PCA representation.
        n=min(200,len(wf));pick=np.random.default_rng(42000+uid).choice(len(wf),n,replace=False)
        sample_wfs.append((wf[pick]/noise).reshape(n,-1));sample_labels.extend([uid]*n)
        spikes.extend([(uid,int(x),x/FS) for x in f])
        choose=np.linspace(0,len(f)-1,min(1500,len(f)),dtype=int)
        amplitude_rows.extend([(uid,int(f[k]),f[k]/FS,float(amp[k])) for k in choose])
    if not rows:raise RuntimeError('Sorter found no nonempty candidate clusters')
    qm=pd.DataFrame(rows).set_index('unit_id');X=np.concatenate(sample_wfs);labels=np.asarray(sample_labels)
    pca=PCA(n_components=min(10,len(X)-1,X.shape[1]),svd_solver='randomized',random_state=42)
    pcs=pca.fit_transform(X);del X,sample_wfs
    k=min(6,len(pcs));idx=NearestNeighbors(n_neighbors=k).fit(pcs).kneighbors(pcs,return_distance=False)[:,1:]
    purity=(labels[idx]==labels[:,None]).mean(axis=1)
    for uid in qm.index:qm.loc[uid,'global_pc_nn_purity_diagnostic']=float(purity[labels==uid].mean())
    local,detail=local_isolation(rec,sorting,qm,folder)
    pd.DataFrame(detail).to_csv(folder/'local_isolation_details.csv',index=False)
    for uid in qm.index:
        qm.loc[uid,'local_nn_isolation'],qm.loc[uid,'nearest_local_competitor'],qm.loc[uid,'local_competitor_count']=local[int(uid)]
    qm['sampled_pc_nn_purity']=qm.global_pc_nn_purity_diagnostic
    qm['quality_failure_reasons']=['; '.join(name for name,ok in [
        ('N<200',r.spike_count>=200),('trough_SNR<4',r.snr_trough_noise>=4),
        ('residual_SNR<4',r.snr_p2p_residual>=4),('RPV>=1%',r.isi_rpv_pct<1),
        ('presence<0.8',r.presence_ratio>=.8),('local_NN<0.95',r.local_nn_isolation>=.95),
        ('amplitude_drift>0.5',r.amplitude_drift_fraction<=.5)] if not ok) for r in qm.itertuples()]
    passed=quality_screen(qm)
    qm['automated_screen_pass']=passed
    qm['interpretation']=np.where(passed,'passes automated screen; manual review required','candidate/MUA; fails automated screen')
    qm.to_csv(folder/'unit_metrics.csv')
    pd.DataFrame(spikes,columns=['unit_id','elapsed_frame','elapsed_time_s']).sort_values('elapsed_frame').to_csv(folder/'sorted_spikes.csv',index=False)
    pd.DataFrame(amplitude_rows,columns=['unit_id','elapsed_frame','elapsed_time_s','amplitude_uv']).to_csv(folder/'sampled_spike_amplitudes.csv',index=False)
    pcdf=pd.DataFrame(pcs,columns=[f'PC{i+1}' for i in range(pcs.shape[1])]);pcdf.insert(0,'unit_id',labels);pcdf.to_csv(folder/'waveform_pca.csv',index=False)
    np.savez_compressed(folder/'templates.npz',unit_ids=qm.index.to_numpy(),mean_uv=np.stack(templates),sd_uv=np.stack(stdevs),offsets_samples=offsets,
                         channel_ids=chs,locations_um=locations,pca_explained_variance_ratio=pca.explained_variance_ratio_)
    if quality_only:
        write_json(folder/'quality_summary.json', dict(candidate_clusters=len(qm),
            sorted_spikes=int(qm.spike_count.sum()),automated_screen_pass=int(passed.sum()),
            scope='waveforms, features and quality only; stimulus analyses not recomputed'))
        return
    trials=pd.read_csv(folder/'trials.csv');valid_trials=trials[trials.valid_analysis_window]
    trialrows=[];tuning=[];response=[];psth=[];raster=[]
    edges=np.linspace(-.2,.3,51)
    for uid in qm.index:
        frames=sorting.get_unit_spike_train(uid);times=frames/FS;onsets=valid_trials.onset_frame.to_numpy()
        baseline=trial_counts(frames,onsets,-6000,0);evoked=trial_counts(frames,onsets,0,6000)
        for tr,b,e in zip(valid_trials.itertuples(),baseline,evoked):trialrows.append((uid,tr.trial,tr.frequency_hz,tr.repetition,b,e))
        hists=[]
        for tr in valid_trials.itertuples():
            relframes=frames[np.searchsorted(frames,tr.onset_frame-6000):np.searchsorted(frames,tr.onset_frame+9000)]-tr.onset_frame
            rel=relframes/FS
            raster.extend((uid,tr.trial,tr.frequency_hz,float(t)) for t in rel)
            hists.append(np.histogram(relframes,np.arange(-6000,9001,300))[0])
        hists=np.asarray(hists);rate=hists/.01
        for j in range(50):psth.append((uid,(edges[j]+edges[j+1])/2,float(rate[:,j].mean()),float(stats.sem(rate[:,j]))))
        for freq in sorted(valid_trials.frequency_hz.unique()):
            mask=valid_trials.frequency_hz.to_numpy()==freq;b=baseline[mask];e=evoked[mask]
            selected_onsets=onsets[mask];phase=[]
            for onset in selected_onsets:
                rel=(frames[np.searchsorted(frames,onset+600):np.searchsorted(frames,onset+6000)]-onset)/FS
                phase.extend(np.exp(2j*np.pi*freq*rel))
            vs=float(abs(np.mean(phase))) if len(phase)>=20 else np.nan
            tuning.append(dict(unit_id=uid,frequency_hz=freq,trials=int(mask.sum()),baseline_rate_hz=float(b.mean()/.2),response_rate_hz=float(e.mean()/.2),
               evoked_rate_hz=float((e-b).mean()/.2),response_sem_hz=float(stats.sem(e/.2)),evoked_sem_hz=float(stats.sem((e-b)/.2)),
               paired_permutation_p=paired_permutation(e-b),sustained_spikes=len(phase),carrier_vector_strength_exploratory=vs))
    tune=pd.DataFrame(tuning);tune['paired_permutation_q']=benjamini_hochberg(tune.paired_permutation_p)
    tune['response_significant_fdr05']=tune.paired_permutation_q<.05
    tune['within_unit_q_exploratory']=tune.groupby('unit_id').paired_permutation_p.transform(lambda p:benjamini_hochberg(p.to_numpy()))
    tune['within_unit_significant_exploratory']=tune.within_unit_q_exploratory<.05
    tune.to_csv(folder/'frequency_tuning.csv',index=False)
    trialdf=pd.DataFrame(trialrows,columns=['unit_id','trial','frequency_hz','repetition','baseline_count','response_count'])
    for uid in qm.index:
        t=tune[tune.unit_id==uid];best=t.loc[t.response_rate_hz.idxmax()]
        trials_u=trialdf[trialdf.unit_id==uid].copy()
        trials_u['difference']=trials_u.response_count-trials_u.baseline_count
        differences=trials_u.pivot(index='repetition',columns='frequency_hz',values='difference').to_numpy()
        sound_p,tuning_p=unit_omnibus_tests(differences,seed=10000+int(uid))
        response.append(dict(unit_id=int(uid),best_observed_frequency_hz=float(best.frequency_hz),
             best_mean_response_hz=float(best.response_rate_hz),best_evoked_response_hz=float(best.evoked_rate_hz),
             legacy_any_frequency_significant=bool(t.response_significant_fdr05.any()),
             sound_response_p=sound_p,frequency_selectivity_p=tuning_p,
             overall_evoked_rate_hz=float(differences.mean()/.2),
             any_within_unit_frequency_exploratory=bool(t.within_unit_significant_exploratory.any()),
             best_frequency_q=float(best.paired_permutation_q),
             level_threshold='not identifiable: single attenuation level',
             characteristic_frequency='not identifiable: no frequency-by-level threshold map'))
    response_df=pd.DataFrame(response)
    corrected=benjamini_hochberg(response_df[['sound_response_p','frequency_selectivity_p']].to_numpy().ravel()).reshape(-1,2)
    response_df['sound_response_q']=corrected[:,0];response_df['frequency_selectivity_q']=corrected[:,1]
    response_df['sound_responsive_fdr05']=response_df.sound_response_q<.05
    response_df['frequency_selective_fdr05']=response_df.frequency_selectivity_q<.05
    response_df.to_csv(folder/'response_summary.csv',index=False)
    pd.DataFrame(trialrows,columns=['unit_id','trial','frequency_hz','repetition','baseline_count','response_count']).to_csv(folder/'trial_spike_counts.csv',index=False)
    pd.DataFrame(psth,columns=['unit_id','time_s','mean_rate_hz','sem_rate_hz']).to_csv(folder/'psth.csv',index=False)
    pd.DataFrame(raster,columns=['unit_id','trial','frequency_hz','relative_time_s']).to_csv(folder/'raster_spikes.csv',index=False)
    pairs=[];ccgs=[];unit_ids=qm.index.to_list()
    for i,u in enumerate(unit_ids):
        a=sorting.get_unit_spike_train(u)
        for v in unit_ids[i+1:]:
            b=sorting.get_unit_spike_train(v);ccg=correlogram(a,b);ccgs.append(ccg)
            both_pass=bool(qm.loc[u,'automated_screen_pass'] and qm.loc[v,'automated_screen_pass'])
            test=True
            p=np.nan;nullmean=np.full(100,np.nan);low=nullmean.copy();high=nullmean.copy()
            if test:
                p,nullmean,low,high=jitter_test(a,b,regions,np.random.default_rng(100000+int(u)*1000+int(v)))
            pairs.append(dict(unit_a=int(u),unit_b=int(v),both_pass_screen=both_pass,candidate_pair_tested=True,jitter_max_stat_p=p,n_surrogates=19999,
              interpretation=('screen-passing candidate pair; manual review required' if both_pass else 'exploratory candidate/MUA pair; not validated neurons'),
              peak_lag_ms=float((np.argmax(ccg)+.5)-50),peak_bin_count=int(ccg.max())))
            np.savez_compressed(folder/f'ccg_{u}_{v}.npz',counts=ccg,null_mean=nullmean,null_low=low,null_high=high)
            if len(pairs)%20==0:print(meta['dataset'],f'jitter pairs {len(pairs)}/{len(unit_ids)*(len(unit_ids)-1)//2}',flush=True)
    pdf=pd.DataFrame(pairs,columns=['unit_a','unit_b','both_pass_screen','candidate_pair_tested','jitter_max_stat_p','n_surrogates','interpretation','peak_lag_ms','peak_bin_count'])
    pdf['jitter_max_stat_q']=benjamini_hochberg(pdf.jitter_max_stat_p.to_numpy())
    pdf['significant_fdr05']=pdf.jitter_max_stat_q<.05
    pdf.to_csv(folder/'pairwise_correlations.csv',index=False)
    annotate_correlations(folder)
    summary=dict(dataset=meta['dataset'],candidate_clusters=len(qm),automated_screen_pass=int(passed.sum()),
          sorted_spikes=int(qm.spike_count.sum()),legacy_frequency_specific_clusters_fdr=int(pd.DataFrame(response).legacy_any_frequency_significant.sum()),
          tested_candidate_pairs=len(pdf),tested_screen_passing_pairs=int(pdf.both_pass_screen.sum()),nominal_candidate_pair_deviations_fdr=int(pdf.significant_fdr05.sum()),
          significant_screen_passing_pairs=int((pdf.significant_fdr05 & pdf.both_pass_screen).sum()),
          sound_responsive_clusters_fdr=int(response_df.sound_responsive_fdr05.sum()),
          frequency_selective_clusters_fdr=int(response_df.frequency_selective_fdr05.sum()),
          within_unit_frequency_clusters_exploratory=int(response_df.any_within_unit_frequency_exploratory.sum()),
          pca_top3_variance_fraction=float(pca.explained_variance_ratio_[:3].sum()),
          source_detection_counts_are_not_sorter_input=True)
    write_json(folder/'analysis_summary.json',summary)
    print(meta['dataset'],'ANALYSIS COMPLETE',summary,flush=True)


def annotate_correlations(folder):
    pairs=pd.read_csv(folder/'pairwise_correlations.csv');z=np.load(folder/'templates.npz')
    ids=z['unit_ids'].tolist();templates=z['mean_uv'].reshape(len(ids),-1).astype(float)
    for i,row in pairs.iterrows():
        a=ids.index(int(row.unit_a));b=ids.index(int(row.unit_b))
        denom=np.linalg.norm(templates[a])*np.linalg.norm(templates[b])
        similarity=float(templates[a]@templates[b]/denom) if denom else np.nan
        ccg=np.load(folder/f'ccg_{int(row.unit_a)}_{int(row.unit_b)}.npz')
        excess=float(np.sum(ccg['counts'][40:60]-ccg['null_mean'][40:60]))
        pairs.loc[i,'template_cosine_similarity']=similarity
        pairs.loc[i,'central_excess_spike_pairs']=excess
        pairs.loc[i,'central_shape']='excess' if excess>0 else 'deficit'
        pairs.loc[i,'mc_tail_exceedances']=int(round(row.jitter_max_stat_p*(int(row.n_surrogates)+1)-1))
        pairs.loc[i,'review_note']=('Similar templates: inspect over-splitting/shared spikes; no synaptic claim' if similarity>=.95 else
             'Inspect sorter dead time, common drive, and cluster quality; no synaptic claim')
    pairs.to_csv(folder/'pairwise_correlations.csv',index=False)


def result_folder(set_number):
    return ANALYSIS_DIR/'results'/f'Set_{set_number}'


# Sriram’s independent per-contact GMM and K-means workflow
# SETTINGS  (edit these)
# ============================================================================
REDO = False           # False = skip a step whose output already exists (saves time on re-runs)

# --- Part 1 parameters ---
BAND = (300, 3000)     # band-pass (Hz)
FILTER_ORDER = 3       # Butterworth order (forward + backward = zero phase)
CHUNK_S = 10.0         # process 10 s at a time (keeps RAM low)
PAD_S = 0.5            # extra data around each chunk to absorb filter transients
K_AMP = 4.5            # amplitude threshold = -K_AMP * sigma, sigma = median|x| / 0.6745
C_NEO = 8.0            # NEO threshold = C_NEO * mean(NEO)
NEO_SMOOTH = 7         # Bartlett window length (samples) used to smooth NEO
TROUGH_WIN_MS = 1.0    # after a crossing, search this long for the trough
NEO_WIN_MS = 0.5       # NEO must cross its threshold within +/- this of the trough
DEAD_MS = 1.0          # one spike per channel per 1 ms
EDGE_S = 0.5           # exclude first / last 0.5 s
GAP_PAD_S = 0.05       # exclude +/- 50 ms around recording gaps

# --- Part 2 parameters ---
NEIGHBOR_UM = 45.0     # sites closer than this are "neighbours": one spike can show up on all of them
MERGE_MS = 0.5         # detections on neighbouring sites within +/-0.5 ms = the SAME spike
WF_PRE_MS = 0.5        # waveform window: 0.5 ms before the trough ...
WF_POST_MS = 1.0       # ... to 1.0 ms after it (46 samples at 30 kHz)


# OPEN EPHYS FILE FORMAT (legacy .continuous / .events)
# ============================================================================
HEADER_BYTES = 1024                     # every file starts with a 1024-byte text header
SAMPLES_PER_RECORD = 1024               # samples per .continuous record
CONTINUOUS_RECORD = np.dtype([          # one .continuous record
    ("timestamp", "<i8"),               # timestamp of first sample in the record
    ("n_samples", "<u2"),               # always 1024
    ("rec_num", "<u2"),                 # recording number
    ("samples", ">i2", SAMPLES_PER_RECORD),   # data, BIG-endian int16
    ("marker", "u1", 10),               # 0 1 2 ... 8 255 (integrity check)
])
RECORD_MARKER = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 255], dtype=np.uint8)
EVENT_RECORD = np.dtype([               # one all_channels.events record
    ("timestamp", "<i8"), ("pos", "<i2"), ("event_type", "u1"), ("processor_id", "u1"),
    ("event_id", "u1"),                 # 1 = rising edge (ON), 0 = falling edge (OFF)
    ("channel", "u1"), ("rec_num", "<u2"),
])
TTL_EVENT_TYPE = 3


# ============================================================================
# HELPERS: finding files
# ============================================================================
def find_one(folder, pattern, required=True):
    """Find a file matching `pattern` anywhere inside `folder` (any sub-folder)."""
    hits = sorted(Path(folder).rglob(pattern))
    if not hits:
        if required:
            raise FileNotFoundError(f"No '{pattern}' found inside {folder}")
        return None
    if len(hits) > 1:
        print(f"  ! several '{pattern}' found, using {hits[0].relative_to(folder)}")
    return hits[0]


def continuous_files(set_dir):
    """Return {channel number: path} for every *_CH<n>.continuous file in the set folder.

    The prefix (100_, 101_, ...) and the sub-folder don't matter. Files of a second recording
    session (e.g. 100_CH1_2.continuous) are NOT included; we warn if any exist.
    """
    files, extra = {}, []
    for p in Path(set_dir).rglob("*.continuous"):
        m = re.fullmatch(r".*_CH(\d+)\.continuous", p.name)
        if m:
            ch = int(m.group(1))
            if ch in files:
                raise RuntimeError(f"Two files for CH{ch}: {files[ch]} and {p}")
            files[ch] = p
        else:
            extra.append(p.name)
    if extra:
        print(f"  ! ignoring {len(extra)} other .continuous files (e.g. {extra[0]}) - "
              "possibly a second recording session")
    return files


def release(path):
    """Delete an old output file before rewriting it.

    On Windows a file that is still memory-mapped (e.g. left open by an earlier crashed run in
    the same Jupyter session) cannot be overwritten - this gives a clear message instead.
    """
    path = Path(path)
    if path.exists():
        try:
            path.unlink()
        except PermissionError:
            raise PermissionError(f"{path.name} is still open from an earlier run. "
                                  "Restart the Jupyter kernel and run again.")


# ============================================================================
# HELPERS: reading files
# ============================================================================
def read_header(path):
    """Parse the text header ('header.key = value;') into a dict."""
    text = Path(path).read_bytes()[:HEADER_BYTES].decode("latin-1")
    header = {}
    for key, value in re.findall(r"header\.(\w+)\s*=\s*(.*?);", text):
        value = value.strip().strip("'")
        try:
            value = float(value)
        except ValueError:
            pass
        header[key] = value
    return header


def alternate_read_continuous(path):
    """Read one .continuous file -> (int16 samples, record timestamps, header)."""
    header = read_header(path)
    raw = np.fromfile(path, dtype=np.uint8, offset=HEADER_BYTES)
    n_rec = raw.size // CONTINUOUS_RECORD.itemsize            # ignore an incomplete final record
    rec = np.frombuffer(raw[: n_rec * CONTINUOUS_RECORD.itemsize].tobytes(), dtype=CONTINUOUS_RECORD)

    if not np.all(rec["marker"] == RECORD_MARKER):
        raise ValueError(f"{Path(path).name}: corrupt record markers")
    if not np.all(rec["n_samples"] == SAMPLES_PER_RECORD):
        raise ValueError(f"{Path(path).name}: unexpected samples per record")

    # Open Ephys often writes an irregular last record when recording stops
    # (Set 25: last timestamp jumps by 1536 instead of 1024). Drop it - only 34 ms.
    jumps = np.flatnonzero(np.diff(rec["timestamp"]) != SAMPLES_PER_RECORD)
    if jumps.size and jumps[-1] == len(rec) - 2:
        rec = rec[:-1]

    samples = rec["samples"].reshape(-1).astype(np.int16)     # big-endian -> native int16
    return samples, rec["timestamp"].astype(np.int64), header


def ts_to_sample(ts, rec_ts):
    """Convert Open Ephys timestamps to row numbers of our data array.

    Uses the record timestamps, so it stays correct even if the recording has gaps.
    Returns -1 for timestamps that fall inside a gap or outside the recording.
    """
    i = np.searchsorted(rec_ts, ts, side="right") - 1          # record containing each timestamp
    off = ts - rec_ts[np.clip(i, 0, None)]                    # position inside that record
    ok = (i >= 0) & (off < SAMPLES_PER_RECORD)
    return np.where(ok, i * SAMPLES_PER_RECORD + off, -1).astype(np.int64)


def alternate_load_channel_map(path):
    """chanMap.mat -> table with one row per probe site (row i of our array = site i)."""
    m = io.loadmat(path)
    return pd.DataFrame({
        "site": np.arange(m["chanMap"].size),                 # 0-based probe-site index
        "file_channel": m["chanMap"].ravel().astype(int),     # CH number of the file for this site
        "x_um": m["xcoords"].ravel().astype(float),
        "y_um": m["ycoords"].ravel().astype(float),
        "shank": m["kcoords"].ravel().astype(int),
        "connected": m["connected"].ravel().astype(bool),     # False = dead / unused contact
    })


def alternate_load_events(path):
    """TTL rising/falling-edge timestamps from all_channels.events."""
    ev = np.fromfile(path, dtype=EVENT_RECORD, offset=HEADER_BYTES)
    ttl = ev[ev["event_type"] == TTL_EVENT_TYPE]
    ttl_ch = int(np.bincount(ttl["channel"]).argmax())         # the TTL line that carries the tones
    ttl = ttl[ttl["channel"] == ttl_ch]
    return (ttl[ttl["event_id"] == 1]["timestamp"].astype(np.int64),   # onsets
            ttl[ttl["event_id"] == 0]["timestamp"].astype(np.int64),   # offsets
            ttl_ch)


def _clean(name):
    """'attn(dB)' -> 'attn_db', 'tone Hz' -> 'tone_hz'."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def _numbers_block(text, begin, end):
    block = text.split(begin, 1)[1].split(end, 1)[0]
    return np.array([list(map(float, ln.split())) for ln in block.strip().splitlines()
                     if ln.strip() and not ln.strip().startswith("%")])


def alternate_load_stimuli(path):
    """Parse stimuli.m -> stimulus table (one row per stimulus) and trial order (one row per trial).

    Column names are read from the file itself, so other stimulus types (not just tones) work too.
    """
    text = Path(path).read_text(encoding="latin-1")
    tags = re.search(r"stimulus_tags_ch1\s*=\s*\{(.*?)\}", text, re.S).group(1)
    cols = [_clean(t) for t in re.findall(r"'([^']*)'", tags)]
    stim = pd.DataFrame(_numbers_block(text, "% BEGIN STIMULUS CH 1", "% END STIMULUS CH 1"), columns=cols)
    stim = stim.rename(columns={"rep": "n_reps", "tone_hz": "freq_hz"})
    stim["stim_num"] = stim["stim_num"].astype(int)

    data = _numbers_block(text, "% BEGIN DATA", "% END DATA")  # stim_num, rep, ch_num, time
    data = data[data[:, 2] == data[0, 2]]                     # each trial is listed once per channel
    order = pd.DataFrame({"stim_num": data[:, 0].astype(int), "rep": data[:, 1].astype(int)})

    params = {}
    for key in ["pre_stimulus_record_time", "post_stimulus_record_time", "nstim",
                "presentation_mode", "analysis_type"]:
        m = re.search(rf"x\.{key}\s*=\s*'?([^;']*)'?;", text)
        if m:
            v = m.group(1).strip()
            try:
                v = float(v)
            except ValueError:
                pass
            params[key] = v
    return stim, order, params


# ============================================================================
# STEP 0: load raw data, reorder to probe order, build the trial table
# ============================================================================
def step0(set_dir):
    set_dir = Path(set_dir)
    print("STEP 0")

    # --- channel map + raw files ---
    channels = alternate_load_channel_map(find_one(set_dir, "chanMap*.mat"))
    files = continuous_files(set_dir)
    missing = sorted(set(channels["file_channel"]) - set(files))
    if missing:
        raise FileNotFoundError(f"No .continuous file for channels {missing}")
    n_sites = len(channels)
    dead = channels.loc[~channels["connected"], "file_channel"].tolist()
    print(f"  {n_sites} sites, data in '{files[channels.file_channel[0]].parent.relative_to(set_dir)}', "
          f"disconnected channels: {dead}")

    # --- first file: length, timestamps, sampling rate, µV per bit ---
    _, rec_ts, header = alternate_read_continuous(files[channels["file_channel"][0]])
    n_samples = rec_ts.size * SAMPLES_PER_RECORD
    fs, bit_volts = float(header["sampleRate"]), float(header["bitVolts"])

    # --- write all channels into one (samples x sites) int16 file, probe order ---
    raw_path = set_dir / "raw_int16.npy"
    release(raw_path)
    raw = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.int16, shape=(n_samples, n_sites))
    try:
        for site, ch in zip(channels["site"], channels["file_channel"]):
            x, ts, _ = alternate_read_continuous(files[ch])
            if not np.array_equal(ts, rec_ts):                # every channel must share the same clock
                raise ValueError(f"CH{ch} timestamps differ from the other channels")
            raw[:, site] = x                                  # column = probe site, not file number
            if site % 16 == 15:
                print(f"  loaded {site + 1}/{n_sites} channels")
        raw.flush()
    finally:
        del raw                                               # close the file (avoids Windows lock)

    gaps = (np.flatnonzero(np.diff(rec_ts) != SAMPLES_PER_RECORD) + 1) * SAMPLES_PER_RECORD
    print(f"  raw_int16.npy: {n_samples / fs:.1f} s at {fs:.0f} Hz, {bit_volts} µV/bit, "
          f"{len(gaps)} gaps inside the recording")

    # --- TTL events -> sample numbers ---
    on_ts, off_ts, ttl_ch = alternate_load_events(find_one(set_dir, "all_channels.events"))
    onsets, offsets = ts_to_sample(on_ts, rec_ts), ts_to_sample(off_ts, rec_ts)
    print(f"  TTL channel {ttl_ch}: {onsets.size} onsets, {offsets.size} offsets")

    # --- stimuli.m -> trial table ---
    stim_path = find_one(set_dir, "stimuli*.m", required=False)
    if stim_path is not None:
        stim, order, stim_params = alternate_load_stimuli(stim_path)
        stim.to_csv(set_dir / "stimuli.csv", index=False)
    else:
        print("  ! no stimuli.m - trial table will have timing only")
        stim, order, stim_params = None, pd.DataFrame({"stim_num": np.full(onsets.size, -1)}), {}

    if onsets.size != len(order):
        print(f"  ! {onsets.size} TTL onsets but {len(order)} trials in stimuli.m - pairing in order, "
              "CHECK THIS")
    n = min(onsets.size, len(order))
    trials = order.iloc[:n].reset_index(drop=True)
    trials.insert(0, "trial", np.arange(n))
    trials["onset_sample"] = onsets[:n]
    trials["offset_sample"] = offsets[:n] if offsets.size >= n else -1
    trials["onset_s"] = trials["onset_sample"] / fs
    trials["offset_s"] = trials["offset_sample"] / fs
    if stim is not None:
        trials = trials.merge(stim.drop(columns=["n_reps"], errors="ignore"), on="stim_num", how="left")
    trials.to_csv(set_dir / "trials.csv", index=False)
    channels.to_csv(set_dir / "channels.csv", index=False)
    print(f"  trials.csv: {n} trials")

    # metadata.json is written LAST: its presence means Step 0 finished
    meta = {"dataset": set_dir.name, "fs_hz": fs, "bit_volts_uV": bit_volts,
            "n_samples": int(n_samples), "duration_s": n_samples / fs, "n_sites": int(n_sites),
            "first_timestamp": int(rec_ts[0]), "gap_samples": gaps.tolist(),
            "disconnected_file_channels": dead, "ttl_channel": ttl_ch, "n_trials": int(n),
            "stim_params": stim_params,
            "array_layout": "raw_int16.npy is (n_samples, n_sites); column i = probe site i in channels.csv"}
    (set_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("  Step 0 done")


# PART 1 helpers: NEO and single-channel detection
# ============================================================================
def neo(x):
    """Nonlinear Energy Operator along time: psi[n] = x[n]^2 - x[n+1]*x[n-1], then smoothed.
    Large only when the signal is both big AND fast-changing (a spike)."""
    psi = np.zeros_like(x)
    psi[1:-1] = x[1:-1] ** 2 - x[2:] * x[:-2]
    win = np.bartlett(NEO_SMOOTH)
    return convolve1d(psi, win / win.sum(), axis=0, mode="nearest")


def detect_channel(v, psi, a_thr, n_thr, fs):
    """1) amplitude crossing below -a_thr  2) align to trough within 1 ms
    3) keep only if NEO > n_thr within +/-0.5 ms  4) 1 ms dead time (deeper trough wins)."""
    trough_win = int(TROUGH_WIN_MS * 1e-3 * fs)
    neo_win = int(NEO_WIN_MS * 1e-3 * fs)
    dead = int(DEAD_MS * 1e-3 * fs)

    below = v < -a_thr
    starts = np.flatnonzero(below[1:] & ~below[:-1]) + 1
    if starts.size == 0:
        return np.array([], dtype=np.int64)
    look = np.clip(starts[:, None] + np.arange(trough_win), 0, v.size - 1)
    troughs = np.unique(look[np.arange(len(starts)), np.argmin(v[look], axis=1)])

    win = np.clip(troughs[:, None] + np.arange(-neo_win, neo_win + 1), 0, v.size - 1)
    troughs = troughs[psi[win].max(axis=1) > n_thr]

    keep = []
    for t in troughs:
        if keep and t - keep[-1] < dead:
            if v[t] < v[keep[-1]]:
                keep[-1] = t
        else:
            keep.append(t)
    return np.asarray(keep, dtype=np.int64)


# PART 1: band-pass + common average reference + amplitude/NEO detection
# ============================================================================
def part1(set_dir):
    set_dir = Path(set_dir)
    print("PART 1")
    meta = json.loads((set_dir / "metadata.json").read_text())
    channels = pd.read_csv(set_dir / "channels.csv")
    fs, bit_volts, n_samples = meta["fs_hz"], meta["bit_volts_uV"], meta["n_samples"]
    good = channels["connected"].to_numpy()
    good_sites = np.flatnonzero(good)

    # --- exclusion mask: edges + gaps (gap positions saved by Step 0) ---
    excluded = np.zeros(n_samples, dtype=bool)
    edge, gp = int(EDGE_S * fs), int(GAP_PAD_S * fs)
    excluded[:edge] = excluded[-edge:] = True
    for g in meta["gap_samples"]:
        excluded[max(0, g - gp): g + gp] = True
    print(f"  {len(meta['gap_samples'])} gaps; excluded {excluded.mean() * 100:.2f}% of samples")

    # --- band-pass + CAR, chunk by chunk -> filt_car_int16.npy ---
    sos = signal.butter(FILTER_ORDER, BAND, btype="bandpass", fs=fs, output="sos")
    filt_path = set_dir / "filt_car_int16.npy"
    release(filt_path)
    raw = np.load(set_dir / "raw_int16.npy", mmap_mode="r")
    filt = np.lib.format.open_memmap(filt_path, mode="w+", dtype=np.int16, shape=raw.shape)
    chunk, pad = int(CHUNK_S * fs), int(PAD_S * fs)
    try:
        for s0 in range(0, n_samples, chunk):
            s1 = min(s0 + chunk, n_samples)
            a, b = max(0, s0 - pad), min(n_samples, s1 + pad)
            x = signal.sosfiltfilt(sos, raw[a:b].astype(np.float32), axis=0)   # zero-phase band-pass
            x = x - x[:, good].mean(axis=1, keepdims=True)                     # common average reference
            x[:, ~good] = 0                                                    # dead sites -> 0
            filt[s0:s1] = np.round(x[s0 - a: s0 - a + (s1 - s0)]).astype(np.int16)
        filt.flush()
    finally:
        del raw, filt
    print("  filt_car_int16.npy saved")

    filt = np.load(filt_path, mmap_mode="r")
    try:
        # --- noise: sigma and NEO mean from 1-s blocks every 10 s ---
        one_s = int(fs)
        blocks = [s for s in range(edge, n_samples - edge - one_s, 10 * one_s)
                  if not excluded[s: s + one_s].any()]
        sample = np.concatenate([filt[s: s + one_s].astype(np.float32) * bit_volts for s in blocks])
        sigma = np.median(np.abs(sample), axis=0) / 0.6745
        amp_thr = K_AMP * sigma
        neo_thr = C_NEO * np.mean(neo(sample), axis=0)
        print(f"  sigma median {np.median(sigma[good]):.1f} µV "
              f"(range {sigma[good].min():.1f}-{sigma[good].max():.1f})")

        # --- detection, chunk by chunk ---
        margin = int((TROUGH_WIN_MS + NEO_WIN_MS + DEAD_MS) * 1e-3 * fs)
        rows = []
        for s0 in range(0, n_samples, chunk):
            s1 = min(s0 + chunk, n_samples)
            a, b = max(0, s0 - margin), min(n_samples, s1 + margin)
            x = filt[a:b].astype(np.float32) * bit_volts
            psi = neo(x)
            for site in good_sites:
                t = detect_channel(x[:, site], psi[:, site], amp_thr[site], neo_thr[site], fs) + a
                t = t[(t >= s0) & (t < s1)]                   # each spike in exactly one chunk
                t = t[~excluded[t]]                           # drop edges / gaps
                if t.size:
                    rows.append(pd.DataFrame({
                        "sample": t, "time_s": t / fs, "site": site,
                        "file_channel": channels.loc[site, "file_channel"],
                        "amp_uV": x[t - a, site], "snr": -x[t - a, site] / sigma[site],
                        "neo": psi[t - a, site]}))
    finally:
        del filt

    spikes = pd.concat(rows).sort_values(["sample", "site"]).reset_index(drop=True)
    pd.DataFrame({"site": channels["site"], "file_channel": channels["file_channel"],
                  "sigma_uV": sigma, "amp_thr_uV": -amp_thr, "neo_thr": neo_thr,
                  "n_spikes": np.bincount(spikes["site"], minlength=len(channels))}
                 ).to_csv(set_dir / "thresholds_part1.csv", index=False)
    spikes.to_csv(set_dir / "spikes_part1.csv", index=False)  # written last = Part 1 finished
    print(f"  {len(spikes)} events on {spikes.site.nunique()} sites "
          f"({len(spikes) / (n_samples / fs):.0f} events/s across the probe)")


# ============================================================================


# ============================================================================
# PART 2 helpers: neighbours, merging, waveform features
# ============================================================================
def neighbour_table(channels, radius):
    """Which sites are close enough to see the same neuron?

    Returns
    -------
    is_nb    : (64, 64) bool, is_nb[i, j] = True if sites i and j are within `radius` µm
               (dead sites are nobody's neighbour)
    nb_table : (64, n_max) int, for each site the list of its neighbours sorted by distance,
               padded with -1. Column 0 is always the site itself.
    """
    xy = channels[["x_um", "y_um"]].to_numpy()
    good = channels["connected"].to_numpy()
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)   # site-to-site distance (µm)
    is_nb = (d <= radius) & good[:, None] & good[None, :]
    nb_table = np.full((len(channels), is_nb.sum(1).max()), -1, dtype=int)
    for s in range(len(channels)):
        nb = np.flatnonzero(is_nb[s])
        nb_table[s, :nb.size] = nb[np.argsort(d[s, nb])]           # closest first
    return is_nb, nb_table


def merge_detections(spikes, is_nb, win):
    """Turn per-channel detections into one event per spike.

    The probe contacts are 20 µm apart, so one action potential crosses threshold on
    several neighbouring sites at almost the same time. Rule: a detection is kept only if
    it is the DEEPEST trough among all detections on neighbouring sites within +/-win samples.
    That deepest site is the event's "peak site" (the contact closest to the neuron).

    Done without a Python loop over spikes: after sorting by time we compare each detection
    with the one k places later, for k = 1, 2, ... until no pairs are within the window.
    """
    order = np.argsort(spikes["sample"].to_numpy(), kind="stable")
    t = spikes["sample"].to_numpy()[order]
    s = spikes["site"].to_numpy()[order]
    amp = spikes["amp_uV"].to_numpy()[order]                      # negative trough values
    keep = np.ones(t.size, dtype=bool)

    k = 1
    while True:
        i = np.arange(t.size - k)
        j = i + k
        close = (t[j] - t[i]) <= win                              # within +/-0.5 ms
        if not close.any():                                       # sorted -> no closer pairs further on
            break
        i, j = i[close], j[close]
        nb = is_nb[s[i], s[j]]                                    # ... AND on neighbouring sites
        i, j = i[nb], j[nb]
        j_deeper = amp[j] < amp[i]
        keep[i[j_deeper]] = False                                 # shallower copy is dropped
        keep[j[~j_deeper]] = False
        k += 1
    return spikes.iloc[order[keep]].reset_index(drop=True)


def waveform_features(w, peak_sites, nb_table, xy, sigma, pre, fs):
    """Per-event features from the neighbourhood waveforms.

    w : (n_events, T, n_nb) µV, column 0 = peak site, others = neighbours (NaN = no site)
    """
    nbs = nb_table[peak_sites]                                    # neighbour site ids per event
    valid = nbs >= 0
    wz = np.nan_to_num(w)
    trough = wz[:, pre - 9: pre + 10, :].min(axis=1)              # deepest point within +/-0.3 ms, per channel

    # Footprint = how many channels see this spike above their own Part 1 threshold
    n_channels = ((trough < -K_AMP * sigma[np.clip(nbs, 0, None)]) & valid).sum(1)

    # Amplitude-weighted (centre-of-mass) position: channels with a deeper trough pull the
    # estimate towards them. Gives sub-contact resolution for where the neuron sits.
    wgt = np.where(valid, np.clip(-trough, 0, None), 0.0)
    sx, sy = xy[np.clip(nbs, 0, None), 0], xy[np.clip(nbs, 0, None), 1]
    x_com = (wgt * sx).sum(1) / wgt.sum(1)
    y_com = (wgt * sy).sum(1) / wgt.sum(1)

    # Shape on the peak channel: peak-to-peak amplitude and trough-to-peak width
    pk = wz[:, :, 0]
    after = pk[:, pre:]                                           # from trough onwards
    return pd.DataFrame({
        "peak_x_um": xy[peak_sites, 0], "peak_y_um": xy[peak_sites, 1],
        "ptp_uV": after.max(1) - pk[:, pre],
        "width_ms": after.argmax(1) / fs * 1e3,                   # trough -> following peak
        "n_channels": n_channels,
        "x_com_um": x_com, "y_com_um": y_com,
    })


# ============================================================================
# PART 2: merge duplicates, extract waveforms, spatial footprint & location
# ============================================================================
def part2(set_dir):
    set_dir = Path(set_dir)
    print("PART 2")
    meta = json.loads((set_dir / "metadata.json").read_text())
    fs, bv = meta["fs_hz"], meta["bit_volts_uV"]
    channels = pd.read_csv(set_dir / "channels.csv")
    xy = channels[["x_um", "y_um"]].to_numpy()
    sigma = pd.read_csv(set_dir / "thresholds_part1.csv")["sigma_uV"].to_numpy()
    spikes = pd.read_csv(set_dir / "spikes_part1.csv")

    # --- 1. neighbours + merge duplicate detections -> one row per spike ---
    is_nb, nb_table = neighbour_table(channels, NEIGHBOR_UM)
    np.save(set_dir / "neighbours_part2.npy", nb_table)
    events = merge_detections(spikes, is_nb, int(MERGE_MS * 1e-3 * fs))
    events = events.rename(columns={"site": "peak_site"}).drop(columns=["neo"])
    print(f"  neighbours within {NEIGHBOR_UM:g} µm: {is_nb.sum(1)[channels.connected].min()}-"
          f"{is_nb.sum(1).max()} per site (incl. itself)")
    print(f"  {len(spikes)} detections -> {len(events)} events "
          f"({len(spikes) / len(events):.2f} detections per spike)")

    # --- 2. waveforms on the peak site + its neighbours -> waveforms_part2.npy ---
    pre, post = int(WF_PRE_MS * 1e-3 * fs), int(WF_POST_MS * 1e-3 * fs)
    lag = np.arange(-pre, post + 1)
    t_all = events["sample"].to_numpy()
    peak_all = events["peak_site"].to_numpy()
    n_ev, n_t, n_nb = len(events), lag.size, nb_table.shape[1]

    wf_path = set_dir / "waveforms_part2.npy"
    release(wf_path)
    filt = np.load(set_dir / "filt_car_int16.npy", mmap_mode="r")
    wf = np.lib.format.open_memmap(wf_path, mode="w+", dtype=np.float32, shape=(n_ev, n_t, n_nb))
    feats = []
    chunk = int(CHUNK_S * fs)
    try:
        for s0 in range(0, meta["n_samples"], chunk):            # 10 s of events at a time
            sel = np.flatnonzero((t_all >= s0) & (t_all < s0 + chunk))
            if sel.size == 0:
                continue
            a = t_all[sel].min() - pre
            b = t_all[sel].max() + post + 1
            block = filt[a:b].astype(np.float32) * bv             # (time, 64) µV
            rows = (t_all[sel] - a)[:, None] + lag                # (n, T) sample index of each point
            nbs = nb_table[peak_all[sel]]                         # (n, n_nb) channels of each event
            w = block[rows[:, :, None], np.clip(nbs, 0, None)[:, None, :]]   # (n, T, n_nb)
            w = np.where((nbs < 0)[:, None, :], np.nan, w)        # padded slots -> NaN
            wf[sel] = w
            feats.append(waveform_features(w, peak_all[sel], nb_table, xy, sigma, pre, fs).set_index(sel))
        wf.flush()
    finally:
        del filt, wf                                              # release files (Windows)

    # --- 3. save the event table (written last = Part 2 finished) ---
    events = pd.concat([events, pd.concat(feats).sort_index()], axis=1)
    events.insert(0, "event", np.arange(n_ev))
    events.to_csv(set_dir / "events_part2.csv", index=False)
    print(f"  waveforms_part2.npy: {n_ev} events x {n_t} samples x {n_nb} channels "
          f"(column 0 = peak site; channel ids in neighbours_part2.npy[peak_site])")
    print(f"  median footprint {events.n_channels.median():.0f} channels, "
          f"median width {events.width_ms.median():.2f} ms")


# --- Part 3 parameters ---
N_PC = 3               # principal components kept per channel
N_CH_PCA = 4           # channels used for features: peak channel + its 3 nearest neighbours
PCA_FIT_MAX = 50000    # fit PCA on at most this many random spikes (all spikes are then projected)


def part3_pca(set_dir):
    """PCA on spike waveforms (from Part 2) -> a few numbers per spike that describe its shape.

    Each spike is a 46-sample waveform = a point in 46-D space. PCA finds the few directions
    (principal components) along which spikes differ most. Projecting each spike onto the
    first N_PC components gives its "scores": a compact description of its shape that
    clustering can use.

    - PCA basis is computed from the PEAK-channel waveforms (column 0 of waveforms_part2.npy),
      so the components are shared by all spikes and all sites.
    - The same basis is then applied to the 3 nearest neighbour channels too, so each spike
      also gets shape features from its surroundings (multichannel features).
    """
    set_dir = Path(set_dir)
    print("PART 3 - PCA")
    events = pd.read_csv(set_dir / "events_part2.csv")

    wf = np.load(set_dir / "waveforms_part2.npy", mmap_mode="r")
    try:
        W = np.array(wf[:, :, :N_CH_PCA], dtype=np.float32)      # (n_spikes, 46 samples, N_CH) µV
    finally:
        del wf                                                    # release the file (Windows)
    missing = np.isnan(W).all(axis=1)                             # (n, N_CH): channel doesn't exist
    W = np.nan_to_num(W)
    X = W[:, :, 0]                                                # peak-channel waveforms (n, 46)

    # --- fit PCA (via SVD) on a random subset ---
    rng = np.random.default_rng(0)
    fit = rng.choice(len(X), min(len(X), PCA_FIT_MAX), replace=False)
    mu = X[fit].mean(axis=0)                                      # mean waveform
    _, S, Vt = np.linalg.svd(X[fit] - mu, full_matrices=False)    # rows of Vt = principal components
    evr = S ** 2 / np.sum(S ** 2)                                 # fraction of variance per component
    comps = Vt[:N_PC].copy()
    # SVD signs are arbitrary; fix them so results are identical every run
    comps *= np.sign(comps[np.arange(N_PC), np.abs(comps).argmax(axis=1)])[:, None]

    # --- project ALL spikes ---
    scores = (X - mu) @ comps.T                                   # (n, N_PC) peak channel
    multi = np.einsum("ntc,kt->nck", W - mu[None, :, None], comps)    # (n, N_CH, N_PC) all channels
    multi[missing] = 0                                            # no channel -> no information

    np.savez(set_dir / "pca_part3.npz", components=comps, mean=mu,
             explained_variance_ratio=evr, scores=scores, scores_multi=multi)

    # --- feature table for clustering: position + amplitude + shape ---
    feats = events[["event", "sample", "time_s", "peak_site", "amp_uV", "ptp_uV",
                    "width_ms", "x_com_um", "y_com_um"]].copy()
    for k in range(N_PC):
        feats[f"pc{k + 1}"] = scores[:, k]
    for c in range(1, N_CH_PCA):
        for k in range(N_PC):
            feats[f"nb{c}_pc{k + 1}"] = multi[:, c, k]            # neighbour c (1 = closest)
    feats.to_csv(set_dir / "features_part3.csv", index=False)
    print(f"  PCA fitted on {len(fit)} spikes; PC1-{N_PC} explain {evr[:N_PC].sum() * 100:.1f}% of "
          f"variance ({', '.join(f'{v * 100:.1f}%' for v in evr[:N_PC])})")
    print(f"  features_part3.csv: {len(feats)} spikes x {feats.shape[1]} columns")


# --- Part 3 clustering parameters ---
CLUSTER_FEATURES = ["pc1", "pc2", "pc3",                 # shape on the peak contact
                    "nb1_pc1", "nb1_pc2", "nb2_pc1",     # shape on the nearest neighbours
                    "nb2_pc2", "nb3_pc1", "nb3_pc2",
                    "x_com_um", "y_com_um"]              # estimated position (Part 2)
MAX_K = 6               # try 1..MAX_K clusters per contact, pick the best by BIC
GMM_FIT_MAX = 3000      # fit each GMM on at most this many spikes (then label all of them)
MIN_UNIT_SPIKES = 30    # clusters smaller than this are labelled noise (-1)
MERGE_SIM = 0.95        # merge two clusters if their templates are this similar (cosine) ...
MERGE_DIST_UM = 20      # ... AND their locations are this close ...
MERGE_AMP_RATIO = 0.8   # ... AND their amplitudes are within 20% of each other
TEMPLATE_N = 300        # spikes averaged to build each unit's template
ISI_VIOL_MS = 1.5       # inter-spike interval below this = refractory violation
SU_MAX_ISI_PCT = 1.0    # single unit: < 1% refractory violations ...
SU_MIN_PTP = 50         # ... and peak-to-peak amplitude >= 50 µV


# ============================================================================
# PART 3b: clustering (Gaussian mixture per contact + merging across contacts)
# ============================================================================
def _templates(filt, samples, labels, n_units, lag, bv, rng):
    """Mean waveform of each unit on ALL channels -> (n_units, T, 64) µV."""
    out = np.zeros((n_units, lag.size, filt.shape[1]), dtype=np.float32)
    for u in range(n_units):
        s = samples[labels == u]
        pick = np.sort(rng.choice(s, min(s.size, TEMPLATE_N), replace=False))
        out[u] = (filt[pick[:, None] + lag].astype(np.float32) * bv).mean(axis=0)
    return out


def _merge_similar(templates, loc, peak, is_nb):
    """Return a new unit number for each cluster after merging duplicates.

    A neuron sitting between two contacts has some spikes peaking on one contact and some on
    the other, so it gets split into two clusters (one per contact). Two clusters are joined if
    their templates have almost the same shape (cosine similarity on all channels), they sit at
    almost the same location, they have similar amplitude, and their peak contacts are neighbours.
    """
    n = len(templates)
    flat = templates.reshape(n, -1)
    flat = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    sim = flat @ flat.T                                           # shape similarity (1 = identical)
    dist = np.linalg.norm(loc[:, None, :] - loc[None, :, :], axis=2)
    ptp = (templates.max(axis=1) - templates.min(axis=1)).max(axis=1)
    ratio = np.minimum.outer(ptp, ptp) / np.maximum.outer(ptp, ptp)
    cand = ((sim > MERGE_SIM) & (dist < MERGE_DIST_UM) & (ratio > MERGE_AMP_RATIO)
            & is_nb[peak[:, None], peak[None, :]])
    np.fill_diagonal(cand, False)

    parent = np.arange(n)                                         # union-find
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(cand))):
        parent[root(j)] = root(i)
    _, new = np.unique([root(i) for i in range(n)], return_inverse=True)
    return new


SIL_MIN = 0.25          # K-means: split a contact only if the best silhouette score exceeds this


def part3_cluster(set_dir, method="gmm"):
    """Cluster spikes into units.  method = "gmm" or "kmeans".

    1) For each contact: z-score the features of the spikes that peak there, then
         gmm    : fit Gaussian mixtures with k = 1..MAX_K, keep the lowest BIC
         kmeans : fit K-means with k = 2..MAX_K, keep the highest silhouette score;
                  if no k beats SIL_MIN, the contact stays as one cluster (k = 1)
    2) Build a template per cluster and merge clusters that are the same neuron.
    3) Quality metrics; label each unit single unit (SU) or multi-unit (MU).
    Output files end in _gmm or _kmeans so both results can be kept side by side.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    set_dir = Path(set_dir)
    print(f"PART 3 - clustering ({method})")
    meta = json.loads((set_dir / "metadata.json").read_text())
    fs, bv, n_samples = meta["fs_hz"], meta["bit_volts_uV"], meta["n_samples"]
    channels = pd.read_csv(set_dir / "channels.csv")
    good = channels["connected"].to_numpy()
    xy = channels[["x_um", "y_um"]].to_numpy()
    feats = pd.read_csv(set_dir / "features_part3.csv")
    is_nb, _ = neighbour_table(channels, NEIGHBOR_UM)
    cols = [c for c in CLUSTER_FEATURES if c in feats.columns]
    rng = np.random.default_rng(0)

    # --- 1. cluster each contact separately ---
    label = np.full(len(feats), -1, dtype=int)                    # -1 = noise / unassigned
    sel_rows, n_clusters = [], 0
    for site, idx in feats.groupby("peak_site").indices.items():
        if idx.size < MIN_UNIT_SPIKES:
            continue
        X = StandardScaler().fit_transform(feats.iloc[idx][cols].to_numpy())  # equal weight per feature
        fit = rng.choice(idx.size, min(idx.size, GMM_FIT_MAX), replace=False)
        rows = []

        if method == "gmm":
            best, model = np.inf, None
            for k in range(1, MAX_K + 1):
                if k * MIN_UNIT_SPIKES > fit.size:
                    break
                m = GaussianMixture(k, covariance_type="full", n_init=2, random_state=0).fit(X[fit])
                score = m.bic(X[fit])                             # lower = better
                rows.append({"site": site, "k": k, "score": score})
                if score < best:
                    best, model, k_best = score, m, k
        else:
            model, k_best = KMeans(1, n_init=1, random_state=0).fit(X[fit]), 1
            best = SIL_MIN                                        # a split must beat this
            for k in range(2, MAX_K + 1):
                if k * MIN_UNIT_SPIKES > fit.size:
                    break
                m = KMeans(k, n_init=10, random_state=0).fit(X[fit])
                score = silhouette_score(X[fit], m.labels_, sample_size=min(2000, fit.size),
                                         random_state=0)          # higher = better (max 1)
                rows.append({"site": site, "k": k, "score": score})
                if score > best:
                    best, model, k_best = score, m, k
            if k_best == 1:
                rows.append({"site": site, "k": 1, "score": np.nan})

        for r in rows:
            r["chosen"] = r["k"] == k_best
        sel_rows += rows

        lab = model.predict(X)                                    # label every spike on this contact
        for c in np.unique(lab):
            members = idx[lab == c]
            if members.size >= MIN_UNIT_SPIKES:
                label[members] = n_clusters
                n_clusters += 1
    pd.DataFrame(sel_rows).to_csv(set_dir / f"modelsel_part3_{method}.csv", index=False)
    print(f"  {n_clusters} clusters on {feats.peak_site.nunique()} contacts")

    # --- 2. templates + merge clusters that are the same neuron ---
    pre, post = int(WF_PRE_MS * 1e-3 * fs), int(WF_POST_MS * 1e-3 * fs)
    lag = np.arange(-pre, post + 1)
    samples = feats["sample"].to_numpy()
    filt = np.load(set_dir / "filt_car_int16.npy", mmap_mode="r")
    try:
        tpl = _templates(filt, samples, label, n_clusters, lag, bv, rng)
        tpl[:, :, ~good] = 0
        loc = np.array([feats.loc[label == u, ["x_com_um", "y_com_um"]].mean().to_numpy()
                        for u in range(n_clusters)])
        peak = (tpl.max(axis=1) - tpl.min(axis=1)).argmax(axis=1)
        new = _merge_similar(tpl, loc, peak, is_nb)
        label = np.where(label >= 0, new[np.clip(label, 0, None)], -1)
        n_units = int(new.max()) + 1
        print(f"  merged into {n_units} units")
        templates = _templates(filt, samples, label, n_units, lag, bv, rng)
        templates[:, :, ~good] = 0
    finally:
        del filt

    # --- 3. per-unit metrics ---
    sigma = pd.read_csv(set_dir / "thresholds_part1.csv")["sigma_uV"].to_numpy()
    rows = []
    for u in range(n_units):
        t = np.sort(samples[label == u])
        ptp = templates[u].max(axis=0) - templates[u].min(axis=0)
        pk = int(np.argmax(ptp))
        w = np.where(ptp >= 0.3 * ptp[pk], ptp, 0)
        isi = np.diff(t) / fs * 1e3
        viol = (isi < ISI_VIOL_MS).mean() * 100 if isi.size else 0.0
        rows.append({
            "unit": u, "n_spikes": t.size, "rate_hz": t.size / (n_samples / fs),
            "peak_site": pk, "file_channel": channels.loc[pk, "file_channel"],
            "peak_x_um": xy[pk, 0], "peak_y_um": xy[pk, 1],
            "x_com_um": (w * xy[:, 0]).sum() / w.sum(), "y_com_um": (w * xy[:, 1]).sum() / w.sum(),
            "amp_uV": templates[u][pre, pk], "ptp_uV": ptp[pk],
            "snr": -templates[u][pre, pk] / sigma[pk],
            "width_ms": np.argmax(templates[u][pre:, pk]) / fs * 1e3,
            "n_channels": int((ptp > 0.3 * ptp[pk]).sum()),
            "isi_viol_pct": viol,
            "type": "SU" if (viol < SU_MAX_ISI_PCT and ptp[pk] >= SU_MIN_PTP) else "MU",
        })
    units = pd.DataFrame(rows)

    # --- 4. save (suffix = method) ---
    out = feats[["event", "sample", "time_s", "peak_site"]].copy()
    out["unit"] = label
    out.to_csv(set_dir / f"clusters_part3_{method}.csv", index=False)
    np.savez(set_dir / f"templates_part3_{method}.npz", templates=templates)
    units.to_csv(set_dir / f"units_part3_{method}.csv", index=False)   # written last = finished
    print(f"  {(units.type == 'SU').sum()} single units, {(units.type == 'MU').sum()} multi-units, "
          f"{(label < 0).mean() * 100:.1f}% of spikes left as noise")


def compare_clusterings(set_dir):
    """Side-by-side summary of GMM vs K-means, plus how much their spike labels agree."""
    from sklearn.metrics import adjusted_rand_score
    set_dir = Path(set_dir)
    summary = []
    for method in ["gmm", "kmeans"]:
        u = pd.read_csv(set_dir / f"units_part3_{method}.csv")
        c = pd.read_csv(set_dir / f"clusters_part3_{method}.csv")
        summary.append({"method": method, "units": len(u), "single units": (u.type == "SU").sum(),
                        "multi-units": (u.type == "MU").sum(),
                        "noise spikes (%)": round((c.unit < 0).mean() * 100, 1),
                        "median ISI viol (%)": round(u.isi_viol_pct.median(), 2)})
    print(pd.DataFrame(summary).to_string(index=False))

    g = pd.read_csv(set_dir / "clusters_part3_gmm.csv")["unit"]
    k = pd.read_csv(set_dir / "clusters_part3_kmeans.csv")["unit"]
    both = (g >= 0) & (k >= 0)
    # Adjusted Rand index: 1 = identical grouping of spikes, 0 = no better than chance
    print(f"Agreement (adjusted Rand index) on spikes assigned by both: "
          f"{adjusted_rand_score(g[both], k[both]):.3f}")

def run_alternate_sorting(workspace, sets):
    for set_name in sets:
        source = ROOT / 'Group 13' / set_name
        for path in source.rglob('*'):
            if path.is_file() and path.suffix in {'.continuous', '.events', '.mat', '.m'}:
                destination = workspace / set_name / path.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    destination.symlink_to(path)

    for set_name in sets:
        set_dir = workspace / set_name
        print(f'\n========== {set_name} ==========', flush=True)
        steps = [
            ('step0', step0),
            ('part1', part1),
            ('part2', part2),
            ('part3_pca', part3_pca),
            ('gmm', partial(part3_cluster, method='gmm')),
            ('kmeans', partial(part3_cluster, method='kmeans')),
            ('compare', compare_clusterings),
        ]
        for name, step in steps:
            print(f'--- {name}', flush=True)
            step(set_dir)
        output = ALTERNATE_OUTPUT / set_name.replace(' ', '_')
        output.mkdir(parents=True, exist_ok=True)
        for path in set_dir.iterdir():
            if path.is_file() and not path.is_symlink() and path.suffix in {'.csv', '.json'} and path.stat().st_size < 50e6:
                shutil.copy2(path, output / path.name)
    print('\ndone; small outputs copied to', ALTERNATE_OUTPUT)


def rescore_alternate_units(sets):
    """Apply the computable quality criteria and match spikes within ±0.5 ms."""
    TOL = FS // 2000  # 0.5 ms match tolerance
    rows, pair_rows = [], []
    for set_name in sets:
        s = set_name.replace(' ', '_')
        sd = ALTERNATE_OUTPUT / s
        ev = pd.read_csv(sd / 'events_part2.csv')
        dur = ev['sample'].max() / FS
        ms = pd.read_csv(ROOT / 'Corrected_Analysis/results' / s / 'sorted_spikes.csv')
        um = pd.read_csv(ROOT / 'Corrected_Analysis/results' / s / 'unit_metrics.csv').set_index('unit_id')
        ms = ms.sort_values('elapsed_frame')
        ms_t, ms_u = ms.elapsed_frame.to_numpy(), ms.unit_id.to_numpy()
        passing_trains = {uid: g.elapsed_frame.to_numpy() for uid, g in ms.groupby('unit_id')
                          if um.loc[uid, 'automated_screen_pass']}
        for method in ['gmm', 'kmeans']:
            units = pd.read_csv(sd / f'units_part3_{method}.csv').set_index('unit')
            cl = pd.read_csv(sd / f'clusters_part3_{method}.csv').merge(ev[['event', 'amp_uV', 'snr']], on='event')
            best_pairs = {}
            for uid, g in cl[cl.unit >= 0].groupby('unit'):
                t = np.sort(g['sample'].to_numpy())
                for ms_uid, reference in passing_trains.items():
                    matched = count_spike_matches(reference, t, TOL)
                    if ms_uid not in best_pairs or matched > best_pairs[ms_uid]['matched_spikes']:
                        best_pairs[ms_uid] = dict(
                            dataset=s, method=method, ms5_unit=ms_uid, alternative_unit=uid,
                            alternative_label=units.loc[uid, 'type'], matched_spikes=matched,
                            ms5_spikes=len(reference), alternative_spikes=len(t),
                            fraction_ms5_matched=matched / len(reference),
                            fraction_alternative_matched=matched / len(t))
                isi = np.diff(t) / FS * 1000
                bins = np.minimum((t / FS / dur * 10).astype(int), 9)
                med_amp = g.groupby(np.minimum((g['sample'] / FS / dur * 10).astype(int), 9)).amp_uV.median().abs()
                drift = (med_amp.max() - med_amp.min()) / max(np.abs(g.amp_uV).median(), 1e-9)
                crit = dict(n_ge_200=len(t) >= 200,
                            isi_lt_1pct=(isi < 1.5).mean() < 0.01 if len(isi) else False,
                            presence_ge_8of10=len(np.unique(bins)) >= 8,
                            drift_le_50pct=drift <= 0.5,
                            median_snr_ge_4=g.snr.abs().median() >= 4)
                # spike matching to MountainSort5 clusters
                i = np.clip(np.searchsorted(ms_t, t), 1, len(ms_t) - 1)
                near = np.where(np.abs(ms_t[i - 1] - t) <= np.abs(ms_t[i] - t), i - 1, i)
                hit = np.abs(ms_t[near] - t) <= TOL
                if hit.any():
                    best, cnt = pd.Series(ms_u[near[hit]]).value_counts().index[0], pd.Series(ms_u[near[hit]]).value_counts().iloc[0]
                else:
                    best, cnt = None, 0
                rows.append(dict(dataset=s, method=method, sriram_unit=uid, sriram_type=units.loc[uid, 'type'],
                                 n_spikes=len(t), file_channel=units.loc[uid, 'file_channel'], ptp_uV=round(units.loc[uid, 'ptp_uV'], 1),
                                 isi_viol_pct=round((isi < 1.5).mean() * 100, 3) if len(isi) else np.nan,
                                 amp_drift_fraction=round(drift, 3), **crit,
                                 passes_computable_criteria=all(crit.values()),
                                 frac_spikes_matched_any_ms5=round(hit.mean(), 3),
                                 best_ms5_cluster=best, frac_spikes_in_best_ms5=round(cnt / len(t), 3),
                                 best_ms5_cluster_passes_full_screen=bool(um.loc[best, 'automated_screen_pass']) if best is not None else False))
            pair_rows.extend(best_pairs.values())

    df = pd.DataFrame(rows)
    out = ALTERNATE_OUTPUT.parent / 'sriram_rescored_units.csv'
    df.to_csv(out, index=False)
    pd.DataFrame(pair_rows).to_csv(out.with_name('sriram_passing_unit_matches.csv'), index=False)
    assert len(df) > 0 and df.frac_spikes_in_best_ms5.between(0, 1).all()
    summ = df.groupby(['dataset', 'method']).apply(lambda g: pd.Series(dict(
        units=len(g), sriram_SU=(g.sriram_type == 'SU').sum(),
        SU_pass_computable=((g.sriram_type == 'SU') & g.passes_computable_criteria).sum(),
        SU_best_match_is_ms5_passing=((g.sriram_type == 'SU') & g.best_ms5_cluster_passes_full_screen & (g.frac_spikes_in_best_ms5 >= .5)).sum(),
        SU_median_frac_matched=g.loc[g.sriram_type == 'SU', 'frac_spikes_matched_any_ms5'].median())), include_groups=False)
    print(summ.to_string())
    print('\nSriram SU units whose spikes are mostly (>=50%) in a screen-passing MountainSort5 cluster:')
    print(df[(df.sriram_type == 'SU') & df.best_ms5_cluster_passes_full_screen & (df.frac_spikes_in_best_ms5 >= .5)]
          [['dataset', 'method', 'sriram_unit', 'n_spikes', 'best_ms5_cluster', 'frac_spikes_in_best_ms5', 'passes_computable_criteria']].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', choices=['25', '26', 'all'], default='all')
    parser.add_argument('--stage', choices=['preprocess','sort','analyze','quality','all'], default='all',
                        help='Stage of the primary MountainSort5 workflow')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--alternate', action='store_true', help='Run Sriram’s per-contact GMM and K-means sorting')
    mode.add_argument('--rescore', action='store_true', help='Compare saved alternate assignments with MountainSort5')
    parser.add_argument('--workspace', type=Path, help='Scratch directory for --alternate')
    args = parser.parse_args()
    set_numbers = ['25', '26'] if args.set == 'all' else [args.set]
    set_names = [f'Set {number}' for number in set_numbers]

    if args.alternate:
        run_alternate_sorting(args.workspace or (Path(gettempdir()) / 'sriram_ws'), set_names)
        return
    if args.rescore:
        if args.set != 'all':
            parser.error('--rescore compares both sets and writes combined tables')
        rescore_alternate_units(set_names)
        return
    if args.workspace:
        parser.error('--workspace requires --alternate')

    for s in set_numbers:
        folder = result_folder(s)
        if args.stage in ['preprocess', 'all']:
            preprocess(f'Set {s}', folder)
        if args.stage in ['sort', 'all']:
            sort_recording(folder)
        if args.stage in ['analyze', 'all']:
            analyze(folder)
        if args.stage == 'quality':
            analyze(folder, quality_only=True)
    versions = {x: importlib.metadata.version(x) for x in
                ['numpy', 'scipy', 'pandas', 'scikit-learn', 'mountainsort5', 'spikeinterface', 'numba']}
    write_json(ANALYSIS_DIR / 'software_versions.json', versions)


if __name__ == '__main__':
    main()
