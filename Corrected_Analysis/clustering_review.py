"""Explicit local feature comparisons and independent sorter sensitivity benchmarks.

Results are experimental, saved separately from October 15 outputs. Agreement is
not accuracy. See clustering_revision_2026-10-22/REVIEW.md for source-backed limits.
"""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import rand_score, adjusted_rand_score
from run_analysis import ANALYSIS_DIR, FS, load_recording, valid_at, write_json

OUT=ANALYSIS_DIR/'clustering_revision_2026-10-22'
VARIANTS=('baseline','local_pca10','local_pca10_sensitive','sensitive','local_pca10_partial')


def sorter_parameters(variant,duration=None):
    import mountainsort5 as ms5
    if variant not in VARIANTS:raise ValueError('Unknown sorter configuration')
    kw=dict(phase1_detect_channel_radius=85,detect_channel_radius=50,
        phase1_detect_threshold=5.5,detect_threshold=5.5,
        phase1_detect_time_radius_msec=1.,detect_time_radius_msec=.5,
        snippet_T1=30,snippet_T2=60,snippet_mask_radius=85,
        training_duration_sec=120 if duration is None else duration*.36,
        training_recording_sampling_mode='uniform',classification_chunk_sec=10)
    if variant.startswith('local_pca10'):kw.update(classifier_npca=10)
    if variant in ('local_pca10','local_pca10_sensitive'):kw.update(training_duration_sec=None)
    if variant.endswith('sensitive'):kw.update(phase1_detect_threshold=4.5,detect_threshold=4.5)
    return ms5.Scheme2SortingParameters(**kw)


def compare_labels(event_ids_a,event_ids_b,labels_a,labels_b):
    a=np.asarray(event_ids_a);b=np.asarray(event_ids_b)
    if a.ndim!=1 or not np.array_equal(a,b) or len(np.unique(a))!=len(a):
        raise ValueError('Clustering scores require identical, ordered, unique event IDs')
    if len(a)!=len(labels_a) or len(a)!=len(labels_b) or len(a)<2:
        raise ValueError('At least two matching event labels required')
    return dict(n_events=len(a),rand=float(rand_score(labels_a,labels_b)),
                adjusted_rand=float(adjusted_rand_score(labels_a,labels_b)),
                noise_policy='included as a label, not silently removed')


def local_waveform_features(waveforms,primary_index,n_components=10,seed=42,fit_indices=None):
    w=np.asarray(waveforms,dtype=float)
    if w.ndim!=3 or not np.isfinite(w).all():raise ValueError('Expected finite events x samples x channels')
    w=w-np.median(w[:,:5,:],axis=1,keepdims=True)
    fit=np.arange(len(w)) if fit_indices is None else np.asarray(fit_indices)
    peak=np.argmin(w[fit,:,primary_index].mean(axis=0));lo=max(5,peak-5);hi=min(w.shape[1]-5,peak+6)
    trough=np.argmin(w[:,lo:hi,primary_index],axis=1)+lo
    shifts=trough-peak
    # Common aligned window removes edge-padding artifacts. Preserve physical amplitude.
    start=5;stop=w.shape[1]-5
    aligned=np.stack([w[i,start+shift:stop+shift,:] for i,shift in enumerate(shifts)])
    flat=aligned.reshape(len(w),-1)
    fit=np.arange(len(w)) if fit_indices is None else np.asarray(fit_indices)
    nc=min(n_components,len(fit)-1,flat.shape[1])
    if nc<1:raise ValueError('Too few training events')
    model=PCA(n_components=nc,svd_solver='randomized',random_state=seed)
    model.fit(flat[fit]);features=model.transform(flat)
    return features,dict(alignment_shift_max_samples=int(abs(shifts).max()),
        amplitude_normalized=False,n_components=nc,explained_variance_fraction=float(model.explained_variance_ratio_.sum()),
        feature_fit_events=len(fit),feature_total_events=len(w))


def benchmark(seeds=(42,73), noises=(1.,5.), select=True, variants=VARIANTS):
    import spikeinterface as si
    import spikeinterface.preprocessing as spre
    import spikeinterface.comparison as sc
    import mountainsort5 as ms5
    target=OUT/'benchmark';target.mkdir(parents=True,exist_ok=True)
    # Fixed before outcomes: selection seed 42; independent confirmation seed 73.
    # Same geometry, units and traces for every configuration within each fixture.
    rows=[]
    result_path=target/('benchmark_results.csv' if select else 'independent_confirmation.csv')
    for seed in seeds:
      for noise in noises:
        rec,truth=si.generate_ground_truth_recording(durations=[30],sampling_frequency=FS,
          num_channels=8,num_units=4,seed=seed,
          generate_unit_locations_kwargs={'margin_um':0,'minimum_z':5,'maximum_z':10,'minimum_distance':20},
          generate_templates_kwargs={'unit_params':{'alpha':200.,'spatial_decay':20.}},
          generate_sorting_kwargs={'firing_rates':15,'refractory_period_ms':3},
          noise_kwargs={'noise_levels':noise,'strategy':'on_the_fly'})
        filtered=spre.bandpass_filter(rec,freq_min=300,freq_max=3000,filter_order=3,dtype='float32')
        # Same common-average step as the real pipeline (absent in old synthetic test).
        filtered=spre.common_reference(filtered,reference='global',operator='average')
        white=spre.whiten(filtered,dtype='float32',seed=42,regularize=True,apply_mean=True,regularize_kwargs={'method':'LedoitWolf'})
        traces=white.get_traces();cached=si.NumpyRecording(traces,sampling_frequency=FS)
        cached.set_dummy_probe_from_locations(rec.get_channel_locations())
        for variant in variants:
            prefix=target/f'seed{seed}_noise{noise:g}_{variant}'
            if prefix.with_suffix('.json').exists():
                rows.append(json.loads(prefix.with_suffix('.json').read_text()));continue
            np.random.seed(42);start=time.time()
            found=si.load(str(prefix)+'_sorting') if Path(str(prefix)+'_sorting').exists() else ms5.sorting_scheme2(cached,sorting_parameters=sorter_parameters(variant,30))
            comp=sc.compare_sorter_to_ground_truth(truth,found,exhaustive_gt=True)
            performance=comp.get_performance();performance.to_csv(str(prefix)+'_per_unit.csv')
            if not Path(str(prefix)+'_sorting').exists():found.save(folder=str(prefix)+'_sorting')
            # Matched ground-truth accuracy plus count of unmatched clusters: no GT-only precision claim.
            row=dict(seed=seed,role='selection' if seed==42 else 'confirmation',noise_uv=noise,variant=variant,
                mean_accuracy=float(performance.accuracy.mean()),mean_precision=float(performance.precision.mean()),
                mean_recall=float(performance.recall.mean()),weakest_accuracy=float(performance.accuracy.min()),
                found_clusters=len(found.unit_ids),unmatched_clusters=len(comp.get_false_positive_units())+len(comp.get_redundant_units()),elapsed_s=time.time()-start)
            write_json(prefix.with_suffix('.json'),row);rows.append(row)
            pd.DataFrame(rows).to_csv(result_path,index=False)
    df=pd.DataFrame(rows);df.to_csv(result_path,index=False)
    if not select:return df
    # No target unit count. Accept only if mean accuracy improves on selection and confirmation,
    # with no >0.02 accuracy regression in any fixture and no increase in unmatched clusters.
    candidates=[]
    for v in VARIANTS[1:]:
        base=df[df.variant=='baseline'].set_index(['seed','noise_uv']);new=df[df.variant==v].set_index(['seed','noise_uv'])
        delta=new.mean_accuracy-base.mean_accuracy
        accepted=bool(delta.loc[42].mean()>0 and delta.loc[73].mean()>0 and delta.min()>=-.02 and
                      (new.unmatched_clusters<=base.unmatched_clusters).all())
        candidates.append(dict(variant=v,selection_accuracy_gain=float(delta.loc[42].mean()),
           confirmation_accuracy_gain=float(delta.loc[73].mean()),worst_fixture_accuracy_change=float(delta.min()),eligible=accepted))
    eligible=[x for x in candidates if x['eligible']]
    chosen=max(eligible,key=lambda x:x['selection_accuracy_gain'])['variant'] if eligible else 'baseline'
    write_json(target/'selection.json',dict(chosen_variant=chosen,status='exploratory selection; fresh independent confirmation required',candidates=candidates,
          rule='selection and confirmation mean gain >0; no fixture accuracy loss >0.02; no extra unmatched clusters',
          biological_validation=False))
    return df


def comparison(set_number):
    """GMM versus K-means on identical existing sorter events, not new neuron discovery."""
    folder=ANALYSIS_DIR/'results'/f'Set_{set_number}';rec,meta=load_recording(folder)
    target=OUT/f'Set_{set_number}'/'comparison';target.mkdir(parents=True,exist_ok=True)
    qm=pd.read_csv(folder/'unit_metrics.csv').set_index('unit_id')
    events=pd.read_csv(folder/'sorted_spikes.csv');loc=rec.get_channel_locations();chs=rec.channel_ids
    # Fixed 80um y strips reduce spatially unrelated waveform mixtures. Report within-strip
    # agreement so separation between strips cannot inflate the substantive comparison.
    group_by_unit={int(u):int(loc[np.flatnonzero(chs==r.primary_channel)[0],1]//80) for u,r in qm.iterrows()}
    events['group']=events.unit_id.map(group_by_unit);events['event_id']=np.arange(len(events))
    data=np.memmap(folder/'filtered_uV.bin',dtype='float32',mode='r',shape=(meta['elapsed_samples'],len(chs)))
    allrows=[];search=[];assignments=[];rng=np.random.default_rng(42)
    for group,ev in events.groupby('group'):
        # Fixed deterministic cap, not selected for high agreement.
        if len(ev)>4000:ev=ev.iloc[np.sort(rng.choice(len(ev),4000,replace=False))]
        if len(ev)<40:continue
        frames=ev.elapsed_frame.to_numpy();center=np.array([loc[:,0].mean(),group*80+40])
        local=np.flatnonzero(np.linalg.norm(loc-center,axis=1)<=85)
        wf=np.asarray(data[(frames[:,None]+np.arange(-30,60))[...,None],local],dtype=float)
        # Train on 80%, assess agreement on the untouched remaining 20%.
        order=rng.permutation(len(ev));train=order[:min(2000,int(.8*len(ev)))];test=order[int(.8*len(ev)):]
        channel=int(np.argmin(wf[train].mean(axis=0).min(axis=0)))
        X,features=local_waveform_features(wf,channel,fit_indices=train)
        models=[];maxk=min(8,max(1,len(train)//40))
        for k in range(1,maxk+1):
          for cov in ('diag','full'):
            model=GaussianMixture(k,covariance_type=cov,n_init=3,reg_covar=1e-5,random_state=42,max_iter=300).fit(X[train])
            if not model.converged_:continue
            bic=float(model.bic(X[train]));models.append((bic,model))
            search.append(dict(group=group,k=k,covariance=cov,bic=bic,heldout_log_likelihood=float(model.score(X[test]))))
        bic,gmm=min(models,key=lambda z:z[0]);k=gmm.n_components
        km=KMeans(n_clusters=k,n_init=20,random_state=42).fit(X[train])
        a=gmm.predict(X[test]);b=km.predict(X[test]);ids=ev.event_id.to_numpy()[test]
        stats=compare_labels(ids,ids,a,b)
        # Independent restart check at the selected K, not optimized against GMM/KM agreement.
        km2=KMeans(n_clusters=k,n_init=20,random_state=73).fit(X[train])
        gm2=GaussianMixture(k,covariance_type=gmm.covariance_type,n_init=3,reg_covar=1e-5,random_state=73,max_iter=300).fit(X[train])
        stats.update(group=int(group),k=k,covariance=gmm.covariance_type,n_train=len(train),
           gmm_restart_ari=float(adjusted_rand_score(a,gm2.predict(X[test]))),
           kmeans_restart_ari=float(adjusted_rand_score(b,km2.predict(X[test]))),
           n_local_channels=len(local),**features)
        allrows.append(stats)
        for i in range(len(test)):
            assignments.append(dict(event_id=int(ids[i]),elapsed_frame=int(frames[test[i]]),group=group,
              source_unit_id=int(ev.unit_id.iloc[test[i]]),gmm_label=f'{group}:{a[i]}',kmeans_label=f'{group}:{b[i]}',
              pc1=float(X[test[i],0]),pc2=float(X[test[i],1])))
    pd.DataFrame(allrows).to_csv(target/'local_agreement.csv',index=False)
    pd.DataFrame(search).to_csv(target/'model_selection.csv',index=False)
    df=pd.DataFrame(assignments);df.to_csv(target/'heldout_event_labels.csv',index=False)
    pooled=compare_labels(df.event_id.to_numpy(),df.event_id.to_numpy(),df.gmm_label,df.kmeans_label)
    pooled.update(within_group_weighted_adjusted_rand=float(np.average([r['adjusted_rand'] for r in allrows],weights=[r['n_events'] for r in allrows])),
                  groups=len(allrows),interpretation='algorithm agreement on a sample of existing sorter events; not ground-truth accuracy or neuron counts')
    write_json(target/'agreement_summary.json',pooled)
    return pooled


def rerun(set_number,variant):
    """Keep variants isolated and evaluate with the same unrelaxed quality screen."""
    import shutil
    import spikeinterface as si
    import mountainsort5 as ms5
    from run_analysis import analyze
    source=ANALYSIS_DIR/'results'/f'Set_{set_number}';target=OUT/f'Set_{set_number}'/variant
    target.mkdir(parents=True,exist_ok=True)
    for name in ('metadata.json','channel_metrics.csv'):
        shutil.copy2(source/name,target/name)
    for name in ('filtered_uV.bin','whitened'):
        if not (target/name).exists():(target/name).symlink_to(source/name,target_is_directory=(source/name).is_dir())
    rec,meta=load_recording(target);params=sorter_parameters(variant)
    paramdict=asdict(params);fingerprint=hashlib.sha256(json.dumps(paramdict,sort_keys=True).encode()).hexdigest()
    if (target/'sorting').exists():
        previous=json.loads((target/'sorter_parameters.json').read_text())
        if previous!=paramdict:raise ValueError('Parameter mismatch: refusing stale sorting cache')
    else:
        white=si.load(source/'whitened');np.random.seed(42)
        start=time.time();sorting=ms5.sorting_scheme2(white,sorting_parameters=params)
        arrays={int(u):np.unique(f[valid_at(f,meta['continuous_regions'])]) for u in sorting.unit_ids for f in [sorting.get_unit_spike_train(u)]}
        arrays={u:f for u,f in arrays.items() if len(f)>0}
        si.NumpySorting.from_unit_dict(arrays,sampling_frequency=FS).save(folder=target/'sorting')
        write_json(target/'sorter_parameters.json',paramdict)
        write_json(target/'sorting_run.json',dict(elapsed_s=time.time()-start,parameter_sha256=fingerprint))
    analyze(target,quality_only=True)
    return pd.read_csv(target/'unit_metrics.csv')


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['benchmark','confirm','compare','rerun'],required=True)
    p.add_argument('--set',choices=['25','26','all'],default='all');p.add_argument('--variant',choices=VARIANTS,default='baseline')
    args=p.parse_args();OUT.mkdir(exist_ok=True)
    if args.stage=='benchmark':benchmark()
    elif args.stage=='confirm':benchmark(seeds=(103,211),noises=(1.,5.,12.),select=False,variants=('baseline','local_pca10_partial'))
    else:
      for n in ([25,26] if args.set=='all' else [int(args.set)]):
        if args.stage=='compare':print(n,comparison(n),flush=True)
        else:print(n,rerun(n,args.variant)[['unit_id','automated_screen_pass']],flush=True)

if __name__=='__main__':main()
