"""Audited local isolation and explicit, separate functional/correlation hypotheses."""
import numpy as np
from numba import njit


@njit(cache=True)
def correlogram(a,b,half_frames=1500,bin_frames=30):
    out=np.zeros(2*half_frames//bin_frames,dtype=np.int64);left=0
    for t in a:
        while left<len(b) and b[left]<t-half_frames:left+=1
        j=left
        while j<len(b) and b[j]<t+half_frames:
            out[(b[j]-t+half_frames)//bin_frames]+=1;j+=1
    return out


def jitter_support(frames,regions):
    """Allowed pieces of each 50 ms bin, intersected with all valid intervals."""
    frames=np.asarray(frames,dtype=np.int64);left=(frames//1500)*1500
    low=np.column_stack([np.maximum(left,lo+300) for _,_,lo,hi in regions])
    high=np.column_stack([np.minimum(left+1500,hi-300) for _,_,lo,hi in regions])
    high=np.maximum(low,high)
    if np.any((high-low).sum(axis=1)<=0):raise ValueError('Spike has no valid conditional jitter support')
    return low,high


def draw_conditional_jitter(frames,low,high,rng):
    lengths=high-low;draw=rng.integers(0,lengths.sum(axis=1));out=np.empty(len(frames),dtype=np.int64)
    assigned=np.zeros(len(frames),dtype=bool)
    for c in range(low.shape[1]):
        use=(~assigned)&(draw<lengths[:,c]);out[use]=low[use,c]+draw[use];assigned|=use
        draw[~assigned]-=lengths[~assigned,c]
    assert assigned.all()
    return np.sort(out)


@njit(cache=True)
def _jitter_counts(a,b,low,high,n_surrogates,seed):
    np.random.seed(seed)
    lengths=high-low;total=lengths.sum(axis=1)
    counts=np.empty((n_surrogates,100),dtype=np.int32)
    for r in range(n_surrogates):
        jittered=np.empty(len(b),dtype=np.int64)
        for j in range(len(b)):
            draw=np.random.randint(0,total[j])
            for c in range(low.shape[1]):
                if draw<lengths[j,c]:
                    jittered[j]=low[j,c]+draw;break
                draw-=lengths[j,c]
        jittered.sort();counts[r]=correlogram(a,jittered)
    return counts


def jitter_test(a,b,regions,rng,n_surrogates=19999):
    """Conditional count-preserving jitter; symmetric studentization incl. observation."""
    a=np.asarray(a,dtype=np.int64);b=np.asarray(b,dtype=np.int64)
    low,high=jitter_support(b,regions)
    null=_jitter_counts(a,b,low,high,n_surrogates,int(rng.integers(0,2**31-1)))
    observed=correlogram(a,b)
    ensemble=np.vstack([observed,null]);mean=ensemble.mean(axis=0);sd=ensemble.std(axis=0,ddof=1)+1
    central=slice(40,60)
    statistic=np.max(np.abs((ensemble[:,central]-mean[central])/sd[central]),axis=1)
    p=float(np.mean(statistic>=statistic[0]-1e-12))
    return p,null.mean(axis=0),np.quantile(null,.025,axis=0),np.quantile(null,.975,axis=0)


def unit_omnibus_tests(differences,seed,n_resamples=19999):
    """Mean tone-vs-baseline change; frequency-label effect within repetition blocks.

    Paired sign flips use all trial pairs; frequency-label shuffles preserve each
    repetition block. They test different nulls and cannot establish each frequency.
    Source: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
    """
    d=np.asarray(differences,dtype=float)
    if d.ndim!=2 or not np.isfinite(d).all():raise ValueError('Expected finite repetition x frequency counts')
    if not np.any(d):return 1.,1.
    rng=np.random.default_rng(seed);flat=d.ravel();observed_response=abs(flat.sum())
    centered=d-d.mean(axis=1,keepdims=True)
    observed_tuning=np.sum(centered.mean(axis=0)**2)
    response_exceed=0;tuning_exceed=0
    for start in range(0,n_resamples,500):
        size=min(500,n_resamples-start)
        signs=2*rng.integers(0,2,size=(size,len(flat)),dtype=np.int8)-1
        response_exceed+=int(np.sum(abs(signs@flat)>=observed_response-1e-12))
        if observed_tuning>1e-12:
            shuffled=rng.permuted(np.broadcast_to(centered,(size,*centered.shape)),axis=2)
            null=np.sum(shuffled.mean(axis=1)**2,axis=1)
            tuning_exceed+=int(np.sum(null>=observed_tuning-1e-12))
    response_p=(1+response_exceed)/(n_resamples+1)
    tuning_p=(1+tuning_exceed)/(n_resamples+1) if observed_tuning>1e-12 else 1.
    return float(response_p),float(tuning_p)


def local_isolation(recording,sorting,qm,folder,radius_um=85):
    """Use the installed SpikeInterface pairwise, balanced local-PC isolation metric.

    The radius and score cutoff are fixed before examining the revised scores.
    Source: https://spikeinterface.readthedocs.io/en/0.105.0/modules/metrics/qualitymetrics/nearest_neighbor.html
    """
    import spikeinterface as si
    from spikeinterface.metrics.quality.pca_metrics import nearest_neighbors_isolation
    if (folder/'local_quality_analyzer').exists():
        analyzer=si.SortingAnalyzer.load_from_binary_folder(folder/'local_quality_analyzer',recording=recording)
    else:
        loc=recording.get_channel_locations();ch=recording.channel_ids
        main=np.array([np.flatnonzero(ch==qm.loc[int(u),'primary_channel'])[0] for u in sorting.unit_ids])
        mask=np.linalg.norm(loc[None,:,:]-loc[main,None,:],axis=2)<=radius_um
        sparsity=si.ChannelSparsity(mask,sorting.unit_ids,ch)
        analyzer=si.create_sorting_analyzer(sorting,recording,format='binary_folder',
             folder=folder/'local_quality_analyzer',sparse=True,sparsity=sparsity,
             main_channel_indices=main)
        analyzer.compute('random_spikes',max_spikes_per_unit=300,seed=42)
        analyzer.compute('waveforms',ms_before=1.,ms_after=2.,n_jobs=1,chunk_duration='1s',progress_bar=False)
        analyzer.compute('templates',operators=['average'])
    scores={};details=[]
    mask=analyzer.sparsity.mask
    for i,uid in enumerate(sorting.unit_ids):
        n=int(qm.loc[int(uid),'spike_count'])
        others=[int(v) for j,v in enumerate(sorting.unit_ids) if j!=i and
           qm.loc[int(v),'spike_count']>=10 and (mask[j]&mask[i]).sum()>=mask[i].sum()*.5]
        if n<10:score=np.nan;nearest=np.nan
        else:
            score,nearest=nearest_neighbors_isolation(analyzer,uid,max_spikes=200,min_spikes=10,
                     n_neighbors=5,n_components=10,radius_um=radius_um,min_spatial_overlap=.5,seed=42)
        scores[int(uid)]=(float(score),float(nearest) if np.isfinite(nearest) else np.nan,len(others))
        details.append(dict(unit_id=int(uid),radius_um=radius_um,channels=','.join(map(str,recording.channel_ids[mask[i]])),
             competitor_ids=','.join(map(str,others)),min_pairwise_isolation=score,nearest_competitor=nearest,
             no_local_competitor=(len(others)==0)))
        print('Local isolation',int(uid),scores[int(uid)],flush=True)
    return scores,details


@njit(cache=True)
def count_spike_matches(a, b, tolerance_frames):
    """Count one-to-one matches between two sorted spike trains."""
    i = j = count = 0
    while i < len(a) and j < len(b):
        offset = a[i] - b[j]
        if abs(offset) <= tolerance_frames:
            count += 1
            i += 1
            j += 1
        elif offset < 0:
            i += 1
        else:
            j += 1
    return count
