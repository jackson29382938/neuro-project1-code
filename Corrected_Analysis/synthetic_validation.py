"""Ground-truth integration check; simulated accuracy is not biological ground truth."""
from pathlib import Path
import json
import numpy as np
import spikeinterface as si
import spikeinterface.preprocessing as spre
import spikeinterface.comparison as sc
import mountainsort5 as ms5

out=Path(__file__).resolve().parent/'synthetic_validation'
out.mkdir(exist_ok=True)
rec,truth=si.generate_ground_truth_recording(durations=[30],sampling_frequency=30000,
    num_channels=8,num_units=4,seed=42,
    generate_unit_locations_kwargs={'margin_um':0,'minimum_z':5,'maximum_z':10,'minimum_distance':20},
    generate_templates_kwargs={'unit_params':{'alpha':200.,'spatial_decay':20.}},
    generate_sorting_kwargs={'firing_rates':15,'refractory_period_ms':3},
    noise_kwargs={'noise_levels':1,'strategy':'on_the_fly'})
filtered=spre.bandpass_filter(rec,freq_min=300,freq_max=3000,filter_order=3,dtype='float32')
white=spre.whiten(filtered,dtype='float32',seed=42,regularize=True,apply_mean=True,regularize_kwargs={'method':'LedoitWolf'})
# Materialize this small fixture so preprocessing cannot change between reads.
traces=white.get_traces()
cached=si.NumpyRecording(traces,sampling_frequency=30000)
cached.set_dummy_probe_from_locations(rec.get_channel_locations())
np.random.seed(42)
found=ms5.sorting_scheme2(cached,sorting_parameters=ms5.Scheme2SortingParameters(
    phase1_detect_channel_radius=85,detect_channel_radius=50,
    phase1_detect_time_radius_msec=1,snippet_T1=30,snippet_T2=60,
    snippet_mask_radius=85,training_duration_sec=20,training_recording_sampling_mode='uniform'))
comparison=sc.compare_sorter_to_ground_truth(truth,found,exhaustive_gt=True)
performance=comparison.get_performance()
performance.to_csv(out/'ground_truth_per_unit.csv')
accuracy=float(performance.accuracy.mean())
result={'seed':42,'noise_level_uv':1,'fixture':'four near-probe alpha=200 spatial_decay=20 units','duration_s':30,'channels':8,'true_units':4,'found_clusters':len(found.unit_ids),
        'mean_accuracy':accuracy,'required_mean_accuracy':.8,
        'mean_precision':float(performance.precision.mean()),'mean_recall':float(performance.recall.mean()),
        'pass':bool(accuracy>=.8)}
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
assert result['pass'], 'Ground-truth spike recovery did not meet the preset 0.80 accuracy threshold'
