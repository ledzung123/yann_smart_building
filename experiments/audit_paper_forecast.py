"""Prequential forecast-error audit of frozen v1r on development caches only.

Sensor y[k] is delayed: current[k] targets y[k+1], planner H=2 targets y[k+3].
Fixed-Q H=2 errors include subsequent action changes; they are not pure noise.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment


def target_index(issue, horizon):
    if horizon not in (0, 2):
        raise ValueError('Audit supports current-state and H=2 predictions only')
    return issue + 1 + horizon


def score_arrivals(pending, index, sensed, errors):
    """Match labels before any learning on the newly arrived observation."""
    for target in list(pending):
        if target < index:
            raise ValueError('Missed a forecast label')
        if target == index:
            for name, issue, prediction in pending.pop(target):
                errors[name][issue] = prediction - sensed


def error_stats(values):
    values=np.asarray(values).ravel()
    values=values[np.isfinite(values)]
    if not len(values):
        return {'zone_steps':0}
    return {'zone_steps':int(len(values)), 'mean_signed_pred_minus_sensor_k':float(values.mean()),
        'mae_k':float(np.abs(values).mean()), 'p99_abs_k':float(np.quantile(np.abs(values),.99)),
        'heating_risk_positive_q95_q99_k':[float(max(0,np.quantile(values,q))) for q in (.95,.99)],
        'cooling_risk_negative_q95_q99_k':[float(max(0,np.quantile(-values,q))) for q in (.95,.99)],
        'fraction_pred_too_warm_above_0_283k':float(np.mean(values>.283)),
        'fraction_pred_too_cold_above_0_260k':float(np.mean(values<-.260))}


def audit(cache, output, frozen):
    protocol=json.loads((cache/'protocol.json').read_text())
    summary=json.loads((cache/'summary.json').read_text())
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    assert summary['status']=='complete' and summary['mode']=='paper_v1r' and summary['stage']=='development'
    assert summary['protocol_sha256']==digest(cache/'protocol.json')
    for source,expected in frozen.items():
        assert protocol['source_hashes'][source]==expected and digest(ROOT/source)==expected
    for source,expected in protocol['source_hashes'].items():
        if 'smart_control' in Path(source).parts or Path(source).name=='config.gin':
            assert digest(ROOT/source)==expected
    building,weather=summary['case'].split('/')
    config=ROOT/'smart_buildings/training_scenarios'/building/weather/'config.gin'
    env=load_hybrid_environment(config)
    env.metrics_path=None
    try:
        env.reset()
        meta=create_building_meta_data(env,config.parent)
        meta['occupancy_normalization_constant']=env.occupancy_normalization_constant
        assert meta['occupancy_normalization_constant']==0
        policy=PaperV1RPolicy(meta,env.action_spec())
    finally:
        env.close()
    capture={}
    original_finish=policy.core.finish
    def finish(context,plan):
        capture.update(context=context,plan=plan)
        return original_finish(context,plan)
    policy.core.finish=finish
    steps,n=summary['steps'],len(policy.core.interface.vavs)
    errors={name:np.full((steps,n),np.nan) for name in ('current','h2_diagonal','h2_full')}
    direction=np.zeros((steps,n),np.int8)
    occupied=np.zeros(steps,bool)
    present=np.zeros(steps,bool)
    pending={}
    occ_index=meta['observation_field_names'].index('num_occupants')
    started=time.perf_counter()
    trace_path=cache/'public_interface.npz'
    trace_sha=digest(trace_path)
    with np.load(trace_path,allow_pickle=False) as trace:
        assert len(trace['observations'])==steps
        for k,obs in enumerate(trace['observations']):
            sensed=policy.core.interface.snapshot(obs)['temperature']
            present[k]=obs[occ_index]>0
            score_arrivals(pending,k,sensed,errors)
            action=policy.get_action(obs)
            for name,key in (('continuous_action','continuous'),('discrete_action','discrete')):
                np.testing.assert_array_equal(action[name],trace[key][k])
            context,plan=capture['context'],capture['plan']
            model=policy.core.adapter.model
            current,mass=context['current'],context['planning_mass']
            outside=float(context['state']['outside'].mean())
            q=plan['capacity']*(plan['discharge']-current)/1000
            free,_=model.rollout(current,mass,outside,0.,context['scheduled'],2)
            unit,_=model.rollout(current,mass,outside,1.,context['scheduled'],2)
            full,_=model.rollout(current,mass,outside,q,context['scheduled'],2)
            forecasts={'current':current.copy(),
                       'h2_diagonal':free+np.maximum(unit-free,1e-4)*q+2*model.disturbance,
                       'h2_full':full+2*model.disturbance}
            for name,prediction in forecasts.items():
                target=target_index(k,0 if name=='current' else 2)
                pending.setdefault(target,[]).append((name,k,prediction.copy()))
            occupied[k]=policy.last_diagnostics['occupied']
            direction[k]=np.where(q>.01,1,np.where(q<-.01,-1,0))
            if (k+1)%720==0:
                print(f"Forecast audit {summary['case']}: {k+1}/{steps}",flush=True)
    stats={}
    for name,array in errors.items():
        lead=1 if name=='current' else 3
        target_present=np.zeros(steps,bool)
        target_present[:-lead]=present[lead:]
        source_and_target=occupied & target_present
        mature=source_and_target & (np.arange(steps)>=288)
        stats[name]={
            'source_occupied_all':error_stats(array[occupied]),
            'both_source_policy_occupied_and_target_people_present':error_stats(array[source_and_target]),
            'after_first_day_target_people_present':error_stats(array[mature]),
            'after_first_day_heating':error_stats(array[(mature[:,None]) & (direction==1)]),
            'after_first_day_cooling':error_stats(array[(mature[:,None]) & (direction==-1)])}
    name=f'{building}_{weather}_errors.npz'
    np.savez_compressed(output/name,**errors,direction=direction,source_occupied=occupied,
                        target_sensor_people_present=present,zone_ids=np.array(policy.core.interface.vavs))
    result={'case':summary['case'],'steps':steps,'exact_action_matches':steps,'statistics':stats,
            'tail_predictions_without_observed_target':{name:int(np.sum(~np.isfinite(a[:,0]))) for name,a in errors.items()},
            'errors_file':(output/name).relative_to(ROOT).as_posix(),'errors_sha256':digest(output/name),
            'cache':cache.relative_to(ROOT).as_posix(),'protocol_sha256':digest(cache/'protocol.json'),
            'trace_sha256':trace_sha,'wall_seconds':time.perf_counter()-started}
    assert trace_sha==digest(trace_path)
    print(json.dumps({'case':summary['case'],'mature_heating':stats['current']['after_first_day_heating'],
                      'mature_cooling':stats['current']['after_first_day_cooling']},indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir=args.output_dir.resolve()
    if args.output_dir.exists():
        parser.error('Use a fresh output directory')
    args.output_dir.mkdir(parents=True)
    frozen=json.loads((ROOT/'submission/paper_v1r/manifest.json').read_text())['source_hashes']
    cases=[audit(ROOT/'results/paper_v1r'/relative,args.output_dir,frozen) for relative in (
        'step5_long/fairbanks_1','step5_long/phoenix_5','step6_building2/fairbanks_2','step6_building2/phoenix_6')]
    for source,expected in frozen.items():
        assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==expected
    report={'status':'complete','source_hashes':frozen,'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'new_simulator_steps':0,'validation_used':False,'cases':cases,
        'error_sign':'prediction minus later sensor; positive is heating risk, negative cooling risk',
        'timeline':'Issue k: nowcast targets sensor k+1; H=2 rollout targets sensor k+3. Last 1/3 targets are unavailable, never filled.',
        'limitations':['Current error measures state-estimation risk, not full planner-horizon risk.',
            'H2 assumes frozen Q, outdoor temperature and schedule; includes later actual command/input changes.',
            'Retrospective target occupancy filters are for diagnosis; never input to issuing forecasts.',
            'Quantiles are descriptive on the reference trajectory; not safety guarantees or counterfactual score gains.',
            'No pooling of different horizons/buildings or validation-based parameter selection.']}
    (args.output_dir/'diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Forecast audit complete.',flush=True)


if __name__=='__main__':
    main()
