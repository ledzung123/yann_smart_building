"""Fixed seven-day transfer pairs; native reward, frozen design, no search.

python experiments/native_flow_evidence.py
Two subprocesses, one per climate; each runs old/new sequentially. Only compact
protocol, result and compressed reward rows are retained. Candidate actions are
checked against the submission notebook on the first 288 shared observations.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import concurrent.futures, csv, hashlib, io, json, random, subprocess, sys, time, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/native_flow_transfer'
SOURCE=ROOT/'submission/smart-buildings-native-flow-arbitration.ipynb'
CASES=('building_train_2/phoenix_6','building_train_2/fairbanks_2')
STEPS=2016
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def reference():
    import numpy as np
    import types
    module=types.ModuleType('native_flow_reference');sys.modules[module.__name__]=module
    module.__dict__['np']=np
    from smart_buildings.baselines import transfer_policy as tp
    module.__dict__['smart_buildings_inference_server']=types.SimpleNamespace(Policy=tp._PolicyBase)
    notebook=json.loads(SOURCE.read_text('utf-8'))
    for i in (2,3,4,5):
        exec(compile(''.join(notebook['cells'][i]['source']),f'{SOURCE.name}:cell{i}','exec'),module.__dict__)
    return module.SubmissionPolicy
def run(case,method):
    import gin,numpy as np
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines import transfer_policy as tp
    os.chdir(ROOT);random.seed(20261205);np.random.seed(20261205)
    cfg=ROOT/'smart_buildings/training_scenarios'/case/'config.gin'
    folder=OUT/case/method;folder.mkdir(parents=True,exist_ok=True)
    hashes={str(p.relative_to(ROOT)):sha(p) for group in ('simulator','environment','reward')
            for p in (ROOT/'smart_buildings/smart_control'/group).glob('*.py')}
    proto=dict(case=case,method=method,steps=STEPS,process_seed=20261205,occupancy_seed=17321,
        config_sha256=sha(cfg),policy_sha256=sha(tp.__file__),runner_sha256=sha(__file__),
        notebook_sha256=sha(SOURCE),environment_sources=hashes,parameter_search=False)
    if (folder/'result.json').exists():
        old=json.loads((folder/'result.json').read_text('utf-8'))
        assert all(old['protocol'][k]==v for k,v in proto.items()),'Refuse stale results'
        return
    gin.clear_config();gin.parse_config_file(str(cfg))
    with gin.unlock_config():gin.bind_parameter('randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed',17321)
    env=ev.hybrid_action_environment.HybridActionEnvironment();env.metrics_path=None
    meta=ev.create_building_meta_data(env,cfg.parent)
    meta['occupancy_normalization_constant']=float(env.occupancy_normalization_constant)
    proto.update(start_timestamp=str(env.building.current_timestamp),normalization=float(env.occupancy_normalization_constant))
    dump(folder/'protocol.json',proto)
    policy=tp.TransferPolicy(meta,env.action_spec(),method=method)
    shadow=reference()(meta,env.action_spec()) if method=='native_flow' else None
    obs,_=env.reset();original=env.get_reward_info_and_response;cached=[]
    def logged():
        r=original();cached[:]=[r];return r
    env.get_reward_info_and_response=logged
    rows=[];action_seconds=0.;start=time.perf_counter();parity=0
    for step in range(STEPS):
        cached.clear();t=time.perf_counter();action=policy.get_action(obs);action_seconds+=time.perf_counter()-t
        if shadow is not None and step<288:
            expected=shadow.get_action(obs)
            assert all(np.array_equal(action[k],expected[k]) for k in action),f'Parity failed {case} {step}'
            parity+=1
        action=ev.validate_action(action,env.action_spec())
        assert all(np.isfinite(action[k]).all() for k in action)
        obs,reward,terminated,truncated,_=env.step(action)
        _,response=cached[-1]
        row={k:float(getattr(response,k)) for k in ('normalized_productivity_regret','normalized_energy_cost','normalized_carbon_emission','total_occupancy','electricity_energy_cost','natural_gas_energy_cost','carbon_emitted')}
        row.update(timestamp=str(env.building.current_timestamp),reward=float(reward))
        assert abs(row['reward']-(.6*row['normalized_productivity_regret']-.2*row['normalized_energy_cost']-.2*row['normalized_carbon_emission']))<1e-6
        rows.append(row)
        if (step+1)%144==0:dump(folder/'progress.json',dict(step=step+1,total=STEPS,elapsed_s=time.perf_counter()-start))
        assert not(terminated or truncated),'Unexpected early end'
    inner=policy._controller
    assert not inner.controller_errors and not inner.stats.get('guarded_steps',0)
    assert not any(inner._sanitize.fixes.values())
    if shadow is not None:
        assert not shadow.controller_errors and not shadow.stats.get('guarded_steps',0)
        assert not any(shadow._sanitize.fixes.values())
    assert sha(tp.__file__)==proto['policy_sha256']
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);raw=buf.getvalue().encode()
    with zipfile.ZipFile(folder/'rewards.zip','w',zipfile.ZIP_DEFLATED) as z:z.writestr('reward_components.csv',raw)
    metrics=dict(loss=-np.mean([x['reward'] for x in rows]),
        comfort=-.6*np.mean([x['normalized_productivity_regret'] for x in rows]),
        energy=.2*np.mean([x['normalized_energy_cost'] for x in rows]),
        carbon=.2*np.mean([x['normalized_carbon_emission'] for x in rows]))
    assert abs(metrics['loss']-sum(metrics[k] for k in ('comfort','energy','carbon')))<1e-7
    metrics.update(total_reward=sum(x['reward'] for x in rows),steps=len(rows))
    dump(folder/'result.json',dict(protocol=proto,metrics=metrics,raw_sha256=hashlib.sha256(raw).hexdigest(),
        parity_steps=parity,elapsed_s=time.perf_counter()-start,mean_action_ms=1000*action_seconds/STEPS,
        diagnostics=inner.experiment_diagnostics()))
    dump(folder/'progress.json',dict(state='complete',step=STEPS,total=STEPS))
def compare(case):
    records={m:json.loads((OUT/case/m/'result.json').read_text('utf-8')) for m in ('arbitration','native_flow')}
    a,b=records.values()
    for k in ('case','steps','process_seed','occupancy_seed','config_sha256','policy_sha256','runner_sha256','notebook_sha256','environment_sources','normalization','start_timestamp'):
        assert a['protocol'][k]==b['protocol'][k],k
    rows={}
    for m,r in records.items():
        raw=zipfile.ZipFile(OUT/case/m/'rewards.zip').read('reward_components.csv')
        assert hashlib.sha256(raw).hexdigest()==r['raw_sha256']
        rows[m]=list(csv.DictReader(io.StringIO(raw.decode())))
    assert all(x['timestamp']==y['timestamp'] and x['total_occupancy']==y['total_occupancy'] for x,y in zip(*rows.values()))
    result=dict(case=case,audit_passed=True,arbitration=a['metrics'],native_flow=b['metrics'],
        loss_change_percent=100*(b['metrics']['loss']/a['metrics']['loss']-1),parity_steps=b['parity_steps'],
        component_deltas={k:b['metrics'][k]-a['metrics'][k] for k in ('comfort','energy','carbon')})
    dump(OUT/case/'comparison.json',result);return result
def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1:
        case=sys.argv[1]
        for method in ('arbitration','native_flow'):run(case,method)
        compare(case);return
    status=dict(finished=False,cases=CASES,completed=[],steps=STEPS,workers=2)
    dump(OUT/'suite_status.json',status)
    def job(case):
        with (OUT/(case.replace('/','__')+'.log')).open('w',encoding='utf-8') as log:
            cp=subprocess.run([sys.executable,__file__,case],stdout=log,stderr=subprocess.STDOUT)
        return dict(case=case,returncode=cp.returncode)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for f in concurrent.futures.as_completed([pool.submit(job,c) for c in CASES]):
            status['completed'].append(f.result());dump(OUT/'suite_status.json',status)
    status.update(finished=True,success=all(x['returncode']==0 for x in status['completed']))
    if status['success']:dump(OUT/'comparisons.json',[compare(c) for c in CASES])
    dump(OUT/'suite_status.json',status)
if __name__=='__main__':main()
