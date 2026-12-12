"""Three matched dispatch choices from the exact submitted notebook; no tuning.

Keep the HBD observer, targets, water and constants fixed. Only the dispatch
choice changes. Source notebook is retained and hashed in every run protocol.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, concurrent.futures, csv, hashlib, io, json, random, subprocess, sys, time, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/arbitration_paired'
SOURCE=ROOT/'submission/smart-buildings-arbitration.ipynb'
CASES=('building_train_1/atlanta_2','building_train_1/fairbanks_1')
BRANCHES=('flow','hbd','arbitration')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def classes():
    import numpy as np
    n=json.loads(SOURCE.read_text('utf-8'));ns={'np':np}
    for i in (2,3,4):exec(compile(''.join(n['cells'][i]['source']),f'{SOURCE.name}:cell{i}','exec'),ns)
    hbd=ns['SafePolicy'];flow=ns['hybrid_class'](hbd,ns['FlowMixPlantClass'])
    arb=ns['arbitration_class'](flow,hbd)
    return {'hbd':hbd,'flow':flow,'arbitration':arb}
def cost(p,plan,group,temp,low,high,load,mass,outside):
    import numpy as np
    c,supply,coil=plan['conductance'],plan['supply'],plan['coil']
    g,k=p.gain[group],p.coupling[group]
    after=(temp+g*(coil+c*supply+load+k*mass))/(1+g*(c+k))
    miss=float((np.maximum(low-after,0)+np.maximum(after-high,0)).sum())
    air=float(c.sum());ret=float(np.dot(c,temp)/air) if air>0 else float(temp.mean())
    mix=plan['recirc']*ret+(1-plan['recirc'])*outside
    fan=air/p.AIR_WK*max(plan['pressure'],p.PRESSURE_FLOOR)/p.FAN_EFFICIENCY*(2-plan['recirc'])
    chill=air*max(mix-float(supply[0]),0)/p.COOLING_COP
    return p.ELECTRIC_WEIGHT*(fan+chill)+float(coil.sum())+p.COMFORT_W_PER_K*miss
def run(case,branch,steps):
    import gin,numpy as np
    from smart_buildings import evaluate as ev
    os.chdir(ROOT);folder=OUT/case/f'{branch}_n{steps}';folder.mkdir(parents=True,exist_ok=True)
    cfg=ROOT/'smart_buildings/training_scenarios'/case/'config.gin'
    protocol=dict(scenario=case,branch=branch,steps=steps,seed=20261205,occupancy_seed=17321,
                  notebook_sha256=sha(SOURCE),runner_sha256=sha(__file__),config_sha256=sha(cfg))
    if (folder/'result.json').exists():
        saved=json.loads((folder/'result.json').read_text('utf-8'))
        if saved['protocol']!=protocol:raise ValueError('Existing protocol differs')
        return
    random.seed(protocol['seed']);np.random.seed(protocol['seed']);gin.clear_config();gin.parse_config_file(str(cfg))
    with gin.unlock_config():gin.bind_parameter('randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed',17321)
    env=ev.hybrid_action_environment.HybridActionEnvironment();env.metrics_path=None;env._occupancy_normalization_constant=125.
    meta=ev.create_building_meta_data(env,cfg.parent);types=classes();base=types[branch]
    diag=dict(dispatches=0,flow_selected=0,hbd_selected=0,proxy_gain_over_hbd_W_sum=0.,proxy_gain_over_flow_W_sum=0.,action_seconds=0.,timed_actions=0,parity_actions=0)
    if branch=='arbitration':
        class Measured(base):
            def _dispatch(self,*args):
                # Pure proposal/scoring calls do not change the thermal observer.
                # Original selection remains authoritative; compare every returned plan.
                fp=types['flow']._dispatch(self,*args);hp=types['hbd']._dispatch(self,*args)
                group,temp,low,high,load,mass,outside,water,max_flow,engaged=args
                jf=cost(self,fp,group,temp,low,high,load,mass,outside)
                jh=cost(self,hp,group,temp,low,high,load,mass,outside)
                chosen=super()._dispatch(*args);expected=fp if jf<jh-1e-6 else hp
                for key in chosen:
                    if not np.allclose(chosen[key],expected[key],rtol=0,atol=1e-10):raise RuntimeError('Selector mismatch')
                diag['dispatches']+=1;diag['flow_selected' if jf<jh-1e-6 else 'hbd_selected']+=1
                j=min(jf,jh) if jf<jh-1e-6 else jh
                diag['proxy_gain_over_hbd_W_sum']+=jh-j;diag['proxy_gain_over_flow_W_sum']+=jf-j
                return chosen
        policy=Measured(meta,env.action_spec())
    else:policy=base(meta,env.action_spec())
    # Shadow original notebook class checks instrumentation parity on identical observations.
    shadow=base(meta,env.action_spec())
    tracker=ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False);tracker.reset();obs=tracker.last_obs
    signatures=hashlib.sha256();start=time.perf_counter()
    for i in range(steps):
        t=time.perf_counter();action=policy.get_action(obs);elapsed=time.perf_counter()-t
        if i>=12:diag['action_seconds']+=elapsed;diag['timed_actions']+=1
        if i<36:
            other=shadow.get_action(obs)
            for key in action:
                if not np.array_equal(action[key],other[key]):raise RuntimeError('Notebook action parity failed')
            diag['parity_actions']+=1
        action=ev.validate_action(action,env.action_spec())
        if not np.isfinite(action['continuous_action']).all():raise RuntimeError('Invalid action')
        obs,_,term,trunc,_=tracker.step(action)
        if (i+1)%144==0:dump(folder/'progress.json',dict(step=i+1,total=steps,elapsed_s=time.perf_counter()-start))
        if term or trunc:break
    n=len(tracker.rewards)
    if n!=steps:raise RuntimeError('Incomplete rollout')
    if policy.controller_errors or policy.stats.get('guarded_steps',0) or any(policy._sanitize.fixes.values()):raise RuntimeError('Fallback or sanitizer used')
    rc=tracker.reward_components
    metrics=dict(steps=n,total_reward=float(np.sum(tracker.rewards)),mean_loss=-float(np.sum(tracker.rewards))/n,
      comfort_loss=-.6*sum(float(r.get('normalized_productivity_regret',0)) for r in rc)/n,
      energy_loss=.2*sum(float(r.get('normalized_energy_cost',0)) for r in rc)/n,
      carbon_loss=.2*sum(float(r.get('normalized_carbon_emission',0)) for r in rc)/n)
    if abs(metrics['mean_loss']-sum(metrics[k] for k in ('comfort_loss','energy_loss','carbon_loss')))>1e-7:raise RuntimeError('Components mismatch')
    diag.update(elapsed_s=time.perf_counter()-start,mean_action_ms=diag['action_seconds']*1000/max(1,diag['timed_actions']),fallbacks=0,sanitizer_fixes=policy._sanitize.fixes)
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rc[0]));w.writeheader();w.writerows(rc);raw=stream.getvalue().encode()
    with zipfile.ZipFile(folder/'rewards.zip','w',zipfile.ZIP_DEFLATED) as z:z.writestr('reward_components.csv',raw)
    pairing=json.dumps(dict(timestamps=[x.isoformat() for x in tracker.timestamps],occupancy=[float(x) for x in tracker.occupancy]),sort_keys=True).encode()
    dump(folder/'result.json',dict(protocol=protocol,metrics=metrics,diagnostics=diag,raw_sha256=hashlib.sha256(raw).hexdigest(),pairing_sha256=hashlib.sha256(pairing).hexdigest()))
    (folder/'progress.json').unlink(missing_ok=True)
    print(case,branch,metrics,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=2);p.add_argument('--steps',type=int,default=864);a=p.parse_args();OUT.mkdir(exist_ok=True)
    if a.worker:return run(*a.worker,a.steps)
    jobs=[(c,b) for c in CASES for b in BRANCHES]
    def job(x):
        with (OUT/(x[0].replace('/','__')+'__'+x[1]+'.log')).open('w',encoding='utf-8') as f:
            cp=subprocess.run([sys.executable,__file__,'--worker',*x,'--steps',str(a.steps)],stdout=f,stderr=subprocess.STDOUT)
        return dict(case=x[0],branch=x[1],returncode=cp.returncode)
    done=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(job,jobs):
            done.append(result);dump(OUT/'suite_status.json',dict(completed=done,total=len(jobs),finished=False))
    dump(OUT/'suite_status.json',dict(completed=done,total=len(jobs),finished=True,success=all(x['returncode']==0 for x in done)))
if __name__=='__main__':main()
