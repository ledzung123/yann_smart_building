"""Fixed paired evidence protocol, not parameter search. No production policy edits.

Retains one protocol, one result and compressed reward rows per run. Diagnostics
are accumulated per zone, not observation/action traces. Re-run skips only exact
code/config matches. Theta-frozen freezes RLS theta/covariance only: disturbance
and mass adaptation remain enabled. MAE is measured BEFORE fitting aligned labels.
"""
import argparse, concurrent.futures, csv, hashlib, inspect, io, json, os
from pathlib import Path
import platform, random, subprocess, sys, time, zipfile
for _thread_env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[_thread_env]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/report_completion'
CASES=['building_train_1/fairbanks_1','building_train_2/denver_8']
HOT_COLD=['building_train_1/phoenix_5','building_train_1/fairbanks_1']
PATCH_OLD="target[eligible] = np.maximum(0.08, target[eligible] - correction[eligible])"
PATCH_NEW="target[eligible] = target[eligible]  # ablation: disable only hourly correction"
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8');tmp.replace(p)
def tasks():
 return [(c,v) for c in CASES for v in ['hourly_on','hourly_off']]+[(c,v) for c in HOT_COLD for v in ['flow_mix','demand']]+[(c,v) for c in CASES for v in ['theta_online','theta_frozen']]
def run(case,variant,steps):
 os.chdir(ROOT)
 import gin,numpy as np
 from smart_buildings import evaluate as ev
 from smart_buildings.baselines import transfer_policy as tp
 config=ROOT/'smart_buildings/training_scenarios'/case
 folder=OUT/case/f'{variant}_n{steps}';folder.mkdir(parents=True,exist_ok=True)
 proto=dict(scenario=case,variant=variant,steps=steps,process_seed=20261205,occupancy_seed=17321,
            config_sha256=digest(config/'config.gin'),policy_sha256=digest(tp.__file__),runner_sha256=digest(__file__),
            hourly_ablation=dict(old=PATCH_OLD,new=PATCH_NEW),
            frozen_definition='RLS theta/covariance frozen at initial prior; disturbance/mass still adapt',
            prediction_metric='issued aligned one-step delta forecast, stored before label arrives; prior shadow uses same features/disturbance',
            warmup_steps=288)
 if (folder/'result.json').exists():
  saved=json.loads((folder/'result.json').read_text('utf-8'))
  if saved['protocol']!=proto:raise RuntimeError('Existing evidence differs: '+str(folder))
  return saved
 random.seed(20261205);np.random.seed(20261205)
 gin.clear_config();gin.parse_config_file(str(config/'config.gin'))
 with gin.unlock_config():gin.bind_parameter('randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed',17321)
 env=ev.hybrid_action_environment.HybridActionEnvironment()
 env.metrics_path=None;env._occupancy_normalization_constant=125.0
 meta=ev.create_building_meta_data(env,config)
 method={'hourly_on':'hourly_heatlearn','hourly_off':'hourly_heatlearn','flow_mix':'joint_economizer','demand':'demand','theta_online':'thermal_interval_tuned','theta_frozen':'thermal_interval_tuned'}[variant]
 if variant=='hourly_off':
  source=inspect.getsource(tp._build_hourly_heatlearn)
  if source.count(PATCH_OLD)!=1:raise RuntimeError('Ablation target changed')
  ns=dict(tp.__dict__);exec(compile(source.replace(PATCH_OLD,PATCH_NEW),'<hourly-correction-only-ablation>','exec'),ns)
  policy=ns['_build_hourly_heatlearn']()(meta,env.action_spec())
 else:policy=tp.TransferPolicy(meta,env.action_spec(),method=method)
 inner=policy
 while hasattr(inner,'_controller'):inner=inner._controller
 diag=dict(action_seconds=0.,timed_actions=0,feedback_zone_steps=0)
 sums={};current_step=[0];hooked=[False]
 def add(k,arr):
  arr=np.asarray(arr,dtype=float)
  if k not in sums:sums[k]=np.zeros_like(arr)
  sums[k]+=arr
 if hasattr(inner,'core'):
  core=inner.core;prepare=core.prepare;finish=core.finish
  def prep(obs,**kwargs):
   ctx=prepare(obs,**kwargs)
   if not hooked[0]:
    adapter=core.adapter;model=adapter.model;fit=model.fit_transition;prior=model.theta.copy();forecast=[None]
    def measured_fit(phi,delta,active):
     if forecast[0] is None:raise RuntimeError('Missing forecast issued before label')
     saved_phi,pred,shadow=forecast[0]
     if not np.array_equal(saved_phi,phi):raise RuntimeError('Forecast/label alignment mismatch')
     valid=np.isfinite(delta)&(np.abs(delta)<3)&np.isfinite(phi).all(axis=1)
     for prefix,mask in [('all',valid),('postwarmup',valid&(current_step[0]>=288))]:
      add(prefix+'_n',mask);add(prefix+'_abs_error',np.where(mask,np.abs(delta-pred),0))
      add(prefix+'_squared_error',np.where(mask,(delta-pred)**2,0))
      add(prefix+'_prior_abs_error',np.where(mask,np.abs(delta-shadow),0))
     theta=model.theta.copy();cov=model.cov.copy()
     result=fit(phi,delta,active)
     if variant=='theta_frozen':model.theta[:]=theta;model.cov[:]=cov
     return result
    model.fit_transition=measured_fit
    observe=adapter.observe
    def issued_observe(sensed,active):
     result=observe(sensed,active)
     if adapter.pending is not None:
      phi=adapter.pending[0].copy()
      forecast[0]=(phi,np.einsum('ij,ij->i',model.theta,phi)+model.disturbance.copy(),np.einsum('ij,ij->i',prior,phi)+model.disturbance.copy())
     return result
    adapter.observe=issued_observe;hooked[0]=True
   if kwargs.get('occupied',False):
    low,high=meta['comfort_temp_window'];temp=ctx['state']['temperature']
    add('occupied_n',np.ones(len(temp)));add('occupied_excess_low_K',np.maximum(temp-low,0))
    add('occupied_cold_violation_K',np.maximum(low-temp,0));add('occupied_hot_violation_K',np.maximum(temp-high,0))
   return ctx
  def finished(ctx,plan):
   q=plan['capacity']*(plan['discharge']-ctx['current'])/1000
   add('delivered_heat_kWh',np.maximum(q,0)*300/3600)
   return finish(ctx,plan)
  core.prepare=prep;core.finish=finished
 tracker=ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
 tracker.reset();obs=tracker.last_obs;start=time.perf_counter()
 for i in range(steps):
  current_step[0]=i;t=time.perf_counter();action=policy.get_action(obs);dt=time.perf_counter()-t
  if i>=12:diag['action_seconds']+=dt;diag['timed_actions']+=1
  action=ev.validate_action(action,env.action_spec())
  if not np.isfinite(action['continuous_action']).all():raise RuntimeError('Non-finite action')
  obs,_,terminated,truncated,_=tracker.step(action)
  if (i+1)%288==0:dump(folder/'progress.json',dict(step=i+1,total=steps,elapsed_s=time.perf_counter()-start))
  if terminated or truncated:break
 n=len(tracker.rewards)
 if n!=steps:raise RuntimeError(f'Incomplete: {n}/{steps}')
 errors=getattr(inner,'controller_errors',0)+getattr(inner,'stats',{}).get('guarded_steps',0)
 fixes=getattr(getattr(inner,'_sanitize',None),'fixes',{})
 if errors or any(fixes.values()):raise RuntimeError('Fallback or sanitizer activated')
 rc=tracker.reward_components
 comfort=-.6*sum(float(r.get('normalized_productivity_regret',0)) for r in rc)/n
 energy=.2*sum(float(r.get('normalized_energy_cost',0)) for r in rc)/n
 carbon=.2*sum(float(r.get('normalized_carbon_emission',0)) for r in rc)/n
 loss=-float(np.sum(tracker.rewards))/n
 if abs(loss-comfort-energy-carbon)>1e-7:raise RuntimeError('Reward component mismatch')
 diag.update(feedback_zone_steps=int(getattr(inner,'feedback_zone_steps',0)),
             mean_action_ms=1000*diag['action_seconds']/max(1,diag['timed_actions']),
             elapsed_s=time.perf_counter()-start,fallbacks=int(errors))
 if variant=='hourly_off' and diag['feedback_zone_steps']!=0:raise RuntimeError('Hourly off is not a no-correction ablation')
 metrics=dict(mean_loss=loss,comfort_loss=comfort,energy_loss=energy,carbon_loss=carbon,total_reward=float(np.sum(tracker.rewards)),steps=n)
 for key in ['electricity_energy_cost','natural_gas_energy_cost','carbon_emitted']:
  metrics['total_'+key]=sum(float(r[key]) for r in rc)
 for prefix in ['all','postwarmup']:
  if prefix+'_n' in sums:
   count=sums[prefix+'_n'];den=np.maximum(1,count)
   diag[prefix+'_mae_K']=(sums[prefix+'_abs_error']/den).tolist()
   diag[prefix+'_rmse_K']=np.sqrt(sums[prefix+'_squared_error']/den).tolist()
   diag[prefix+'_prior_shadow_mae_K']=(sums[prefix+'_prior_abs_error']/den).tolist()
   diag[prefix+'_n_per_zone']=count.tolist()
 diag['zone_aggregates']={k:v.tolist() for k,v in sums.items() if not any(x in k for x in ['abs_error','squared_error','prior_abs'])}
 buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(rc[0]));writer.writeheader();writer.writerows(rc)
 raw=buf.getvalue().encode('utf-8')
 with zipfile.ZipFile(folder/'rewards.zip','w',zipfile.ZIP_DEFLATED) as z:z.writestr('reward_components.csv',raw)
 result=dict(protocol=proto,metrics=metrics,diagnostics=diag,reward_csv_sha256=hashlib.sha256(raw).hexdigest())
 dump(folder/'result.json',result)
 (folder/'progress.json').unlink(missing_ok=True)
 print('[complete]',case,variant,loss,flush=True)
 return result
def summarize():
 runs=[]
 for p in OUT.glob('building*/*/*/result.json'):
  x=json.loads(p.read_text('utf-8'));runs.append(dict(scenario=x['protocol']['scenario'],variant=x['protocol']['variant'],**x['metrics'],mean_action_ms=x['diagnostics']['mean_action_ms']))
 if runs:
  with (OUT/'summary.csv').open('w',encoding='utf-8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(runs[0]));w.writeheader();w.writerows(runs)
 return runs
def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',nargs=2);p.add_argument('--steps',type=int,default=2016);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 if a.worker:run(*a.worker,a.steps);return
 dump(OUT/'protocol.json',dict(tasks=tasks(),steps=a.steps,workers=a.workers,seed=20261205,occupancy_seed=17321,python=sys.version,platform=platform.platform(),processor=os.environ.get('PROCESSOR_IDENTIFIER'),runner_sha256=digest(__file__)))
 def job(task):
  log=OUT/(task[0].replace('/','__')+'__'+task[1]+'.log')
  with log.open('w',encoding='utf-8') as f:
   cp=subprocess.run([sys.executable,__file__,'--worker',*task,'--steps',str(a.steps)],stdout=f,stderr=subprocess.STDOUT)
  return dict(scenario=task[0],variant=task[1],returncode=cp.returncode)
 done=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(job,t) for t in tasks()]
  for future in concurrent.futures.as_completed(futures):
   item=future.result()
   done.append(item);dump(OUT/'suite_status.json',dict(completed=done,total=len(tasks()),finished=False));summarize()
 summarize();dump(OUT/'suite_status.json',dict(completed=done,total=len(tasks()),finished=True,success=all(x['returncode']==0 for x in done)))
if __name__=='__main__':main()
