"""Frozen-source, resumable full T1/T3/T4a/T4b evidence suite.

No tuning, no reuse of unverified historical attempts, no simulation in analysis.
"""
from pathlib import Path
import argparse
import concurrent.futures as futures
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).parent))
from report_common import referenced_config_assets, environment_fingerprint

OUT=ROOT/'results/report_remaining_complete'
METHODS=['joint_economizer','thermal_interval_tuned','bang_bang','fixed_setpoint','pid','pid_water']
DEVELOPMENT=['building_train_1/fairbanks_1','building_train_1/phoenix_5','building_train_2/denver_8','building_train_2/singapore_1','building_train_4/fairbanks_4','building_train_4/phoenix_8','building_train_7/fairbanks_7','building_train_7/phoenix_3']
HELDOUT=['building_train_5/fairbanks_5','building_train_8/singapore_7']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),'utf-8');tmp.replace(path)
def jobs():
    result=[]
    def add(stage,scenario,method,variant,steps,seed=17321):
        result.append(dict(stage=stage,scenario=scenario,method=method,variant=variant,steps=steps,occupancy_seed=seed,process_seed=20261205))
    for s in HELDOUT:
        for m in METHODS:add('T4a',s,m,'default',2016)
    for s in (DEVELOPMENT[0],DEVELOPMENT[3]):
        for seed in (17321,17322,17323):
            for m,v in (('joint_economizer','default'),('joint_economizer','theta_frozen'),('thermal_interval_tuned','default')):
                add('T3',s,m,v,864,seed)
    for s in DEVELOPMENT:
        for v in ('default','theta_frozen'):add('T1',s,'joint_economizer',v,2016)
    for m in METHODS[:2]:add('T4b',DEVELOPMENT[0],m,'default',8640)
    assert len(result)==48 and sum(j['steps'] for j in result)==89280
    return result
def sources():
    paths=list((ROOT/'smart_buildings').rglob('*.py'))
    paths += [ROOT/'experiments'/n for n in ('run_remaining_evidence.py','remaining_evidence_support.py','evaluate_remaining_evidence.py','evaluate_submitted.py','report_common.py','notebook_tools.py')]
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in paths}
def plan():
    js=jobs();assets={}
    for s in sorted({j['scenario'] for j in js}):
        config=ROOT/'smart_buildings/training_scenarios'/s/'config.gin'
        assets[s]=referenced_config_assets(config,ROOT)
    return {'version':'remaining-complete-20261207-v1','jobs':js,'source_hashes':sources(),'assets':assets,'workers':2,'policy_tuning':False,'heldout_scope':'No prior evaluation artifacts found in the audited local results; public training buildings, not competition hidden test.'}
def identity(job,pl):
    return hashlib.sha256(json.dumps([job,pl['source_hashes'],pl['assets'][job['scenario']]],sort_keys=True).encode()).hexdigest()
def run_id(j):return '__'.join([j['stage'],j['method'],j['variant'],j['scenario'].replace('/','__'),str(j['occupancy_seed']),str(j['steps'])])
def assert_source(pl):
    for name,h in pl['source_hashes'].items():
        if digest(ROOT/name)!=h:raise RuntimeError('Source changed after freeze: '+name)

def audit(attempt,j):
    s=json.loads((attempt/'summary.json').read_text());p=json.loads((attempt/'protocol.json').read_text())
    assert s['status']=='complete' and s['steps']==j['steps']
    assert s['effective_occupancy_seed']==j['occupancy_seed'] and isinstance(s['effective_convection_seed'],int)
    with (attempt/'reward_components.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==j['steps'] and [int(r['step']) for r in rows]==list(range(1,j['steps']+1))
    times=[datetime.fromisoformat(r['timestamp']) for r in rows]
    assert all((b-a).total_seconds()==300 for a,b in zip(times,times[1:]))
    for k in ('loss','comfort_loss','energy_loss','carbon_loss'):
        values=[float(r[k]) for r in rows]
        assert all(math.isfinite(v) for v in values)
        assert abs(statistics.fmean(values)-s[k])<1e-10
    assert max(abs(float(r['agent_reward'])+float(r['loss'])) for r in rows)<1e-6
    assert max(abs(sum(float(r[k]) for k in ('comfort_loss','energy_loss','carbon_loss'))-float(r['loss'])) for r in rows)<1e-6
    with (attempt/'action_trace.csv').open() as f:
        actions=list(csv.DictReader(f))
    assert len(actions)==j['steps'] and [int(r['step']) for r in actions]==list(range(1,j['steps']+1))
    assert all(math.isfinite(float(v)) for r in actions for k,v in r.items() if k not in ('step','timestamp'))
    if j['variant']=='theta_frozen':
        a=json.loads((attempt/'learning_audit.json').read_text())
        assert a['theta_max_move']==0 and a['fit_calls']>0 and a['covariance_changed_zone_transitions']>0
    record={**j,**{k:s[k] for k in ('loss','comfort_loss','energy_loss','carbon_loss','first_timestamp','last_timestamp','effective_occupancy_seed','effective_convection_seed')},'attempt':str(attempt),'identity':p['identity'],'whole_run_seconds':s['runtime_seconds']['whole_run']}
    record['occupancy_checksum']=hashlib.sha256(','.join(r['total_occupancy'] for r in rows).encode()).hexdigest()
    if j['stage']=='T4b':
        record['weekly_blocks']=[{'start_step':i+1,'steps':len(rows[i:i+2016]),'loss':statistics.fmean(float(r['loss']) for r in rows[i:i+2016])} for i in range(0,len(rows),2016)]
    return record

def csv_write(name,rows):
    path=OUT/'tables'/name;path.parent.mkdir(exist_ok=True)
    if not rows:return
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def analyze(records):
    csv_write('all_runs.csv',records)
    paired=[]
    for stage,scenarios,seeds in (('T1',DEVELOPMENT,[17321]),('T3',[DEVELOPMENT[0],DEVELOPMENT[3]],[17321,17322,17323])):
        for s in scenarios:
            for seed in seeds:
                found={(r['method'],r['variant']):r for r in records if r['stage']==stage and r['scenario']==s and r['occupancy_seed']==seed}
                on=found.get(('joint_economizer','default'))
                for label,key in [('online_vs_frozen',('joint_economizer','theta_frozen')),('final_vs_tuned',('thermal_interval_tuned','default'))]:
                    off=found.get(key)
                    if on and off:
                        assert on['first_timestamp']==off['first_timestamp'] and on['effective_convection_seed']==off['effective_convection_seed']
                        paired.append(dict(stage=stage,scenario=s,seed=seed,comparison=label,candidate_loss=on['loss'],reference_loss=off['loss'],relative_percent=100*(on['loss']/off['loss']-1)))
    csv_write('paired_effects.csv',paired)
    held=[]
    for s in HELDOUT:
        group=[r for r in records if r['stage']=='T4a' and r['scenario']==s]
        if len(group)==6:
            final=next(r for r in group if r['method']=='joint_economizer')
            best=min([r for r in group if r['method'] in METHODS[2:]],key=lambda r:r['loss'])
            held.append(dict(scenario=s,final_loss=final['loss'],best_starter=best['method'],best_starter_loss=best['loss'],relative_vs_best_starter=100*(final['loss']/best['loss']-1)))
    csv_write('heldout_comparison.csv',held)
    seed_summary=[]
    for s in (DEVELOPMENT[0],DEVELOPMENT[3]):
        checksum=[r['occupancy_checksum'] for r in records if r['stage']=='T3' and r['scenario']==s and r['method']=='joint_economizer' and r['variant']=='default']
        for comp in ('online_vs_frozen','final_vs_tuned'):
            vals=[p['relative_percent'] for p in paired if p['stage']=='T3' and p['scenario']==s and p['comparison']==comp]
            if len(vals)==3:
                seed_summary.append(dict(scenario=s,comparison=comp,n=3,mean_relative=statistics.fmean(vals),sample_std=statistics.stdev(vals),occupancy_streams_differ=len(set(checksum))>1))
    csv_write('seed_summary.csv',seed_summary)
    csv_write('long_horizon.csv',[dict(method=r['method'],scenario=r['scenario'],**b) for r in records if r['stage']=='T4b' for b in r['weekly_blocks']])
    summary={'complete_runs':len(records),'expected_runs':48,'complete_steps':sum(r['steps'] for r in records),'expected_steps':89280,'T1_pair_count':sum(p['stage']=='T1' for p in paired),'T4a_complete_cases':len(held),'T3_seed_summaries':len(seed_summary),'T4b_complete_runs':sum(r['stage']=='T4b' for r in records)}
    if len(records)==48:
        assert summary['T1_pair_count']==8 and len(held)==2 and len(seed_summary)==4 and summary['T4b_complete_runs']==2
        assert all(r['occupancy_streams_differ'] for r in seed_summary),'Occupancy seeds did not change streams'
    atomic(OUT/'analysis_status.json',summary)
    lines=['# Remaining complete evidence','',f"Audited complete runs: {len(records)}/48; steps: {summary['complete_steps']}/89280.",'','Results are interim until all jobs and audits finish. No tuning or Word edits.','']
    t1=[p['relative_percent'] for p in paired if p['stage']=='T1']
    if t1:lines.append(f'T1: {sum(v< -1e-10 for v in t1)}/{len(t1)} online wins; mean paired change {statistics.fmean(t1):+.6f}%.')
    for h in held:lines.append(f"Held-out {h['scenario']}: final {h['final_loss']:.9f}; strongest starter {h['best_starter']}; delta {h['relative_vs_best_starter']:+.4f}%.")
    lines+=['','See tables/all_runs.csv, paired_effects.csv, heldout_comparison.csv, seed_summary.csv, long_horizon.csv.','Public-training-building holdout is not a hidden-competition evaluation. Three seeds give descriptive variability, not a broad statistical guarantee.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n','utf-8')

def execute(j,pl,root=OUT):
    assert_source(pl)
    for item in pl['assets'][j['scenario']]:
        if digest(ROOT/item['path'])!=item['sha256']:raise RuntimeError('Config/asset drift: '+item['path'])
    directory=root/'runs'/run_id(j);directory.mkdir(parents=True,exist_ok=True)
    attempt=directory/f'attempt-{len(list(directory.glob("attempt-*")))+1:03d}';attempt.mkdir()
    protocol={**j,'identity':identity(j,pl),'source_hashes':pl['source_hashes'],'config_dependencies':pl['assets'][j['scenario']]}
    atomic(attempt/'protocol.json',protocol)
    config=ROOT/'smart_buildings/training_scenarios'/j['scenario']/'config.gin'
    cmd=[sys.executable,str(ROOT/'experiments/evaluate_remaining_evidence.py'),'--run-id',run_id(j),'--stage',j['stage'],'--method',j['method'],'--variant',j['variant'],'--scenario',j['scenario'],'--config',str(config),'--steps',str(j['steps']),'--process-seed',str(j['process_seed']),'--occupancy-seed',str(j['occupancy_seed']),'--output',str(attempt)]
    with (attempt/'stdout.log').open('w') as stdout,(attempt/'stderr.log').open('w') as stderr:
        process=subprocess.run(cmd,cwd=ROOT,stdout=stdout,stderr=stderr)
    if process.returncode:raise RuntimeError(f'{attempt}: worker exited {process.returncode}; see stderr.log')
    return audit(attempt,j)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    pl=plan()
    if args.preflight:
        smoke=[]
        for m in METHODS:
            smoke.append(dict(stage='SMOKE',scenario=HELDOUT[0],method=m,variant='default',steps=2,occupancy_seed=17321,process_seed=20261205))
        smoke.append(dict(stage='SMOKE',scenario=HELDOUT[0],method='joint_economizer',variant='theta_frozen',steps=4,occupancy_seed=17322,process_seed=20261205))
        with futures.ThreadPoolExecutor(max_workers=2) as pool: result=list(pool.map(lambda j:execute(j,pl,OUT/'preflight'),smoke))
        atomic(OUT/'preflight.json',{'passed':True,'jobs':len(result),'steps':sum(r['steps'] for r in result),'methods':METHODS,'variant':'theta_frozen checked'})
        print('PREFLIGHT PASSED',flush=True);return
    if not args.run:print(json.dumps({'jobs':len(pl['jobs']),'steps':sum(j['steps'] for j in pl['jobs'])}));return
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    frozen=OUT/'plan_frozen.json'
    if frozen.exists():
        old=json.loads(frozen.read_text());assert old==pl,'Frozen plan/source changed; do not mix revisions'
    else:
        for name in pl['source_hashes']:
            dest=OUT/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
        for assets in pl['assets'].values():
            for item in assets:
                dest=OUT/'source_snapshot'/item['path'];dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():shutil.copy2(ROOT/item['path'],dest)
        atomic(OUT/'environment.json',environment_fingerprint(ROOT))
        atomic(frozen,pl)
    records=[];pending=[]
    for j in pl['jobs']:
        found=None
        if args.resume:
            for a in sorted((OUT/'runs'/run_id(j)).glob('attempt-*'),reverse=True):
                if (a/'summary.json').exists() and json.loads((a/'protocol.json').read_text())['identity']==identity(j,pl):
                    try:found=audit(a,j);break
                    except (AssertionError,KeyError,ValueError):pass
        if found:records.append(found)
        else:pending.append(j)
    active={};started=time.time();error=None
    atomic(OUT/'runner_identity.json',{'pid':os.getpid(),'started_utc':datetime.utcnow().isoformat(),'python':sys.executable})
    atomic(OUT/'suite_status.json',{'status':'running','complete_jobs':len(records),'total_jobs':48,'active_jobs':[],'pending_jobs':len(pending),'phase':'starting workers'})
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        while active or pending:
            stop=(OUT/'STOP_AFTER_CURRENT').exists()
            while len(active)<2 and pending and not stop:
                j=pending.pop(0);active[pool.submit(execute,j,pl)]=j
            if not active:break
            ready,_=futures.wait(active,timeout=20,return_when=futures.FIRST_COMPLETED)
            for f in ready:
                j=active.pop(f)
                try:records.append(f.result());analyze(records)
                except Exception as exc:error=repr(exc);pending.clear();atomic(OUT/'failure.json',{'job':j,'error':error});break
            atomic(OUT/'suite_status.json',{'status':'error' if error else 'running','complete_jobs':len(records),'total_jobs':48,'active_jobs':[run_id(j) for j in active.values()],'pending_jobs':len(pending),'elapsed_seconds':time.time()-started,'updated_utc':datetime.utcnow().isoformat(),'error':error})
            if error:break
    analyze(records)
    final='complete' if len(records)==48 and not error else ('error' if error else 'stopped_after_current')
    atomic(OUT/'suite_status.json',{'status':final,'complete_jobs':len(records),'total_jobs':48,'elapsed_seconds':time.time()-started,'error':error})
    if error:raise RuntimeError(error)

if __name__=='__main__':main()
