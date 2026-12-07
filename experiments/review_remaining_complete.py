"""Post-run audit of the frozen 48-run suite. No simulation or raw mutation."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
from datetime import datetime,timedelta
from run_remaining_evidence import OUT,ROOT,audit,identity,run_id

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    plan=json.loads((OUT/'plan_frozen.json').read_text())
    issues=[];drift=[];records=[]
    for name,digest in plan['source_hashes'].items():
        for kind,path in [('snapshot',OUT/'source_snapshot'/name),('current',ROOT/name)]:
            if not path.exists() or sha(path)!=digest:drift.append({'kind':kind,'path':name})
    for scenario,assets in plan['assets'].items():
        for asset in assets:
            for kind,path in [('snapshot',OUT/'source_snapshot'/asset['path']),('current',ROOT/asset['path'])]:
                if not path.exists() or sha(path)!=asset['sha256']:drift.append({'kind':kind,'path':asset['path']})
    for job in plan['jobs']:
        try:
            directory=OUT/'runs'/run_id(job)
            attempts=sorted(directory.glob('attempt-*'))
            attempt=attempts[-1]
            protocol=json.loads((attempt/'protocol.json').read_text())
            assert protocol['identity']==identity(job,plan),'identity mismatch'
            assert protocol['source_hashes']==plan['source_hashes'],'source mismatch'
            assert protocol['config_dependencies']==plan['assets'][job['scenario']],'assets mismatch'
            record=audit(attempt,job)
            summary=json.loads((attempt/'summary.json').read_text())
            assert summary['requested_steps']==job['steps']
            assert summary['process_seed']==job['process_seed']
            start=datetime.fromisoformat(record['first_timestamp'])-timedelta(minutes=5)
            assert datetime.fromisoformat(record['last_timestamp'])-start==timedelta(minutes=5*job['steps'])
            with (attempt/'reward_components.csv').open() as f:reward=list(csv.DictReader(f))
            assert abs(sum(float(r['agent_reward']) for r in reward)-summary['total_reward'])<1e-7
            with (attempt/'action_trace.csv').open() as f:actions=list(csv.DictReader(f))
            assert len({r['step'] for r in actions})==len(actions)
            assert not (attempt/'stderr.log').read_text().strip(),'nonempty worker stderr'
            records.append(record)
        except Exception as exc:issues.append({'job':job,'error':repr(exc)})
    groups={}
    for r in records:
        key=(r['stage'],r['scenario'],r['occupancy_seed'])
        groups.setdefault(key,[]).append(r)
    for key,rr in groups.items():
        assert len({r['occupancy_checksum'] for r in rr})==1,('paired occupancy mismatch',key)
        assert len({(r['first_timestamp'],r['last_timestamp'],r['effective_convection_seed']) for r in rr})==1,('paired timing or convection mismatch',key)
    result={'passed':len(records)==48 and not issues and not drift,'complete_runs':len(records),'steps':sum(r['steps'] for r in records),'issues':issues,'source_asset_drift':drift,'paired_occupancy_streams_match':True,'raw_files_modified':False}
    t1=[];hold=[];long=[]
    for key,rr in groups.items():
        stage,scenario,seed=key
        by={(r['method'],r['variant']):r for r in rr}
        if stage=='T1':
            on=by['joint_economizer','default'];off=by['joint_economizer','theta_frozen']
            t1.append(100*(on['loss']/off['loss']-1))
        if stage in ('T4a','T4b'):
            on=by['joint_economizer','default'];tuned=by['thermal_interval_tuned','default']
            item={'scenario':scenario,'final_loss':on['loss'],'tuned_loss':tuned['loss'],'final_vs_tuned_percent':100*(on['loss']/tuned['loss']-1)}
            (hold if stage=='T4a' else long).append(item)
    result.update(T1_wins=sum(v<0 for v in t1),T1_mean_percent=statistics.fmean(t1),heldout_final_vs_tuned=hold,long_horizon_final_vs_tuned=long)
    (OUT/'postrun_review.json').write_text(json.dumps(result,indent=2),'utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
