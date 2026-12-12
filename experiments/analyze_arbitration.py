"""Audit and tabulate the three-branch Arbitration experiment; no simulation."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/arbitration_paired'
def main():
    rows=[];groups={}
    for path in OUT.glob('building*/*/*_n864/result.json'):
        x=json.loads(path.read_text('utf-8'));p=x['protocol'];m=x['metrics'];d=x['diagnostics']
        assert p['steps']==m['steps']==864
        assert d['parity_actions']==36 and d['fallbacks']==0 and not any(d['sanitizer_fixes'].values())
        with zipfile.ZipFile(path.parent/'rewards.zip') as z:raw=z.read('reward_components.csv')
        assert hashlib.sha256(raw).hexdigest()==x['raw_sha256']
        rc=list(csv.DictReader(io.StringIO(raw.decode())))
        assert len(rc)==864
        for metric,column,weight in [('comfort_loss','normalized_productivity_regret',-.6),('energy_loss','normalized_energy_cost',.2),('carbon_loss','normalized_carbon_emission',.2)]:
            value=weight*sum(float(r[column]) for r in rc)/864
            assert abs(value-m[metric])<1e-10
        assert abs(m['mean_loss']-sum(m[k] for k in ('comfort_loss','energy_loss','carbon_loss')))<1e-7
        assert hashlib.sha256((ROOT/'submission/smart-buildings-arbitration.ipynb').read_bytes()).hexdigest()==p['notebook_sha256']
        groups.setdefault(p['scenario'],{})[p['branch']]=x
        if p['branch']!='hbd':
            rows.append(dict(scenario=p['scenario'],branch=p['branch'],**m,**{k:d[k] for k in ('flow_selected','hbd_selected','dispatches','mean_action_ms')}))
    assert len(groups)==2 and len(rows)==4,'Suite not complete'
    comparisons=[]
    for case,g in groups.items():
        assert set(g)=={'flow','hbd','arbitration'}
        for field in ('seed','occupancy_seed','steps','config_sha256','notebook_sha256','runner_sha256'):
            assert len({x['protocol'][field] for x in g.values()})==1,(case,field)
        assert len({x['pairing_sha256'] for x in g.values()})==1,'Occupancy/timestamps differ'
        # HBD-only remains a technical control, outside the six-notebook report.
        for ref in ('flow',):
            a=g['arbitration']['metrics'];b=g[ref]['metrics']
            comparisons.append(dict(scenario=case,reference=ref,loss_reduction_percent=100*(b['mean_loss']-a['mean_loss'])/b['mean_loss'],
              **{'delta_'+k:a[k]-b[k] for k in ('mean_loss','comfort_loss','energy_loss','carbon_loss')}))
    for name,data in [('summary.csv',rows),('paired_comparisons.csv',comparisons)]:
        with (OUT/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (OUT/'audit.json').write_text(json.dumps(dict(passed=True,runs=6,pairing_verified=True,raw_rewards_verified=True,action_parity_steps_per_run=36),indent=2),encoding='utf-8')
    print(json.dumps(comparisons,indent=2))
if __name__=='__main__':main()
