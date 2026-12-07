"""Rebuild Tier-D tables from raw rewards and compare published tables; no simulation."""
import argparse
import csv
import io
import json
import math
import statistics
import zipfile
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'results/report_final_evidence')
    parser.add_argument('--output', type=Path, default=ROOT/'results/report_final_rebuild')
    args = parser.parse_args(); root = args.root.resolve(); out = args.output.resolve()
    if out == root: raise ValueError('Use a separate output directory')
    out.mkdir(parents=True, exist_ok=True)
    records=[]; problems=[]; keys=('loss','comfort_loss','energy_loss','carbon_loss')
    with zipfile.ZipFile(root/'raw-evidence.zip') as archive:
        for folder in sorted((root/'runs').glob('*/attempt-001')):
            protocol=json.loads((folder/'protocol.json').read_text('utf-8'))
            summary=json.loads((folder/'summary.json').read_text('utf-8'))
            raw=folder/'reward_components.csv'
            if raw.exists(): rows=list(csv.DictReader(io.StringIO(raw.read_text('utf-8-sig'))))
            else:
                with archive.open(raw.relative_to(root).as_posix()) as stream:
                    rows=list(csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8-sig')))
            run=protocol['run_id']
            if len(rows)!=protocol['steps'] or len(rows)!=summary['steps']: problems.append([run,'step_count'])
            if [int(r['step']) for r in rows]!=list(range(1,len(rows)+1)): problems.append([run,'step_order'])
            if any(not math.isfinite(float(v)) for r in rows for k,v in r.items() if k!='timestamp'): problems.append([run,'nonfinite'])
            if max(abs(float(r['loss'])-sum(float(r[k]) for k in keys[1:])) for r in rows)>1e-6: problems.append([run,'decomposition'])
            record={k:protocol[k] for k in ('run_id','stage','method','variant','scenario','steps')}
            for key in keys:
                record[key]=statistics.fmean(float(r[key]) for r in rows)
                if not math.isclose(record[key],summary[key],rel_tol=1e-10,abs_tol=1e-10): problems.append([run,'summary_'+key])
            runtime=summary['runtime_seconds']
            for dest,source in [('whole_run_seconds','whole_run'),('policy_inference_seconds','policy_inference_total'),('environment_creation_seconds','environment_creation'),('rollout_seconds','rollout_total')]: record[dest]=runtime[source]
            records.append(record)
    if len(records)!=14: problems.append(['coverage',f'expected 14, got {len(records)}'])
    all_runs=pd.DataFrame(records)
    ranking=all_runs[all_runs.stage=='BASE7'][['scenario','method','loss']].copy()
    ranking['rank']=ranking.groupby('scenario')['loss'].rank(method='min').astype(int)
    ranking=ranking.sort_values(['scenario','rank'])
    pairs=[]
    for scenario, group in all_runs[all_runs.stage=='ML'].groupby('scenario'):
        default=group[group.variant=='default'].iloc[0]; frozen=group[group.variant=='theta_frozen'].iloc[0]
        row=dict(stage='ML',method=default['method'],scenario=scenario,default_variant='default',other_variant='theta_frozen',default_loss=default.loss,variant_loss=frozen.loss,loss_delta_variant_minus_default=frozen.loss-default.loss,relative_change_percent=100*(frozen.loss/default.loss-1))
        for component in ('comfort','energy','carbon'): row[component+'_delta']=frozen[component+'_loss']-default[component+'_loss']
        pairs.append(row)
    rebuilt={'all_runs.csv':all_runs,'baseline_ranking.csv':ranking,'paired_effects.csv':pd.DataFrame(pairs)}
    comparisons={}
    for name,frame in rebuilt.items():
        frame.to_csv(out/name,index=False)
        old=pd.read_csv(root/'tables'/name)
        index={'all_runs.csv':['run_id'],'baseline_ranking.csv':['scenario','method'],'paired_effects.csv':['stage','method','scenario']}[name]
        try:
            pd.testing.assert_frame_equal(frame[old.columns].sort_values(index).reset_index(drop=True),old.sort_values(index).reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-10)
            comparisons[name]='match'
        except AssertionError as error:
            comparisons[name]=str(error); problems.append(['table_mismatch',name])
    report={'passed':not problems,'runs':len(records),'steps':sum(r['steps'] for r in records),'raw_reward_checks':True,'table_comparisons':comparisons,'issues':problems,'scope':'Raw rewards, summary means and Tier-D tables; not a hidden-test or causal validity certificate.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps(report,indent=2))
    return int(bool(problems))
if __name__=='__main__': raise SystemExit(main())
