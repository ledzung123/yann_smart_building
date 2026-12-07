"""Read-only checks of rollout evidence; no simulator or policy execution.

Writes a separate integrity review, preserving the run files.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/report_final_evidence'


def main():
    records, issues, trace_checks = [], [], []
    for folder in sorted((DATA / 'runs').glob('*/attempt-001')):
        protocol = json.loads((folder / 'protocol.json').read_text('utf-8'))
        summary = json.loads((folder / 'summary.json').read_text('utf-8'))
        with (folder / 'reward_components.csv').open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        errors = []
        if len(rows) != protocol['steps'] or len(rows) != summary['steps']:
            errors.append('row_count')
        if [int(r['step']) for r in rows] != list(range(1, len(rows)+1)):
            errors.append('step_sequence')
        numeric = [k for k in rows[0] if k != 'timestamp']
        if any(not math.isfinite(float(r[k])) for r in rows for k in numeric):
            errors.append('nonfinite')
        max_residual = max(abs(float(r['loss']) - sum(float(r[k]) for k in ('comfort_loss', 'energy_loss', 'carbon_loss'))) for r in rows)
        if max_residual > 1e-6:
            errors.append('decomposition')
        for key in ('loss', 'comfort_loss', 'energy_loss', 'carbon_loss'):
            if abs(statistics.fmean(float(r[key]) for r in rows)-summary[key]) > 1e-10:
                errors.append('summary_'+key)
        hashes = dict(protocol['source_sha256'])
        hashes.update({r['path']: r['sha256'] for r in protocol['config_dependencies']})
        drift = [name for name, digest in hashes.items() if not (ROOT/name).exists() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest]
        if drift:
            errors.append('current_file_drift')
        records.append({'run': protocol['run_id'], 'rows': len(rows), 'errors': errors, 'max_decomposition_residual': max_residual, 'drift': drift, 'seed': protocol['random_seed'], 'first': rows[0]['timestamp'], 'last': rows[-1]['timestamp']})
        if errors:
            issues.append({'run':protocol['run_id'], 'errors':errors})
        path = folder/'learning_trace.csv'
        if not path.exists():
            continue
        n = changed = cov_changed = dist_changed = accepted = bad_forecast = frozen_moved = unknown_times = 0
        sums = {p:[0.,0.,0.] for p in ('persistence','frozen_prior','online_rls')}
        with path.open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                n += 1
                before, after, prior = (json.loads(row[k]) for k in ('theta_before_json','theta_after_json','prior_snapshot_json'))
                changed += before != after
                cov_changed += row['covariance_before_json'] != row['covariance_after_json']
                dist_changed += row['disturbance_before_json'] != row['disturbance_after_json']
                frozen_moved += max(abs(a-b) for a,b in zip(after,prior)) > 1e-12 if protocol['variant']=='theta_frozen' else 0
                unknown_times += row['issued_step']=='-1' or row['target_step']=='-1'
                if row['valid'].lower()!='true':
                    continue
                accepted += 1
                phi = json.loads(row['phi_json'])
                label = float(row['measured_delta_json'])
                online = sum(a*b for a,b in zip(before,phi))
                frozen = sum(a*b for a,b in zip(prior,phi))
                bad_forecast += abs(online-float(row['structural_forecast_json'])) > 1e-10
                for name,pred in (('persistence',0),('frozen_prior',frozen),('online_rls',online)):
                    err=label-pred
                    sums[name][0]+=abs(err); sums[name][1]+=err*err; sums[name][2]+=err
        metrics = {p:{'mae':s[0]/accepted,'rmse':math.sqrt(s[1]/accepted),'bias':s[2]/accepted} for p,s in sums.items()}
        trace_checks.append({'run':protocol['run_id'],'rows':n,'valid':accepted,'theta_changed_rows':changed,'cov_changed_rows':cov_changed,'disturbance_changed_rows':dist_changed,'frozen_prior_moved_rows':frozen_moved,'forecast_mismatch_rows':bad_forecast,'unknown_step_rows':unknown_times,'metrics':metrics})
    review={'scope':'Independent read-only review of Tier 1 raw runs, not a simulation rerun','runs':len(records),'steps':sum(r['rows'] for r in records),'issues':issues,'rollouts':records,'learning_traces':trace_checks,'limitations':['Learning trace issued_step and target_step are -1; no timestamp-linked forecast issuance audit is possible.', 'Learning rows lack an explicit zone id; no per-zone forecast MAE is claimed.', 'Existing analyzer audit status and missing_evidence lists are hard-coded, not sufficient integrity checks by themselves.','Replay uses pre-fit theta on accepted controller-conditioned transitions, not independent holdout.']}
    (DATA/'integrity_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps({'runs':review['runs'],'steps':review['steps'],'issues':issues,'traces':[{k:v for k,v in r.items() if k!='metrics'} for r in trace_checks]},ensure_ascii=False))


if __name__=='__main__':
    main()
