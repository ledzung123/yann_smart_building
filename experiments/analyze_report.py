"""Audit retained raw rewards and export compact tables for the five-method report."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'results/evidence'
OUT = ROOT / 'results/tables'


def export(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for suite in ('report_suite', 'report_extension', 'report_remaining_complete'):
        base = EVIDENCE / suite
        table = list(csv.DictReader((base / 'selected_runs.csv').open(encoding='utf-8-sig', newline='')))
        checks = json.loads((base / 'raw-evidence-manifest.json').read_text(encoding='utf-8'))['files']
        hashes = {r['path']: r['sha256'] for r in checks}
        with zipfile.ZipFile(base / 'raw-evidence.zip') as z:
            for row in table:
                attempt = (row.get('attempt_path') or row.get('attempt')).replace('\\', '/')
                relative = attempt.split(f'results/{suite}/')[-1] if f'results/{suite}/' in attempt else attempt
                path = relative.rstrip('/') + '/reward_components.csv'
                raw = z.read(path)
                assert hashlib.sha256(raw).hexdigest() == hashes[path], path
                rewards = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
                n = len(rewards)
                assert n == int(row['steps']), (path, n, row['steps'])
                values = [float(r['agent_reward']) for r in rewards]
                assert all(math.isfinite(v) for v in values)
                loss = -math.fsum(values) / n
                assert abs(loss - float(row['loss'])) < 1e-8, (path, loss, row['loss'])
                weighted = math.fsum(-0.6 * float(r['normalized_productivity_regret']) +
                                     0.2 * float(r['normalized_energy_cost']) +
                                     0.2 * float(r['normalized_carbon_emission']) for r in rewards) / n
                assert abs(loss - weighted) < 1e-7, (path, loss, weighted)
                protocol_path = base / relative / 'protocol.json'
                protocol = json.loads(protocol_path.read_text(encoding='utf-8')) if protocol_path.exists() else {}
                all_rows.append(dict(suite=suite, method=row['method'], scenario=row.get('scenario') or row.get('case'),
                                     steps=n, stage=row['stage'], seed=row.get('process_seed') or row.get('random_seed') or protocol.get('random_seed'),
                                     occupancy_seed=row.get('effective_occupancy_seed') or protocol.get('effective_occupancy_seed') or 17321,
                                     mean_reward=-loss, mean_loss=loss, comfort_loss=float(row['comfort_loss']),
                                     energy_loss=float(row['energy_loss']), carbon_loss=float(row['carbon_loss']),
                                     raw_file=f'{suite}/raw-evidence.zip::{path}'))
    export('historical_comparisons.csv', all_rows)
    notebook_rows = []
    manifest = json.loads((ROOT / 'submission/manifest.json').read_text(encoding='utf-8'))
    for row in manifest['notebooks']:
        path = ROOT / 'submission' / row['filename']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        nb = json.loads(path.read_text(encoding='utf-8'))
        text = '\n'.join(''.join(o.get('text', [])) for c in nb['cells'] for o in c.get('outputs', []))
        total = re.findall(r"Total reward:.*?'agent_0':\s*([-+\d.eE]+)", text)
        steps = re.findall(r'over (\d+) steps', text)
        assert total and steps, f'Missing gateway evidence: {path}'
        reward, n = float(total[-1]), int(steps[-1])
        notebook_rows.append(dict(method=row['method'], total_reward=reward, steps=n, mean_reward=reward / n,
                                  source=row['filename'], evidence_kind='gateway_example_not_public_score'))
    export('gateway_five_methods.csv', notebook_rows)
    demand = json.loads((EVIDENCE / 'demand_3d_water/comparison.json').read_text(encoding='utf-8'))
    for label in ('flowmix', 'hybrid', 'hybrid_water350'):
        paths = list((EVIDENCE / 'demand_3d_water' / label).rglob('reward_components.csv'))
        assert len(paths) == 1
        rewards = list(csv.DictReader(paths[0].open(encoding='utf-8-sig', newline='')))
        expected = demand['results'][label]
        assert len(rewards) == expected['total_steps']
        assert abs(math.fsum(float(r['agent_reward']) for r in rewards) - expected['total_reward']) < 1e-8
    export('demand_water_ablation.csv', [dict(method=k, **{m: v[m] for m in ('total_reward', 'total_steps', 'avg_reward',
           'total_normalized_productivity_regret', 'total_normalized_energy_cost', 'total_normalized_carbon_emission')})
           for k, v in demand['results'].items() if k in ('flowmix', 'hybrid', 'hybrid_water350')])
    new_rows = []
    for path in sorted((ROOT / 'results/new_runs').rglob('result.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        p, r = payload['protocol'], payload['result']
        assert r['total_steps'] == p['steps']
        new_rows.append(dict(method=p['method'], variant=p['variant'], scenario=p['scenario'],
                             steps=p['steps'], process_seed=p['process_seed'],
                             occupancy_seed_override=p['occupancy_seed_override'],
                             mean_reward=r['avg_reward'], mean_loss=-r['avg_reward'],
                             source=str(path.relative_to(ROOT))))
    export('new_runs.csv', new_rows)
    audit = dict(historical_runs_verified=len(all_rows), notebook_gateway_logs_verified=len(notebook_rows),
                 demand_water_runs_verified=3,
                 raw_hashes_verified=True, reward_decomposition_verified=True,
                 note='Do not pool different scenarios, windows, seeds or stages; comparisons across versions are not single-mechanism ablations.')
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))


def verify_historical_policy(source, expected_ast_sha256):
    """Verify the old executable AST after isolating documented new methods.

    Never update historical run hashes or ignore edits inside old implementations.
    Restore only two descriptive docstrings before comparing the legacy AST.
    """
    import ast
    tree = ast.parse(source)
    def fingerprint(t):
        return hashlib.sha256(ast.dump(t, include_attributes=False).encode()).hexdigest()
    if fingerprint(tree) == expected_ast_sha256:
        return
    # Native-Flow adds an independent factory instance. Verify the legacy HBD
    # body exactly; only the optional, default-None override hook is reversible.
    native_keys = {'NATIVE_FLOW_MILD', '_NATIVE_HBD', 'NativeFlowImplementation',
                   'NativeFlowPolicy', 'METHODS:native_flow',
                   '_IMPLEMENTATIONS:native_flow', 'METHOD_POLICIES:native_flow'}
    def node_key(node):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                return t.id
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and isinstance(t.slice, ast.Constant):
                return t.value.id + ':' + str(t.slice.value)
        return getattr(node, 'name', None)
    found_native = [node_key(n) for n in tree.body if node_key(n) in native_keys]
    if found_native:
        assert len(found_native) == len(native_keys) and set(found_native) == native_keys
        tree.body = [n for n in tree.body if node_key(n) not in native_keys]
        factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_build_hbd')
        assert [a.arg for a in factory.args.args] == ['water350', 'regime_overrides']
        assert isinstance(factory.args.defaults[-1], ast.Constant) and factory.args.defaults[-1].value is None
        hook = ast.parse('''if regime_overrides is not None:
    for regime, values in regime_overrides.items():
        REGIME_PARAMS[regime].update(values)
''').body[0]
        matches = [n for n in factory.body if ast.dump(n) == ast.dump(hook)]
        assert len(matches) == 1, 'Unexpected legacy factory override hook'
        factory.body.remove(matches[0])
        factory.args.args.pop(); factory.args.defaults.pop()
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TransferPolicy')
        assert cls.body[0].value.value == 'Select one of the seven report milestones. Default remains Flow-Mix.'
        cls.body[0].value.value = 'Select one of the six report milestones. Default remains Flow-Mix.'
    # This verifies legacy equivalence only. New-method behavior is checked by
    # notebook parity and paired rollouts, not by stripping it from this tree.
    additions = {'_arbitration_class', 'ArbitrationImplementation', 'ArbitrationPolicy',
                 "METHODS:arbitration", "_IMPLEMENTATIONS:arbitration", "METHOD_POLICIES:arbitration"}
    found = set()
    kept = []
    for node in tree.body:
        key = getattr(node, 'name', None)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                key = target.id
            elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                  and isinstance(target.slice, ast.Constant) and target.slice.value == 'arbitration'):
                key = target.value.id + ':arbitration'
        if key in additions:
            assert key not in found, ('Duplicate extension', key)
            found.add(key)
        else:
            kept.append(node)
    assert found == additions, ('Unexpected extension structure', found)
    tree.body = kept
    assert tree.body[0].value.value.startswith('Six report methods;')
    tree.body[0].value.value = tree.body[0].value.value.replace('Six report methods;', 'Five report methods;', 1)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TransferPolicy')
    assert cls.body[0].value.value.startswith('Select one of the six report milestones.')
    cls.body[0].value.value = cls.body[0].value.value.replace('six report milestones', 'five report milestones', 1)
    assert fingerprint(tree) == expected_ast_sha256, 'Historical executable policy changed'


def analyze_completion():
    """Audit the fixed 12-run paired protocol; never combine smoke/partial runs."""
    base = ROOT / 'results/report_completion'
    runs = {}
    models = []
    prediction_summary = []
    reward_rows = {}
    def file_hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(base.glob('building*/*/*_n2016/result.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        p, m, d = payload['protocol'], payload['metrics'], payload['diagnostics']
        assert p['runner_sha256'] == file_hash(ROOT / 'experiments/complete_report_evidence.py')
        current_policy = ROOT / 'smart_buildings/baselines/transfer_policy.py'
        if p['policy_sha256'] != file_hash(current_policy):
            note = json.loads((base / 'protocol.json').read_text(encoding='utf-8'))['source_documentation_update']
            assert note['kind'] == 'comments_only'
            assert note['before_sha256'] == p['policy_sha256']
            verify_historical_policy(current_policy.read_text(encoding='utf-8-sig'), note['ast_sha256'])
        assert p['config_sha256'] == file_hash(ROOT / 'smart_buildings/training_scenarios' / p['scenario'] / 'config.gin')
        assert m['steps'] == p['steps'] == 2016
        with zipfile.ZipFile(path.parent / 'rewards.zip') as z:
            raw = z.read('reward_components.csv')
        assert hashlib.sha256(raw).hexdigest() == payload['reward_csv_sha256']
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
        assert len(rows) == 2016
        for row in rows:
            r, c, e, g = [float(row[k]) for k in ('agent_reward', 'normalized_productivity_regret', 'normalized_energy_cost', 'normalized_carbon_emission')]
            assert all(math.isfinite(v) for v in (r, c, e, g))
            assert abs(r - (0.6*c - 0.2*e - 0.2*g)) < 1e-7
        assert abs(math.fsum(float(r['agent_reward']) for r in rows) - m['total_reward']) < 1e-8
        assert abs(m['mean_loss'] - m['comfort_loss'] - m['energy_loss'] - m['carbon_loss']) < 1e-7
        assert d['fallbacks'] == 0
        if p['variant'] == 'hourly_off':
            assert d['feedback_zone_steps'] == 0
        key = (p['scenario'], p['variant'])
        assert key not in runs
        runs[key] = payload
        reward_rows[key] = rows
        if 'postwarmup_mae_K' in d:
            for i, (mae, n, shadow) in enumerate(zip(d['postwarmup_mae_K'], d['postwarmup_n_per_zone'], d['postwarmup_prior_shadow_mae_K'])):
                models.append(dict(scenario=p['scenario'], variant=p['variant'], zone_index=i,
                                   n=int(n), issued_forecast_mae_K=mae, prior_shadow_mae_K=shadow))
            counts = d['postwarmup_n_per_zone']
            total = math.fsum(counts)
            prediction_summary.append(dict(scenario=p['scenario'], variant=p['variant'],
                mae_K=math.fsum(a*n for a, n in zip(d['postwarmup_mae_K'], counts))/total,
                prior_shadow_mae_K=math.fsum(a*n for a, n in zip(d['postwarmup_prior_shadow_mae_K'], counts))/total,
                valid_zone_steps=int(total), min_samples_per_zone=int(min(counts)), max_samples_per_zone=int(max(counts)),
                note='After 288-step warmup; finite aligned labels with abs(delta_T)<3 K only; shadow shares trajectory and disturbance.'))
    paired = []
    for candidate, control in [('hourly_on', 'hourly_off'), ('demand', 'flow_mix'), ('theta_online', 'theta_frozen')]:
        cases = sorted(c for c, v in runs if v == candidate and (c, control) in runs)
        for case in cases:
            a, b = runs[case, candidate], runs[case, control]
            for k in ['config_sha256', 'policy_sha256', 'runner_sha256', 'steps', 'process_seed', 'occupancy_seed']:
                assert a['protocol'][k] == b['protocol'][k], (case, k)
            am, bm = a['metrics'], b['metrics']
            for left, right in zip(reward_rows[case, candidate], reward_rows[case, control]):
                assert left['timestamp'] == right['timestamp']
                assert left['total_occupancy'] == right['total_occupancy']
            item = dict(scenario=case, candidate=candidate, control=control,
                        candidate_loss=am['mean_loss'], control_loss=bm['mean_loss'],
                        loss_change_pct=100 * (am['mean_loss'] / bm['mean_loss'] - 1),
                        feedback_zone_steps=a['diagnostics']['feedback_zone_steps'],
                        candidate_action_ms=a['diagnostics']['mean_action_ms'], control_action_ms=b['diagnostics']['mean_action_ms'])
            for k in ['comfort_loss', 'energy_loss', 'carbon_loss', 'total_electricity_energy_cost', 'total_natural_gas_energy_cost']:
                item[k + '_delta'] = am[k] - bm[k]
            paired.append(item)
    def write(name, rows):
        if rows:
            with (base / name).open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write('paired_comparisons.csv', paired)
    write('prediction_by_zone.csv', models)
    write('prediction_summary.csv', prediction_summary)
    audit = dict(verified_runs=len(runs), matched_pairs=len(paired), complete=len(runs) == 12 and len(paired) == 6,
                 hashes_and_reward_identity_verified=True, negative_loss_change_is_better=True,
                 paired_timestamps_and_occupancy_verified=True, historical_policy_hashes_preserved=True,
                 current_source_compatibility_and_config_hashes_verified=True,
                 current_policy_sha256=file_hash(ROOT / 'smart_buildings/baselines/transfer_policy.py'),
                 per_step_reward_decomposition_verified=True,
                 interpretation='Frozen means theta/covariance only. Prior shadow MAE uses the online trajectory, not a separate controller. One seed per scenario, no population significance claim.')
    (base / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(dict(audit=audit, paired=paired), indent=2))

if __name__ == '__main__':
    import sys
    analyze_completion() if '--completion' in sys.argv else main()
