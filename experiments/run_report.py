"""One runner for the five report milestones and starter baselines. No tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import gin
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smart_buildings import evaluate as ev
from smart_buildings.baselines.transfer_policy import METHODS, TransferPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policies', nargs='+', choices=tuple(METHODS) + ('bang_bang', 'fixed_setpoint', 'pid', 'pid_water', 'all_off'), default=list(METHODS))
    parser.add_argument('--scenarios', nargs='+', required=True, help='e.g. building_train_1/atlanta_2')
    parser.add_argument('--steps', type=int, default=864)
    parser.add_argument('--seed', type=int, default=20261205)
    parser.add_argument('--occupancy-seed', type=int)
    parser.add_argument('--water350', action='store_true', help='Demand-only water-setpoint ablation')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/new_runs')
    args = parser.parse_args()
    if args.steps <= 0 or (args.water350 and args.policies != ['demand']):
        parser.error('Positive steps required; --water350 requires --policies demand')
    original_loader = ev.load_hybrid_environment

    def loader(config):
        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config_file(str(config))
            if args.occupancy_seed is not None:
                gin.bind_parameter('randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed', args.occupancy_seed)
        return ev.hybrid_action_environment.HybridActionEnvironment()

    ev.load_hybrid_environment = loader
    try:
        for scenario in args.scenarios:
            config = (ROOT / 'smart_buildings/training_scenarios' / scenario).resolve()
            if not config.is_relative_to(ROOT / 'smart_buildings/training_scenarios'):
                raise ValueError('Scenario must be inside training_scenarios')
            for method in args.policies:
                label = method + ('_water350' if args.water350 else '')
                out = args.output / scenario / f'{label}_n{args.steps}_s{args.seed}_o{args.occupancy_seed}'
                out.mkdir(parents=True, exist_ok=True)
                protocol = dict(method=method, variant='water350' if args.water350 else 'default',
                                scenario=scenario, steps=args.steps, process_seed=args.seed,
                                occupancy_seed_override=args.occupancy_seed,
                                config_sha256=hashlib.sha256((config / 'config.gin').read_bytes()).hexdigest(),
                                policy_sha256=hashlib.sha256((ROOT / 'smart_buildings/baselines/transfer_policy.py').read_bytes()).hexdigest())
                if (out / 'result.json').exists():
                    saved = json.loads((out / 'result.json').read_text(encoding='utf-8'))
                    if saved['protocol'] != protocol:
                        raise RuntimeError(f'Existing run uses different code/configuration: {out}')
                    print(f'[skip completed] {out}', flush=True)
                    continue
                random.seed(args.seed); np.random.seed(args.seed)
                instances = []
                def factory(meta, spec):
                    obj = TransferPolicy(meta, spec, method=method, water350=args.water350) if method in METHODS else ev.POLICY_MAP[method](meta, spec)
                    instances.append(obj)
                    return obj
                print(f'[start] {scenario}/{label}, {args.steps} steps', flush=True)
                result = ev.evaluate_policy_for_config(out, config, label, factory, args.steps, False)
                if result['total_steps'] != args.steps:
                    raise RuntimeError('Incomplete rollout: do not use as matched evidence')
                obj = instances[-1]
                while hasattr(obj, '_controller'):
                    obj = obj._controller
                errors = getattr(obj, 'controller_errors', 0) + getattr(obj, 'stats', {}).get('guarded_steps', 0)
                fixes = getattr(getattr(obj, '_sanitize', None), 'fixes', {})
                if errors or any(fixes.values()):
                    raise RuntimeError(f'Policy fallback/sanitizer activated: {errors}, {fixes}')
                (out / 'result.json').write_text(json.dumps(dict(protocol=protocol, result=result), indent=2), encoding='utf-8')
    finally:
        ev.load_hybrid_environment = original_loader


if __name__ == '__main__':
    main()
