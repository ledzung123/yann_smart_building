"""Replay frozen development v1r to audit plant cost vs measured energy/carbon.

No simulator steps or changed controller. Reward internals are diagnostic only:
they must not be copied into a submitted policy as hidden input assumptions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
from smart_buildings.baselines.paper_v1r_control import AIR_CAPACITY


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def powers(plan, temp, outside, members):
    fan = chill = reheat = 0.
    for a, idx in enumerate(members):
        volume = plan['capacity'][idx].sum() / AIR_CAPACITY
        mixed = plan['recirc'][a]*temp[idx].mean()+(1-plan['recirc'][a])*outside[a]
        fan += volume*plan['pressure'][a]*(2-plan['recirc'][a])/.9
        supply = min(mixed, plan['sat'][a])
        chill += AIR_CAPACITY*volume*max(mixed-supply, 0)/3.5
        reheat += np.sum(plan['capacity'][idx]*np.maximum(plan['discharge'][idx]-supply, 0))
    return np.array([fan, chill, reheat])


def errors(predicted, measured):
    result = {}
    for lag in (0, 1, 2):
        p, m = (predicted[:-lag], measured[lag:]) if lag else (predicted, measured)
        result[str(lag)] = {'mae_w': float(np.abs(p-m).mean()),
                           'signed_mean_error_w': float((p-m).mean()),
                           'mean_prediction_w': float(p.mean()), 'mean_meter_w': float(m.mean())}
    return result


def audit(cache, frozen):
    protocol = json.loads((cache/'protocol.json').read_text())
    saved = json.loads((cache/'summary.json').read_text())
    assert saved['status']=='complete' and saved['mode']=='paper_v1r' and saved['stage']=='development'
    assert saved['protocol_sha256']==digest(cache/'protocol.json')
    for source, expected in frozen.items():
        assert protocol['source_hashes'][source]==expected and digest(ROOT/source)==expected
    building, weather = saved['case'].split('/')
    config = ROOT/'smart_buildings/training_scenarios'/building/weather/'config.gin'
    for source, expected in protocol['source_hashes'].items():
        if 'smart_control' in Path(source).parts or Path(source).name=='config.gin':
            assert digest(ROOT/source)==expected
    env = load_hybrid_environment(config)
    env.metrics_path = None
    try:
        env.reset()
        meta = create_building_meta_data(env, config.parent)
        meta['occupancy_normalization_constant'] = env.occupancy_normalization_constant
        assert meta['occupancy_normalization_constant']==0
        policy = PaperV1RPolicy(meta, env.action_spec())
        reward = env.reward_function
        # Scorer internals here are strictly offline diagnostic ground truth.
        electric, gas = reward._electricity_energy_cost, reward._natural_gas_energy_cost
        max_e, max_g = reward._max_electricity_rate, reward._max_natural_gas_rate
        weights = reward.weights
        weight_sum = sum(weights.values())
        we, wc = weights['energy_cost_weight']/weight_sum, weights['carbon_emission_weight']/weight_sum
    finally:
        env.close()
    capture = {}
    original = policy.core.finish
    def finish(context, plan):
        capture.update(context=context, plan=plan)
        return original(context, plan)
    policy.core.finish = finish
    rc = pd.read_csv(cache/'reward_components.csv')
    steps = saved['steps']
    assert len(rc)==steps
    predicted, metered, gas_loss, ratios, idle, water = [], [], [], [], [], []
    reweighted, ranking_changed, predicted_saving = 0, 0, 0.
    off_run = 0
    started = time.perf_counter()
    trace_hash = digest(cache/'public_interface.npz')
    with np.load(cache/'public_interface.npz', allow_pickle=False) as trace:
        assert len(trace['observations'])==steps
        for k, obs in enumerate(trace['observations']):
            action = policy.get_action(obs)
            for key, saved_key in (('continuous_action','continuous'),('discrete_action','discrete')):
                np.testing.assert_array_equal(action[key], trace[saved_key][k])
            context, plan = capture['context'], capture['plan']
            state, temp = context['state'], context['current']
            members = policy.core.interface.members
            power = powers(plan,temp,state['outside'],members)
            row = rc.iloc[k]
            # simulator.reward_info bills [current_timestamp, current+step].
            # Tracker labels the reward with that current timestamp, not its end.
            start = pd.Timestamp(row.timestamp)
            end = start+pd.Timedelta(minutes=5)
            ec = electric.cost(start,end,1.)
            gc = gas.cost(start,end,1.)
            eg = electric.carbon(start,end,1.)
            gg = gas.carbon(start,end,1.)
            de, dc = ec*max_e+gc*max_g, eg*max_e+gg*max_g
            pe, pg = row.electricity_energy_cost/ec, row.natural_gas_energy_cost/gc
            np.testing.assert_allclose(pe*eg+pg*gg,row.carbon_emitted,rtol=3e-6,atol=1e-6)
            marginal_e, marginal_g = we*ec/de+wc*eg/dc, we*gc/de+wc*gg/dc
            ratio = marginal_e/marginal_g
            predicted.append(power)
            metered.append([pe,pg])
            gas_loss.append(we*row.natural_gas_energy_cost/de+wc*(pg*gg)/dc)
            ratios.append(ratio)
            off = not np.any(plan['running']) and plan['pump']==0
            off_run = off_run+1 if off else 0
            idle.append(off_run>=12)
            water.append(state['water'])
            # Same candidate set and constraint penalty: only score weighting varies.
            clock = policy.last_diagnostics
            if clock['occupied'] and not clock['trim']:
                for a, idx in enumerate(members):
                    if not plan['running'][a] or not np.any(context['hi_kw'][idx]<0):
                        continue
                    costs, actual_costs = [], []
                    for sat in (285.,287.,289.,291.,293.):
                        returned, outside = temp[idx].mean(),state['outside'][a]
                        recirc = .7
                        if outside<returned-1:
                            recirc=float(np.clip(1-(returned-sat)/(returned-outside),0,.7))
                        candidate=policy.core.plant._group(temp[idx],state['full_capacity'][idx],outside,
                            max(state['water'],310.),context['lo_kw'][idx],context['hi_kw'][idx],sat,recirc)
                        volume=candidate['capacity'].sum()/AIR_CAPACITY
                        mixed=recirc*returned+(1-recirc)*outside
                        e=volume*candidate['pressure']*(2-recirc)/.9+AIR_CAPACITY*volume*max(mixed-sat,0)/3.5
                        g=float(np.sum(candidate['capacity']*np.maximum(candidate['discharge']-min(mixed,sat),0)))
                        penalty=1e6*np.maximum(candidate['heat_kw']-context['hi_kw'][idx],0).sum()
                        costs.append(candidate['cost'])
                        actual_costs.append(ratio*e+g+penalty)
                    i,j=int(np.argmin(costs)),int(np.argmin(actual_costs))
                    assert (285.,287.,289.,291.,293.)[i]==plan['sat'][a]
                    reweighted+=1
                    ranking_changed+=int(i!=j)
                    predicted_saving+=max(0.,actual_costs[i]-actual_costs[j])*marginal_g
            if (k+1)%720==0:
                print(f"Plant audit {saved['case']}: {k+1}/{steps}",flush=True)
    predicted, metered, idle, water = np.asarray(predicted),np.asarray(metered),np.asarray(idle),np.asarray(water)
    gas_loss=np.asarray(gas_loss)
    total_loss=float(-rc.agent_reward.sum())
    wp=we*rc.normalized_energy_cost.to_numpy()+wc*rc.normalized_carbon_emission.to_numpy()
    result={'case':saved['case'],'steps':steps,'stage':'development','exact_action_matches':steps,
        'prediction_vs_meter_lag_audit':{'electric_fan_plus_cooling_no_pump':errors(predicted[:,:2].sum(axis=1),metered[:,0]),
                                       'gas_reheat_only_no_tank_or_standby':errors(predicted[:,2],metered[:,1])},
        'mean_predicted_fan_w':float(predicted[:,0].mean()),'mean_predicted_cooling_w':float(predicted[:,1].mean()),
        'mean_predicted_reheat_w':float(predicted[:,2].mean()),'mean_metered_gas_w':float(metered[:,1].mean()),
        'sustained_all_off_steps_after_12_commands':int(idle.sum()),
        'sustained_all_off_gas_loss_share_of_total_loss':float(gas_loss[idle].sum()/total_loss),
        'sustained_all_off_mean_gas_w':float(metered[idle,1].mean()) if idle.any() else None,
        'sustained_all_off_mean_water_k':float(water[idle].mean()) if idle.any() else None,
        'gas_loss_share_of_total_loss':float(gas_loss.sum()/total_loss),
        'energy_carbon_share_of_total_loss':float(wp.sum()/total_loss),
        'exact_scorer_electricity_to_gas_marginal_weight_min_max':[float(min(ratios)),float(max(ratios))],
        'cooling_occupied_ahu_decisions_checked':reweighted,'sat_choice_changed_by_exact_weight':ranking_changed,
        'counterfactual_same_state_estimated_loss_saving_share':float(predicted_saving/total_loss),
        'public_energy_or_water_observation_fields':[n for n in meta['observation_field_names'] if any(s in n for s in ('power','energy_rate','consumption','water_temperature'))],
        'public_metadata_contains_reward_or_tariff':any(any(s in key for s in ('reward','tariff','price')) for key in meta),
        'source_protocol_sha256':digest(cache/'protocol.json'),'source_trace_sha256':trace_hash,
        'reward_csv_sha256':digest(cache/'reward_components.csv'),'cache':cache.relative_to(ROOT).as_posix(),
        'wall_seconds':time.perf_counter()-started}
    assert digest(cache/'public_interface.npz')==trace_hash
    print(json.dumps({k:v for k,v in result.items() if k not in ('public_energy_or_water_observation_fields','prediction_vs_meter_lag_audit')},indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output file')
    frozen=json.loads((ROOT/'submission/paper_v1r/manifest.json').read_text())['source_hashes']
    cases=[audit(ROOT/'results/paper_v1r'/p,frozen) for p in ('step5_long/fairbanks_1','step5_long/phoenix_5',
                                                           'step6_building2/fairbanks_2','step6_building2/phoenix_6')]
    for source,expected in frozen.items():
        assert digest(ROOT/source)==expected
    report={'status':'complete','source_hashes':frozen,'analysis_sha256':digest(Path(__file__)),
            'new_simulator_steps':0,'validation_or_confirmation_used':False,'cases':cases,
            'limitations':['Different horizons are reported separately; no pooled loss comparison.',
                'Metered powers are reconstructed from scorer tariffs offline; reward internals are not policy inputs.',
                'Predicted power uses commanded flow and model temperatures, not exact simulator return temperatures.',
                'Lag 0/1/2 are all reported; no best-lag selection claim.',
                'Reheat-only gas estimate omits tank dynamics and standby. Idle gas is measured cost, not guaranteed recoverable saving.',
                'Reweighted SAT savings are same-state surrogate estimates, not closed-loop score gains.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'Saved {args.output}',flush=True)


if __name__=='__main__':
    main()
