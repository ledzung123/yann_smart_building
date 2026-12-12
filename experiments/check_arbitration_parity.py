"""Check direct Python integration against the retained notebook, no fitting/tuning."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import gin,numpy as np
from smart_buildings import evaluate as ev
from smart_buildings.baselines import transfer_policy as tp
from arbitration_evidence import classes
def main():
    os.chdir(ROOT)
    cases=[]
    for case in ('building_train_1/atlanta_2','building_train_1/fairbanks_1'):
        random.seed(20261205);np.random.seed(20261205);gin.clear_config()
        cfg=ROOT/'smart_buildings/training_scenarios'/case
        gin.parse_config_file(str(cfg/'config.gin'))
        with gin.unlock_config():gin.bind_parameter('randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed',17321)
        env=ev.hybrid_action_environment.HybridActionEnvironment();env.metrics_path=None;env._occupancy_normalization_constant=125.
        meta=ev.create_building_meta_data(env,cfg);ref=classes()['arbitration'](meta,env.action_spec())
        live=tp.TransferPolicy(meta,env.action_spec(),method='arbitration')
        tracker=ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False);tracker.reset();obs=tracker.last_obs
        for i in range(144):
            a=live.get_action(obs);b=ref.get_action(obs)
            for k in a:assert np.array_equal(a[k],b[k]),(case,i,k)
            obs,_,term,trunc,_=tracker.step(ev.validate_action(a,env.action_spec()))
            assert not (term or trunc)
        for controller in (ref,live._controller):
            assert controller.controller_errors==0 and controller.stats.get('guarded_steps',0)==0
            assert not any(controller._sanitize.fixes.values())
        cases.append(dict(scenario=case,steps=144,exact_action_match=True));print(cases[-1],flush=True)
    out=ROOT/'results/arbitration_paired/integration_parity.json'
    out.write_text(json.dumps(dict(passed=True,cases=cases,policy_sha256=hashlib.sha256(Path(tp.__file__).read_bytes()).hexdigest(),notebook_sha256=hashlib.sha256((ROOT/'submission/smart-buildings-arbitration.ipynb').read_bytes()).hexdigest()),indent=2),encoding='utf-8')
if __name__=='__main__':main()
