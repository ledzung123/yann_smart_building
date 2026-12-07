"""Rerun only four preheat-off jobs with non-invasive trigger instrumentation."""
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/report_strengthening_corrected'

def run(job):
    previous=sorted(job.glob('attempt-*'))[-1]
    protocol=json.loads((previous/'protocol.json').read_text('utf-8'))
    number=max(int(p.name.split('-')[-1]) for p in job.glob('attempt-*'))+1
    attempt=job/f'attempt-{number:03d}';attempt.mkdir()
    protocol.pop('protocol_sha256',None)
    protocol['followup']='preheat trigger/request logging; no control formula change'
    for path in protocol['source_sha256']:
        protocol['source_sha256'][path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    protocol['protocol_sha256']=hashlib.sha256(json.dumps(protocol,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (attempt/'protocol.json').write_text(json.dumps(protocol,indent=2),'utf-8')
    command=[sys.executable,str(ROOT/'experiments/evaluate_strengthening.py'),
        '--run-id',protocol['run_id'],'--stage','T2','--method','joint_economizer',
        '--variant','adaptive_preheat_off','--scenario',protocol['scenario'],
        '--config',str(ROOT/protocol['config']),'--steps','864','--process-seed','20261205',
        '--occupancy-seed','17321','--output',str(attempt),'--progress-interval','72']
    with (attempt/'stdout.log').open('w') as stdout,(attempt/'stderr.log').open('w') as stderr:
        result=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr)
    if result.returncode:raise RuntimeError(f'{attempt}: return code {result.returncode}')
    summary=json.loads((attempt/'summary.json').read_text())
    before=json.loads((previous/'summary.json').read_text())
    delta=summary['loss']-before['loss']
    if abs(delta)>1e-10:raise RuntimeError(f'Logging-only rerun changed loss: {attempt} delta={delta}')
    return {'scenario':protocol['scenario'],'previous':str(previous),'attempt':str(attempt),'loss':summary['loss'],'loss_difference':delta,'control_parity':True}

def main():
    snapshot=OUT/'source_snapshot/preheat-followup'
    snapshot.mkdir(exist_ok=True)
    for name in ('strengthening_variants.py','evaluate_strengthening.py','finish_strengthening_preheat.py'):
        shutil.copy2(ROOT/'experiments'/name,snapshot/name)
    jobs=sorted((OUT/'runs').glob('T2__joint_economizer__adaptive_preheat_off__*'))
    assert len(jobs)==4
    done=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run,j) for j in jobs]):
            done.append(future.result())
            (OUT/'validation/preheat_followup.json').write_text(json.dumps({'complete':len(done)==4,'runs':done},indent=2),'utf-8')
            print(json.dumps(done[-1]),flush=True)

if __name__=='__main__':main()
