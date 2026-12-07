"""Load the exact submitted algorithm locally without starting Kaggle's server.

Only the gateway Policy base is replaced. Controller code, presets, adapters and
cell order stay unchanged. Source notebooks and their saved outputs are never edited.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.util
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
SUBMITTED=ROOT/'submission/submitted'


class LocalPolicyBase:
    def __init__(self,building_meta_data,action_spec):
        self.building_meta_data=building_meta_data
        self.action_spec=action_spec


def load_policy(path):
    path=Path(path).resolve()
    ns={'__name__':'submitted_controller','__file__':str(path),
        'smart_buildings_inference_server':SimpleNamespace(Policy=LocalPolicyBase)}
    if path.suffix=='.py':
        # Normal policy modules are imported as Python, not treated as source
        # snippets. The legacy snapshots lack a gateway-independent entrypoint
        # and remain supported below ONLY as immutable comparison evidence.
        if path.name=='transfer_policy.py':
            name='local_transfer_'+hashlib.sha256(str(path).encode()).hexdigest()[:12]
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module
            try:spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(name,None)
                raise
            return module.TransferPolicy
        exec(compile(path.read_text(encoding='utf-8-sig'),str(path),'exec'),ns)
        return ns['TransferPolicy'] if 'METHOD_POLICIES' in ns else ns['PaperV1RPolicy']
    nb=json.loads(path.read_text(encoding='utf-8-sig'))
    loaded=0
    for i,c in enumerate(nb['cells']):
        if c['cell_type']!='code':continue
        src=''.join(c['source'])
        compile(src,f'{path.name}:cell{i}','exec')
        # The 15 archived notebooks use a separate bootstrap and launcher cell.
        if 'from kaggle_evaluation import smart_buildings_inference_server' in src:
            if 'class ' in src:raise ValueError('Bootstrap mixed with controller; review required')
            continue
        if 'SmartBuildingsInferenceServer(SubmissionPolicy).run(' in src:
            if 'class ' in src:raise ValueError('Launcher mixed with controller; review required')
            continue
        exec(compile(src,f'{path.name}:cell{i}','exec'),ns)
        loaded+=1
    if loaded<2 or 'SubmissionPolicy' not in ns:
        raise ValueError('Missing controller or exact submission adapter')
    return ns['SubmissionPolicy']


def verify_all():
    manifest=json.loads((SUBMITTED/'manifest.json').read_text(encoding='utf-8'))
    for row in manifest['notebooks']:
        p=SUBMITTED/row['filename']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],p
        load_policy(p)
    return len(manifest['notebooks'])


if __name__=='__main__':
    print(f'Verified hashes, code cells and local loading: {verify_all()}/15 notebooks')
