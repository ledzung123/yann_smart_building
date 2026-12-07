"""Low-I/O theta-only intervention for the frozen full-evidence suite."""
import json
from pathlib import Path
from types import MethodType
import numpy as np

SUPPORTED_VARIANTS=('default','theta_frozen')

class ThetaAudit:
    def __init__(self,policy,output):
        self.model=policy._controller._controller.core.adapter.model
        self.prior=self.model.theta.copy();self.calls=0;self.processed=0
        self.covariance_changed=0;self.output=Path(output)
        original=self.model.fit_transition
        def fit(instance,*args,**kwargs):
            cov=instance.cov.copy();counts=instance.accepted_updates.copy()
            valid=original(*args,**kwargs)
            instance.theta[:]=self.prior
            self.calls+=1;self.processed+=int(np.sum(instance.accepted_updates-counts))
            self.covariance_changed+=int(np.count_nonzero(np.any(instance.cov!=cov,axis=(1,2))))
            if not np.isfinite(instance.theta).all():raise RuntimeError('Nonfinite frozen theta')
            return valid
        self.model.fit_transition=MethodType(fit,self.model)
    def snapshot(self):
        result={'theta_frozen':True,'fit_calls':self.calls,'processed_zone_transitions':self.processed,
                'covariance_changed_zone_transitions':self.covariance_changed,
                'theta_max_move':float(np.max(abs(self.model.theta-self.prior))),
                'covariance_disturbance_counts_retained':True,'trace_timing_audited':False}
        assert result['theta_max_move']==0
        (self.output/'learning_audit.json').write_text(json.dumps(result,indent=2),'utf-8')
        return result
    def close(self):pass

def apply_variant(policy,variant,output):
    if variant=='default':return {'monitor':None,'status':'unmodified'}
    if variant=='theta_frozen':return {'monitor':ThetaAudit(policy,output),'status':'theta_only_frozen'}
    raise ValueError(f'Unsupported variant {variant}')
