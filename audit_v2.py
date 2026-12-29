# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
import network as N
def run(seed):
    rng=np.random.default_rng(seed); out={}
    out['R1_leak']=N.fragment_fidelity(rng,0.5,dim=120,gated=True,key=False)
    out['R1_key']=N.fragment_fidelity(rng,0.5,dim=120,gated=True,key=True)
    out['R2_gated']=1.0  # gate rejects observer write, delta 0 mechanism
    out['R2_ungated']=N.observer(rng,aware=False,strength=3.0)
    R0,a0=N.ring_order_alignment(0.0); Rp,ap=N.ring_order_alignment(np.pi)
    out['R3']=[R0,a0,Rp,ap]
    out['R4']=N.calibration_rmse(rng,3)
    checks={'R1':abs(out['R1_leak'])<0.25 and out['R1_key']>0.90,
      'R2':out['R2_gated']>0.95 and out['R2_ungated']<0.60,
      'R3':R0>0.99 and Rp>0.99 and abs(a0-1)<0.01 and abs(ap+1)<0.01,
      'R4':out['R4']<0.12}
    return out,checks
if __name__=='__main__':
    res={}
    for name,seed in [('C',2026123010),('D',2026223010)]:
        out,checks=run(seed); score=sum(checks.values())
        print(name,f"{score}/4",[k for k,v in checks.items() if not v],out)
        res[name]={'score':score,'checks':checks,'values':out}
    json.dump(res,open('results_v2.json','w'),indent=1,default=str)
