# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
import network as N
def run(seed):
    rng=np.random.default_rng(seed); out={}
    out['S1_key']=N.fragment_fidelity(rng,0.5,dim=19,gated=True,key=True)
    out['S1_leak']=N.fragment_fidelity(rng,0.5,dim=120,gated=True,key=False)
    R0,a0=N.ring_order_alignment(0.0,Kn=3.0,steps=2000)
    Rp,ap=N.ring_order_alignment(np.pi,Kn=3.0,steps=2000)
    out['S2']=[R0,a0,Rp,ap]
    out['S3']=N.calibration_rmse(rng,3,noise=0.12)
    out['S4_ungated']=N.observer(rng,aware=False,strength=3.0)
    checks={'S1':out['S1_key']>0.90 and abs(out['S1_leak'])<0.25,
      'S2':R0>0.99 and Rp>0.99 and abs(a0-1)<0.01 and abs(ap+1)<0.01,
      'S3':out['S3']<0.12,'S4':out['S4_ungated']<0.60}
    return out,checks
if __name__=='__main__':
    res={}
    for name,seed in [('E',2026123110),('F',2026223110)]:
        out,checks=run(seed); score=sum(checks.values())
        print(name,f"{score}/4",[k for k,v in checks.items() if not v],out)
        res[name]={'score':score,'checks':checks,'values':out}
    json.dump(res,open('results_v3.json','w'),indent=1,default=str)
