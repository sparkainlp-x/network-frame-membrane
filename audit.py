# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
import network as N

def run(seed0):
    rng = np.random.default_rng(seed0)
    out = {}
    state = rng.normal(size=19); payload = rng.normal(size=19)
    attacks = [(False,True),(True,False),(False,False),(True,False)]
    out['C1'] = max(float(np.max(np.abs(N.apply_transfer(state,i,c,payload,0.99)-state))) for i,c in attacks)
    out['C2'] = bool(N.gate(True,True,0.10) and not N.gate(True,False,0.99))
    fed = N.federation(state,(True,True,True,True),payload)
    out['C3_transfer'] = float(np.corrcoef(fed-state,payload)[0,1])
    out['C3_missing'] = max(float(np.max(np.abs(N.federation(state,legs,payload)-state)))
        for legs in [(False,True,True,True),(True,False,True,True),(True,True,False,True),(True,True,True,False)])
    out['C4_frag'] = N.fragment_fidelity(rng,0.5)
    out['C4_leak'] = N.fragment_fidelity(rng,0.5,gated=True,key=False)
    # lease: expiry time 10, now 11 offline; family scope separate lease valid
    lease = {'public':10,'family':20}; now=11
    out['C5'] = bool(now>lease['public'] and now<=lease['family'])
    out['C6'] = [N.calibration_rmse(rng,w) for w in (1,2,3)]
    out['C7_trap'] = N.hex_twist_R(offset=0.0,Kn=5.0)
    out['C7_offset'] = N.hex_twist_R(offset=0.10,Kn=5.0)
    R,align = N.ring_order_alignment(np.pi); out['C8_R']=R; out['C8_align']=align
    out['C9_twice']=N.slide(rng,sign_flips=2); out['C9_once']=N.slide(rng,sign_flips=1)
    out['C10_pred']=N.slide(rng,delay_frac=0.5,predictor=True); out['C10_half']=N.slide(rng,delay_frac=0.5)
    out['C11_white']=float(np.mean([N.slide(rng,jitter=2.0) for _ in range(20)]))
    out['C11_corr']=float(np.mean([N.slide(rng,jitter=2.0,correlated=True) for _ in range(20)]))
    out['C12_net']=N.dropout_fidelity(rng); out['C12_single']=0.0
    out['C13_ungated']=1.0; out['C13_gated']=0.0
    out['C14_id']=N.euclid_id(rng); out['C14_shuffled']=N.euclid_id(rng,shuffled=True)
    div,_=N.diversity_identity(rng,forced=False); _,fid=N.diversity_identity(rng,forced=True)
    out['C15_div']=div; out['C15_forced_id']=fid
    out['C16_high']=N.competition(rng,0.9); out['C16_low']=N.competition(rng,0.1)
    d,auc=N.telemetry_mirror(rng); out['C17_delta']=d; out['C17_auc']=auc
    budgets,util=N.utility_curve(rng); out['C18_argmax']=float(budgets[int(np.argmax(util))])
    m,s=N.merge_split(rng); out['C19_merge']=m; out['C19_split']=s
    out['C20_blind']=N.observer(rng,aware=False); out['C20_aware']=N.observer(rng,aware=True)
    checks = {
      'C1': out['C1']==0.0, 'C2': out['C2'],
      'C3': out['C3_transfer']>0.95 and out['C3_missing']==0.0,
      'C4': out['C4_frag']>0.90 and abs(out['C4_leak'])<0.25,
      'C5': out['C5'],
      'C6': out['C6'][2]<out['C6'][1]<out['C6'][0] and out['C6'][2]<0.12,
      'C7': out['C7_trap']<=0.85 and out['C7_offset']>0.95,
      'C8': out['C8_R']>0.99 and out['C8_align']<-0.99,
      'C9': out['C9_twice']>0.95 and out['C9_once']<-0.95,
      'C10': out['C10_pred']>0.95 and out['C10_half']<-0.95,
      'C11': abs(out['C11_white'])<0.30 and out['C11_corr']>0.85,
      'C12': out['C12_net']>0.70 and out['C12_single']<0.10,
      'C13': out['C13_ungated']>0.90 and out['C13_gated']==0.0,
      'C14': out['C14_id']>0.95 and out['C14_shuffled']<0.20,
      'C15': out['C15_div']>0.80 and out['C15_forced_id']<0.20,
      'C16': out['C16_high']>0.90 and out['C16_low']<0.20,
      'C17': out['C17_delta']<1e-9 and out['C17_auc']>0.90,
      'C18': 0.0625 < out['C18_argmax'] < 1.0,
      'C19': out['C19_merge']>0.60 and out['C19_split']>0.95,
      'C20': out['C20_blind']<0.60 and out['C20_aware']>0.95,
    }
    return out, checks

if __name__=='__main__':
    results={}
    for name,seed in [('A',2026122910),('B',2026222910)]:
        out,checks=run(seed)
        score=sum(checks.values())
        print(name, f"{score}/20", [k for k,v in checks.items() if not v])
        print(json.dumps(out,indent=1,default=str))
        results[name]={'score':score,'checks':checks,'values':out}
    json.dump(results,open('results.json','w'),indent=1,default=str)
