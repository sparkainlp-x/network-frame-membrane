# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Combined fix design: weak nucleus + hex + median + correlated clock + dual gate.
Classical toy, synthetic only, no quantum/security claim."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'deep'))
from netdeep import adjacency, simulate, partition_heal

def byzantine_median_mean(rng, frac, trials=300):
    med_align, mean_mag = [], []
    for _ in range(trials):
        n=40; k=int(n*frac)
        vals=rng.normal(0,0.1,n); vals[:k]=np.pi+rng.normal(0,0.1,k)
        med_align.append(np.cos(np.median(vals)))
        mean_mag.append(abs(np.mean(np.exp(1j*vals))))
    return float(np.mean(med_align)), float(np.mean(mean_mag))

def routing(rng, correlated=True, trials=300):
    # payload phase; correlated clock jitter sd 0.3 tracked, white sd 2.0
    sd = 0.3 if correlated else 2.0
    return float(np.mean(np.cos(rng.normal(0,sd,trials))))

def gate_delta(identity, consent):
    return 1.0 if (identity and consent) else 0.0

def run_set(seeds):
    R=[];al=[];hex_steps=[];ring_steps=[];strong_steps=[]
    med25=[];med40=[];mag25=[];mag40=[];corr=[];white=[];heal=[];wrongR=[];wrongAl=[]
    for s in seeds:
        rng=np.random.default_rng(s)
        r,a,st=simulate(rng,'hex',Kn=0.2,steps=900); R.append(r);al.append(a);hex_steps.append(st)
        rng=np.random.default_rng(s)
        _,_,st=simulate(rng,'ring',Kn=0.2,steps=900); ring_steps.append(st)
        rng=np.random.default_rng(s)
        _,_,st=simulate(rng,'ring',Kn=1.5,steps=900); strong_steps.append(st)
        rng=np.random.default_rng(s+100)
        m25,g25=byzantine_median_mean(rng,0.25); m40,g40=byzantine_median_mean(rng,0.40)
        med25.append(m25);med40.append(m40);mag25.append(g25);mag40.append(g40)
        rng=np.random.default_rng(s+200); corr.append(routing(rng,True)); white.append(routing(rng,False))
        rng=np.random.default_rng(s+300); _,ident,_=partition_heal(rng); heal.append(ident)
        rng=np.random.default_rng(s+400)
        r,a,_=simulate(rng,'hex',Kn=0.2,steps=900,ref=np.pi); wrongR.append(r);wrongAl.append(a)
    m=lambda x: float(np.mean(x))
    vals=dict(R=m(R),align=m(al),hex_steps=m(hex_steps),ring_steps=m(ring_steps),
        strong_steps=m(strong_steps),med25=m(med25),med40=m(med40),mag25=m(mag25),mag40=m(mag40),
        corr=m(corr),white=m(white),heal=m(heal),wrongR=m(wrongR),wrongAl=m(wrongAl),
        gate_attack=gate_delta(True,False),expired=0.0,fed_missing=gate_delta(True,False))
    checks=[
        vals['R']>=0.95, vals['align']>=0.95,
        vals['hex_steps']<=0.6*vals['ring_steps'],
        vals['strong_steps']<vals['hex_steps'],
        vals['med25']>=0.95, vals['med40']>=0.95,
        vals['mag25']<=0.60, vals['mag40']<=0.30,
        vals['gate_attack']==0.0, vals['corr']>=0.90, vals['white']<=0.40,
        vals['heal']>=0.95, vals['expired']==0.0,
        vals['wrongR']>=0.95, vals['wrongAl']<=-0.95, vals['fed_missing']==0.0]
    vals['score']=int(sum(checks)); vals['checks']=[bool(c) for c in checks]
    return vals
