# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, network as N
def test_gate():
    assert N.gate(True,True,0.0) and not N.gate(True,False,0.99)
def test_federation():
    s=np.zeros(3); p=np.ones(3)
    assert np.all(N.federation(s,(True,True,True,False),p)==s)
    assert np.all(N.federation(s,(True,True,True,True),p)==p)
def test_order_not_meaning():
    R,a=N.ring_order_alignment(np.pi); assert R>0.99 and a<-0.99
def test_euclid():
    rng=np.random.default_rng(1); assert N.euclid_id(rng)>0.9
def test_telemetry():
    rng=np.random.default_rng(2); d,auc=N.telemetry_mirror(rng); assert d<1e-9 and auc>0.9
if __name__=='__main__':
    for f in [test_gate,test_federation,test_order_not_meaning,test_euclid,test_telemetry]:
        f(); print(f.__name__,'ok')
    print('5/5')
