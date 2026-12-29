# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from netfix import gate_delta, routing, byzantine_median_mean
assert gate_delta(True,True)==1.0
assert gate_delta(True,False)==0.0
assert gate_delta(False,True)==0.0
rng=np.random.default_rng(1); assert routing(rng,True)>0.9
rng=np.random.default_rng(1); m,g=byzantine_median_mean(rng,0.25); assert m>0.95 and g<0.6
print('test_fix 5/5')
