# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import netdeep as nd
rng = np.random.default_rng(1)
assert nd.adjacency('ring').shape == (36, 36)
R, al, _ = nd.simulate(np.random.default_rng(2), 'hex', ref=np.pi)
assert R > 0.95 and al < -0.9
assert nd.gated_route()[0] == 0.0
assert nd.partition_heal(rng, expired=True)[0] == 0.0
assert nd.layered_ratio() > 5
deg, util = nd.utility_topology(rng)
assert 0 < int(np.argmax(util)) < len(util)-1
print('deep tests 6/6')
