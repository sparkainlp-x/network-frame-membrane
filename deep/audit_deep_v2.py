# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import netdeep as nd

def byz_mag(rng, frac, trials=200):
    mags, meds = [], []
    for _ in range(trials):
        n = 40; k = int(n*frac)
        vals = rng.normal(0, 0.1, n); vals[:k] = np.pi + rng.normal(0, 0.1, k)
        mags.append(abs(np.mean(np.exp(1j*vals))))
        meds.append(np.cos(np.median(vals)))
    return float(np.mean(mags)), float(np.mean(meds))

def run(seeds):
    steps = {}
    for topo in ['ring','triangle','hex']:
        ss = []
        for s in seeds:
            _, _, st = nd.simulate(np.random.default_rng(s), topo, Kn=0.2, steps=2000)
            ss.append(st)
        steps[topo] = float(np.mean(ss))
    r1 = min(steps['hex'], steps['triangle']) <= 0.85*steps['ring']
    mag25, med25 = byz_mag(np.random.default_rng(seeds[0]), 0.25)
    mag40, _ = byz_mag(np.random.default_rng(seeds[1]), 0.40)
    Rs = {}
    for topo in ['ring','hex']:
        rs = []
        for s in seeds:
            R, _, _ = nd.simulate(np.random.default_rng(s), topo, Kn=0.0, steps=800)
            rs.append(R)
        Rs[topo] = float(np.mean(rs))
    claims = {
        'R1': (r1, steps),
        'R2': (mag25 <= 0.60 and med25 >= 0.90, (mag25, med25)),
        'R3': (mag40 <= 0.30, mag40),
        'R4': (Rs['hex'] >= Rs['ring']-0.02, Rs),
    }
    return claims

if __name__ == '__main__':
    out = {}
    for name, seeds in [('G', list(range(2026123010, 2026123018))),
                        ('H', list(range(2026223010, 2026223018)))]:
        claims = run(seeds)
        score = sum(1 for v in claims.values() if v[0])
        print(name, f"{score}/4")
        for k, (ok, val) in claims.items():
            print(k, 'PASS' if ok else 'FAIL', val)
        out[name] = {k: [bool(v[0]), str(v[1])] for k, v in claims.items()}
        out[name+'_score'] = score
    with open(os.path.join(os.path.dirname(__file__), 'results_deep_v2.json'), 'w') as f:
        json.dump(out, f, indent=1)
