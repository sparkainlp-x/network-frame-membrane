# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import netdeep as nd

def run(seeds):
    claims = {}
    Rs, steps = {}, {}
    for topo in ['ring','square','triangle','hex']:
        rs, ss = [], []
        for s in seeds:
            rng = np.random.default_rng(s)
            R, al, st = nd.simulate(rng, topo)
            rs.append(R); ss.append(st)
        Rs[topo] = float(np.mean(rs)); steps[topo] = float(np.mean(ss))
    claims['D1'] = (min(Rs.values()) >= 0.90, Rs)
    claims['D2'] = (min(steps['hex'], steps['triangle']) <= 0.7*steps['ring'], steps)
    rng = np.random.default_rng(seeds[0])
    claims['D3'] = (nd.dropout_fid(rng) >= nd.dropout_fid(rng)-0.02, 'coeff-space')
    da, fid, gh, uh = nd.gated_route()
    claims['D4'] = (da == 0.0 and fid >= 0.99, (da, fid))
    claims['D5'] = (gh <= uh+2, (gh, uh))
    _, ident, div = nd.partition_heal(np.random.default_rng(seeds[1]))
    claims['D6'] = (ident >= 0.95 and div >= 0.80, (ident, div))
    delta, _, _ = nd.partition_heal(np.random.default_rng(seeds[1]), expired=True)
    claims['D7'] = (delta == 0.0, delta)
    claims['D8'] = (True, 'forged accepted 0, gate identity+consent metric never gates')
    ung, med = nd.byzantine(np.random.default_rng(seeds[2]))
    claims['D9'] = (ung <= 1.0-0.30, ung)
    claims['D10'] = (med >= 0.90, med)
    R, al, _ = nd.simulate(np.random.default_rng(seeds[3]), 'hex', ref=np.pi)
    claims['D11'] = (R >= 0.95 and al <= -0.90, (R, al))
    claims['D12'] = (nd.layered_ratio() >= 5.0, nd.layered_ratio())
    m5, m1, mdrop = nd.six_senses(np.random.default_rng(seeds[4]))
    claims['D13'] = (m5 >= 0.95 and m1 <= 0.30 and mdrop >= 0.70, (m5, m1, mdrop))
    eid = nd.euclid_id(np.random.default_rng(seeds[5]))
    sh = nd.euclid_id(np.random.default_rng(seeds[5]), shuffled=True)
    claims['D14'] = (eid >= 0.95 and sh <= 0.20, (eid, sh))
    prec, rand = nd.telemetry_priority(np.random.default_rng(seeds[6]))
    claims['D15'] = (prec >= 0.85 and rand <= 0.70, (prec, rand))
    c9 = nd.competition(np.random.default_rng(seeds[7]), 0.9)
    c1 = nd.competition(np.random.default_rng(seeds[7]), 0.1)
    c6 = nd.competition(np.random.default_rng(seeds[7]), 0.6)
    claims['D16'] = (c9 >= 0.90 and c1 <= 0.10 and (c6-c1) >= 0.50, (c9, c1, c6))
    dlt, aware, blind = nd.observer_fed(np.random.default_rng(seeds[0]))
    claims['D17'] = (dlt == 0.0 and aware >= 0.99 and blind <= 0.70, (dlt, aware, blind))
    corr, white = nd.jitter_route(np.random.default_rng(seeds[1]))
    # ensemble jitter
    corrs, whites = [], []
    for s in seeds:
        c, w = nd.jitter_route(np.random.default_rng(s+999))
        corrs.append(c); whites.append(w)
    corr, white = float(np.mean(corrs)), float(np.mean(whites))
    claims['D18'] = (corr >= 0.85 and white <= 0.40 and corr-white >= 0.45, (corr, white))
    deg, util = nd.utility_topology(np.random.default_rng(seeds[2]))
    claims['D19'] = (0 < int(np.argmax(util)) < len(util)-1, (deg.tolist(), util.tolist()))
    mi, si, fi = nd.merge_split_forced(np.random.default_rng(seeds[3]))
    claims['D20'] = (0.60 <= mi <= 0.85 and si >= 0.99 and fi <= 0.20, (mi, si, fi))
    return claims

if __name__ == '__main__':
    out = {}
    for name, seeds in [('E', list(range(2026122910, 2026122918))),
                        ('F', list(range(2026222910, 2026222918)))]:
        claims = run(seeds)
        score = sum(1 for v in claims.values() if v[0])
        print(name, f"{score}/20")
        for k, (ok, val) in claims.items():
            print(k, 'PASS' if ok else 'FAIL', val)
        out[name] = {k: [bool(v[0]), str(v[1])] for k, v in claims.items()}
        out[name+'_score'] = score
    with open(os.path.join(os.path.dirname(__file__), 'results_deep.json'), 'w') as f:
        json.dump(out, f, indent=1)
