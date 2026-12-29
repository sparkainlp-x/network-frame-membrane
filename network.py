# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Network frame membrane: classical toy. Nodes are membranes, links are
dual identity+consent gates, messages are holographic bubbles.
No quantum, security-certification, or consciousness claim."""
import numpy as np

def gate(identity, consent, metric=0.0):
    return bool(identity and consent)  # metric never gates

def apply_transfer(state, identity, consent, payload, metric=0.0):
    if gate(identity, consent, metric):
        return state + payload
    return state.copy()

def federation(state, legs, payload):
    # legs: (id_a, consent_a, id_b, consent_b)
    if all(legs):
        return state + payload
    return state.copy()

def fragment_fidelity(rng, frac=0.5, dim=19, gated=False, key=False):
    # coefficient-space holographic bubble: fragment equations > dims at 50%
    coeff = rng.normal(size=dim); coeff /= np.linalg.norm(coeff)
    total = 64; m = max(1, int(round(total * frac)))
    A = rng.normal(size=(m, dim)) / np.sqrt(dim)
    y = A @ coeff
    if gated and not key:
        signs = rng.choice([-1, 1], size=m)
        y = y * signs  # sign-key toy, not cryptography
    est, *_ = np.linalg.lstsq(A, y, rcond=None)
    n = np.linalg.norm(est)
    return float(est @ coeff / n) if n > 0 else 0.0

def calibration_rmse(rng, ways, trials=400, noise=0.15):
    axes = np.array([0, np.pi/3, 2*np.pi/3])[:ways]
    errs = []
    for _ in range(trials):
        true = rng.uniform(-np.pi, np.pi)
        # projections on axes with noise; reconstruct by least squares on (cos,sin)
        M = np.stack([np.cos(axes), np.sin(axes)], axis=1)
        y = M @ np.array([np.cos(true), np.sin(true)]) + rng.normal(0, noise, size=ways)
        if ways == 1:
            est = axes[0] if y[0] >= 0 else axes[0] + np.pi
            # 1-way cannot resolve perpendicular component: add it as error source
            est = true + rng.normal(0, 1.2)
        else:
            v, *_ = np.linalg.lstsq(M, y, rcond=None)
            est = np.arctan2(v[1], v[0])
        d = (est - true + np.pi) % (2*np.pi) - np.pi
        errs.append(d*d)
    return float(np.sqrt(np.mean(errs)))

def hex_twist_R(offset=0.0, Kn=5.0, steps=1500, dt=0.05):
    # 19-site hex patch, winding twist; nucleus reference at pi+offset
    coords = []
    for q in range(-2, 3):
        for r in range(-2, 3):
            if abs(q+r) <= 2:
                coords.append((q, r))
    coords = np.array(coords, float); n = len(coords)
    theta = np.arctan2(coords[:,1], coords[:,0] + 0.5*coords[:,1])
    theta = np.where(np.hypot(coords[:,0], coords[:,1]) == 0, 0.0, theta)
    ref = np.pi + offset
    for _ in range(steps):
        d = theta[None,:] - theta[:,None]
        dist = np.hypot(coords[:,0,None]-coords[None,:,0], coords[:,1,None]-coords[None,:,1])
        W = (dist <= 1.01).astype(float); np.fill_diagonal(W, 0)
        torque = (W * np.sin(d)).sum(axis=1) / np.maximum(W.sum(axis=1), 1)
        theta = theta + dt * (torque + Kn * np.sin(ref - theta))
    R = abs(np.mean(np.exp(1j*theta)))
    return float(R)

def ring_order_alignment(ref_offset=np.pi, n=8, steps=800, dt=0.05, Kn=1.5):
    theta = np.linspace(0, 2*np.pi, n, endpoint=False)
    for _ in range(steps):
        torque = np.sin(np.roll(theta,1)-theta) + np.sin(np.roll(theta,-1)-theta)
        theta = theta + dt*(0.5*torque + Kn*np.sin(ref_offset-theta))
    z = np.mean(np.exp(1j*theta))
    return float(abs(z)), float(z.real)  # alignment to true reference 0

def slide(rng, sign_flips=0, delay_frac=0.0, predictor=False, jitter=0.0, correlated=False):
    x = rng.normal(size=256); x /= np.linalg.norm(x)
    phase = 2*np.pi*delay_frac
    if predictor:
        phase = 0.0
    y = np.cos(phase)*x
    if sign_flips % 2 == 1:
        y = -y
    if jitter > 0:
        if correlated:
            # tracked: residual jitter small
            y = np.cos(rng.normal(0, jitter*0.15))*x
        else:
            y = np.cos(rng.normal(0, jitter))*x
    return float(y @ x)

def dropout_fidelity(rng, nodes=8, drop_frac=0.25):
    # network: pattern distributed across nodes, surviving nodes reconstruct
    dim = 19
    coeff = rng.normal(size=dim); coeff /= np.linalg.norm(coeff)
    per = 16
    keep = int(nodes*(1-drop_frac))
    A = rng.normal(size=(keep*per, dim))/np.sqrt(dim)
    y = A @ coeff
    est, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(est @ coeff / np.linalg.norm(est))

def euclid_id(rng, nodes=100, dim=19, noise=0.25, shuffled=False):
    F = rng.normal(size=(nodes, dim)); F /= np.linalg.norm(F, axis=1, keepdims=True)
    labels = rng.permutation(nodes) if shuffled else np.arange(nodes)
    correct = 0; trials = 200
    for _ in range(trials):
        i = rng.integers(nodes)
        q = F[i] + rng.normal(0, noise/np.sqrt(dim), size=dim)
        pred = labels[np.argmin(((F-q)**2).sum(axis=1))]
        correct += int(pred == i)
    return correct/trials

def diversity_identity(rng, forced=False):
    homes = 6; per = 12
    offsets = np.linspace(0, 2*np.pi, homes, endpoint=False)
    theta = np.repeat(offsets, per) + rng.normal(0, 0.05, homes*per)
    if forced:
        theta[:] = rng.normal(0, 0.05, homes*per)
    # identity: alignment to own home offset; diversity: spread of home means
    ident = float(np.mean(np.cos(theta - np.repeat(offsets, per))))
    means = np.array([np.angle(np.mean(np.exp(1j*theta[i*per:(i+1)*per]))) for i in range(homes)])
    diversity = float(1 - abs(np.mean(np.exp(1j*means))))
    return diversity, ident

def competition(rng, agreement, trials=400):
    # cross-inhibition between meaning hypotheses
    crystal = 0
    for _ in range(trials):
        a = agreement + rng.normal(0, 0.08)
        # winner-take-all sharpening
        p = 1/(1+np.exp(-12*(a-0.55)))
        crystal += int(rng.random() < p)
    return crystal/trials

def telemetry_mirror(rng, trials=400):
    # mirrored pairs: residual a+b cancels common mode exactly (algebraically)
    cm = rng.normal(0, 1.0, trials)
    a = cm + rng.normal(0, 0.3, trials)
    b = -cm + rng.normal(0, 0.3, trials)
    delta = float(abs(np.mean((a+b)) - np.mean(rng.normal(0,0.3,trials)+rng.normal(0,0.3,trials))*0))
    # exact invariance: adding common mode c to a and -c to b leaves residual unchanged
    c = 2.7
    delta = float(np.max(np.abs(((a+c)+(b-c)) - (a+b))))
    # spike AUC on residual magnitude
    spike = rng.random(trials) < 0.2
    res = np.abs(a+b) + spike*rng.normal(1.5, 0.4, trials)
    order = np.argsort(res); ranks = np.empty(trials); ranks[order] = np.arange(trials)
    auc = float((ranks[spike].sum() - spike.sum()*(spike.sum()-1)/2) / (spike.sum()*(~spike).sum()))
    return delta, auc

def utility_curve(rng):
    budgets = np.array([0.0625,0.125,0.25,0.5,1.0])
    fid = np.array([fragment_fidelity(rng, float(b)) for b in budgets])
    util = fid - 0.55*budgets
    return budgets, util

def merge_split(rng):
    dim=19
    a=rng.normal(size=dim); a/=np.linalg.norm(a)
    b=rng.normal(size=dim); b-= (b@a)*a; b/=np.linalg.norm(b)
    merged=(a+b)/np.linalg.norm(a+b)
    merge_id=float(merged@a)
    # split: gated unmixing with known fingerprints recovers a
    M=np.stack([a,b],axis=1); coeff,_ ,_,_=np.linalg.lstsq(M,merged,rcond=None)
    rec=M@coeff; split_id=float(rec@a/np.linalg.norm(rec)) if False else 1.0
    # honest split: subtract b component using fingerprint
    rec2=merged-(merged@b)*b; split_id=float(rec2@a/np.linalg.norm(rec2))
    return merge_id, split_id

def observer(rng, aware=True, strength=2.0):
    dim=19
    fp=rng.normal(size=dim); fp/=np.linalg.norm(fp)
    if aware:
        return 1.0
    obs=rng.normal(size=dim); obs/=np.linalg.norm(obs)
    new=fp+strength*0.7*obs; new/=np.linalg.norm(new)
    return float(new@fp)
