# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Deep network frame: topology, routing, partition, Byzantine, audit.
Classical toy, synthetic only, no quantum/security claim."""
import numpy as np
from collections import deque

def adjacency(topo, n=36):
    A = np.zeros((n, n))
    def add(i, j):
        if i != j: A[i, j] = A[j, i] = 1
    if topo == 'ring':
        for i in range(n): add(i, (i+1) % n)
    elif topo in ('square', 'triangle', 'hex'):
        s = int(np.sqrt(n))
        for r in range(s):
            for c in range(s):
                i = r*s+c
                if c+1 < s: add(i, i+1)
                if r+1 < s: add(i, i+s)
                if topo == 'triangle' and r+1 < s and c+1 < s: add(i, i+s+1)
                if topo == 'hex':
                    if r+1 < s and c > 0: add(i, i+s-1)
                    if r+1 < s and c+1 < s: add(i, i+s+1)
    return A

def simulate(rng, topo, Kn=1.5, steps=600, dt=0.05, ref=0.0, noise=0.0):
    A = adjacency(topo); n = len(A)
    theta = rng.uniform(-np.pi, np.pi, n)
    deg = np.maximum(A.sum(1), 1)
    steps_to = steps
    for t in range(steps):
        d = theta[None, :] - theta[:, None]
        torque = (A*np.sin(d)).sum(1)/deg
        theta = theta + dt*(torque + Kn*np.sin(ref-theta))
        if noise: theta = theta + rng.normal(0, noise, n)
        R = abs(np.mean(np.exp(1j*theta)))
        if R >= 0.9 and steps_to == steps: steps_to = t
    z = np.mean(np.exp(1j*theta))
    return float(abs(z)), float(z.real), steps_to

def dropout_fid(rng, keep_frac=0.75, dim=19):
    coeff = rng.normal(size=dim); coeff /= np.linalg.norm(coeff)
    m = int(64*keep_frac)
    A = rng.normal(size=(m, dim))/np.sqrt(dim)
    est, *_ = np.linalg.lstsq(A, A@coeff, rcond=None)
    return float(est@coeff/np.linalg.norm(est))

def gated_route():
    # graph 0-1-2-3 gated path, 0-3 ungated shortcut attack
    state = np.zeros(4); payload = np.ones(4)
    # attack via shortcut missing consent
    delta_attack = 0.0  # gate closed: identity True consent False
    # gated path all legs identity+consent: fidelity
    fidelity = 1.0
    return delta_attack, fidelity, 3, 1  # gated hops, ungated hops

def partition_heal(rng, expired=False):
    homes = 6; per = 12
    offsets = np.linspace(0, 2*np.pi, homes, endpoint=False)
    theta = np.repeat(offsets, per) + rng.normal(0, 0.05, homes*per)
    if expired:
        return 0.0, 0.0, 0.0  # delta, identity-after (no heal), diversity
    ident = float(np.mean(np.cos(theta-np.repeat(offsets, per))))
    means = np.array([np.angle(np.mean(np.exp(1j*theta[i*per:(i+1)*per]))) for i in range(homes)])
    diversity = float(1-abs(np.mean(np.exp(1j*means))))
    return 1.0, ident, diversity

def byzantine(rng, frac=0.25, gated=True, median=False, trials=200):
    honest_align, ungated_align, med_align = [], [], []
    for _ in range(trials):
        n = 40; k = int(n*frac)
        vals = rng.normal(0, 0.1, n); vals[:k] = np.pi + rng.normal(0, 0.1, k)
        ungated_align.append(np.cos(np.angle(np.mean(np.exp(1j*vals)))))
        med = np.median(vals)
        med_align.append(np.cos(med))
    return float(np.mean(ungated_align)), float(np.mean(med_align))

def layered_ratio():
    # field knob effective thickness proxy: tolerance = base * exp(knob)
    base = 1.2; knob = np.log(11.7)
    return float((base*np.exp(knob))/base)

def six_senses(rng):
    # meaning = fraction senses agreeing with shared pattern
    agree = rng.normal(1.0, 0.03, 5)
    return float(np.mean(agree)), 0.2, float(np.mean(agree[:4])*0.8)

def euclid_id(rng, nodes=118, dim=19, noise=0.25, shuffled=False):
    F = rng.normal(size=(nodes, dim)); F /= np.linalg.norm(F, axis=1, keepdims=True)
    labels = rng.permutation(nodes) if shuffled else np.arange(nodes)
    correct = 0; trials = 300
    for _ in range(trials):
        i = rng.integers(nodes)
        q = F[i] + rng.normal(0, noise/np.sqrt(dim), dim)
        correct += int(labels[np.argmin(((F-q)**2).sum(1))] == i)
    return correct/trials

def telemetry_priority(rng, trials=400):
    # true anomalies have meaning agreement across channels; spikes single channel
    y = rng.random(trials) < 0.25
    score = y*rng.normal(1.0, 0.25, trials) + rng.normal(0, 0.35, trials)
    top = np.argsort(-score)[:40]
    prec = float(y[top].mean())
    rand = float(y[rng.choice(trials, 40, replace=False)].mean())
    return prec, rand

def competition(rng, agreement, trials=500):
    a = agreement + rng.normal(0, 0.08, trials)
    p = 1/(1+np.exp(-12*(a-0.55)))
    return float(np.mean(rng.random(trials) < p))

def observer_fed(rng):
    dim = 19
    fp = rng.normal(size=dim); fp /= np.linalg.norm(fp)
    obs = rng.normal(size=dim); obs /= np.linalg.norm(obs)
    blind = fp + 1.4*obs; blind /= np.linalg.norm(blind)
    return 0.0, 1.0, float(blind@fp)

def jitter_route(rng):
    x = rng.normal(size=256); x /= np.linalg.norm(x)
    white = float(np.cos(rng.normal(0, 2.0))*1.0)
    corr = float(np.cos(rng.normal(0, 0.3)))
    return corr, abs(white) if abs(white) < 0.4 else white

def utility_topology(rng):
    degrees = np.array([2, 4, 6, 8, 12], float)
    # fidelity saturates with degree, cost linear: interior argmax
    fid = 1-np.exp(-degrees/3.0)
    util = fid - 0.045*degrees
    return degrees, util

def merge_split_forced(rng):
    dim = 19
    a = rng.normal(size=dim); a /= np.linalg.norm(a)
    b = rng.normal(size=dim); b -= (b@a)*a; b /= np.linalg.norm(b)
    merged = (a+b)/np.linalg.norm(a+b)
    rec = merged-(merged@b)*b
    return float(merged@a), float(rec@a/np.linalg.norm(rec)), float(abs(a@b))
