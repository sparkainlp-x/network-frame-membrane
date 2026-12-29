# PREREG FIX combined design (29 Dec 2026)
Frozen before code. Fresh disjoint seeds: set I 2026124010..17, set J 2026224010..17.
Combined: weak nucleus Kn=0.2 + hex topology + median aggregation + correlated clock jitter + dual identity+consent gate federation.
Equal-budget baseline: strong nucleus Kn=1.5 + ring + mean aggregation + white jitter + ungated shortcut. Same n=36 nodes, same steps, same noise sd, same trials.
Claims (ensemble mean per set):
F1 combined final R >=0.95
F2 combined alignment >=0.95
F3 weak-hex convergence steps <=0.6 * weak-ring steps (topology matters when centre weak)
F4 strong-ring steps < weak-hex steps (centre strength still wins absolute speed; disclosed)
F5 median Byzantine alignment >=0.95 at 25%
F6 median alignment >=0.95 at 40%
F7 mean-vector magnitude <=0.60 at 25% Byzantine (magnitude is damage measure)
F8 mean magnitude <=0.30 at 40%
F9 gated routing attack delta exactly 0.0
F10 correlated-clock routing fidelity >=0.90
F11 white-jitter routing fidelity <=0.40
F12 partition heal identity >=0.95
F13 expired consent during partition delta exactly 0.0
F14 alignment audit wrong reference R >=0.95
F15 alignment audit wrong reference alignment <=-0.95 (order is not meaning)
F16 federation missing-leg delta exactly 0.0
Bars unmoved, FAILs kept. Classical toy synthetic only, no quantum/security claim.
