#!/usr/bin/env python3
"""Confidence-scheduled verification with a MEASURED linear pass-cost model: T(1+k) = T1 + k * marginal.

The marginal per extra token comes from the v113 bench (random-token passes of 1..8 tokens through the prefill graph with
decode-style lane: fixed 222 ms + 130 ms per extra token, R^2 0.989) scaled from random-token routing (184 missed
(token, expert) pairs per token) to natural text (10.9 pairs): marginal = a + pairs * c, with c = 0.63-0.71 ms per missed
pair (two independent estimates) and a = 0-14 ms of non-CPU work per extra token."""
import sys, numpy as np
d = np.load(sys.argv[1]); conf, ok = d["conf"], d["ok"]
T1 = 77.0
def rate(theta, marginal, draft_ms):
    toks = ms = 0.0
    for cf, o in zip(conf, ok):
        k = 0
        while k < len(cf) and cf[k] >= theta: k += 1
        acc = 0
        while acc < k and o[acc]: acc += 1
        ms += T1 + k * marginal + (draft_ms if theta <= 1.0 else 0.0); toks += 1 + acc
    return toks / ms * 1000.0
print(f"steps {len(conf)}; plain decode {1000 / T1:.1f} tok/s; cost model T(1+k) = 77 ms + k * marginal")
rows = (("low  marginal  8 ms  (a 0, c 0.71)", 8.0), ("mid  marginal 14 ms  (a 7)", 14.0), ("high marginal 21 ms  (a 14, c 0.63)", 21.0),
        ("high, draft pins lost (+45% misses): 25 ms", 25.0))
for dm in (25, 40, 60):
    print(f"-- draft round {dm} ms")
    for label, m in rows:
        print(f"{label:46s} " + "  ".join(f"th{th}: {rate(th, m, dm):5.1f}" for th in (0.0, 0.3, 0.5, 0.7, 0.9)))
