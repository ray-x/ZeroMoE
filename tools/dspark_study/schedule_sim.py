#!/usr/bin/env python3
"""Confidence-scheduled verification on the DeepSeek placement: combine study.py --steps-out data with the route-replay
miss ratios (verify_cost_model.py). A cycle verifies the anchor plus the first k drafts, k = leading drafts with
confidence >= theta (vllm adaptive verification, simplified); it commits 1 + accepted prefix within k tokens."""
import sys, numpy as np
d = np.load(sys.argv[1]); conf, ok = d["conf"], d["ok"]
R = {1: 1.0, 2: 1.96, 3: 2.88, 4: 3.81, 5: 4.75, 6: 5.68}          # distinct missed experts vs one token (replay)
T1 = 77.0
MISS = float(sys.argv[2]) if len(sys.argv) > 2 else 11.1                  # ms exposed CPU-lane wait per token (v109 decode log: 11.1 ms mean)
BASE = T1 - MISS
def cycle(theta, b, c, draft_ms, miss_mult):
    toks = 0.0; ms = 0.0
    for cf, o in zip(conf, ok):
        k = 0
        while k < len(cf) and cf[k] >= theta: k += 1
        acc = 0
        while acc < k and o[acc]: acc += 1
        n = 1 + k
        t = BASE * (b if n > 1 else 1.0) + MISS * miss_mult * R[n] * (c if n > 1 else 1.0)
        ms += t + (draft_ms if k > 0 or theta <= 1.0 else 0.0); toks += 1 + acc
    return toks / ms * 1000.0
print(f"steps {len(conf)}; plain decode {1000 / T1:.1f} tok/s")
for label, b, c, dm, mm in (("optimistic  b1.0 c1.0 draft 25ms pins kept", 1.0, 1.0, 25, 1.0),
                            ("central     b1.3 c1.0 draft 40ms pins kept", 1.3, 1.0, 40, 1.0),
                            ("central     b1.3 c1.0 draft 40ms pins lost", 1.3, 1.0, 40, 1.45),
                            ("pessimistic b1.6 c1.3 draft 60ms pins lost", 1.6, 1.3, 60, 1.45)):
    row = []
    for th in (0.0, 0.3, 0.5, 0.7, 0.9):
        row.append(f"th{th}: {cycle(th, b, c, dm, mm):5.1f}")
    print(f"{label:46s} " + "  ".join(row))
