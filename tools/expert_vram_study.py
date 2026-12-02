#!/usr/bin/env python3
"""How much can the VRAM expert tier gain from policy or allocation? Replays a ZRT1 route trace (see expert_cache_policy_sim.py).
Per layer, the VRAM tier is a pure dynamic cache (no pins) of `slots` experts; only decode misses are counted (each is one upload).
Policies: lru, slru (scan resistant: probation + protected segment), opt (Belady, the lower bound).
Allocation: uniform (total/layers each) or optimal (dynamic programme over per-layer miss curves, same total)."""
import argparse, collections, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from expert_cache_policy_sim import parse

GRID = [0, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]


def layer_seqs(ev, n_layers):
    seqs = [[] for _ in range(n_layers)]
    for _, phase, layer, _, ids in ev:
        if phase > 1:
            continue
        seen = list(dict.fromkeys(int(x) for row in ids for x in row)) if phase == 0 else list(dict.fromkeys(int(x) for x in ids[0]))
        seqs[layer].extend((phase, e) for e in seen)
    return seqs


def lru(seq, size):
    if size <= 0:
        return sum(1 for ph, _ in seq if ph == 1)
    c, miss = collections.OrderedDict(), 0
    for ph, e in seq:
        if e in c:
            c.move_to_end(e)
        else:
            miss += ph == 1
            c[e] = True
            if len(c) > size:
                c.popitem(last=False)
    return miss


def slru(seq, size, prot_frac=0.8):
    if size <= 0:
        return sum(1 for ph, _ in seq if ph == 1)
    prot_cap = max(1, int(size * prot_frac)) if size > 1 else 0
    prob, prot, miss = collections.OrderedDict(), collections.OrderedDict(), 0
    for ph, e in seq:
        if e in prot:
            prot.move_to_end(e)
        elif e in prob:  # second touch: promote
            del prob[e]
            prot[e] = True
            if len(prot) > prot_cap:
                old, _ = prot.popitem(last=False)
                prob[old] = True
        else:
            miss += ph == 1
            prob[e] = True
        while len(prob) + len(prot) > size:
            if prob:
                prob.popitem(last=False)
            else:
                prot.popitem(last=False)
    return miss


def opt(seq, size):
    if size <= 0:
        return sum(1 for ph, _ in seq if ph == 1)
    n = len(seq)
    nxt, last = [0] * n, {}
    for i in range(n - 1, -1, -1):
        e = seq[i][1]
        nxt[i] = last.get(e, 1 << 60)
        last[e] = i
    cached, miss = {}, 0
    for i, (ph, e) in enumerate(seq):
        if e in cached:
            cached[e] = nxt[i]
            continue
        miss += ph == 1
        if len(cached) >= size:
            v = max(cached, key=cached.get)
            if cached[v] > nxt[i]:
                del cached[v]
                cached[e] = nxt[i]
        else:
            cached[e] = nxt[i]
    return miss


def optimal_alloc(curves, total, unit=8):
    """curves[l][g] = misses with GRID[g] slots; choose sizes summing to <= total minimising misses (DP in `unit` steps)."""
    L, B = len(curves), total // unit
    INF = float("inf")
    best = [0.0] + [INF] * B
    choice = []
    for l in range(L):
        new, ch = [INF] * (B + 1), [0] * (B + 1)
        for b in range(B + 1):
            for gi, g in enumerate(GRID):
                w = (g + unit - 1) // unit
                if w <= b and best[b - w] + curves[l][gi] < new[b]:
                    new[b], ch[b] = best[b - w] + curves[l][gi], gi
        best = new
        choice.append(ch)
    b = min(range(B + 1), key=lambda x: best[x])
    sizes = []
    for l in range(L - 1, -1, -1):
        gi = choice[l][b]
        sizes.append(GRID[gi])
        b -= (GRID[gi] + unit - 1) // unit
    return best[min(range(B + 1), key=lambda x: best[x])], sizes[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--slots", type=int, default=2896)
    a = ap.parse_args()
    ev = parse(a.trace)
    seqs = layer_seqs(ev, a.layers)
    dec_tokens = sum(len(ids) for _, ph, layer, _, ids in ev if ph == 1 and layer == 0)
    uni = a.slots // a.layers
    print(f"{len(ev)} events, {dec_tokens} decode tokens, {a.slots} VRAM slots ({uni}/layer uniform); decode uploads per token (lower is better)")
    for name, fn in (("lru", lru), ("slru", slru), ("opt", opt)):
        miss = sum(fn(s, uni) for s in seqs)
        print(f"  uniform {uni}/layer  {name:5s} {miss / dec_tokens:6.1f}")
    for name, fn in (("lru", lru), ("slru", slru)):
        curves = [[fn(s, g) for g in GRID] for s in seqs]
        tot, sizes = optimal_alloc(curves, a.slots)
        print(f"  optimal per-layer  {name:5s} {tot / dec_tokens:6.1f}   slots per layer: min {min(sizes)} max {max(sizes)} | " +
              " ".join(str(x) for x in sizes))
    print(f"  the measured engine (1,000 pins + dynamic LRU) is about 43 uploads/token on unseen prompts")


if __name__ == "__main__":
    main()
