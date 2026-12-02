#!/usr/bin/env python3
"""Expert-miss cost of speculative verify steps, from a ZRT1 route trace (single-token decode routes).
A verify step of k tokens needs the union of the experts of those k tokens at every layer. The study regroups each request's decode tokens into steps
following a schedule (e.g. 2,2,2,3 = 2.25 committed tokens per step, the offline acceptance of block 3), replays them through the cache simulator
(pins + dynamic VRAM LRU + DDR LRU that keeps its copy) and reports SSD reads and uploads per COMMITTED token. Verify steps are a lower bound: the
experts of rejected draft tokens add to them, and the draft's own experts and the larger batched compute are not counted here."""
import argparse, collections, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from expert_cache_policy_sim import parse, simulate, survey_from_file, SSD_MS, H2D_MS


def regroup(ev, sched, layers):
    out, reqs = [], sorted({e[0] for e in ev})
    for r in reqs:
        out.extend(e for e in ev if e[0] == r and e[1] == 0)
        dec = collections.defaultdict(list)
        pos0 = {}
        for _, ph, l, pos, ids in (e for e in ev if e[0] == r and e[1] == 1):
            dec[l].append(ids[0]); pos0.setdefault(l, pos)
        n = min((len(v) for v in dec.values()), default=0)
        i, k = 0, 0
        while i < n:
            m = min(sched[k % len(sched)], n - i); k += 1
            for l in range(layers):
                if l in dec:
                    out.append((r, 1, l, pos0[l] + i, [dec[l][j] for j in range(i, i + m)]))
            i += m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--survey", required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--pins", type=int, default=1000)
    ap.add_argument("--vram-slots", type=int, default=2896)
    ap.add_argument("--ddr", type=int, default=255)
    ap.add_argument("--floor-ms", type=float, default=34.0, help="per-token compute without misses (fitted)")
    a = ap.parse_args()
    ev = parse(a.trace)
    cnt = survey_from_file(a.survey, a.layers, a.experts)
    cases = [("plain (1 token/step)", [1], 0), ("block 2 (1.6 tok/step)", [2, 2, 1, 1, 2], 0), ("block 3 (2.25 tok/step)", [2, 2, 2, 3], 0),
             ("block 5 (2.73 tok/step)", [3, 3, 3, 2, 3, 2, 3, 3, 2, 3, 3], 0),
             ("block 3, draft takes 750 VRAM slots", [2, 2, 2, 3], 750)]
    print(f"pins {a.pins}, DDR {a.ddr}/layer (copy kept); miss cost = {SSD_MS} ms per SSD read + {H2D_MS} ms per upload; compute floor {a.floor_ms} ms per committed token (plain)")
    print(f"{'case':38s} {'tok/step':>8} {'SSD/tok':>8} {'upl/tok':>8} {'miss ms/tok':>11} {'ms/tok incl. floor':>18} {'tok/s':>7}  {'ideal tok/s':>11}")
    for name, sched, lose in cases:
        slots = a.vram_slots - lose
        dyn = max(0, (slots - a.pins) // a.layers)
        evs = regroup(ev, sched, a.layers)
        stat, _ = simulate(evs, cnt, a.pins, a.ddr, dyn, "lru_rank", False, "lru")
        committed = sum(1 for e in ev if e[1] == 1 and e[2] == 0)
        ssd = sum(v["ssd"] for (r, ph), v in stat.items() if ph == 1)
        h2d = sum(v["h2d"] for (r, ph), v in stat.items() if ph == 1)
        miss = (SSD_MS * ssd + H2D_MS * h2d) / committed
        tps = sum(sched) / len(sched)
        ideal = a.floor_ms / tps + miss  # a verify step of k tokens computes in the time of one plain step, and the draft is free
        print(f"{name:38s} {tps:8.2f} {ssd / committed:8.1f} {h2d / committed:8.1f} {miss:11.1f} {a.floor_ms + miss:18.1f} {1000 / (a.floor_ms + miss):7.1f}  {1000 / ideal:11.1f}")
    print("'tok/s' charges every committed token the plain floor (no amortisation); 'ideal tok/s' is the upper bound where a verify step costs one plain step and the")
    print("draft is free. A real step computes k tokens and DSpark's draft adds a pass, so the truth lies below 'ideal'.")


if __name__ == "__main__":
    main()
