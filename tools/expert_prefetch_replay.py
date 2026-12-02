#!/usr/bin/env python3
"""Closed-loop replay of a ZRT1 route trace with the router pilot's logged predictions driving prefetch.

Timeline model of one decode token (layers in order):
  layer l starts at t; its experts are needed at t + attn_ms; the layer ends at t + layer_ms plus any stall.
  A needed expert that is not resident is uploaded on demand (queued behind earlier copies on the layer's GPU); one that is not in DDR first waits for an SSD read.
  When layer l ends, the pilot's depth-d predictions (phases 4/5/6 of the trace: top-16 for layers l+1..l+3) start prefetches for the top-K non-resident
  experts: an SSD read first if the expert is not in DDR, then an upload; the expert is inserted into the layer's dynamic VRAM LRU at once (so prefetch can pollute).
VRAM = pinned set (survey, global ranking) + per-layer dynamic LRU; DDR = per-layer LRU that keeps its copy (the calibrated regime).
Output: stall per token (ms), projected tok/s = 1000 / (layers * layer_ms + stall), uploads and SSD reads split into demand and prefetch, waste.
"""
import argparse, collections, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from expert_cache_policy_sim import parse, placement, survey_from_file, Cache


def build_items(ev):
    items, cur = [], None
    for req, phase, layer, pos, ids in ev:
        if phase == 0:
            items.append(("prefill", req, layer, list(dict.fromkeys(int(x) for row in ids for x in row))))
        elif phase == 1:
            if layer == 0:
                cur = {"req": req, "routes": {}, "preds": {}}
                items.append(("token", req, cur))
            if cur is not None:
                cur["routes"][layer] = [int(x) for x in ids[0]]
        elif phase in (4, 5, 6) and cur is not None:
            cur["preds"][(layer, phase - 3)] = [int(x) for x in ids[0]]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--survey", required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--pins", type=int, default=1000)
    ap.add_argument("--vram-slots", type=int, default=2896)
    ap.add_argument("--ddr", type=int, default=255)
    ap.add_argument("--layer-ms", type=float, default=0.85, help="per-layer compute without misses (34 ms/token fitted over 40 layers)")
    ap.add_argument("--attn-ms", type=float, default=0.3, help="time from layer start to its experts being needed")
    ap.add_argument("--up0-ms", type=float, default=0.9, help="one expert upload to GPU0 (x16 gen3)")
    ap.add_argument("--up1-ms", type=float, default=1.55, help="one expert upload to GPU1 (x8 gen3)")
    ap.add_argument("--ssd-ms", type=float, default=4.3)
    ap.add_argument("--ssd-par", type=int, default=4, help="concurrent SSD reads for prefetch (demand reads are serial, as calibrated)")
    ap.add_argument("--prio", action="store_true", help="demand uploads wait for at most one in-flight prefetch transfer instead of the whole prefetch queue")
    ap.add_argument("--configs", default="none:0:0,1:4:0,1:8:0,2:8:0,2:16:0,3:8:0,3:16:0,3:16:16",
                    help="comma list of depth:topK_vram:topK_ssd_hint (depth 0 = no prefetch); the ssd hint covers the same depth")
    a = ap.parse_args()
    ev = parse(a.trace)
    items = build_items(ev)
    cnt = survey_from_file(a.survey, a.layers, a.experts)
    pinned, rest = placement(cnt, a.pins, a.ddr)
    dyn_cap = max(0, (a.vram_slots - a.pins) // a.layers)
    gpu_of = [0 if (l * 5) % 8 < 5 else 1 for l in range(a.layers)]  # about 63% of the layers on the x16 GPU, as the measured byte split
    up = [a.up0_ms, a.up1_ms]
    print(f"{len(items)} items, dyn {dyn_cap}/layer, pins {a.pins}, layer {a.layer_ms} ms (attn {a.attn_ms}), upload {a.up0_ms}/{a.up1_ms} ms, SSD {a.ssd_ms} ms")
    print("config(depth:K_vram:K_ssd)   stall ms/token  tok/s   demand up  prefetch up  useless%  demand SSD  prefetch SSD")
    for spec in a.configs.split(","):
        d_s, kv_s, ks_s = (spec.split(":") + ["0", "0"])[:3] if spec != "none:0:0" else ("0", "0", "0")
        depth, kv, ks = int(d_s) if d_s != "none" else 0, int(kv_s), int(ks_s)
        dyn = [collections.OrderedDict() for _ in range(a.layers)]
        ddr = [Cache(a.ddr, rest[l], cnt[l], "lru_rank") for l in range(a.layers)]
        st = collections.Counter()
        toks = 0
        stall_sum = 0.0
        for it in items:
            if it[0] == "prefill":
                _, _, l, exps = it
                for e in exps:
                    ddr[l].access(e, 0)
                    if e not in pinned[l]:
                        if e in dyn[l]:
                            dyn[l].move_to_end(e)
                        else:
                            dyn[l][e] = None
                            if len(dyn[l]) > dyn_cap:
                                dyn[l].popitem(last=False)
                continue
            _, req, tok = it
            toks += 1
            t = 0.0
            queue = [0.0, 0.0]   # demand copy queue per GPU
            pq = [0.0, 0.0]      # prefetch copy queue per GPU
            ssd_slots = [0.0] * a.ssd_par
            inflight = {}  # (layer, expert) -> (finish time, prefetch)
            used = set()
            for l in range(a.layers):
                routes = tok["routes"].get(l)
                if routes is None:
                    t += a.layer_ms
                    continue
                need = t + a.attn_ms
                ready = need
                serial_ssd = 0.0
                for e in routes:
                    if e in pinned[l]:
                        continue
                    key = (l, e)
                    if key in inflight:
                        fin, pf = inflight[key]
                        used.add(key)
                        ready = max(ready, fin)
                        if e in dyn[l]:
                            dyn[l].move_to_end(e)
                        continue
                    if e in dyn[l]:
                        dyn[l].move_to_end(e)
                        continue
                    # demand miss
                    hit = ddr[l].access(e, 1)
                    start = need
                    if not hit:
                        st["demand_ssd"] += 1
                        serial_ssd += a.ssd_ms
                        start = need + serial_ssd
                    g = gpu_of[l]
                    behind = pq[g] if not a.prio else min(pq[g], start + up[g])
                    s0 = max(queue[g], start, behind)
                    queue[g] = s0 + up[g]
                    ready = max(ready, queue[g])
                    st["demand_up"] += 1
                    dyn[l][e] = None
                    if len(dyn[l]) > dyn_cap:
                        dyn[l].popitem(last=False)
                stall = ready - need
                stall_sum += stall
                t = ready + (a.layer_ms - a.attn_ms)
                if depth:
                    for dd in range(1, depth + 1):
                        L = l + dd
                        pred = tok["preds"].get((L, dd))
                        if pred is None or L >= a.layers:
                            continue
                        for rank, e in enumerate(pred):
                            if dd != depth:
                                continue
                            if e in pinned[L] or (L, e) in inflight or e in dyn[L]:
                                continue
                            if rank < kv:
                                inddr = e in ddr[L].clock
                                fin = t
                                if not inddr:
                                    sl = min(range(a.ssd_par), key=lambda i: ssd_slots[i])
                                    ssd_slots[sl] = max(ssd_slots[sl], t) + a.ssd_ms
                                    fin = ssd_slots[sl]
                                    st["prefetch_ssd"] += 1
                                    ddr[L].access(e, 1)
                                g = gpu_of[L]
                                s0 = max(pq[g], queue[g], fin)
                                pq[g] = s0 + up[g]
                                inflight[(L, e)] = (pq[g], True)
                                st["prefetch_up"] += 1
                                dyn[L][e] = None
                                if len(dyn[L]) > dyn_cap:
                                    dyn[L].popitem(last=False)
                            elif rank < ks and e not in ddr[L].clock:
                                sl = min(range(a.ssd_par), key=lambda i: ssd_slots[i])
                                ssd_slots[sl] = max(ssd_slots[sl], t) + a.ssd_ms
                                st["prefetch_ssd"] += 1
                                ddr[L].access(e, 1)
            for key, (fin, pf) in inflight.items():
                if pf and key not in used:
                    st["useless_up"] += 1
        per_tok = stall_sum / max(toks, 1)
        total = a.layers * a.layer_ms + per_tok
        pu = st["prefetch_up"]
        print(f"{spec:27s} {per_tok:10.1f} {1000 / total:9.1f} {st['demand_up'] / toks:11.1f} {pu / toks:12.1f} {100 * st['useless_up'] / max(pu, 1):8.0f}% "
              f"{st['demand_ssd'] / toks:10.1f} {st['prefetch_ssd'] / toks:12.1f}")


if __name__ == "__main__":
    main()
