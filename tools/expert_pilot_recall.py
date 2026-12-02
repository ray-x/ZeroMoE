#!/usr/bin/env python3
"""Recall of the router pilot (phase-4 records: its ranked top-16 for the next layer) against what the engine really needed.
Walks a ZRT1 trace in order. A decode token is: for each layer, [pilot prediction for that layer (phase 4)] -> routed experts (phase 1) ->
experts that missed VRAM (phase 3) -> experts that also missed DDR, i.e. SSD reads (phase 2).
Reports, for top-K in 4/6/8/12/16: share of the routed experts, of the VRAM misses and of the SSD reads that the prediction contained,
and the share of predicted experts that were not routed (wasted if prefetched)."""
import argparse, collections, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from expert_cache_policy_sim import parse

KS = [4, 6, 8, 12, 16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--skip", type=int, default=0, help="ignore the first N decode tokens of each request (cache warm-up)")
    a = ap.parse_args()
    ev = parse(a.trace)
    pred = {1: {}, 2: {}, 3: {}}
    cur = None  # (layer) of the last phase-1 record, for notes
    tot = collections.Counter()
    per_req = collections.defaultdict(collections.Counter)
    tok_of_req = collections.Counter()
    seen_layer0 = collections.Counter()
    for req, phase, layer, pos, ids in ev:
        if phase in (4, 5, 6):
            pred[phase - 3][layer] = [int(x) for x in ids[0]]
        elif phase == 1:
            actual = [int(x) for x in ids[0]]
            if layer == 0:
                seen_layer0[req] += 1
            cur = {"req": req, "layer": layer, "actual": set(actual), "pred": pred[1].pop(layer, None),
                   "ok": seen_layer0[req] > a.skip}
            for d in (2, 3):
                pd = pred[d].pop(layer, None)
                if pd is not None and cur["ok"]:
                    for k in KS:
                        top = set(pd[:k])
                        tot[f"d{d}routed{k}"] += len(cur["actual"] & top)
                    tot[f"d{d}n"] += 1
                    cur[f"d{d}"] = pd
            if cur["pred"] is not None and cur["ok"]:
                for k in KS:
                    top = set(cur["pred"][:k])
                    for st in (tot, per_req[req]):
                        st[f"routed{k}"] += len(cur["actual"] & top)
                        st[f"wasted{k}"] += len(top - cur["actual"])
                        st[f"top{k}"] += len(top)
                for st in (tot, per_req[req]):
                    st["routed_total"] += len(cur["actual"])
                    st["layers"] += 1
        elif phase in (2, 3) and cur and cur["pred"] is not None and cur["ok"] and cur["layer"] == layer:
            got = set(int(x) for x in ids[0])
            key = "vram" if phase == 3 else "ssd"
            for k in KS:
                top = set(cur["pred"][:k])
                for st in (tot, per_req[cur["req"]]):
                    st[f"{key}{k}"] += len(got & top)
                for d in (2, 3):
                    if f"d{d}" in cur:
                        tot[f"d{d}{key}{k}"] += len(got & set(cur[f"d{d}"][:k]))
            for st in (tot, per_req[cur["req"]]):
                st[f"{key}_total"] += len(got)
    n = tot["layers"]
    if not n:
        print("no phase-4 pilot records found (run with graph_decode_gpu_hc = false)")
        return
    print(f"{n} layer-predictions with a pilot record; routed experts per layer-prediction: {tot['routed_total'] / n:.1f}")
    print("topK  routed-recall  VRAM-miss-recall  SSD-read-recall  predicted-not-routed")
    for k in KS:
        print(f"{k:4d}  {100 * tot[f'routed{k}'] / tot['routed_total']:10.1f}%  "
              f"{100 * tot[f'vram{k}'] / max(tot['vram_total'], 1):13.1f}%  {100 * tot[f'ssd{k}'] / max(tot['ssd_total'], 1):13.1f}%  "
              f"{100 * tot[f'wasted{k}'] / tot[f'top{k}']:14.1f}%")
    print("lead time (layers ahead) -> routed-recall / VRAM-miss-recall / SSD-read-recall, top-8 and top-16:")
    for d in (1, 2, 3):
        pre = "" if d == 1 else f"d{d}"
        den = tot["routed_total"] if d == 1 else 6 * tot[f"d{d}n"]
        if d > 1 and not tot[f"d{d}n"]:
            continue
        print(f"  depth {d}: " + "  |  ".join(
            f"top-{k}: {100 * tot[f'{pre}routed{k}'] / max(den, 1):5.1f}% / {100 * tot[f'{pre}vram{k}'] / max(tot['vram_total'], 1):5.1f}% / {100 * tot[f'{pre}ssd{k}'] / max(tot['ssd_total'], 1):5.1f}%" for k in (8, 16)))
    print(f"(VRAM misses seen: {tot['vram_total']}, SSD reads: {tot['ssd_total']})")
    print("per request, routed-recall at top-8 / VRAM-miss-recall at top-8:")
    for r, st in sorted(per_req.items()):
        if st["layers"]:
            print(f"  req {r}: {100 * st['routed8'] / st['routed_total']:5.1f}%  {100 * st['vram8'] / max(st['vram_total'], 1):5.1f}%")


if __name__ == "__main__":
    main()
