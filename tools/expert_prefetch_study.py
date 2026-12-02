#!/usr/bin/env python3
"""Can the routed experts of layer l predict the VRAM misses of layer l+1? Replays a ZRT1 route trace token by token.
Predictor (needs only route ids already on the host): co-occurrence counts M[l][a][b] = how often expert b at layer l+1 followed expert a at layer l
for the same token, learned online from prefill rows and earlier decode tokens. VRAM tier = a per-layer LRU of `--slots` experts (no pins).
Reports, over decode tokens, the share of LRU misses at layer l+1 that the top-K prediction (made when layer l's route was known) would have covered,
and the share of predictions that were wasted (neither used nor already resident)."""
import argparse, collections, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from expert_cache_policy_sim import parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--slots", type=int, default=72)
    ap.add_argument("--ks", default="6,12,24")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    ev = parse(a.trace)
    L = a.layers
    M = [collections.defaultdict(collections.Counter) for _ in range(L)]  # M[l][a] -> Counter(b at l+1)
    cache = [collections.OrderedDict() for _ in range(L)]

    def touch(l, e):
        c = cache[l]
        hit = e in c
        if hit:
            c.move_to_end(e)
        else:
            c[e] = True
            if len(c) > a.slots:
                c.popitem(last=False)
        return hit

    # group prefill rows by (request, layer) so rows align by token across layers
    pre = collections.defaultdict(dict)
    for req, phase, layer, pos, ids in ev:
        if phase == 0:
            pre[req][layer] = ids
    dec = collections.defaultdict(lambda: collections.defaultdict(dict))  # req -> pos -> layer -> ids
    for req, phase, layer, pos, ids in ev:
        if phase == 1:
            dec[req][pos][layer] = ids[0]
    tot = collections.Counter()
    per_req = {}
    for req in sorted(dec):
        if req in pre:  # learn from this request's prefill (token-aligned rows) and warm the LRUs with its unique experts
            rows = pre[req]
            for l in range(L - 1):
                if l in rows and l + 1 in rows:
                    for ra, rb in zip(rows[l], rows[l + 1]):
                        for x in ra:
                            for y in rb:
                                M[l][int(x)][int(y)] += 1
            for l in range(L):
                if l in rows:
                    for e in dict.fromkeys(int(x) for row in rows[l] for x in row):
                        touch(l, e)
        st = collections.Counter()
        for pos in sorted(dec[req]):
            layers = dec[req][pos]
            for l in range(L):
                if l not in layers:
                    continue
                actual = [int(x) for x in layers[l]]
                # prediction for layer l made when layer l-1's route was known (before layer l is accessed)
                preds = {}
                if l > 0 and l - 1 in layers:
                    score = collections.Counter()
                    for x in layers[l - 1]:
                        for b, n in M[l - 1][int(x)].items():
                            score[b] += n
                    ranked = [b for b, _ in score.most_common(max(ks))]
                    preds = {k: set(ranked[:k]) for k in ks}
                misses = [e for e in actual if e not in cache[l]]
                st["acc"] += len(actual)
                st["miss"] += len(misses)
                if preds:
                    st["pred_layers"] += 1
                    for k in ks:
                        covered = [e for e in misses if e in preds[k]]
                        st[f"cov{k}"] += len(covered)
                        waste = [b for b in preds[k] if b not in cache[l] and b not in actual]
                        st[f"waste{k}"] += len(waste)
                        st[f"fetch{k}"] += len([b for b in preds[k] if b not in cache[l]])
                for e in actual:
                    touch(l, e)
                if l > 0 and l - 1 in layers:  # online update with this token's pair
                    for x in layers[l - 1]:
                        for y in layers[l]:
                            M[l - 1][int(x)][int(y)] += 1
        per_req[req] = st
        tot.update(st)
    toks = sum(len(dec[r]) for r in dec)
    print(f"{toks} decode tokens; VRAM LRU {a.slots}/layer without pins: {tot['miss'] / toks:.1f} misses/token ({100 * tot['miss'] / max(tot['acc'], 1):.0f}% of routes)")
    print("top-K  miss coverage   prefetched/token   wasted share of prefetched")
    for k in ks:
        print(f"{k:5d}  {100 * tot[f'cov{k}'] / max(tot['miss'], 1):8.1f}%   {tot[f'fetch{k}'] / toks:14.1f}   {100 * tot[f'waste{k}'] / max(tot[f'fetch{k}'], 1):10.1f}%")
    print("per request (decode tokens, misses/token, coverage at top-" + str(ks[1]) + "):")
    for r, st in per_req.items():
        n = len(dec[r])
        print(f"  req {r:2d} {n:5d} tok  {st['miss'] / n:5.1f}  {100 * st[f'cov{ks[1]}'] / max(st['miss'], 1):5.1f}%")


if __name__ == "__main__":
    main()
