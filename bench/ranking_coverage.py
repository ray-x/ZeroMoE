#!/usr/bin/env python3
"""Offline cold-route estimate: how much of a held-out survey's routing falls outside the hot set a ranking would pin.
  bench/ranking_coverage.py --test TEST.usage --n 3575 [--floor 1] RANKING.txt [RANKING2.txt ...]
Files hold "layer expert count" lines. The hot set mirrors the engine's global_topn: `floor` experts per layer, then the
globally highest counts up to --n experts in total. Prints the share of TEST routes inside (hot) and outside (cold)."""
import argparse, collections


def load(path):
    c = collections.Counter()
    for line in open(path):
        t = line.split()
        if len(t) == 3:
            c[(int(t[0]), int(t[1]))] += int(t[2])
    return c


def hot_set(rank, n, floor):
    per_layer = collections.defaultdict(list)
    for (l, e), v in rank.items():
        per_layer[l].append((v, e))
    chosen = set()
    for l, lst in per_layer.items():
        for _, e in sorted(lst, reverse=True)[:floor]:
            chosen.add((l, e))
    for (l, e), _ in rank.most_common():
        if len(chosen) >= n:
            break
        chosen.add((l, e))
    return chosen


ap = argparse.ArgumentParser()
ap.add_argument("--test", required=True)
ap.add_argument("--n", type=int, default=3575)
ap.add_argument("--floor", type=int, default=1)
ap.add_argument("rankings", nargs="+")
a = ap.parse_args()
test = load(a.test)
total = sum(test.values())
for path in a.rankings:
    hot = hot_set(load(path), a.n, a.floor)
    inside = sum(v for k, v in test.items() if k in hot)
    print(f"{path}: hot {len(hot)} experts, cold routes {100.0 * (1 - inside / total):.1f}% ({total} test routes)")
