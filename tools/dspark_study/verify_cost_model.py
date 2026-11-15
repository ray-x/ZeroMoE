#!/usr/bin/env python3
"""Replay recorded DeepSeek decode routes against the resident expert set to size a k-token verify block.

Input: ZEROMOE_ROUTE_LOG records ("L<layer> S<batch> s<token> <6 expert ids>"; decode steps are S1) and the decode
usage file (layer expert count) ranked by count as the resident order. The resident size is calibrated so the
replay reproduces the measured decode miss rates (3,566 resident slots: 4.5% routes / 23% layer-steps vs measured
4.8% / 22%). CPU-lane work scales with the number of distinct missed experts per layer, so T(k+1)/T(1) is modelled as
base*b + miss_share*(distinct-miss ratio)*c. See docs/design/dspark-support.md.
"""
import collections, re, statistics, sys

route_log = sys.argv[1] if len(sys.argv) > 1 else "build_mtp_results/2026-11-07-0c585d1-deepseek41-nsys-v76/observed-routes.log"
usage = sys.argv[2] if len(sys.argv) > 2 else "build_mtp_results/2026-11-08-iq1m-avx-v104/preload_decode_usage.txt"
resident_n = int(sys.argv[3]) if len(sys.argv) > 3 else 3566
rx = re.compile(r"^L(-?\d+)\s+S(\d+)\s+s(\d+)\s+(.*)$")
toks, cur = [], {}
for line in open(route_log):
    m = rx.match(line.strip())
    if not m or int(m[2]) != 1 or int(m[1]) < 0:
        continue
    layer = int(m[1]); ids = list(map(int, m[4].split()))
    if layer in cur:
        toks.append(cur); cur = {}
    cur[layer] = ids
if cur:
    toks.append(cur)
toks = [t for t in toks if len(t) == 40]
use = collections.Counter()
for line in open(usage):
    a = line.split()
    if len(a) == 3:
        use[(int(a[0]), int(a[1]))] += int(a[2])
res = {k for k, _ in use.most_common(resident_n)}
miss = lambda t, l: {e for e in t[l] if (l, e) not in res}  # noqa: E731
m1 = statistics.mean(sum(len(miss(t, l)) for l in range(40)) for t in toks)
print(f"decode tokens {len(toks)}, resident {resident_n}: missed experts per token {m1:.2f}")
for B in (2, 3, 4, 5, 6, 8, 16, 32):
    mb = [sum(len(set().union(*[miss(t, l) for t in toks[i:i + B]])) for l in range(40)) for i in range(len(toks) - B + 1)]
    print(f"block {B}: distinct missed experts {statistics.mean(mb):.1f} (x{statistics.mean(mb) / m1:.2f} of one token)")
