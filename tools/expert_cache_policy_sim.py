#!/usr/bin/env python3
"""Replay an ordered DeepSeek route trace (deepseek_route_trace_file, magic ZRT1) against expert-cache policies.

Model (one simulation per request, started from the startup placement, like a benchmark launch):
  * survey   : per (layer, expert) decode counts (a usage file, or built from the trace itself / the other requests).
  * VRAM tier: `--pins` experts chosen from the survey (global ranking, floor 1 per layer) never move, plus `--dyn` LRU slots per layer.
  * DDR tier : `--ddr` slots per layer, preloaded with the next-ranked experts of that layer; the policy decides who is evicted.
  * an access that misses VRAM is an H2D upload; one that also misses DDR is an SSD read (then admitted to DDR unless the policy bypasses it).
Policies (DDR tier): lru_old (preload leaves the hottest expert oldest: the engine before 2026-12-02), lru_rank (hottest newest),
  lrfu (clock + 64*hits), prior (lrfu + persistent survey prior), *_bypass (prefill misses are streamed, not admitted), belady (offline optimum, may bypass).
"""
import argparse, collections, struct, sys
from array import array

SSD_MS, H2D_MS = 4.3, 0.9  # measured: 4.26 ms per expert read (r9), 10.6 MB over ~12 GB/s


def parse(path):
    data = open(path, "rb").read()
    assert data[:4] == b"ZRT1", "not a ZRT1 route trace"
    off, ev = 4, []
    req, prev = -1, 1
    while off + 9 <= len(data):
        phase, layer = data[off], data[off + 1]
        pos, = struct.unpack_from("<i", data, off + 2)
        ntok, = struct.unpack_from("<H", data, off + 6)
        topk = data[off + 8]
        off += 9
        if off + 2 * ntok * topk > len(data):
            break
        flat = array("h")
        flat.frombytes(data[off:off + 2 * ntok * topk])
        ids = [flat[i * topk:(i + 1) * topk] for i in range(ntok)]
        off += 2 * ntok * topk
        if phase == 0 and prev != 0:
            req += 1
        prev = phase
        ev.append((req, phase, layer, pos, ids))
    return ev


def survey_from(events, n_layers, n_experts):
    cnt = [[0] * n_experts for _ in range(n_layers)]
    for _, phase, layer, _, ids in events:
        if phase == 1:
            for row in ids:
                for e in row:
                    cnt[layer][e] += 1
    return cnt


def survey_from_file(path, n_layers, n_experts):
    cnt = [[0] * n_experts for _ in range(n_layers)]
    for line in open(path):
        p = line.split()
        if len(p) == 3 and p[0].isdigit():
            cnt[int(p[0])][int(p[1])] = int(p[2])
    return cnt


def measured(events):
    """Ground truth logged by the engine: per request, decode SSD reads and VRAM misses (H2D) per token."""
    ssd, h2d, tok = collections.Counter(), collections.Counter(), collections.Counter()
    for req, phase, layer, _, ids in events:
        if phase == 2:
            ssd[req] += len(ids[0])
        elif phase == 3:
            h2d[req] += len(ids[0])
        elif phase == 1 and layer == 0:
            tok[req] += len(ids)
    return ssd, h2d, tok


def placement(cnt, pins, ddr):
    """Global top-N pins (floor 1/layer), then per-layer DDR = next `ddr` ranked experts. Returns pinned sets, ddr lists (hottest first), rank counts."""
    n_layers, n_experts = len(cnt), len(cnt[0])
    order = [sorted(range(n_experts), key=lambda e: (-cnt[l][e], e)) for l in range(n_layers)]
    pinned = [set() for _ in range(n_layers)]
    for l in range(n_layers):
        if cnt[l][order[l][0]] > 0:
            pinned[l].add(order[l][0])
    flat = sorted(((-cnt[l][e], l, e) for l in range(n_layers) for e in range(n_experts) if cnt[l][e] > 0))
    for _, l, e in flat:
        if sum(map(len, pinned)) >= pins:
            break
        pinned[l].add(e)
    rest = [[e for e in order[l] if e not in pinned[l]][:ddr] for l in range(n_layers)]
    return pinned, rest


class Cache:
    """DDR tier of one layer. score = clock + 64*hits + W*prior; lowest score is evicted."""

    def __init__(self, cap, initial, cnt_row, policy):
        self.cap, self.policy, self.t = cap, policy, 0
        self.clock, self.hits, self.prior = {}, {}, {}
        self.bypass = policy.endswith("_bypass")
        base = policy.replace("_bypass", "")
        self.base = base
        self.w = (1 << 14) if base == "prior" else 0
        n = len(initial)
        for i, e in enumerate(initial):
            self.t += 1
            self.hits[e] = 0
            self.prior[e] = int(cnt_row[e])
            if base == "lru_old":
                self.clock[e] = self.t  # preload order: the hottest expert gets the lowest clock (evicted first)
            else:
                # hottest newest; usage-file experts above unlisted ones (the engine's retention bonus, lost on first use)
                self.clock[e] = (1 << 30 if cnt_row[e] > 0 else 0) + (n - i)
        self.t = n
        self.cnt_row = cnt_row

    def score(self, e):
        return self.clock[e] + 64 * self.hits[e] + self.w * self.prior[e]

    def access(self, e, phase):
        """True on hit. On a miss the expert is admitted unless bypassed."""
        self.t += 1
        if e in self.clock:
            self.clock[e] = self.t
            self.hits[e] += 1
            return True
        if self.bypass and phase == 0:
            return False
        if len(self.clock) >= self.cap:
            v = min(self.clock, key=self.score)
            for d in (self.clock, self.hits, self.prior):
                del d[v]
        self.clock[e], self.hits[e], self.prior[e] = self.t, 1, int(self.cnt_row[e])
        return False


def next_use_table(seq):
    """seq: list of (event_index, expert) for one layer; returns next occurrence index (position in seq) per position."""
    nxt, last = [0] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        e = seq[i][1]
        nxt[i] = last.get(e, 1 << 60)
        last[e] = i
    return nxt


def simulate(events, cnt, pins, ddr, dyn, policy, move=False, dynpol="lru"):
    """Events are replayed in order (one session). Returns stat[(req, phase)] counters and tokens[(req, phase)]."""
    n_layers, n_experts = len(cnt), len(cnt[0])
    pinned, rest = placement(cnt, pins, ddr)
    per_layer = [[] for _ in range(n_layers)]
    tokens = collections.Counter()
    for idx, (req, phase, layer, _, ids) in enumerate(events):
        if phase > 1:
            continue
        seen = list(dict.fromkeys(int(x) for x in [e for row in ids for e in row]))  # a verify step carries several rows: its experts are the union
        per_layer[layer].append((idx, req, phase, seen))
        if layer == 0 and phase <= 1:
            tokens[(req, phase)] += len(ids)
    stat = collections.defaultdict(collections.Counter)
    for l in range(n_layers):
        dynq = {}
        dt_ = 0
        flat = [(i, e, ph, rq) for i, rq, ph, seen in per_layer[l] for e in seen]
        belady = policy == "belady"
        if belady:
            nxt = next_use_table([(i, e) for i, e, _, _ in flat])
            first = {}
            for p, (_, e, _, _) in enumerate(flat):
                first.setdefault(e, p)
            cached = {e: first.get(e, 1 << 60) for e in rest[l]}
        else:
            cache = Cache(ddr, rest[l], cnt[l], policy)
        for p, (_, e, ph, rq) in enumerate(flat):
            st = stat[(rq, ph)]
            st["acc"] += 1
            if e in pinned[l]:
                st["vram"] += 1
                continue
            dt_ += 1
            if e in dynq:
                dynq[e][0], dynq[e][1] = dt_, dynq[e][1] + 1
                st["vram"] += 1
                continue
            if belady:
                hit_ddr = e in cached
                nu = nxt[p]
                if hit_ddr:
                    cached[e] = nu
                elif len(cached) >= ddr:
                    v = max(cached, key=lambda k: cached[k])
                    if cached[v] > nu:  # else bypass: needed later than everything cached
                        del cached[v]
                        cached[e] = nu
                else:
                    cached[e] = nu
            else:
                hit_ddr = cache.access(e, ph)
            st["h2d"] += 1
            if not hit_ddr:
                st["ssd"] += 1
            if move:  # promotion frees the DDR slot; the VRAM dynamic slot is the only copy and is not demoted on eviction
                if belady:
                    cached.pop(e, None)
                else:
                    for d in (cache.clock, cache.hits, cache.prior):
                        d.pop(e, None)
            if dyn > 0:
                dynq[e] = [dt_, 1]
                if len(dynq) > dyn:
                    key = (lambda k: dynq[k][0]) if dynpol == "lru" else (
                        (lambda k: dynq[k][0] + 64 * dynq[k][1]) if dynpol == "lrfu" else (lambda k: (dynq[k][1], dynq[k][0])))
                    del dynq[min(dynq, key=key)]
    return stat, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--pins", type=int, default=2650)
    ap.add_argument("--ddr", type=int, default=255)
    ap.add_argument("--dyn", type=int, default=6)
    ap.add_argument("--survey", required=True, help="usage file (layer expert count) | self (all decode in the trace) | first (request 0 only)")
    ap.add_argument("--dynpol", default="lru", help="VRAM dynamic slot policy: lru | lrfu | lfu")
    ap.add_argument("--vram-slots", type=int, default=0, help="total VRAM slots; dyn/layer = (slots - pins) / layers (overrides --dyn)")
    ap.add_argument("--move", action="store_true", help="promotion to VRAM frees the DDR copy (move_on_promotion)")
    ap.add_argument("--mode", default="session", help="session: one continuous cache for all requests; fresh: restart from the preload per request")
    ap.add_argument("--policies", default="lru_old,lru_rank,lrfu,prior,lru_rank_bypass,prior_bypass,belady")
    a = ap.parse_args()
    ev = parse(a.trace)
    reqs = sorted({e[0] for e in ev})
    if a.survey == "self":
        cnt = survey_from(ev, a.layers, a.experts)
    elif a.survey == "first":
        cnt = survey_from([e for e in ev if e[0] == reqs[0]], a.layers, a.experts)
    else:
        cnt = survey_from_file(a.survey, a.layers, a.experts)
    if a.vram_slots:
        a.dyn = max(0, (a.vram_slots - a.pins) // a.layers)
    pols = a.policies.split(",")
    print(f"{len(ev)} events, {len(reqs)} requests; pins={a.pins} ddr/layer={a.ddr} dyn/layer={a.dyn} survey={a.survey} mode={a.mode}")
    print("decode, per token: SSD reads / H2D uploads = est ms (4.3*ssd + 0.9*h2d)")
    m_ssd, m_h2d, m_tok = measured(ev)
    print("req  dec_tok  " + f"{'MEASURED':>18}  " + "  ".join(f"{p:>18}" for p in pols))
    res = {}
    for p in pols:
        if a.mode == "session":
            res[p] = simulate(ev, cnt, a.pins, a.ddr, a.dyn, p, a.move, a.dynpol)
        else:
            st, tk = collections.defaultdict(collections.Counter), collections.Counter()
            for r in reqs:
                s1, t1 = simulate([e for e in ev if e[0] == r], cnt, a.pins, a.ddr, a.dyn, p, a.move, a.dynpol)
                for k, v in s1.items(): st[k].update(v)
                tk.update(t1)
            res[p] = (st, tk)
    tot = {p: [0, 0, 0] for p in pols}
    for r in reqs:
        dt = res[pols[0]][1][(r, 1)]
        cells = []
        for p in pols:
            st = res[p][0][(r, 1)]
            s_, h_ = st["ssd"] / max(dt, 1), st["h2d"] / max(dt, 1)
            tot[p][0] += st["ssd"]; tot[p][1] += st["h2d"]; tot[p][2] += dt
            cells.append(f"{s_:5.1f}/{h_:5.1f}={SSD_MS * s_ + H2D_MS * h_:6.0f}")
        ms, mh = m_ssd[r] / max(m_tok[r], 1), m_h2d[r] / max(m_tok[r], 1)
        mcell = f"{ms:5.1f}/{mh:5.1f}={SSD_MS * ms + H2D_MS * mh:6.0f}" if m_tok[r] and (m_ssd[r] or m_h2d[r]) else "n/a"
        print(f"{r:3d}  {dt:6d}   {mcell:>18}  " + "  ".join(f"{c:>18}" for c in cells))
    print("ALL         " + "  ".join(f"{SSD_MS * tot[p][0] / max(tot[p][2], 1) + H2D_MS * tot[p][1] / max(tot[p][2], 1):18.0f}" for p in pols))


if __name__ == "__main__":
    main()
