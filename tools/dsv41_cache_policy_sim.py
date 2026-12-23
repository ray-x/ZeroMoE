#!/usr/bin/env python3
"""Offline VRAM-cache policy replay for DeepSeek V4.1 UD-IQ1_M decode.

The replay consumes the per-token route sequence captured from the real cache
graph (`ZEROMOE_DSV41_ROUTE_SEQ_LOG`) and models the actual cache geometry:
permanent survey pins plus per-(GPU, size-class) dynamic slots scored by
`last_used_clock + hit_count * expert_evict_freq_bonus` with global hit-count
decay.  Pinned hits, dynamic hits, per-layer compute holds, COPY-backed
victims, the decode upload GPU rotation, and the size-class dynamic slot
allocator are all reproduced.

Validated against the fixed 1,338-token prompt / 1,536 forced decode run on
2026-12-22 host A:
  - master config (2,595 pins, 500 dynamic, decay 4096, no seed):
    simulation 47.62 misses/token vs measured 47.67
  - 3/4-pin + LRFU config (2,321 pins, 774 dynamic, decay 4096, seed /16 cap 8):
    simulation 46.58 vs measured 46.48

Capture a trace with:
  ZEROMOE_DSV41_ROUTE_SEQ_LOG=.../routes.log \
  ZEROMOE_DSV41_CACHE_SNAPSHOT=.../post_prefill_snapshot.txt \
    build_dsv41/zeromoe bench ... --bench-ngen 1536
The snapshot is optional; replay starts from the post-prefill cache state
with `--snapshot`, or from empty dynamic slots otherwise.
"""
import argparse
import collections
import math

POOL_LAYERS = [range(0, 5), range(5, 20), range(20, 30), range(30, 38), range(38, 40)]
POOL_OF_LAYER = {}
for _pool, _layers in enumerate(POOL_LAYERS):
    for _layer in _layers:
        POOL_OF_LAYER[_layer] = _pool

# Usable (non-spare) physical slots per (GPU, size class) on host A:
# RTX 3090 + RTX 5060 Ti, UD-IQ1_M 1214, 3,175 physical slots - 80 spares.
BASE_PHYSICAL = [[179, 537, 358, 287, 72], [208, 623, 416, 332, 83]]
STAGING_WEIGHTS = [5, 15, 10, 8, 2]  # routed layers sharing each size class


def allocate_dynamic_slots(requested):
    """Exact replica of reindex_expert_vram_cache size-class allocation
    for the shared-dynamic split (deepseek_shared_dynamic_split=true)."""
    totals = [sum(x) for x in BASE_PHYSICAL]
    req = [0, 0]
    assigned = 0
    while assigned < requested:
        best, best_frac = -1, None
        for i in range(2):
            if req[i] >= totals[i]:
                continue
            frac = req[i] / totals[i]
            if best < 0 or frac < best_frac:
                best, best_frac = i, frac
        if best < 0:
            break
        req[best] += 1
        assigned += 1
    caps = []
    for i in range(2):
        dynamic = [0] * len(BASE_PHYSICAL[i])
        placed = 0
        while placed < req[i]:
            best, best_frac = -1, None
            for p in range(len(dynamic)):
                if dynamic[p] >= BASE_PHYSICAL[i][p] or STAGING_WEIGHTS[p] == 0:
                    continue
                frac = dynamic[p] / min(BASE_PHYSICAL[i][p], STAGING_WEIGHTS[p])
                if best < 0 or frac < best_frac:
                    best, best_frac = p, frac
            if best < 0:
                break
            dynamic[best] += 1
            placed += 1
        caps.append(dynamic)
    return caps


def load_counts(path):
    counts = {}
    for line in open(path):
        a = line.split()
        if len(a) == 3:
            counts[(int(a[0]), int(a[1]))] = int(a[2])
    return counts


def plan_pins(counts, pool_pin_capacity, floor_n=1):
    """global_topn planner: floor_n per layer, then globally hottest
    remaining experts, capped by each size class's non-dynamic capacity."""
    by_layer = collections.defaultdict(list)
    for (layer, expert), count in counts.items():
        by_layer[layer].append((count, expert))
    remaining = list(pool_pin_capacity)
    layer_pin = {}
    for layer in range(40):
        v = by_layer[layer]
        v.sort(key=lambda x: -x[0])  # stable by file order for ties
        f = min(floor_n, len(v), remaining[POOL_OF_LAYER[layer]])
        remaining[POOL_OF_LAYER[layer]] -= f
        layer_pin[layer] = f
    candidates = []
    for layer in range(40):
        for count, expert in by_layer[layer][layer_pin[layer]:]:
            candidates.append((count, layer, expert))
    candidates.sort(key=lambda x: -x[0])
    pins = set()
    for layer in range(40):
        for count, expert in by_layer[layer][:layer_pin[layer]]:
            pins.add((layer, expert))
    for count, layer, expert in candidates:
        p = POOL_OF_LAYER[layer]
        if remaining[p] <= 0:
            continue
        remaining[p] -= 1
        pins.add((layer, expert))
    return pins


def load_trace_tokens(path):
    tok_layers = collections.defaultdict(lambda: collections.defaultdict(set))
    for line in open(path):
        a = line.split()
        if not a or a[0] != 'D':
            continue
        pos, layer = int(a[1]), int(a[2])
        tok_layers[pos][layer].update(map(int, a[3:]))
    return [[(layer, sorted(layers[layer])) for layer in sorted(layers)]
            for _pos, layers in sorted(tok_layers.items())]


def load_prefill_tokens(path):
    per_layer = {}
    for line in open(path):
        a = line.split()
        if a and a[0] == 'P':
            layer = int(a[1])
            per_layer[layer] = list(map(int, a[3:]))
    if not per_layer:
        return []
    max_s = max(len(v) // 6 for v in per_layer.values())
    return [[(layer, sorted(set(per_layer[layer][ti * 6:(ti + 1) * 6])))
             for layer in sorted(per_layer)] for ti in range(max_s)]


def load_snapshot(path):
    pinned = set()
    buckets = collections.defaultdict(list)
    clock = 0
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        layer, expert, gpu, pin, dyn, _spare, _ready, last, hits, ddr = map(
            int, line.split())
        if pin:
            pinned.add((layer, expert))
        elif dyn:
            buckets[(gpu, POOL_OF_LAYER[layer])].append(
                dict(layer=layer, expert=expert, last=last, hit=hits,
                     held=False, ddr=ddr))
            clock = max(clock, last)
    return pinned, buckets, clock


class CacheReplay:
    def __init__(self, tokens, pinned, buckets, clock, caps, counts, *,
                 decay_interval=4096, freq_bonus=4096, seed_div=16,
                 seed_cap=8, seed_mode='none'):
        self.tokens = tokens
        self.pinned = set(pinned)
        self.counts = counts
        self.caps = caps
        self.clock = clock
        self.decay_interval = decay_interval
        self.freq_bonus = freq_bonus
        self.seed_div = seed_div
        self.seed_cap = seed_cap
        self.seed_mode = seed_mode
        self.hits_since_decay = 0
        self.swap_other_counter = 0
        self.pools = {}
        self.index = {}
        for g in (0, 1):
            for p in range(len(POOL_LAYERS)):
                key = (g, p)
                self.pools[key] = list(buckets.get(key, []))
                self.index[key] = {(s['layer'], s['expert']): s
                                   for s in self.pools[key]}

    def _decay(self):
        self.hits_since_decay = 0
        for slots in self.pools.values():
            for slot in slots:
                slot['hit'] //= 2

    def _seed(self, layer, expert):
        if self.seed_mode == 'none':
            return 0
        count = self.counts.get((layer, expert), 0)
        if self.seed_mode == 'scaled':
            return min(self.seed_cap, (count + self.seed_div - 1) // self.seed_div)
        return count

    def _victim(self, key):
        slots = self.pools[key]
        if len(slots) < self.caps[key[0]][key[1]]:
            slot = dict(layer=-1, expert=-1, last=0, hit=0, held=False, ddr=1)
            slots.append(slot)
            return slot, False
        victim, best = None, None
        for slot in slots:
            if slot['layer'] < 0:
                return slot, False
            if slot['held']:
                continue
            score = slot['last'] + slot['hit'] * self.freq_bonus
            cand = (score, slot.get('ddr', 1))
            if victim is None:
                victim, best = slot, cand
            elif cand[1] != best[1]:
                # Prefer evicting a DDR-backed slot (no D2H write-back).
                if cand[1] > best[1]:
                    victim, best = slot, cand
            elif cand[0] < best[0]:
                victim, best = slot, cand
        return victim, True

    def run(self):
        misses = 0
        per_token = []
        for token_layers in self.tokens:
            token_misses = 0
            for layer, experts in token_layers:
                pool = POOL_OF_LAYER[layer]
                held = []
                for expert in experts:
                    key = (layer, expert)
                    if key in self.pinned:
                        self.clock += 1
                        self.hits_since_decay += 1
                        if (self.decay_interval and
                                self.hits_since_decay >= self.decay_interval):
                            self._decay()
                        continue
                    hit = None
                    for g in (0, 1):
                        hit = self.index[(g, pool)].get(key)
                        if hit is not None:
                            break
                    if hit is not None:
                        self.clock += 1
                        hit['last'] = self.clock
                        hit['hit'] += 1
                        self.hits_since_decay += 1
                        if (self.decay_interval and
                                self.hits_since_decay >= self.decay_interval):
                            self._decay()
                        hit['held'] = True
                        held.append(hit)
                        continue
                    token_misses += 1
                    misses += 1
                    self.swap_other_counter += 1
                    preferred = 1 if self.swap_other_counter % 5 == 0 else 0
                    victim = used_bucket = None
                    for g in (preferred, 1 - preferred):
                        victim, _ = self._victim((g, pool))
                        if victim is not None:
                            used_bucket = (g, pool)
                            break
                    if victim is None:
                        token_misses -= 1
                        misses -= 1
                        continue
                    old_key = (victim['layer'], victim['expert'])
                    if self.index[used_bucket].get(old_key) is victim:
                        del self.index[used_bucket][old_key]
                    self.clock += 1
                    victim.update(layer=layer, expert=expert, last=self.clock,
                                  hit=self._seed(layer, expert), held=True, ddr=1)
                    self.index[used_bucket][key] = victim
                    held.append(victim)
                for slot in held:
                    slot['held'] = False
            per_token.append(token_misses)
        return misses, per_token


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trace', required=True)
    ap.add_argument('--counts', required=True, help='survey/pin file')
    ap.add_argument('--snapshot', help='post-prefill cache snapshot (optional)')
    ap.add_argument('--dynamic-slots', type=int, default=500)
    ap.add_argument('--decay-interval', type=int, default=4096)
    ap.add_argument('--freq-bonus', type=int, default=4096)
    ap.add_argument('--seed-mode', default='none', choices=['none', 'scaled', 'raw'])
    ap.add_argument('--seed-div', type=int, default=16)
    ap.add_argument('--seed-cap', type=int, default=8)
    ap.add_argument('--prefill-stream', action='store_true',
                    help='replay the P lines as a held-out prompt token stream')
    args = ap.parse_args()

    counts = load_counts(args.counts)
    caps = allocate_dynamic_slots(args.dynamic_slots)
    pool_dynamic = [caps[0][p] + caps[1][p] for p in range(5)]
    pool_physical = [BASE_PHYSICAL[0][p] + BASE_PHYSICAL[1][p] for p in range(5)]
    pins = plan_pins(counts, [pool_physical[p] - pool_dynamic[p] for p in range(5)])

    if args.snapshot:
        pinned, buckets, clock = load_snapshot(args.snapshot)
    else:
        pinned, buckets, clock = pins, {}, 0

    if args.prefill_stream:
        tokens = load_prefill_tokens(args.trace)
    else:
        tokens = load_trace_tokens(args.trace)

    replay = CacheReplay(tokens, pinned, buckets, clock, caps, counts,
                         decay_interval=args.decay_interval,
                         freq_bonus=args.freq_bonus,
                         seed_div=args.seed_div, seed_cap=args.seed_cap,
                         seed_mode=args.seed_mode)
    misses, per = replay.run()
    n = len(tokens)
    half = n // 2
    h1 = sum(per[:half]) / max(half, 1)
    h2 = sum(per[half:]) / max(n - half, 1)
    print(f'tokens={n} pins={len(pinned)} dynamic={args.dynamic_slots} '
          f'caps={caps}')
    print(f'decay={args.decay_interval} bonus={args.freq_bonus} '
          f'seed={args.seed_mode} div={args.seed_div} cap={args.seed_cap}')
    print(f'misses={misses} misses/token={misses / max(n, 1):.3f} '
          f'first_half={h1:.3f} second_half={h2:.3f}')


if __name__ == '__main__':
    main()
