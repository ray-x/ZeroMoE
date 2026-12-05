#!/usr/bin/env python3
"""Build expert pack files (memory/expert_pack.hpp) from a packed-expert GGUF model.

usage: build_expert_pack.py <model_dir_or_shard> <gate_up_out> <down_out> [--verify] [--dry-run] [--layers=N]

Writes two files: every routed expert's gate+up bytes, and its down bytes, one 4 KiB-aligned record per expert (layer
by layer, expert by expert), each padded to a whole number of 4 KiB blocks. The engine reads a record with one direct
read straight into the expert's RAM slab (expert_pack_gate_up / expert_pack_down in the config). A layer is packed
only if its per-expert gate+up size is a multiple of 4096 (so down lands 4 KiB-aligned in the slab). The bytes are
copied verbatim; --verify re-reads every record with O_DIRECT and compares it with the GGUF.
--dry-run prints the plan and sizes only; --layers=N packs only the first N layers (the engine reads the rest
from the GGUF), for a small test pack. Refuses to overwrite an existing output file.
"""
import glob
import mmap
import os
import re
import struct
import sys
import time

ALIGN = 4096
GGML_TYPES = {  # type id: (block elements, block bytes) for the quant types routed experts use
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
    11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
    30: (1, 2), 39: (32, 17),
}


def parse(path):
    """GGUF header: (data_start, {name: (dims, type, absolute_offset)}, file_size)."""
    f = open(path, 'rb')

    def u(fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]

    def s():
        return f.read(u('Q')).decode()

    def skip(t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t == 8:
            s()
        elif t == 9:
            at, n = u('I'), u('Q')
            for _ in range(n):
                skip(at)
        else:
            f.read(sizes[t])

    assert f.read(4) == b'GGUF', path
    u('I')
    n_t, n_kv = u('Q'), u('Q')
    align = 32
    for _ in range(n_kv):
        k, t = s(), u('I')
        if k == 'general.alignment' and t in (4, 5):
            align = u('I')
        else:
            skip(t)
    raw = []
    for _ in range(n_t):
        name = s()
        dims = [u('Q') for _ in range(u('I'))]
        typ, off = u('I'), u('Q')
        raw.append((name, dims, typ, off))
    start = (f.tell() + align - 1) // align * align
    return start, {n: (d, t, start + o) for n, d, t, o in raw}, os.fstat(f.fileno()).st_size


def tensor_bytes(dims, typ):
    be, bb = GGML_TYPES[typ]
    n = 1
    for d in dims:
        n *= d
    assert n % be == 0
    return n // be * bb


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    verify = '--verify' in sys.argv
    if len(args) != 3:
        sys.exit(__doc__)
    src, out_gu, out_dn = args
    shards = sorted(glob.glob(os.path.join(src, '*.gguf'))) if os.path.isdir(src) else [src]
    for o in (out_gu, out_dn):
        if os.path.exists(o):
            sys.exit(f'{o} exists; refusing to overwrite')
    # layer -> {'gate': (path, abs_offset, per_expert_bytes, n_experts), ...}
    layers = {}
    for p in shards:
        _, ts, _ = parse(p)
        for name, (dims, typ, off) in ts.items():
            m = re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$', name)
            if m:
                n_exp = dims[-1]
                per = tensor_bytes(dims, typ) // n_exp
                layers.setdefault(int(m[1]), {})[m[2]] = (p, off, per, n_exp)
    if not layers:
        sys.exit('no packed routed-expert tensors (blk.N.ffn_{gate,up,down}_exps.weight) found')
    n_layers = max(layers) + 1
    n_exp = {v[3] for L in layers.values() for v in L.values()}
    assert len(n_exp) == 1, 'layers differ in expert count'
    n_exp = n_exp.pop()
    rnd = lambda x: (x + ALIGN - 1) // ALIGN * ALIGN
    plan = []  # (layer, gate, up, down, gu_base, gu_stride, dn_base, dn_stride)
    gu_pos = dn_pos = ALIGN
    skipped = []
    limit = next((int(a.split('=', 1)[1]) for a in sys.argv[1:] if a.startswith('--layers=')), n_layers)
    for l in range(min(limit, n_layers)):
        L = layers.get(l)
        if not L or set(L) != {'gate', 'up', 'down'} or (L['gate'][2] + L['up'][2]) % ALIGN:
            if L:
                skipped.append(l)
            continue
        g, up, d = L['gate'], L['up'], L['down']
        gu_stride, dn_stride = g[2] + up[2], rnd(d[2])
        plan.append((l, g, up, d, gu_pos, gu_stride, dn_pos, dn_stride))
        gu_pos += gu_stride * n_exp
        dn_pos += dn_stride * n_exp
    if skipped:
        print(f'layers not packed (gate+up not a multiple of 4096 or incomplete): {skipped}')
    print(f'{len(plan)} layers x {n_exp} experts: gate+up {gu_pos / 2**30:.2f} GiB -> {out_gu}, '
          f'down {dn_pos / 2**30:.2f} GiB -> {out_dn}')
    if '--dry-run' in sys.argv:
        return

    def header(kind, rows):
        h = bytearray(ALIGN)
        h[0:8] = b'ZMXPACK1'
        struct.pack_into('<IIII', h, 8, kind, n_layers, n_exp, 0)
        assert 24 + 32 * n_layers <= ALIGN
        for l, base, stride, payload, src in rows:
            struct.pack_into('<QQQQ', h, 24 + 32 * l, base, stride, payload, src)
        return bytes(h)

    gu_rows = [(l, gb, gs, g[2] + up[2], g[1]) for l, g, up, d, gb, gs, db, ds in plan]
    dn_rows = [(l, db, ds, d[2], d[1]) for l, g, up, d, gb, gs, db, ds in plan]
    fds = {p: os.open(p, os.O_RDONLY) for p in shards}
    t0 = time.time()
    with open(out_gu, 'xb') as fgu, open(out_dn, 'xb') as fdn:
        fgu.write(header(1, gu_rows))
        fdn.write(header(2, dn_rows))
        for l, g, up, d, gb, gs, db, ds in plan:
            for e in range(n_exp):
                a = os.pread(fds[g[0]], g[2], g[1] + e * g[2])
                b = os.pread(fds[up[0]], up[2], up[1] + e * up[2])
                c = os.pread(fds[d[0]], d[2], d[1] + e * d[2])
                assert len(a) == g[2] and len(b) == up[2] and len(c) == d[2]
                assert fgu.tell() == gb + e * gs and fdn.tell() == db + e * ds
                fgu.write(a + b)
                fdn.write(c + bytes(ds - d[2]))
            for p in {g[0], up[0], d[0]}:
                os.posix_fadvise(fds[p], 0, 0, os.POSIX_FADV_DONTNEED)
            print(f'  layer {l} done ({time.time() - t0:.0f} s)', flush=True)
        for f in (fgu, fdn):
            f.flush()
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    print(f'written in {time.time() - t0:.0f} s')
    if not verify:
        return
    buf = mmap.mmap(-1, max(max(r[2] for r in gu_rows), max(r[2] for r in dn_rows)))
    vgu, vdn = os.open(out_gu, os.O_RDONLY | os.O_DIRECT), os.open(out_dn, os.O_RDONLY | os.O_DIRECT)
    bad = 0
    for l, g, up, d, gb, gs, db, ds in plan:
        for e in range(n_exp):
            n = os.preadv(vgu, [memoryview(buf)[:gs]], gb + e * gs)
            ref = os.pread(fds[g[0]], g[2], g[1] + e * g[2]) + os.pread(fds[up[0]], up[2], up[1] + e * up[2])
            bad += n != gs or buf[:gs] != ref
            n = os.preadv(vdn, [memoryview(buf)[:ds]], db + e * ds)
            bad += n != ds or buf[:d[2]] != os.pread(fds[d[0]], d[2], d[1] + e * d[2])
        for p in {g[0], up[0], d[0]}:
            os.posix_fadvise(fds[p], 0, 0, os.POSIX_FADV_DONTNEED)
    print(f'verified {len(plan) * n_exp} experts with O_DIRECT, mismatches: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
