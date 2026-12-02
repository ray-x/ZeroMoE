#!/usr/bin/env python3
"""Per-token breakdown of the decode window of an nsys sqlite export (GPU kernels by class, copies, idle).
usage: dsv41_decode_breakdown.py <nsys.sqlite> <decode wall seconds> <decode intervals> [label]
The window is the last <wall> seconds up to the last GPU kernel. Matvec kernels are classed by their ggml quant type:
IQ* types are routed experts, Q4-Q8 and F32/BF16 types are dense weights."""
import collections, re, sqlite3, sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS",
         17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16"}


def classify(demangled, short):
    if "mul_mat_vec_q" in demangled or "mul_mat_vec_q" in short:
        m = re.search(r"ggml_type\)(\d+)", demangled)
        t = TYPES.get(int(m.group(1)), m.group(1)) if m else "?"
        return ("expert matvec " if t.startswith("IQ") else "dense matvec ") + t
    if "mul_mat_vec_f" in short:
        return "dense matvec F32/F16/BF16"
    if "mul_mat" in short or "mul_mat" in demangled[:80]:
        return "other matmul"
    if "quantize" in short:
        return "activation quantize"
    if "flash_attn" in short or "fattn" in demangled[:120]:
        return "flash attention"
    if "norm" in short:
        return "norms"
    if "argsort" in short or "top_k" in short:
        return "router / top-k sort"
    if "rope" in short:
        return "rope"
    return "other kernels"


def union(iv):
    iv = sorted(iv)
    total, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return total + (ce - cs if cs is not None else 0)


def main():
    db, wall, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    label = sys.argv[4] if len(sys.argv) > 4 else db
    c = sqlite3.connect(db)
    q = lambda s, *a: c.execute(s, a).fetchall()
    sid = {r[0]: r[1] for r in q("select id,value from StringIds")}
    end = q("select max(end) from CUPTI_ACTIVITY_KIND_KERNEL")[0][0]
    lo = end - int(wall * 1e9)
    cls = collections.defaultdict(lambda: [0, 0.0])
    busy = collections.defaultdict(list)
    for dev, dn, sn, s, e in q("select deviceId,demangledName,shortName,start,end from CUPTI_ACTIVITY_KIND_KERNEL where start>=?", lo):
        k = (dev, classify(sid.get(dn, ""), sid.get(sn, "")))
        cls[k][0] += 1
        cls[k][1] += e - s
        busy[dev].append((s, e))
    cop = collections.defaultdict(lambda: [0, 0.0])
    names = {r[0]: r[1] for r in q("select id,label from ENUM_CUDA_MEMCPY_OPER")}
    allbusy = [iv for d in busy.values() for iv in d]
    for kind, dev, b, s, e in q("select copyKind,deviceId,bytes,start,end from CUPTI_ACTIVITY_KIND_MEMCPY where start>=?", lo):
        k = (dev, names.get(kind, kind))
        cop[k][0] += b
        cop[k][1] += e - s
        allbusy.append((s, e))
    ms = lambda ns: ns / 1e6 / n
    print(f"=== {label}: window {wall:.3f} s, {n} token intervals = {wall * 1000 / n:.1f} ms/token (traced; slower than untraced)")
    for dev in sorted(busy):
        print(f"  device {dev}: kernels busy {ms(union(busy[dev])):5.1f} ms/token")
    print(f"  any GPU busy (kernels or copies) {ms(union(allbusy)):5.1f} ms/token; no GPU activity {wall * 1000 / n - ms(union(allbusy)):5.1f} ms/token")
    print("  kernel time by class (ms/token)      dev0   dev1   calls/token")
    classes = sorted({k[1] for k in cls}, key=lambda c_: -sum(cls[(d, c_)][1] for d in busy if (d, c_) in cls))
    for c_ in classes:
        d0, d1 = cls.get((0, c_), [0, 0]), cls.get((1, c_), [0, 0])
        if ms(d0[1] + d1[1]) < 0.15:
            continue
        print(f"    {c_:32s} {ms(d0[1]):6.2f} {ms(d1[1]):6.2f}   {(d0[0] + d1[0]) / n:7.1f}")
    dense = sum(v[1] for k, v in cls.items() if k[1].startswith("dense"))
    expert = sum(v[1] for k, v in cls.items() if k[1].startswith("expert"))
    total = sum(v[1] for v in cls.values())
    print(f"  totals ms/token: dense matvec {ms(dense):.2f}, expert matvec {ms(expert):.2f}, all other kernels {ms(total - dense - expert):.2f}")
    print("  copies                      MB/token   busy ms/token")
    for k, v in sorted(cop.items(), key=lambda kv: -kv[1][1]):
        if v[1] / 1e6 / n >= 0.1:
            print(f"    dev{k[0]} {k[1]:16s}  {v[0] / 1e6 / n:8.1f}   {ms(v[1]):6.2f}")


if __name__ == "__main__":
    main()
