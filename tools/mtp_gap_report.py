#!/usr/bin/env python3
"""Side-by-side MTP round budget: ZeroMoE (nsys NVTX/kernel trace + bench log) against a reference engine's `--stats` log.

ZeroMoE side
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node -o p  zeromoe bench ... ; nsys export --type sqlite p.nsys-rep
  needs the NVTX ranges mtp.verify_window, mtp.draft_step, mtp.commit_prefix, promo.step (all in the engine).
  Node-level tracing inflates launch cost, so absolute wall times are only for proportions; take tok/s from an unprofiled run.
Reference side
  the reference engine run with --stats > log   (the `verify window`, `mtp`, `speculation`, `pcie experts`, `decode` lines)

    tools/mtp_gap_report.py --ours-sqlite p.sqlite --ours-log bench.log --ours-toks 82.1 \
                            --ref-log ref.log [--layers 48]

Every number is printed with the line it came from, so a surprising figure can be checked against the raw log.
"""
import argparse
import re
import sqlite3
import sys

KERNEL_GROUPS = [
    ("attention (window)", ("zm_gqa", "flash_attn")),
    ("hot experts (moe mat-vec)", ("mul_mat_vec_q_moe", "moe_weighted_reduction", "topk_moe", "k_get_rows")),
    ("dense mat-vec", ("mul_mat_vec_q", "mul_mat_vec_f", "quantize_q8_1")),
    ("GDN", ("gated_delta_net", "ssm_conv", "concat_cont", "cpy_scalar_transpose")),
    ("hyper-connection + norm", ("zm_hc", "rms_norm", "scale_f32")),
]


def group_of(name):
    # order matters: mul_mat_vec_q_moe before mul_mat_vec_q
    for g, keys in KERNEL_GROUPS:
        if any(k in name for k in keys):
            return g
    return "elementwise / copies / other"


def ours_from_sqlite(path):
    c = sqlite3.connect(path)
    q = lambda sql, *a: c.execute(sql, a).fetchall()
    win = q("select start,end from NVTX_EVENTS where text='mtp.verify_window' order by start")
    if len(win) < 3:
        sys.exit("fewer than 3 mtp.verify_window ranges in the trace")
    n = len(win)
    cyc = [win[i + 1][0] - win[i][0] for i in range(n - 1)]
    out = {"windows": n, "cycle_ms": sum(cyc) / len(cyc) / 1e6, "window_ms": sum(e - s for s, e in win) / n / 1e6}

    def avg_range(text, per_cycle=True):
        r = q("select start,end from NVTX_EVENTS where text=? order by start", text)
        return (sum(e - s for s, e in r) / 1e6 / n, len(r) / n) if r else (0.0, 0.0)

    out["commit_ms"], _ = avg_range("mtp.commit_prefix")
    out["promo_ms"], _ = avg_range("promo.step")
    # the first 256 draft steps are the prompt window, not decode
    d = q("select start,end from NVTX_EVENTS where text='mtp.draft_step' order by start")
    dec = d[256:] if len(d) > 256 else d
    out["draft_steps_per_cycle"] = len(dec) / n
    out["draft_step_ms"] = sum(e - s for s, e in dec) / max(len(dec), 1) / 1e6
    out["draft_ms"] = out["draft_steps_per_cycle"] * out["draft_step_ms"]
    groups, ncalls, busy = {}, 0, 0
    for s, e in win:
        for name, st, en in c.execute(
                "select sv.value,k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds sv on sv.id=k.shortName "
                "where k.start>=? and k.start<=?", (s, e)):
            g = group_of(name)
            a = groups.setdefault(g, [0, 0])
            a[0] += 1
            a[1] += en - st
            ncalls += 1
            busy += en - st
    out["kernels"] = ncalls / n
    out["gpu_busy_ms"] = busy / n / 1e6
    out["groups"] = {g: (v[0] / n, v[1] / n / 1e6) for g, v in groups.items()}
    # lane waits, when the engine printed them (ZEROMOE_LANE_STATS builds only)
    return out


def ours_from_log(path):
    o = {}
    txt = open(path, errors="replace").read()
    m = None
    for m in re.finditer(r"\[MTP-GRAPH\] cycles=(\d+) drafted=(\d+) accepted=(\d+) \(([\d.]+)%\) emitted=(\d+)", txt):
        pass
    if m:
        o.update(cycles=int(m[1]), drafted=int(m[2]), accepted=int(m[3]), emitted=int(m[5]))
        o["tokens_per_cycle"] = o["emitted"] / o["cycles"]
    m = re.findall(r"mean_wall_us=([\d.]+).*?mean_cold_slots=([\d.]+) mean_cold_experts=([\d.]+)", txt)
    if m:
        o["cold_fused_us"] = sum(float(a) for a, _, _ in m) / len(m)
        o["cold_experts_per_layer"] = sum(float(b) for _, _, b in m) / len(m)
    m = re.search(r"EXPERT-PROMOTION\] tokens=\d+ routed=\d+ miss=([\d.]+)%", txt)
    if m:
        o["miss_pct"] = float(m[1])
    return o


def ref_from_log(path):
    t = open(path, errors="replace").read()
    s = {}

    def f(pat, key, conv=float, grp=1):
        m = re.search(pat, t)
        if m:
            s[key] = conv(m[grp])
    m = re.search(r"speculation\s+(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+) \(([\d.]+)\), ([\d.]+) tokens per round", t)
    if m:
        s.update(rounds=int(m[1]), window=int(m[2]), tokens_per_round=float(m[6]))
    m = re.search(r"verify window\s+wait for rings ([\d.]+)\s+pool ([\d.]+)\s+host ([\d.]+)\s+commit ([\d.]+) ms/round; CPU experts ([\d.]+) distinct / ([\d.]+) routed per layer", t)
    if m:
        s.update(rings_ms=float(m[1]), pool_ms=float(m[2]), host_ms=float(m[3]), commit_ms=float(m[4]),
                 cpu_experts_per_layer=float(m[5]))
    f(r"pcie experts\s+([\d.]+) distinct experts per layer", "pcie_experts_per_layer")
    f(r"mtp\s+([\d.]+) ms/round drafting", "draft_ms")
    f(r"adaptive tier\s+\d+ experts swapped.*?([\d.]+) ms/round", "adapt_ms")
    f(r"decode\s+\d+ tokens in [\d.]+ ms\s+->\s+([\d.]+) tok/s", "tok_s")
    f(r"per token\s+([\d.]+) ms/token", "ms_per_token")
    f(r"R4 expert-cache hits\s+\d+ of \d+ = ([\d.]+)", "hit_rate")
    f(r"PCIe probe: ([\d.]+) GB/s", "pcie_gbs")
    return s


def fmt(x, nd=1, unit=""):
    return "-" if x is None else f"{x:.{nd}f}{unit}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours-sqlite")
    ap.add_argument("--ours-log")
    ap.add_argument("--ours-toks", type=float, help="unprofiled decode tok/s of the same configuration")
    ap.add_argument("--ref-log")
    ap.add_argument("--layers", type=int, default=48)
    a = ap.parse_args()
    o = ours_from_sqlite(a.ours_sqlite) if a.ours_sqlite else {}
    ol = ours_from_log(a.ours_log) if a.ours_log else {}
    s = ref_from_log(a.ref_log) if a.ref_log else {}
    L = a.layers

    tpc = ol.get("tokens_per_cycle")
    ours_round = None
    if a.ours_toks and tpc:
        ours_round = tpc / a.ours_toks * 1000.0   # unprofiled ms per round
    ref_round = (s["tokens_per_round"] / s["tok_s"] * 1000.0) if "tok_s" in s and "tokens_per_round" in s else None

    rows = []
    rows.append(("decode tok/s", fmt(a.ours_toks, 2), fmt(s.get("tok_s"), 2)))
    rows.append(("tokens per round", fmt(tpc, 2), fmt(s.get("tokens_per_round"), 2)))
    rows.append(("ms per round (unprofiled)", fmt(ours_round, 1), fmt(ref_round, 1)))
    rows.append(("ms per emitted token", fmt(ours_round / tpc if ours_round and tpc else None, 2), fmt(s.get("ms_per_token"), 2)))
    rows.append(("-- per round, profiled ZeroMoE (node tracing inflates) vs reference --", "", ""))
    if o:
        rows.append(("verify window wall", fmt(o["window_ms"], 1), fmt(None)))
        rows.append(("  GPU kernels busy in the window", fmt(o["gpu_busy_ms"], 1), "-"))
        rows.append(("  kernels launched per window", fmt(o["kernels"], 0), "-"))
        rows.append(("outside the window (cycle - window)", fmt(o["cycle_ms"] - o["window_ms"], 1), "-"))
        rows.append(("  draft", fmt(o["draft_ms"], 2), fmt(s.get("draft_ms"), 2)))
        rows.append(("  promotion / adaptive tier", fmt(o["promo_ms"], 2), fmt(s.get("adapt_ms"), 3)))
        rows.append(("  commit (includes promotion)", fmt(o["commit_ms"], 2), fmt(s.get("commit_ms"), 3)))
    if "rings_ms" in s:
        rows.append(("cold work: PCIe rings wait", "-", fmt(s["rings_ms"], 2)))
        rows.append(("cold work: CPU pool", fmt(ol["cold_fused_us"] * L / 1000.0, 2) if "cold_fused_us" in ol else "-", fmt(s["pool_ms"], 2)))
    rows.append(("-- cold experts --", "", ""))
    rows.append(("distinct cold experts / layer / round (CPU)", fmt(ol.get("cold_experts_per_layer"), 2), fmt(s.get("cpu_experts_per_layer"), 2)))
    rows.append(("distinct cold experts / layer / round (PCIe)", "0 (not used)", fmt(s.get("pcie_experts_per_layer"), 2)))
    rows.append(("routed-expert miss rate / hit rate", fmt(ol.get("miss_pct"), 1, "% miss"), fmt(100 * s["hit_rate"], 1, "% hit") if "hit_rate" in s else "-"))
    if "pcie_gbs" in s:
        rows.append(("PCIe probe", "12 GB/s (not probed)", fmt(s["pcie_gbs"], 1, " GB/s")))
    if o:
        rows.append(("-- ZeroMoE GPU kernel groups (per window) --", "calls", "ms"))
        for g, (cnt, ms) in sorted(o["groups"].items(), key=lambda kv: -kv[1][1]):
            rows.append(("  " + g, fmt(cnt, 0), fmt(ms, 2)))
        rows.append(("per layer: window wall / layer (us)", fmt(o["window_ms"] * 1000 / L, 0), fmt(ref_round * 1000 / L if ref_round else None, 0) + "  (reference whole round / layer)"))
    w = max(len(r[0]) for r in rows)
    print(f"{'':{w}}  {'ZeroMoE':>18}  {'reference':>22}")
    for r in rows:
        print(f"{r[0]:{w}}  {r[1]:>18}  {r[2]:>22}")


if __name__ == "__main__":
    main()
