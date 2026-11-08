"""Offline acceptance study: run the DSpark draft on recorded target decode data.

Input: dspark_dump.bin written by ZeroMoE (dspark_dump_path). For every recorded step with at least `swa`
committed positions before it, the draft sees the target features of the last `swa` committed positions and
the last committed token (anchor), drafts a block, and the proposals are compared with the target's actual next
tokens (greedy decode, so the recorded continuation is exactly what verification would accept).
"""
import argparse
import glob
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from draft import Draft  # noqa: E402


def load_dump(path):
    d = open(path, "rb").read()
    assert d[:4] == b"DSPK"
    _, nt, D = struct.unpack("<3i", d[4:16])
    rec = 8 + nt * D * 4
    n = (len(d) - 16) // rec
    a = np.frombuffer(d, dtype=np.uint8, offset=16)[: n * rec].reshape(n, rec)
    pos = a[:, 0:4].copy().view("<i4").ravel()
    tok = a[:, 4:8].copy().view("<i4").ravel()
    feat = a[:, 8:].copy().view("<f4").reshape(n, nt * D)
    return pos, tok, feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--target-dir", default="/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS")
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--no-markov", action="store_true")
    ap.add_argument("--cache-gb", type=float, default=10.0, help="GPU memory for dequantised draft experts")
    ap.add_argument("--steps-out", default="", help="save per-step confidence and per-position match as .npz")
    a = ap.parse_args()
    pos, tok, feat = load_dump(a.dump)
    shards = sorted(glob.glob(a.target_dir + "/*IQ2_XXS-0000?-of-00006.gguf"))
    t0 = time.time()
    dr = Draft(a.draft, shards, expert_cache_gb=a.cache_gb)
    print(f"draft loaded in {time.time() - t0:.1f}s  block={dr.block} swa={dr.swa} mask={dr.mask_id}", flush=True)
    breaks = np.where(np.diff(pos) != 1)[0] + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(pos)]
    B = dr.block
    feats_gpu = torch.from_numpy(feat).to(dr.dev)
    pos_gpu = torch.from_numpy(pos.astype(np.int64)).to(dr.dev)
    inj = dr.inject(feats_gpu, pos_gpu)            # per-stage roped K rows for every record
    acc_hist = np.zeros(B + 1, dtype=np.int64)     # accepted length 0..B
    first_ok = 0
    per_pos_ok = np.zeros(B, dtype=np.int64)
    per_pos_n = np.zeros(B, dtype=np.int64)
    conf_ok, conf_all = [], []
    step_conf, step_ok = [], []
    steps = 0
    t0 = time.time()
    for s, e in zip(starts, ends):
        for i in range(s + dr.swa, e - B - 1, a.stride):
            n = int(pos[i])                        # position of the anchor token (last committed)
            lo = i - dr.swa
            ik = [x[lo:i] for x in inj]
            ipos = pos_gpu[lo:i]
            anchor = int(tok[i])
            block = [anchor] + [dr.mask_id] * (B - 1)
            hidden, logits = dr.forward_block(block, n, ik, ipos)
            if a.no_markov:
                toks = logits.argmax(-1).tolist(); confs = [0.0] * B
            else:
                toks, confs = dr.draft_tokens(hidden, logits, anchor)
            truth = tok[i + 1:i + 1 + B].tolist()   # target's greedy continuation after the anchor
            m = 0
            while m < B and toks[m] == truth[m]:
                m += 1
            acc_hist[m] += 1
            step_conf.append(list(confs)); step_ok.append([int(toks[k] == truth[k]) for k in range(B)])
            for k in range(B):
                per_pos_n[k] += 1
                per_pos_ok[k] += int(toks[k] == truth[k])
                conf_all.append(confs[k]); conf_ok.append(int(toks[k] == truth[k]))
            steps += 1
            if steps % 20 == 0:
                mean_acc = (acc_hist * np.arange(B + 1)).sum() / steps
                print(f"steps {steps}  mean accepted prefix {mean_acc:.2f}  first-token acc {per_pos_ok[0] / per_pos_n[0]:.2f}"
                      f"  ({(time.time() - t0) / steps:.2f}s/step)", flush=True)
            if a.max_steps and steps >= a.max_steps:
                break
        if a.max_steps and steps >= a.max_steps:
            break
    if a.steps_out:
        np.savez(a.steps_out, conf=np.array(step_conf), ok=np.array(step_ok))
    mean_acc = (acc_hist * np.arange(B + 1)).sum() / max(steps, 1)
    print("\n== result ==")
    print(f"steps {steps}  block {B}")
    print("accepted-prefix histogram (0..%d):" % B, acc_hist.tolist())
    print(f"mean accepted prefix (drafted tokens accepted per step): {mean_acc:.3f}")
    print(f"tokens committed per target verify step (accepted + 1 target token): {mean_acc + 1:.3f}")
    print("per-position match rate:", [round(per_pos_ok[k] / max(per_pos_n[k], 1), 3) for k in range(B)])
    ca, co = np.array(conf_all), np.array(conf_ok)
    if ca.any():
        for th in (0.3, 0.5, 0.7, 0.9):
            sel = ca >= th
            print(f"confidence >= {th}: kept {sel.mean():.2f}, match rate {co[sel].mean() if sel.any() else float('nan'):.3f}")


if __name__ == "__main__":
    main()
