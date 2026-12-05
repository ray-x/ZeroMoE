#!/usr/bin/env python3
"""Compare the C++ MLX layer-0 taps against an independent MLX reference.

Run the C++ binary with ZEROMOE_MLX_DUMP_DIR=<dir>, then this script with the
same model directory.  The reference intentionally re-states the oQ/oMLX
layout and equations (fused in_proj order q|k|v|r|gate|sink, interleaved
w13 gate/up rows, NVFP4 post-scale) so a mismatch points at the C++ side.
"""
import json
import os
import struct
import sys

import mlx.core as mx
import numpy as np

ROOT = os.environ.get(
    "ZEROMOE_MLX_MODEL",
    "/Users/rayxu/.lmstudio/models/mlx-community/Inkling-2-Mini-oQ4e-mtp",
)
DUMP = os.environ.get("ZEROMOE_MLX_DUMP_DIR", "")
if not DUMP:
    raise SystemExit("ZEROMOE_MLX_DUMP_DIR is required")

CFG = json.load(open(os.path.join(ROOT, "config.json")))
T = CFG["text_config"]
Q = CFG.get("quantization_config") or CFG.get("quantization") or {}
H = T["hidden_size"]
HEADS = T["num_attention_heads"]
KV = T["num_key_value_heads"]
D = T["head_dim"]
DREL = T["d_rel"]
EXTENT = T["rel_extent"]
WINDOW = T["sliding_window_size"]
W = T["sconv_kernel_size"]
F = T["intermediate_size"]
E = T["n_routed_experts"]
TOPK = T["num_experts_per_tok"]
EPS = T["rms_norm_eps"]
QKCLIP = T["qk_l2_clip_threshold"]
RCLIP = T["rel_l2_clip_threshold"]
GATE_CAP = T["mlp_gate_softcap"]
UP_CAP = T["mlp_up_softcap"]
ROUTE_SCALE = T["route_scale"]
NVFP4_DEN = 448.0 * 6.0
LOCAL = set(T.get("local_layer_ids") or [])
SLIDING = 0 in LOCAL or (not LOCAL and (0 + 1) % 6 != 0)


def qspec(name):
    base = name.rsplit(".", 1)[0] if name.endswith((".weight", ".scales", ".biases")) else name
    entry = Q.get(base)
    if isinstance(entry, dict):
        return entry
    return {"bits": Q.get("bits", 4), "group_size": Q.get("group_size", 64),
            "mode": Q.get("mode", "affine")}


shards = []
for name in sorted(os.listdir(ROOT)):
    if name.endswith(".safetensors"):
        shards.append(mx.load(os.path.join(ROOT, name)))
TENSORS = {}
for shard in shards:
    TENSORS.update(shard)


def t(name):
    if name not in TENSORS:
        raise KeyError(name)
    return TENSORS[name]


def rms(x, weight=None, eps=1e-6):
    return mx.fast.rms_norm(x, weight, eps)


def qmm(x, base, biases=True):
    spec = qspec(base)
    w = t(base + ".weight")
    s = t(base + ".scales")
    b = t(base + ".biases") if biases and base + ".biases" in TENSORS else None
    return mx.quantized_matmul(
        x, w, s, b, transpose=True,
        group_size=spec["group_size"], bits=spec["bits"],
        mode=spec.get("mode", "affine"))


def clip(x, scale, threshold):
    xf = x.astype(mx.float32)
    if scale is not None:
        xf = xf * scale.astype(mx.float32)
    norm = mx.sqrt(mx.sum(mx.square(xf), axis=-1, keepdims=True))
    return (xf * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(x.dtype)


def short_conv(x, weight, state, scale, residual=None, dtype=None):
    width = weight.shape[1]
    xf = x.astype(mx.float32)
    context = mx.concatenate([state, xf], axis=1)
    out = mx.zeros((1, x.shape[1], x.shape[2]), mx.float32)
    wf = weight.astype(mx.float32)
    for lag in range(width):
        out = out + context[:, lag:lag + x.shape[1]] * wf[:, lag][None, None, :]
    out = (out + xf) * scale
    combined = mx.concatenate([state, xf], axis=1)
    state = combined[:, combined.shape[1] - (width - 1):]
    if dtype is not None:
        out = out.astype(dtype)
    if residual is not None:
        out = out.astype(mx.float32) + residual.astype(mx.float32)
    return out, state


def attn_res_mix(blocks, partial, query):
    states = mx.stack([*blocks, partial], axis=-2)
    keys = rms(states, None, 1e-6)
    q = query.reshape(query.shape[0], H)
    scores = mx.matmul(keys, mx.contiguous(mx.swapaxes(q, -1, -2)))
    scores = scores * (H ** -0.5)
    weights = mx.softmax(scores, axis=-2)
    weights = mx.swapaxes(weights, -1, -2)
    return mx.matmul(weights, keys)


def mask_bias(rel, q_offset, keys, sliding, extent, sink):
    rl = mx.swapaxes(rel, 1, 2)  # [1,H,L,extent]
    length = rel.shape[1]
    dist = (mx.arange(length)[:, None] + q_offset) - mx.arange(keys)[None, :]
    dist = dist[None, None, :, :]
    idx = mx.clip(dist, 0, extent - 1)
    bias = mx.take_along_axis(rl, idx, axis=-1)
    bias = mx.where(dist >= extent, mx.array(0.0, mx.bfloat16), bias.astype(mx.bfloat16))
    masked = dist < 0
    if sliding > 0:
        masked = masked | (dist >= sliding)
    out = mx.where(masked, mx.array(-1e30, mx.bfloat16), bias)
    return mx.concatenate([out, sink.astype(mx.bfloat16)], axis=-1)


def situ(gate, up, gate_cap, up_cap):
    g = mx.tanh(gate / gate_cap) * gate_cap * mx.sigmoid(gate)
    u = mx.tanh(up / up_cap) * up_cap
    return g * u


def expert_routes(x, ln):
    pre = f"model.layers.{ln}.mlp.experts."
    rw = t(f"model.layers.{ln}.mlp.router_weight")
    rb = t(f"model.layers.{ln}.mlp.router_bias")
    logits = x.astype(mx.float32) @ rw.T
    scores = mx.sigmoid(logits)
    part = mx.argpartition(-(scores + rb), TOPK - 1, axis=-1)
    idx = part[..., :TOPK]
    w = mx.take_along_axis(scores, idx, axis=-1)
    w = w / (w.sum(axis=-1, keepdims=True) + 1e-20) * ROUTE_SCALE
    mx.eval(idx, w)
    return idx, w


def expert_forward(x, idx, w, ln):
    pre = f"model.layers.{ln}.mlp.experts."
    n, k = idx.shape
    out = np.zeros((n, k, H), np.float32)
    for e in range(E):
        rows = np.where(np.asarray(idx) == e)
        if rows[0].size == 0:
            continue
        xe = x[mx.array(rows[0])]
        spec13 = qspec(pre + "w13")
        spec2 = qspec(pre + "w2")
        w13 = t(pre + "w13.weight")[e]
        s13 = t(pre + "w13.scales")[e]
        b13 = t(pre + "w13.biases")[e] if pre + "w13.biases" in TENSORS else None
        w2 = t(pre + "w2.weight")[e]
        s2 = t(pre + "w2.scales")[e]
        b2 = t(pre + "w2.biases")[e] if pre + "w2.biases" in TENSORS else None
        gate_w = mx.reshape(w13.reshape(F, 2, -1)[:, 0], (F, -1))
        up_w = mx.reshape(w13.reshape(F, 2, -1)[:, 1], (F, -1))
        gate_s = mx.reshape(s13.reshape(F, 2, -1)[:, 0], (F, -1))
        up_s = mx.reshape(s13.reshape(F, 2, -1)[:, 1], (F, -1))
        gate_b = up_b = None
        if b13 is not None:
            gate_b = mx.reshape(b13.reshape(F, 2, -1)[:, 0], (F, -1))
            up_b = mx.reshape(b13.reshape(F, 2, -1)[:, 1], (F, -1))
        gate = mx.quantized_matmul(
            xe, gate_w, gate_s, gate_b, transpose=True,
            group_size=spec13["group_size"], bits=spec13["bits"],
            mode=spec13.get("mode", "affine")).astype(mx.float32)
        up = mx.quantized_matmul(
            xe, up_w, up_s, up_b, transpose=True,
            group_size=spec13["group_size"], bits=spec13["bits"],
            mode=spec13.get("mode", "affine")).astype(mx.float32)
        if spec13.get("mode", "affine") == "nvfp4":
            s13v = float(t(pre + "w13.global_scale")[e]) / NVFP4_DEN
            gate = gate * s13v
            up = up * s13v
        act = situ(gate, up, GATE_CAP, UP_CAP).astype(x.dtype)
        down = mx.quantized_matmul(
            act, w2, s2, b2, transpose=True,
            group_size=spec2["group_size"], bits=spec2["bits"],
            mode=spec2.get("mode", "affine")).astype(mx.float32)
        if spec2.get("mode", "affine") == "nvfp4":
            s2v = float(t(pre + "w2.global_scale")[e]) / NVFP4_DEN
            down = down * s2v
        down_np = np.asarray(down.astype(mx.float32))
        for r, (row, col) in enumerate(zip(rows[0], rows[1])):
            out[row, col] = down_np[r]
    out = mx.array(out)
    # sum over k
    return (out * w[..., None]).sum(axis=-2)


def main():
    ids = mx.array([371, 151451, 149879, 151194, 149884], mx.int32)[None, :]
    embed = mx.take(t("model.embed.weight"), ids, axis=0)
    embed_s = mx.take(t("model.embed.scales"), ids, axis=0)
    embed_b = mx.take(t("model.embed.biases"), ids, axis=0)
    h = mx.dequantize(embed, embed_s, embed_b, group_size=64, bits=8,
                      mode="affine")
    h = rms(h.astype(mx.bfloat16), t("model.embed_norm.weight"), EPS)
    h_n = rms(h.astype(mx.float32), None, 1e-6)

    xq = rms(h, t("model.layers.0.attn_norm.weight"), EPS).astype(h.dtype)
    proj = qmm(xq, "model.layers.0.attn.in_proj")
    dq, dkv, dr = HEADS * D, KV * D, HEADS * DREL
    q, k, v, r, gate, sink = mx.split(proj, [dq, dq + dkv, dq + 2 * dkv,
                                              dq + 2 * dkv + dr,
                                              dq + 2 * dkv + dr + dq], axis=-1)
    k, _ = short_conv(k, t("model.layers.0.attn.k_conv"),
                      mx.zeros((1, W - 1, dkv), mx.float32),
                      (W + 1) ** -0.5, dtype=h.dtype)
    v, _ = short_conv(v, t("model.layers.0.attn.v_conv"),
                      mx.zeros((1, W - 1, dkv), mx.float32),
                      (W + 1) ** -0.5)
    q = clip(q.reshape(1, -1, HEADS, D), t("model.layers.0.attn.q_scale"), QKCLIP)
    k = clip(k.reshape(1, -1, KV, D), None, QKCLIP)
    v = rms(v.astype(mx.float32).reshape(1, -1, KV, D), None, EPS).astype(h.dtype)
    r = clip(r.reshape(1, -1, HEADS, DREL), t("model.layers.0.attn.r_scale"), RCLIP)
    rel = r @ t("model.layers.0.attn.rel_proj").astype(r.dtype)
    sink = sink.reshape(1, -1, HEADS).swapaxes(1, 2)[..., None]
    mask = mask_bias(rel, 0, q.shape[1], WINDOW, WINDOW, sink)
    qh = q.transpose(0, 2, 1, 3)
    kh = k.transpose(0, 2, 1, 3)
    vh = v.transpose(0, 2, 1, 3)
    groups = HEADS // KV
    kh = mx.broadcast_to(kh[:, :, None], (1, KV, groups, kh.shape[2], D)).reshape(1, HEADS, kh.shape[2], D)
    vh = mx.broadcast_to(vh[:, :, None], (1, KV, groups, vh.shape[2], D)).reshape(1, HEADS, vh.shape[2], D)
    kh = mx.concatenate([kh, mx.zeros((1, HEADS, 1, D), kh.dtype)], axis=2)
    vh = mx.concatenate([vh, mx.zeros((1, HEADS, 1, D), vh.dtype)], axis=2)
    scores = (qh @ kh.swapaxes(-1, -2)) * (D ** -0.5) + mask
    attn_heads = mx.softmax(scores, axis=-1) @ vh
    attn = attn_heads.transpose(0, 2, 1, 3).reshape(1, -1, HEADS * D)
    attn = (attn.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(h.dtype)
    out = qmm(attn, "model.layers.0.attn.o_proj")
    post, _ = short_conv(out, t("model.layers.0.attn_conv"),
                         mx.zeros((1, W - 1, H), mx.float32), (W + 1) ** -0.5)
    blocks = [h_n]
    mlp_in = attn_res_mix(blocks, rms(post, None, 1e-6),
                          t("model.layers.0.mlp_input.query"))
    mlp_in = mlp_in[:, :, 0, :]
    mlp_normed = rms(mlp_in, t("model.layers.0.mlp_norm.weight"), EPS).astype(h.dtype)
    idx, w = expert_routes(mlp_normed.reshape(-1, H), 0)
    # Router taps for the C++ comparison.
    rw = t("model.layers.0.mlp.router_weight")
    rb = t("model.layers.0.mlp.router_bias")
    logits = mlp_normed.reshape(-1, H).astype(mx.float32) @ rw.T
    for name, ref in (("router_logits", logits), ("router_indices", idx),
                      ("router_weights", w)):
        path = os.path.join(DUMP, f"cpp_{name}.npy")
        if os.path.exists(path):
            got = np.asarray(mx.load(path).astype(mx.float32))
            refn = np.asarray(ref.astype(mx.float32))
            print(f"{name:12s} shape cpp={got.shape} py={refn.shape} "
                  f"equal={np.array_equal(got, refn)} "
                  f"max_abs={np.max(np.abs(got - refn)) if got.shape == refn.shape else 'na'}")
    # Isolate the router and expert math from upstream attention differences:
    # feed the C++ mlp_normed dump into the Python kernels.
    cpp_norm_path = os.path.join(DUMP, "cpp_mlp_normed.npy")
    if os.path.exists(cpp_norm_path):
        cpp_x = mx.load(cpp_norm_path).astype(mx.float32).reshape(-1, H)
        cpp_logits = cpp_x @ rw.T
        got = np.asarray(mx.load(os.path.join(DUMP, "cpp_router_logits.npy")))
        ref = np.asarray(cpp_logits)
        print(f"router_from_cpp_x max_abs={np.max(np.abs(got - ref)):.3e}")
        pre = "model.layers.0.mlp.experts."
        e = 0
        spec13 = qspec(pre + "w13")
        spec2 = qspec(pre + "w2")
        w13 = t(pre + "w13.weight")[e]
        s13 = t(pre + "w13.scales")[e]
        b13 = t(pre + "w13.biases")[e] if pre + "w13.biases" in TENSORS else None
        w2 = t(pre + "w2.weight")[e]
        s2 = t(pre + "w2.scales")[e]
        b2 = t(pre + "w2.biases")[e] if pre + "w2.biases" in TENSORS else None
        gate_w = mx.reshape(w13.reshape(F, 2, -1)[:, 0], (F, -1))
        up_w = mx.reshape(w13.reshape(F, 2, -1)[:, 1], (F, -1))
        gate_s = mx.reshape(s13.reshape(F, 2, -1)[:, 0], (F, -1))
        up_s = mx.reshape(s13.reshape(F, 2, -1)[:, 1], (F, -1))
        gate_b = up_b = None
        if b13 is not None:
            gate_b = mx.reshape(b13.reshape(F, 2, -1)[:, 0], (F, -1))
            up_b = mx.reshape(b13.reshape(F, 2, -1)[:, 1], (F, -1))
        g = mx.quantized_matmul(cpp_x, gate_w, gate_s, gate_b, transpose=True,
                                group_size=spec13["group_size"],
                                bits=spec13["bits"],
                                mode=spec13.get("mode", "affine")).astype(mx.float32)
        u = mx.quantized_matmul(cpp_x, up_w, up_s, up_b, transpose=True,
                                group_size=spec13["group_size"],
                                bits=spec13["bits"],
                                mode=spec13.get("mode", "affine")).astype(mx.float32)
        if spec13.get("mode", "affine") == "nvfp4":
            v = float(t(pre + "w13.global_scale")[e]) / NVFP4_DEN
            g = g * v
            u = u * v
        a = situ(g, u, GATE_CAP, UP_CAP).astype(mx.bfloat16)
        d = mx.quantized_matmul(a, w2, s2, b2, transpose=True,
                                group_size=spec2["group_size"],
                                bits=spec2["bits"],
                                mode=spec2.get("mode", "affine")).astype(mx.float32)
        if spec2.get("mode", "affine") == "nvfp4":
            d = d * (float(t(pre + "w2.global_scale")[e]) / NVFP4_DEN)
        for name, ref_arr in (("expert0_gate", g), ("expert0_up", u),
                              ("expert0_act", a), ("expert0_down", d)):
            path = os.path.join(DUMP, f"cpp_{name}.npy")
            if os.path.exists(path):
                got = np.asarray(mx.load(path).astype(mx.float32))
                refn = np.asarray(ref_arr.astype(mx.float32))
                print(f"{name:16s} shape cpp={got.shape} py={refn.shape} "
                      f"max_abs={np.max(np.abs(got - refn)) if got.shape == refn.shape else 'na'}")
    z = expert_forward(mlp_normed.reshape(-1, H), idx, w, 0).reshape(1, -1, H)
    final, _ = short_conv(z.astype(h.dtype), t("model.layers.0.mlp_conv"),
                          mx.zeros((1, W - 1, H), mx.float32),
                          (W + 1) ** -0.5, residual=post, dtype=h.dtype)

    checks = {
        "embed": (h, "cpp_embed.npy"),
        "h_n": (h_n, "cpp_h_n.npy"),
        "q_raw": (q if False else None, None),
        "q_clip": (q, "cpp_q_clip.npy"),
        "k_clip": (k, "cpp_k_clip.npy"),
        "v_norm": (v, "cpp_v_norm.npy"),
        "r_clip": (r, "cpp_r_clip.npy"),
        "rel": (rel, "cpp_rel.npy"),
        "mask": (mask, "cpp_mask.npy"),
        "sink": (sink, "cpp_sink.npy"),
        "attn": (attn_heads, "cpp_attn.npy"),
        "attn_proj": (out, "cpp_attn_proj.npy"),
        "post_attn": (post, "cpp_post_attn.npy"),
        "mlp_input": (mlp_in[:, :, None, :], "cpp_mlp_input.npy"),
        "mlp_normed": (mlp_normed, "cpp_mlp_normed.npy"),
        "expert_out": (z, "cpp_expert_out.npy"),
        "layer0_out": (final, "cpp_layer0_out.npy"),
    }
    for name, (ref, fn) in checks.items():
        if ref is None or not fn:
            continue
        path = os.path.join(DUMP, fn)
        if not os.path.exists(path):
            print(f"{name:12s} MISSING {path}")
            continue
        got = mx.load(path).astype(mx.float32)
        ref = ref.astype(mx.float32)
        got_np, ref_np = np.asarray(got), np.asarray(ref)
        if got_np.shape != ref_np.shape:
            print(f"{name:12s} SHAPE cpp={got_np.shape} py={ref_np.shape}")
            continue
        diff = got_np - ref_np
        rms_err = np.sqrt(np.mean(diff ** 2))
        base = np.sqrt(np.mean(ref_np ** 2)) + 1e-30
        print(f"{name:12s} rel_rms={rms_err / base:.3e} max_abs={np.max(np.abs(diff)):.3e}")


if __name__ == "__main__":
    main()
