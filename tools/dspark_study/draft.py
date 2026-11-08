"""Torch reference of the DSpark (DFlash) draft for DeepSeek-V4.1 Flash (offline acceptance study).

Mirrors ZeroMoE's V4.1 hyper-connection semantics (the collapse uses the PREVIOUS sub-block's gate:
seed [1,0,0,0], attention uses the previous FFN gate, FFN uses this layer's attention gate, the final collapse
uses the last FFN gate; draft flag dflash.dsv41_semantics) and llama.cpp's dflash.cpp / deepseek4.cpp graph for
everything else. See docs/design/dspark-support.md. No external oracle exists for this model: this is a
faithful port, validated by the acceptance numbers it produces (study.py).
"""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ray/Projects/llama.cpp/gguf-py")
from gguf import GGUFReader  # noqa: E402

from dequant import BLOCK, BYTES, FUNCS  # noqa: E402

DEV = "cuda"


def load_tensor(t, device=DEV):
    """Dequantize a GGUF tensor to float32 [out, in...] (numpy shape order) on the device."""
    name = t.tensor_type.name
    data = t.data
    if name in FUNCS:
        raw = torch.from_numpy(np.ascontiguousarray(data)).to(device)
        out = torch.empty(raw.shape[:-1] + (raw.shape[-1] // BYTES[name] * BLOCK[name],), device=device)
        step = max(1, (1 << 26) // raw.shape[-1])
        flat = raw.reshape(-1, raw.shape[-1])
        of = out.reshape(-1, out.shape[-1])
        for i in range(0, flat.shape[0], step):
            of[i:i + step] = FUNCS[name](flat[i:i + step])
        return out
    if name == "BF16":
        u = torch.from_numpy(np.ascontiguousarray(data).view(np.uint16).astype(np.int32)).to(device)
        return (u << 16).view(torch.float32)
    return torch.from_numpy(np.ascontiguousarray(data)).to(device).to(torch.float32)


def rms(x, w=None, eps=1e-20):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope(x, pos, base=10000.0, rot=64, inverse=False):
    """Plain interleaved-pair (NORM) rope on the LAST `rot` dims. x [..., T, ..., D]; pos [T] broadcast on dim 0 of x."""
    half = rot // 2
    i = torch.arange(half, device=x.device, dtype=torch.float32)
    freq = base ** (-2.0 * i / rot)
    ang = pos.to(torch.float32)[:, None] * freq[None, :]  # [T, half]
    c, s = torch.cos(ang), torch.sin(ang)
    if inverse:
        s = -s
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [half]
    c, s = c.reshape(shape), s.reshape(shape)
    head, tail = x[..., :-rot], x[..., -rot:]
    pair = tail.reshape(*tail.shape[:-1], half, 2)
    x0, x1 = pair[..., 0], pair[..., 1]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    tail = torch.stack([y0, y1], dim=-1).reshape(*tail.shape)
    return torch.cat([head, tail], dim=-1)


class Draft:
    def __init__(self, path, target_shards, device=DEV, expert_cache_gb=10.0):
        self.dev = device
        r = GGUFReader(path)
        kv = r.fields

        def f(k):
            v = kv["dflash." + k]
            return v.contents()

        self.n_layer = int(f("block_count"))
        self.D = int(f("embedding_length"))
        self.H = int(f("attention.head_count"))
        self.hd = int(f("attention.key_length"))
        self.rot = int(f("rope.dimension_count"))
        self.base = float(f("rope.freq_base"))
        self.eps = float(f("attention.layer_norm_rms_epsilon"))
        self.swa = int(f("attention.sliding_window"))
        self.n_exp = int(f("expert_count"))
        self.topk = int(f("expert_used_count"))
        self.exp_scale = float(f("expert_weights_scale"))
        self.og = int(f("attention.output_group_count"))
        self.orank = int(f("attention.output_lora_rank"))
        self.hc = int(f("hyper_connection.count"))
        self.hc_iters = int(f("hyper_connection.sinkhorn_iterations"))
        self.hc_eps = float(f("hyper_connection.epsilon"))
        self.block = int(f("block_size"))
        self.clamp = float(f("swiglu_clamp_exp")[0])
        self.clamp_sh = float(f("swiglu_clamp_shexp")[0])
        self.mask_id = int(kv["tokenizer.ggml.mask_token_id"].contents())
        # upstream llama.cpp picks graph_dsv41 on hyper_connection.single_pass (dsv41_semantics is informational)
        self.dsv41 = ("dflash.hyper_connection.single_pass" in kv and bool(kv["dflash.hyper_connection.single_pass"].contents())) or (
            "dflash.dsv41_semantics" in kv and bool(kv["dflash.dsv41_semantics"].contents()))
        print("draft dsv41_semantics:", self.dsv41, flush=True)
        T = {t.name: t for t in r.tensors}
        self.T = T
        g = lambda n: load_tensor(T[n], device)  # noqa: E731
        self.fc, self.enc_norm, self.out_norm = g("fc.weight"), g("enc.output_norm.weight"), g("output_norm.weight")
        self.mk1, self.mk2 = g("markov_w1.weight"), g("markov_w2.weight")  # [vocab, rank]
        self.conf_w = g("conf_proj.weight").reshape(-1)
        self.layers = []
        for il in range(self.n_layer):
            p = f"blk.{il}."
            L = {k: g(p + k + ".weight") for k in (
                "attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b", "attn_norm", "ffn_norm",
                "attn_q_a_norm", "attn_kv_a_norm", "attn_sinks", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp",
                "ffn_down_shexp", "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale",
                "hc_ffn_base")}
            L["bias"] = g(p + "exp_probs_b.bias")
            for k in ("gate", "up", "down"):
                t = T[p + f"ffn_{k}_exps.weight"]
                L[k + "_raw"] = torch.from_numpy(np.ascontiguousarray(t.data)).to(device)  # [E, rows, bytes]
                L[k + "_type"] = t.tensor_type.name
            self.layers.append(L)
        self.cache = {}
        self.cache_cap = int(expert_cache_gb * 1e9 / (2304 * 5120 * 2))
        # target embedding rows / output head (Q5_K), from the target shards
        self.target = {}
        for sp in target_shards:
            for t in GGUFReader(sp).tensors:
                if t.name in ("token_embd.weight", "output.weight"):
                    self.target[t.name] = t
        self.lm_head = load_tensor(self.target["output.weight"], device).to(torch.float16)  # [vocab, D]
        te = self.target["token_embd.weight"]
        self._embd_raw = torch.from_numpy(np.ascontiguousarray(te.data))
        self._embd_type = te.tensor_type.name

    def embed(self, ids):
        raw = self._embd_raw[torch.as_tensor(ids)].to(self.dev)
        return FUNCS[self._embd_type](raw)

    # ---- hyper-connections (V4.1 carry semantics) ----
    def hc_mix(self, res, fn, scale, base, carry):
        T, HC, D = res.shape
        flat = rms(res.reshape(T, HC * D), None, self.eps)
        mix = flat @ fn.T                                   # [T, (2+HC)*HC]
        pre = torch.sigmoid(mix[:, :HC] * scale[0] + base[:HC]) + self.hc_eps
        post = 2.0 * torch.sigmoid(mix[:, HC:2 * HC] * scale[1] + base[HC:2 * HC])
        comb = (mix[:, 2 * HC:] * scale[2] + base[2 * HC:]).reshape(T, HC, HC)  # [T, src, dst] (dst fastest)
        comb = torch.softmax(comb, dim=-1) + self.hc_eps
        e = self.hc_eps

        def norm_cols(c):   # sum over src for each dst
            return c / (c.sum(dim=1, keepdim=True) + e)

        def norm_rows(c):   # sum over dst for each src
            return c / (c.sum(dim=2, keepdim=True) + e)

        comb = norm_cols(comb)
        for _ in range(1, self.hc_iters):
            comb = norm_cols(norm_rows(comb))
        cur = (res * (pre if getattr(self, 'hc_own', False) else carry)[:, :, None]).sum(dim=1)  # carried gate (V4.1) or own
        return cur, post, comb, pre

    @staticmethod
    def hc_post(x, res, post, comb):
        # out[dst] = x * post[dst] + sum_src comb[src, dst] * res[src]
        return x[:, None, :] * post[:, :, None] + torch.einsum("tsd,tsk->tdk", comb, res)

    # ---- one draft block forward ----
    def forward_block(self, tokens, pos0, inj_k, inj_pos):
        """tokens: list of block token ids (anchor + masks); positions pos0..; inj_k[l]: [N, 512] injected keys
        (already roped) at positions inj_pos [N]. Returns (pre-norm hidden [T, D], logits [T, vocab])."""
        T = len(tokens)
        pos = torch.arange(pos0, pos0 + T, device=self.dev)
        x = self.embed(tokens)                               # [T, D]
        res = x[:, None, :].repeat(1, self.hc, 1)
        carry = torch.zeros(T, self.hc, device=self.dev)
        carry[:, 0] = 1.0
        for il, L in enumerate(self.layers):
            cur, post, comb, pre_a = self.hc_mix(res, L["hc_attn_fn"], L["hc_attn_scale"], L["hc_attn_base"], carry)
            cur = rms(cur, None, self.eps) * L["attn_norm"]
            attn = self.attention(L, cur, pos, inj_k[il], inj_pos)
            res = self.hc_post(attn, res, post, comb)
            cur, post, comb, pre_f = self.hc_mix(res, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"], pre_a)
            cur = rms(cur, None, self.eps) * L["ffn_norm"]
            ffn = self.moe(il, L, cur) + self.shared(L, cur)
            res = self.hc_post(ffn, res, post, comb)
            carry = pre_f
        hidden = (res * (carry if not getattr(self, 'hc_own', False) else carry)[:, :, None]).sum(dim=1)
        normed = rms(hidden, None, self.eps) * self.out_norm
        logits = normed.to(torch.float16) @ self.lm_head.T
        return hidden, logits.float()

    def attention(self, L, cur, pos, ik, ipos):
        T = cur.shape[0]
        qr = rms(cur @ L["attn_q_a"].T, None, self.eps) * L["attn_q_a_norm"]
        q = (qr @ L["attn_q_b"].T).reshape(T, self.H, self.hd)
        # V4.1 draft graph (llama.cpp dflash.cpp graph_dsv41): "single-pass mHC, no per-head q norm".
        q = rope(q if self.dsv41 else rms(q, None, self.eps), pos, self.base, self.rot)
        kv = rope(rms(cur @ L["attn_kv"].T, None, self.eps) * L["attn_kv_a_norm"], pos, self.base, self.rot)
        keys = torch.cat([ik, kv], dim=0)                    # [N+T, 512]
        kpos = torch.cat([ipos, pos], dim=0)
        sc = torch.einsum("thd,nd->thn", q, keys) / math.sqrt(self.hd)
        # DFlash drafts the noise block with NON-causal attention (llama.cpp sets causal_attn=false unless
        # dflash.attention.causal): the block sees all its own tokens; the sliding window only limits how far back.
        # graph_dsv41: "the whole block shares the mask row of its first query (the anchor)".
        qpos = pos[:1].expand_as(pos) if self.dsv41 else pos
        ok = (qpos[:, None] - kpos[None, :]) < self.swa
        sc = sc.masked_fill(~ok[:, None, :], float("-inf"))
        sink = L["attn_sinks"][None, :, None].expand(T, self.H, 1)
        pr = torch.softmax(torch.cat([sc, sink], dim=-1), dim=-1)[..., :-1]
        out = torch.einsum("thn,nd->thd", pr, keys)
        out = rope(out, pos, self.base, self.rot, inverse=True).reshape(T, self.og, -1)  # [T, groups, 4096]
        wa = L["attn_output_a"].reshape(self.og, self.orank, -1)                          # [g, 1024, 4096]
        oa = torch.einsum("tgi,gri->tgr", out, wa).reshape(T, -1)
        return oa @ L["attn_output_b"].T

    def _expert(self, il, L, kind, e):
        key = (il, kind, e)
        w = self.cache.get(key)
        if w is None:
            raw = L[kind + "_raw"][e]
            w = FUNCS[L[kind + "_type"]](raw).to(torch.float16)
            if len(self.cache) >= self.cache_cap:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = w
        return w

    def swiglu(self, g, u, c):
        return torch.nn.functional.silu(g.clamp(max=c)) * u.clamp(-c, c)

    def moe(self, il, L, cur):
        logits = cur @ L["ffn_gate_inp"].T
        probs = torch.sqrt(torch.nn.functional.softplus(logits))
        idx = torch.topk(probs + L["bias"], self.topk, dim=-1).indices
        w = probs.gather(1, idx)
        w = w / w.sum(dim=1, keepdim=True).clamp(min=6.103515625e-5) * self.exp_scale
        out = torch.zeros_like(cur)
        for t in range(cur.shape[0]):
            x = cur[t].to(torch.float16)
            for k in range(self.topk):
                e = int(idx[t, k])
                h = self.swiglu(self._expert(il, L, "gate", e) @ x, self._expert(il, L, "up", e) @ x, self.clamp)
                out[t] += w[t, k] * (self._expert(il, L, "down", e) @ h.to(torch.float16)).float()
        return out

    def shared(self, L, cur):
        h = self.swiglu(cur @ L["ffn_gate_shexp"].T, cur @ L["ffn_up_shexp"].T, self.clamp_sh)
        return h @ L["ffn_down_shexp"].T

    # ---- target-feature injection ----
    def inject(self, feats, pos):
        """feats [N, 3*D] (concatenated taps) at positions pos [N] -> per-stage roped K rows [layers][N, 512]."""
        g = rms(feats @ self.fc.T, None, self.eps) * self.enc_norm
        out = []
        for L in self.layers:
            kv = rms(g @ L["attn_kv"].T, None, self.eps) * L["attn_kv_a_norm"]
            out.append(rope(kv, pos, self.base, self.rot))
        return out

    # ---- Markov chain + confidence ----
    def draft_tokens(self, hidden, logits, anchor):
        prev = int(anchor)
        toks, confs = [], []
        for i in range(logits.shape[0]):
            w1 = self.mk1[prev]
            bias = self.mk2 @ w1
            col = logits[i] + bias
            conf = torch.sigmoid(torch.cat([hidden[i], w1]) @ self.conf_w)
            prev = int(col.argmax())
            toks.append(prev)
            confs.append(float(conf))
        return toks, confs
