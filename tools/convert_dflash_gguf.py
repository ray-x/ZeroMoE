#!/usr/bin/env python3
"""Convert a block drafter (model.safetensors + config.json) to a llama.cpp `dflash` GGUF.

    convert_dflash_gguf.py --safetensors model.safetensors --config config.json \
        --tokenizer-gguf <target>-00001-of-0000N.gguf --out draft-Q8_0.gguf [--type q8_0|bf16|f16|f32]

Two checkpoint formats:
  * z-lab / incoai DFlash, DFlash2 (`dflash_config`; dynamic conv, candidate selector): target_layer_ids index
    decoder-layer OUTPUTS (z-lab dflash/model.py: hidden_states[layer_id + 1]); llama.cpp taps layer INPUTS, so the
    GGUF gets id + 1 (as in the published GLM-5.3-Flash DFlash2 GGUF: [5,14,24,33,42] -> [6,15,25,34,43]).
  * speculators DSpark (`aux_hidden_state_layer_ids`, `transformer_layer_config`; Markov and confidence heads): aux
    hidden states are layer inputs (vLLM's capture), so the ids are kept. Block attention causal = not
    sliding_window_non_causal.
--layer-offset overrides the tap offset. Tensor names and metadata keys follow llama.cpp 8baabd53b
(src/models/dflash.cpp, common/speculative.cpp): 2-D matrices are quantized (Q8_0 default, or kept BF16); norms,
biases and conv base kernels stay F32. The tokenizer comes from the target's GGUF, the mask token from config.json.
Needs numpy and llama.cpp's gguf-py (--gguf-py). Tensors are written one at a time.
"""
import argparse
import json
import os
import struct
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer-gguf", required=True, help="the target model's GGUF (first shard) for tokenizer.*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--type", default="q8_0", choices=["q8_0", "bf16", "f16", "f32"])
    ap.add_argument("--layer-offset", type=int, default=None, help="added to the config's target layer ids")
    ap.add_argument("--gguf-py", default="", help="path to llama.cpp/gguf-py when gguf is not importable")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    import numpy as np
    import gguf
    from gguf import GGMLQuantizationType as Q

    top = json.load(open(a.config))
    dspark = "aux_hidden_state_layer_ids" in top
    if dspark:  # speculators layout: the backbone config is nested
        cfg = dict(top["transformer_layer_config"])
        dc = {"block_size": top["block_size"], "mask_token_id": top["mask_token_id"],
              "target_layer_ids": top["aux_hidden_state_layer_ids"]}
        offset = 0 if a.layer_offset is None else a.layer_offset
        causal = not bool(top.get("sliding_window_non_causal", False))
        sample_from_anchor = bool(top.get("sample_from_anchor", True))
    else:
        cfg = top
        dc = top["dflash_config"]
        offset = 1 if a.layer_offset is None else a.layer_offset
        causal = bool(top.get("is_causal", False))
        sample_from_anchor = None
    taps = [int(x) + offset for x in dc["target_layer_ids"]]
    print(f"{'DSpark' if dspark else 'DFlash'}: target layers {dc['target_layer_ids']} -> GGUF {taps}, "
          f"causal block {causal}", flush=True)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; not overwriting")

    # safetensors header
    f = open(a.safetensors, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    data_off = 8 + n
    raw = np.memmap(a.safetensors, dtype=np.uint8, mode="r")

    def load(name):
        h = header[name]
        b, e = h["data_offsets"]
        buf = raw[data_off + b:data_off + e]
        if h["dtype"] == "BF16":
            x = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif h["dtype"] == "F32":
            x = buf.view(np.float32)
        elif h["dtype"] == "F16":
            x = buf.view(np.float16).astype(np.float32)
        else:
            raise SystemExit(f"{name}: unsupported dtype {h['dtype']}")
        return x.reshape(h["shape"])

    L = cfg["num_hidden_layers"]
    names = {
        "fc.weight": "fc.weight",
        "hidden_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
        "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
        "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
        "candidate_selector.successor_codebook": "selector_successor.weight",
        "markov_head.markov_w1.weight": "markov_w1.weight",
        "markov_head.markov_w2.weight": "markov_w2.weight",
        "confidence_head.proj.weight": "conf_proj.weight",
        "confidence_head.proj.bias": "conf_proj.bias",
    }
    per_layer = {
        "attention_conv.base_kernel": "attn_conv_base",
        "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
        "mlp_conv.base_kernel": "ffn_conv_base",
        "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    for i in range(L):
        for k, v in per_layer.items():
            names[f"layers.{i}.{k}"] = f"blk.{i}.{v}"
    optional = ("_conv.", "candidate_selector.", "markov_head.", "confidence_head.")
    names = {k: v for k, v in names.items() if k in header or not any(o in k for o in optional)}
    missing = sorted(set(header) - set(names))
    absent = sorted(k for k in names if k not in header)
    if missing or absent:
        raise SystemExit(f"unmapped tensors {missing[:8]} / missing tensors {absent[:8]}")

    qtype = {"q8_0": Q.Q8_0, "bf16": Q.BF16, "f16": Q.F16, "f32": Q.F32}[a.type]

    def out_type(gname, shape):
        if len(shape) == 2 and min(shape) > 1 and not gname.endswith("norm.weight"):
            return qtype
        return Q.F32

    w = gguf.GGUFWriter(a.out, "dflash")
    arch = "dflash"
    w.add_type(gguf.GGUFType.MODEL)
    w.add_name(a.name or ("DSpark" if dspark else "DFlash") + " draft")
    w.add_block_count(L)
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg["num_key_value_heads"])
    w.add_key_length(cfg["head_dim"])
    w.add_value_length(cfg["head_dim"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_rope_freq_base(float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000.0))))
    w.add_bool(f"{arch}.attention.causal", causal)
    w.add_uint32(f"{arch}.block_size", dc["block_size"])
    for key in ("conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"):
        if key in dc:
            w.add_uint32(f"{arch}.{key}", dc[key])
    if sample_from_anchor is not None:
        w.add_bool(f"{arch}.sample_from_anchor", sample_from_anchor)
    w.add_array(f"{arch}.target_layers", taps)
    if cfg.get("use_sliding_window") and cfg.get("sliding_window"):
        w.add_sliding_window(cfg["sliding_window"])
        w.add_array(f"{arch}.attention.sliding_window_pattern",
                    [t == "sliding_attention" for t in cfg.get("layer_types", ["sliding_attention"] * L)])
    # tokenizer from the target
    r = gguf.GGUFReader(a.tokenizer_gguf)
    for k, field in r.fields.items():
        if not k.startswith("tokenizer."):
            continue
        t0 = field.types[0]
        val = field.contents()
        if t0 == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, val, t0, sub_type=field.types[1])
        else:
            w.add_key_value(k, val, t0)
    if "mask_token_id" in dc:
        w.add_mask_token_id(int(dc["mask_token_id"]))
    w.add_file_type({"q8_0": gguf.LlamaFileType.MOSTLY_Q8_0, "bf16": gguf.LlamaFileType.MOSTLY_BF16,
                     "f16": gguf.LlamaFileType.MOSTLY_F16, "f32": gguf.LlamaFileType.ALL_F32}[a.type])
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)

    order = sorted(names, key=lambda k: names[k])
    plan = []
    for k in order:
        shape = header[k]["shape"]
        t = out_type(names[k], shape)
        if t == Q.F32:
            w.add_tensor_info(names[k], shape, np.dtype(np.float32), int(np.prod(shape)) * 4)
        elif t == Q.F16:
            w.add_tensor_info(names[k], shape, np.dtype(np.float16), int(np.prod(shape)) * 2)
        elif t == Q.BF16:
            w.add_tensor_info(names[k], shape, np.dtype(np.uint16), int(np.prod(shape)) * 2, raw_dtype=t)
        else:
            bshape = gguf.quant_shape_to_byte_shape(shape, t)
            w.add_tensor_info(names[k], bshape, np.dtype(np.uint8), int(np.prod(bshape)), raw_dtype=t)
        plan.append((k, t))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    total = 0
    for i, (k, t) in enumerate(plan):
        if t == Q.BF16 and header[k]["dtype"] == "BF16":  # keep the checkpoint's bits
            hb, he = header[k]["data_offsets"]
            d = np.ascontiguousarray(raw[data_off + hb:data_off + he].view(np.uint16)).reshape(header[k]["shape"])
            w.write_tensor_data(d)
            total += d.nbytes
            print(f"[{i + 1}/{len(plan)}] {names[k]} {list(d.shape)} -> BF16 (copied) {d.nbytes / 2**20:.1f} MiB", flush=True)
            continue
        x = np.ascontiguousarray(load(k), dtype=np.float32)
        if t == Q.F32:
            d = x
        elif t == Q.F16:
            d = x.astype(np.float16)
        else:
            d = gguf.quants.quantize(x, t)
        w.write_tensor_data(d)
        total += d.nbytes
        print(f"[{i + 1}/{len(plan)}] {names[k]} {list(x.shape)} -> {t.name} {d.nbytes / 2**20:.1f} MiB", flush=True)
    w.close()
    print(f"wrote {a.out}: {total / 2**30:.2f} GiB of tensor data")


if __name__ == "__main__":
    main()
