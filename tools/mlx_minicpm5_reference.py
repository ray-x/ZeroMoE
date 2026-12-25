#!/usr/bin/env python3
"""Compare zeromoe_mlx --trace-dir output for MiniCPM5 with mlx-vlm's own model.

The reference runs mlx-vlm's minicpm5_moe classes. Routed oQh experts are expanded to ordinary float32 matrices
(rotation undone on the weight side), so nothing is shared with the engine's rotated kernels.

  zeromoe_mlx --model DIR --prompt-ids P --force-ids F --predict N --prefill-chunk C --trace-dir T
  mlx_minicpm5_reference.py --mlx-vlm SRC DIR P F T --predict N --prefill-chunk C [--dtype float32]
"""
import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class PlainExperts(nn.Module):
    """Stands in for SwitchLinear; expands only the experts a batch selects."""

    def __init__(self, tensors):
        super().__init__()
        self.t = {k: np.array(v.astype(mx.float32) if v.dtype == mx.bfloat16 else v) for k, v in tensors.items()}
        signs = self.t["oqh_signs"]
        self.inputs, self.block = signs.size, signs.shape[-1]
        self.bits = self.t["weight"].shape[-1] * 32 // self.inputs
        h = np.array([[1.0]], np.float32)
        while len(h) < self.block:
            h = np.block([[h, h], [h, -h]])
        self.h = h / np.sqrt(self.block)

    def expand(self, experts):
        words = mx.array(self.t["weight"][experts])
        groups = (*words.shape[:2], self.inputs // 128)
        w = mx.dequantize(words, mx.ones(groups), mx.full(groups, -(2**self.bits - 1) / 2), group_size=128, bits=self.bits)
        w = np.array(w) * self.t["rscale"][experts][..., None]
        return (w.reshape(-1, self.block) @ self.h).reshape(w.shape) * self.t["oqh_signs"].reshape(-1)

    def __call__(self, x, indices, sorted_indices=False, **_):
        used, local = np.unique(np.array(indices), return_inverse=True)
        w = mx.array(self.expand(used)).swapaxes(-1, -2)
        out = mx.gather_mm(x.astype(mx.float32), w, rhs_indices=mx.array(local.reshape(indices.shape).astype(np.uint32)))
        return out.astype(x.dtype)


def load(source, model_dir, dtype):
    package = types.ModuleType("mlx_vlm")  # skips the package's generation and vision imports
    package.__path__ = [str(source / "mlx_vlm")]
    sys.modules["mlx_vlm"] = package
    module = importlib.import_module("mlx_vlm.models.minicpm5_moe.minicpm5_moe")
    config_class = importlib.import_module("mlx_vlm.models.minicpm5_moe.config").ModelConfig
    config = json.loads((model_dir / "config.json").read_text())
    model = module.Model(config_class.from_dict(config))
    weights = {}
    for file in sorted(model_dir.glob("*.safetensors")):
        weights.update(mx.load(str(file)))
    for i in range(config["first_k_dense_replace"], config["num_hidden_layers"]):
        prefix = f"language_model.model.layers.{i}.mlp."
        fixed = weights.pop(f"zeromoe.router_bias.{i}", None)
        if fixed is not None:
            weights[prefix + "gate.e_score_correction_bias"] = fixed
        switch = model.language_model.model.layers[i].mlp.switch_mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            base = f"{prefix}switch_mlp.{name}."
            tensors = {k[len(base):]: weights.pop(k) for k in list(weights) if k.startswith(base)}
            object.__setattr__(switch, name, PlainExperts(tensors))
            switch.pop(name, None)
    spec = config["quantization"]
    nn.quantize(model, class_predicate=lambda path, m: (
        {k: spec[path][k] for k in ("bits", "group_size", "mode")} if f"{path}.scales" in weights else False))
    if dtype != mx.bfloat16:
        weights = {k: v.astype(dtype) if v.dtype == mx.bfloat16 else v for k, v in weights.items()}
    model.load_weights(list(weights.items()), strict=True)
    return model.language_model, config


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mlx-vlm", type=Path, required=True)
    p.add_argument("model", type=Path)
    p.add_argument("prompt_ids", type=Path)
    p.add_argument("force_ids", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--predict", type=int, default=64)
    p.add_argument("--prefill-chunk", type=int, default=256)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--batches", type=int, help="compare only the first N batches")
    p.add_argument("--save-trace", type=Path, help="also write the reference's own tensors in the engine's trace format")
    a = p.parse_args()
    lm, config = load(a.mlx_vlm, a.model, getattr(mx, a.dtype))
    prompt = [int(x) for x in a.prompt_ids.read_text().split()]
    forced = [int(x) for x in a.force_ids.read_text().split()][: a.predict]
    batches = [prompt[i:i + a.prefill_chunk] for i in range(0, len(prompt), a.prefill_chunk)] + [[t] for t in forced]
    batches = batches[: a.batches]

    captured = {}
    layers = lm.model.layers
    for i, layer in enumerate(layers):
        def wrap(inner, i):
            def call(x, *rest):
                captured[f"layer.{i}.ffn_norm"] = x
                return inner(x, *rest)
            return call
        layer.__dict__.pop("mlp", None)
        inner = layer["mlp"]
        if hasattr(inner, "gate") and hasattr(inner, "switch_mlp"):
            gate = inner["gate"]

            def route(x, gate=gate, i=i):
                ids, weights = gate(x)
                captured[f"layer.{i}.routes"], captured[f"layer.{i}.weights"] = ids, weights
                return ids, weights
            inner.pop("gate")
            object.__setattr__(inner, "gate", route)
        layer.pop("mlp")
        object.__setattr__(layer, "mlp", wrap(inner, i))

    def rel(x, y):
        return float(np.sqrt(((x - y) ** 2).mean() / max((y ** 2).mean(), 1e-30)))

    cache, position = lm.make_cache(), 0
    worst = {}
    rows = route_rows = argmax = 0
    first = None
    cosines = []
    for batch in batches:
        captured.clear()
        out = lm(mx.array([batch]), cache=cache, capture_layer_ids=list(range(len(layers))))
        got = mx.load(str(a.trace / f"pos-{position}.safetensors"))
        got = {k: np.array(v) for k, v in got.items()}
        want = {k: np.array(v.astype(mx.float32) if v.dtype == mx.bfloat16 else v) for k, v in captured.items()}
        want.update({f"layer.{i}.out": np.array(h.astype(mx.float32)) for i, h in enumerate(out.hidden_states)})
        if a.save_trace:
            a.save_trace.mkdir(parents=True, exist_ok=True)
            mx.save_safetensors(str(a.save_trace / f"pos-{position}.safetensors"),
                                {**{k: mx.array(v) for k, v in want.items()}, "logits": out.logits[0, -1]})
        for i in range(len(layers)):
            for name in ("ffn_norm", "out"):
                key = f"layer.{i}.{name}"
                e = rel(got[key], want[key])
                worst[key] = max(worst.get(key, 0), e)
            if f"layer.{i}.routes" in want:
                g, w = (np.sort(z[f"layer.{i}.routes"].reshape(-1, config["num_experts_per_tok"])) for z in (got, want))
                bad = int((g != w).any(-1).sum())
                rows += len(g)
                route_rows += bad
                if bad and first is None:
                    first = (position, i, bad)
        x, y = got["logits"], np.array(out.logits[0, -1])
        cosines.append(float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)))
        argmax += int(x.argmax() == y.argmax())
        position += len(batch)
        captured.clear()
    print(f"frames {len(batches)} ({len(prompt)} prompt tokens, {len(forced)} forced), reference dtype {a.dtype}")
    for i in (0, 1, 2, 7, 14, 21, len(layers) - 1):
        print(f"  layer {i}: worst relative RMS ffn_norm {worst[f'layer.{i}.ffn_norm']:.2e} out {worst[f'layer.{i}.out']:.2e}")
    print(f"route rows with a different expert set: {route_rows}/{rows}; first (position, layer, rows): {first}")
    print(f"logits: argmax equal {argmax}/{len(batches)}, cosine min {min(cosines):.6f} mean {np.mean(cosines):.6f}")


if __name__ == "__main__":
    main()
