#!/usr/bin/env python3
"""Build the per-tensor type list that requantises ONLY the routed experts.

Why this exists: `llama-quantize --tensor-type <regex>=q2_0` only overrides the
matching tensors; every other tensor is re-quantised to the positional default
type, which would silently degrade the dense weights. Listing every tensor at its
current type turns the run into "copy everything, convert the experts", which is
what makes the IQ2_S -> Q2_0 switch a safe, byte-identical change everywhere
except the 144 routed-expert tensors.

Usage:
  python3 tools/make_expert_requant_types.py \
      --gguf-dir /path/to/UD-Q2_0 \
      --out /tmp/qwen_expert_types.txt \
      --target q2_0

Requires the ZeroMoE-prebuilt ggml (for ggml_type_name). It reads tensor headers
only (`no_alloc`), so 70 GB of weights are never touched.

Then:
  llama-quantize --allow-requantize --keep-split \
      --tensor-type-file /tmp/qwen_expert_types.txt \
      <dir>/*-00001-of-*.gguf /out/prefix.gguf q2_k 12
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
import re
import sys

EXPERT_RE = re.compile(r"ffn_(gate|up|down)_exps\.weight$")


class InitParams(ctypes.Structure):
    _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]


def load_ggml(lib_dirs: list[str]):
    last = None
    for d in lib_dirs:
        try:
            base = ctypes.CDLL(os.path.join(d, "libggml-base.so.0"))
            break
        except OSError as exc:  # pragma: no cover - environment dependent
            last = exc
    else:
        raise SystemExit(f"could not load libggml-base.so.0 from {lib_dirs}: {last}")

    base.gguf_init_from_file.restype = ctypes.c_void_p
    base.gguf_init_from_file.argtypes = [ctypes.c_char_p, InitParams]
    base.gguf_free.argtypes = [ctypes.c_void_p]
    base.gguf_get_n_tensors.restype = ctypes.c_int64
    base.gguf_get_n_tensors.argtypes = [ctypes.c_void_p]
    base.gguf_get_tensor_name.restype = ctypes.c_char_p
    base.gguf_get_tensor_name.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    base.gguf_get_tensor_type.restype = ctypes.c_int
    base.gguf_get_tensor_type.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    base.ggml_type_name.restype = ctypes.c_char_p
    base.ggml_type_name.argtypes = [ctypes.c_int]
    return base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-dir", required=True, help="directory holding the shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="q2_0", help="type for the routed experts")
    ap.add_argument(
        "--lib-dir",
        action="append",
        default=[],
        help="directory with libggml-base.so.0 (repeatable)",
    )
    args = ap.parse_args()

    lib_dirs = args.lib_dir or [
        "/home/ray/Projects/ZeroMoE/.worktrees/_ggml_qkv_precision/ggml-build/src",
    ]
    base = load_ggml(lib_dirs)
    init = InitParams(no_alloc=True, ctx=None)

    shards = sorted(glob.glob(os.path.join(args.gguf_dir, "*.gguf")))
    if not shards:
        raise SystemExit(f"no .gguf found in {args.gguf_dir}")

    entries: dict[str, str] = {}
    for path in shards:
        handle = base.gguf_init_from_file(path.encode(), init)
        if not handle:
            raise SystemExit(f"failed to open {path}")
        try:
            n = base.gguf_get_n_tensors(handle)
            for i in range(n):
                name = base.gguf_get_tensor_name(handle, i).decode()
                ty = base.ggml_type_name(base.gguf_get_tensor_type(handle, i)).decode()
                entries[name] = ty
        finally:
            base.gguf_free(handle)

    experts = [n for n in entries if EXPERT_RE.search(n)]
    if not experts:
        raise SystemExit("no routed-expert tensors found; wrong model or directory?")
    for name in experts:
        entries[name] = args.target

    with open(args.out, "w") as fh:
        for name, ty in entries.items():
            fh.write(f"{name}={ty}\n")

    print(f"wrote {args.out}: {len(entries)} tensors, {len(experts)} -> {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
