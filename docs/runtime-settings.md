# Runtime behavior worth knowing

For the settings themselves see [configuration](configuration.md). Numbers are from a Xeon W-2235 (6 cores / 12 threads) with an RTX 3090.

## CPU threads

`-t, --threads N` or `omp_max_threads = N` sets the CPU threads for every model. Without it, ZeroMoE uses the CPU's threads minus a few, which stay
free for the main thread and the rest of the system.

Leave `OMP_WAIT_POLICY` and `GOMP_SPINCOUNT` unset. With Qwen 3.8 Flash, passive waiting cost 11% (30.43 against 34.31 tok/s) and `GOMP_SPINCOUNT=1000` 6%.
A CPU-only microbenchmark had favored passive waiting, but in a real decode the threads idle between the CPU parts of a token, and waking
them costs more than spinning saves.

A second program on the CPU or GPU (a compiler, another model server) slows decoding or prevents the start: the engine checks free RAM and VRAM first.

## First request

The engine prepares its GPU memory at the start, and the first decode graph reuses it, so building that graph takes about 0.1 s instead of more than 3 s.

Qwen models larger than VRAM also upload their hot experts (about 13 GiB) at the start, which takes about 2.7 s. They stay in VRAM while prompts are short.
A long prompt needs the space, so the experts are released before it and loaded again for the reply.

## Qwen4 sparse attention

`qwen4exp_sparse_attention = true` (default `false`) runs a full-attention layer that carries an indexer the way
llama.cpp does: each token scores the mean key of every earlier block of 4 positions, keeps the best `top_k / 4` blocks
and its own incomplete block, and attends to those cells only. Up to `top_k` (2048) tokens of context this is dense
attention, with bitwise identical output. It works with plain prefill and decode; MTP, the prompt cache, a decode
window, a second GPU and layer ranges are refused. The decode key cache adds 640 bytes per context position per
indexer layer (0.24 GiB for 10 layers at 40K context).

Qwen4-35B-A3B UD-IQ4_NL, RTX 3090, 2026-12-06 (dense / sparse, tok/s):

| Prompt tokens | Prefill | Decode |
|---|---|---|
| 5,873 | 4562 / 4415 | 119.8 / 110.6 |
| 14,527 | 4189 / 4058 | 115.9 / 108.5 |
| 29,693 | 3443 / 3199 | 111.0 / 107.7 |

On a 13,425-token prompt, teacher-forced for 16 frames against llama.cpp `a105b192`, the mean logit cosine was
0.961-0.975 sparse and 0.941-0.956 dense across four prefill chunk sizes. The first frame
is about 0.97 in both modes; per-layer parity of this model is not yet established.

## Removed settings

Host-node mode, `ZEROMOE_CUDA_SCHEDULE` and the Qwen state handoff no longer exist. Their measurements are in
[an experiment note](experiments/qwen-removed-runtime-settings.md).
