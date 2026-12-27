# DFlash2 block drafter: port spec for ZeroMoE

Status: 1a (config parser + tensor validator) done and verified against the real
81-tensor file. 1b (block graph) is specified here.

Reference implementation: `llama.cpp` at the pinned commit `8baabd53`,
`src/models/dflash.cpp` — `build_dflash2_conv`, `build_dflash2_selector`,
`llama_model_dflash::graph<false>` (block), `graph<true>` (selector packing),
`load_arch_tensors`. Template inside ZeroMoE: `models/deepseek/dspark_draft.cpp`
(same `inject`/`draft` block contract, same ggml-graph-per-pass shape).

## What the file is

`general.architecture = dflash`, DFlash2 variant. 5 Qwen3-style layers, no MoE, no
hyper-connections, no Markov head:

| item | value |
|---|---|
| embedding | 2048, FFN 6144, RMS eps 1e-6 |
| attention | 16 q heads / 2 kv heads, head_dim 128, rope neox theta 1e7, sliding window 2048, causal block |
| block | `block_size = 8`, mask token id 248077 |
| conv | kernel 2, group 16 -> 128 groups, projection width 512 = groups x kernel x 2 sides |
| selector | rank 256, top-k 16, predecessor/successor tables over 248,320 ids |
| encoder | `fc` 10,240 (= 5 x 2048) -> 2048, then `enc.output_norm` |
| taps | target layer INPUTS [20, 24, 28, 32, 36] (GGUF ids = model layer outputs + 1) |

## Load

Weights stay device-resident (mirror `dspark_draft.cpp::Impl`): one `ggml_context`
holding the 81 tensors, one backend buffer via `ggml_backend_alloc_ctx_tensors`,
then `ggml_backend_tensor_set` per tensor from the GGUF offsets
(`GGUFFile::tensors[name].offset/size_bytes`). The token embedding is not in this
file: read the target GGUF's `token_embd.weight` rows on the host per pass (as
DSpark does with `embd_raw`). The LM head is the target's `output.weight`.

## Inject graph (per committed position)

```
feature[5*D] --fc--> D --enc.output_norm(rms)--> f
for each layer il:
    K = rms(wk_il f, k_norm_il) ; K = rope(K, pos)
    V = wv_il f
    ring_k[il][slot(pos)] = K ; ring_v[il][slot(pos)] = V      (slot = pos % swa)
```

`inject()` is one small graph replay per committed token (DSpark's `build_inject`
is the exact pattern: `ggml_set_rows` into the ring). Rings are `[hd, swa]` per
layer for K and V.

## Block graph (per draft)

Inputs: `x_tokens` I32 [T=8] (anchor + mask ids), `pos` I32 [T],
attention mask F32 [(swa + T) x T] written by the host, ring state as above.

```
inp = get_rows(token_embd, x_tokens)                       // host-dequantised rows
for il in 0..4:
    a  = rms(inp, attn_norm)
    d  = conv_proj_attn . a                                 // [512, T]
    a  = dflash2_conv(a, d, attn_conv_base, side=0)         // modulates a in place
    Q  = wq a -> [hd, 16, T] ; K = wk a -> [hd, 2, T] ; V = wv a
    Q  = rms(Q, q_norm) ; K = rms(K, k_norm)
    Q,K = rope(Q/K, pos)
    cur = attention(Q, [ring_k | K], [ring_v | V], block-causal, swa)
    cur = dflash2_conv(cur, d, attn_conv_base, side=1)
    inp2 = cur + inp
    b  = rms(inp2, ffn_norm)
    d2 = conv_proj_ffn . b
    b  = dflash2_conv(b, d2, ffn_conv_base, side=0)
    b  = ffn_down(silu(ffn_gate b) * ffn_up b)
    b  = dflash2_conv(b, d2, ffn_conv_base, side=1)
    inp = b + inp2
logits = output_head(output_norm(inp))                      // [vocab, T]
```

### conv helper (copy llama.cpp verbatim, do not "simplify")

```
coeffs      = reshape(dynamic, [g, k, 2, T])          // g = D/group = 128, k = 2
coeff_side  = view(coeffs, [g, k, T], offset side)
coeff_all   = repeat_4d(reshape(coeff_side,[1,g,k,T]), [group, g, k, T])
base_side   = reshape(view_1d(base, D*k, side*base->nb[2]), [group, g, k, 1])
weight_all  = coeff_all + base_side                   // [D, k, T]
n_taps      = min(k, T)
for tap in 0..n_taps-1:
    values = hidden
    if tap: values = pad_ext(view(hidden, [D, T-tap], 0), right=tap)   // zeros at the tail
    weight = reshape(cont(view(weight_all, [group,g,1,T], offset tap)), [D, T])
    out   += weight * values
```

Two things to preserve exactly: the conv *replaces* its input (`a = conv(...)`),
and the shifted operand is the truncated-then-padded view (not a rolled one).
Both are llama.cpp's op sequence, and the model was trained against it.

## Selector (rank-256 lattice)

Per slot: top-k 16 candidate ids and their unary logits; `gate = selector_hidden .
hidden` (rank 256); pair score for candidate c after predecessor prev is
`successor[c] . (gate * predecessor[prev]) + unary[c]`. A dynamic program over the
8 slots picks one coherent chain; the chain length to verify is the point where the
best-chain margin drops (this is the confidence-truncated depth lever).

v1 may use per-slot argmax (no lattice) to get the acceptance number first; the
lattice is what raises tokens/pass.

## Costs (measured pieces; estimates marked)

- drafter weights per pass: 235 M params -> 470 MB BF16 / 235 MB Q8
- LM head per pass: one weight read regardless of T (ggml_mul_mat reads W once and
  does T columns): 400 MB full vocab, 67 MB at the 40 k draft vocab
- so a block pass is ~0.9-2.0 ms, i.e. **T=8 costs about the same as T=1**
- verify rows: 1.41 ms marginal each (measured, ZeroMoE)

Projection at 3 verify rows and 2.5 accepted tokens: ~17-18 ms/cycle ->
143-154 tok/s (+11-19%) over today's 129.5. Gate: p2 >= 0.55, else stop.

## Integration (1d)

Add `kind = "dflash2"` to `models/spec/drafter_factory.hpp` (it already takes
`draft_path`, `target_path`, `device`) and a `SpecDraft` adapter for the
single-card loop in `models/graph/mtp_speculation.hpp`: `draft()` returns up to
`block_size` tokens + per-slot confidence, and the verify window S is
`1 + accepted-length` chosen from that confidence (needs graphs resident for the
S values actually used; S=2..4 covers the truncation policy).

## Risks

- The selector lattice may carry much of the drafter's tokens/pass; a v1 without
  it will understate the drafter (our llama.cpp measurement of this file on the
  IQ4_NL target gave only 2.0-2.2 tokens/pass, which may be exactly this).
- The conv's exact pad/tap semantics are easy to get subtly wrong; validate against
  llama.cpp on the same taps before trusting any acceptance number.
- GDN is not in the drafter (it is Qwen3 attention), so tree/parallel verification
  of multiple lattice branches would still be blocked by the *target's* GDN chain.

## Implementation status

The acceptance probe and the tensor dumps used below (`ZEROMOE_DFLASH2_*`) were removed on 2026-12-27, after the verdict at the
end of this section. The draft itself is unchanged: `spec_type = "dflash2"`, and `tools/dflash2_replay.cpp` still runs it alone.

- **1a** `models/qwen/dflash2_config.hpp` — parser + 81-tensor topology validator,
  verified on the real file.
- **1b** `models/qwen/dflash2_draft.{hpp,cpp}` — compiles and links:
  - load: validates with 1a, then keeps the draft's 81 tensors device-resident in
    one backend buffer; rings `[hd, swa, Hkv]` per layer; head gathered to the
    draft vocabulary (`spec_draft_vocab`); target `token_embd` rows stay on
    the host and are dequantised per pass.
  - inject graph: `fc` -> `enc.output_norm` -> per-layer `K` (rms + rope) and `V`
    -> `set_rows` into the ring slot `pos % swa`.
  - block graph: 5 x (attn_norm -> conv(side 0) -> GQA over [ring | block] with a
    host-written block-causal mask -> conv(side 1) -> residual -> ffn_norm ->
    conv -> silu FFN -> conv -> residual) -> output_norm -> restricted head.
  - v1 `draft()` returns per-slot argmax tokens and a softmax-max confidence. The
    selector lattice is **not** implemented yet.

Not yet done, in order: a replay tool to exercise it (synthetic taps + token
stream) and check the conv/mask semantics against llama.cpp; 1c the engine taps at
layers 20/24/28/32/36; 1e the acceptance harness and the p2 >= 0.55 gate; then the
selector lattice, factory entry (`kind = "dflash2"`) and the SpecDraft adapter.

### 1b exercised: replay tool (2026-12-10)

`tools/dflash2_replay.cpp` (built as target `dflash2_replay`) loads the drafter,
injects one position's taps per block, asks for a block and feeds the first
proposal back as the next anchor. On the real files with zero taps:

```
loaded: block=8 window=2048 embd=2048 taps=5 mask=248077
block 1 draft 3.85 ms ; block 2 draft 2.39 ms ; block 3 draft 2.36 ms
inject 0.20-0.40 ms per position ; all confidences finite
```

So the block pass is **2.36 ms** (BF16 weights, 40k head, 8 slots) and inject
0.20 ms, matching the cost model: eight slots cost about one token in weight
traffic. The tool immediately caught a real bug - the block's K/V were
concatenated to the ring on the head axis instead of the position axis - which is
exactly what it exists for.

Next: 1c (taps at layers 20/24/28/32/36 from the Qwen graph) and 1e (acceptance
against the target's greedy stream, gate p2 >= 0.55).

### 1c open question: which tensor is the tap

The drafter's `fc` consumes `n_taps * 2048` floats, so each tap is the D-wide
(2048) hidden state at a layer input. In llama.cpp the tap is
`llm_graph_context::t_layer_inp[il]` (src/llama-graph.cpp), i.e. whatever `cur`
is when layer `il` starts.

For our Qwen4Exp family that is **not** obviously D-wide: the layer body starts
from the hyper-connection stream (hc_mult streams), and the D-wide activation only
exists after the HC mix. Our existing probe dump already writes a D-wide
`L<l>.x.bin` ("FFN input, the HC-mixed activation the router consumes"), but that
is the *router* input, not the layer input, so it is not automatically the right
tap either.

Candidates, in order of likelihood:
1. the HC-collapsed layer input (the same collapse the LM head consumes);
2. the HC stream mean used by the router (`L<l>.x.bin` style);
3. the raw HC stream (8192 wide) - impossible, `fc` expects 10240 = 5 x 2048.

Resolving it needs one measurement, not more reading: publish candidate (1) at
layers 20/24/28/32/36, dump it, and compare the drafter's proposals against the
target's greedy stream. If acceptance collapses, try candidate (2). A tap that is
merely "a D-wide tensor at the right layer" will run without error and simply
underperform, so the acceptance harness is the discriminator, not a shape check.

Mechanism to add: in the layer loop (models/qwen/ggml_qwen4exp_graph_build.cpp,
next to the `qwen_layer_in` marker), when `ZEROMOE_DFLASH2_TAPS` is set, build the
D-wide tap for the requested layers, mark it a graph output, keep it in a
`FullGraph` vector, and expose an accessor that copies the S rows to the host (5 x
2048 x S floats = 80 KB/window).

### 1c done: taps published (2026-12-10)

`ZEROMOE_DFLASH2_TAPS=20,24,28,32,36` publishes, per requested layer, the D-wide
hyper-connection-mixed layer input (`attn_in = hc_mix(res, ...)`) as a graph
output; `FullGraph::dflash2_taps` holds (layer, tensor) pairs. Verified shapes:
`[2048,1,1]` at S=1 and `[2048,2,1]` in the S=2 window, i.e. the 5 x 2048 that
`fc.weight` expects, taken at the same point llama.cpp taps
(`llm_graph_context::t_layer_inp`), so candidate (1) is confirmed over the router
input.

Remaining for the harness: a host accessor for the taps (80 KB/window), the
greedy-stream comparison loop, and the p2 >= 0.55 gate.

### 1e harness runs; p1 = 0.000 (open bug) 2026-12-10

The harness is wired: `ZEROMOE_DFLASH2_TAPS` publishes the taps, the probe
(`ZEROMOE_DFLASH2_DRAFT/_TARGET/_VOCAB`) runs teacher-forced over the prompt and
prints `[DFLASH2-PROBE] positions=35 p1=0.000 p2=0.000 p3=0.000`.

p1 = 0 over 35 positions is a bug, not a weak drafter (a weak drafter still hits
10-20% on the first slot). Two real bugs were found and fixed on the way:

1. the probe injected position i *before* drafting from i, so the anchor sat in
   the ring as well as in block slot 0 (the ring must hold positions < i);
2. the mask's ring mapping was off by one (`slot swa-1` is `qpos-1`, not `qpos`).

p1 is still 0 after both, so the remaining suspects, in order:

1. **tap tensor**: `attn_in` (HC-mixed layer input) may not be what the drafter
   was trained on. The decisive test is a *gold-context* check: build the block
   from the target's own hidden state at the anchor (bypassing the drafter's
   layers) and see whether slot 0 reproduces the target's next token. If even that
   fails, the head gather or the token/position convention is wrong, not the taps.
2. **head gather order**: `sub_ids` must be ascending and the gathered rows must
   follow that same order (`n_sub` rows, `row = size_bytes / shape[1]`).
3. **drafter graph details** the zero-tap replay could not catch: the conv's
   truncate-then-pad semantics, rope type (NEOX vs NORMAL), and whether the
   injected K needs the same per-head norm as the block's K.

### 1e gate measured: port is faithful, drafter loses to MTP (2026-12-10)

Root cause of the earlier p1 = 0: the attention's value matmul used `keys`
instead of `vals` (`ggml_mul_mat(transpose(keys), probs)`), so every block
output was sum p*K. Fixed; everything downstream then matched llama.cpp.

Boundary verification against llama.cpp (a105b1924) on the same 5x2048 features
and the same 8-slot block at pos0=25:

| boundary | result |
|---|---|
| taps (hc_stream_mean at layers 20/24/28/32/36) | cos 0.95-1.00, rms within 1-4% |
| inject (fc -> enc norm -> wk -> per-head norm -> NEOX rope) | bit-equal to a host recompute, both KV heads |
| block attn_norm / conv(side 0) | exact (0.12635/4.6824, 0.67003/11.2057) |
| block Qcur / Kcur / Vcur | exact (1.42465 / 1.39355 / 2.74595) |
| attention probabilities | exact vs host (0.3555 vs 0.3556) |
| selector chain | identical to llama.cpp: 23327, 13, 561, 6511, 314 |
| head gather + vocab | target's own argmax reproduced 1.000 |

Other bugs fixed on the way: proposal slots are 1..T-1 (in-place denoising),
tap layout was tap-major while consumers read position-major, `head->ne[0]` was
used as the vocab size (2048), inject rope was applied to a flat [Hkv*hd, 1] row
(only the first KV head rotated), and the ring mask indexed the wrong ring slot
(the block attended an empty slot instead of the real key).

Selector lattice (v2): rank-256 gate + predecessor/successor tables on the host
(242 MB), top-k 16 per slot on the device, greedy chain walk. On prompt text it
lifts tokens/pass 2.00 -> 2.48; on the generated stream it lifts p2 from 0.027 to 0.113 (chat prompt)

Generated-stream acceptance (greedy, 256 tokens, teacher-forced over the
target's own stream, ZEROMOE_DFLASH2_STREAM_PROBE):

| workload | DFlash2 + selector | MTP depth 1 | MTP depth 2 |
|---|---|---|---|
| plain sentence | 1.86 | 1.855 | 2.415 |
| chat prompt (bench) | 1.56 | 1.778 | 2.151 |

p1..p7 on the plain stream: 0.488 0.181 0.103 0.060 0.021 0.004 0.000.
Oracle bound (truth inside the restricted head's top-16): 0.744 / 0.573 / 0.527
at slots 1/2/3, with only 2.4-10% of truths outside the 40k draft vocabulary, so
the vocab restriction is not the limiter.

Verdict: the port is faithful (it reproduces llama.cpp's chain token for token),
but the drafter's conditional acceptance on this IQ4_NL target is far below the
0.55 gate. DFlash2 matches MTP depth 1 and loses to MTP depth 2, so wiring the
factory/adapter would regress the engine. Step 4 (draft-pass efficiency) is not
worth doing without acceptance, and step 5 (integration) is not done.

DFlash2 can win on highly repetitive streams (llama.cpp reached 3.2 tokens/pass
on a "capital of X is Y" loop), but the production workload is free-form text.

### Probe fix and end-to-end measurement (2026-12-10, late)

**The generated-stream probe was off by one position.** `core/generation_loop.hpp`
read the taps before the forward pass of the token it paired them with, so every
generated row held the previous position's taps (prompt rows were right, which is
why the pos0=25 chain matched llama.cpp). With the read moved after the forward,
per-position acceptance rose to:

| stream (greedy, 1,024 tokens) | before | after | p1 / p2 |
|---|---|---|---|
| chat prompt | 1.56 (256 tok) | 2.34 | 0.63 / 0.35 |
| raw prompt | 1.86 (256 tok) | 3.32 | 0.74 / 0.52 |
| llama.cpp's stream, forced | 1.80 | 2.76 | 0.68 / 0.45 |

**Integration.** `spec_type = "dflash2"` (greedy only) runs
`qwen4exp_graph_dflash2_run` (`core/qwen4exp_graph_mtp.cpp`): draft a block from
the anchor, verify `[anchor, d1..dK]` in one window pass (`GraphWindowTarget`),
emit the matching prefix plus the target's token, `commit_prefix`, inject the
committed rows' taps. Keys: `spec_draft_model` (DFlash2 GGUF),
`spec_draft_vocab` (u32 id list of the restricted head), `spec_draft_n_max` = K.
The tap layers come from the draft's `dflash.target_layers`. Draft weights load
as Q8_0 (2.54 -> 1.99 ms per block, acceptance unchanged).

Live proposals equal the probe's at 121/129 anchors on the same token stream (the
rest is window-row vs S=1 tap rounding; probe right at 3, live at 0), so the
driver is correct. Greedy output is not bit-equal to plain S=1 decode, and
neither is MTP's (window rows round differently): first divergence at token 15
(DFlash2) and 8 (MTP) on the raw prompt.

**End to end** (RTX 5060 Ti, Qwen4-35B-A3B UD-IQ4_NL, conv-user prompt, greedy,
1,024 tokens, 2 reps + 1 warmup, build `76e811ae`+dirty, logs in
`build_mtp_results/2026-12-10-qwen4-target-head/fix/e2e-*`):

| config | decode tok/s | tokens/round | draft ms | verify ms |
|---|---|---|---|---|
| MTP depth 1 (raw prompt) | **124.45** | 1.85 | 0.64 (handoff) | |
| DFlash2 K=1 | 98.49 | 1.69 | 2.54 | 13.83 |
| DFlash2 K=2 | 104.47 | 2.03 | 2.55 | 15.87 |
| DFlash2 K=2, Q8_0 draft | 108.35 | 2.04 | 1.99 | 15.98 |
| DFlash2 K=3 | 101.59 | 2.24 | 2.56 | 18.24 |
| MTP depth 1 (chat prompt) | **129.43** | 1.81 | | |

DFlash2 loses by 13% at its best (raw prompt) and more on chat (1.66
tokens/round at K=2). Two measured reasons, neither fixable by draft-pass work:

1. Each extra verify row costs ~2.2 ms on this MoE target (13.8 -> 15.9 -> 18.2
   ms for 2/3/4 rows), not the 1.41 ms the projection assumed, so DFlash2's many
   proposals are expensive to check.
2. Live slot-1 acceptance is 0.69 (K=1) vs MTP's 0.85. Rounds start right after
   a miss, so live acceptance sits below the per-position probe figure.

Even a free draft only reaches parity: K=2 at 2.04 tokens / (15.9 + 0.4) ms =
125 tok/s. Beating MTP needs a drafter trained against this target (higher
slot-1 acceptance), not engineering.

Separate, pre-existing bug found on the way: a second request with the same
prompt length crashes in `GGML_ASSERT(buffer)` when the retained prefill graph is
reused (`ggml_qwen4exp_graph.cpp`, "reusing retained prefill state graph").
Reproduced with plain decode (`spec_type = "none"`), chat prompt, warmup + 1 rep.
MTP never takes that path. Raw-prompt (S=26) reuse did not crash.
