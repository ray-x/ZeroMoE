# Qwen prefill: the 416 ms outside the graph (2026-11-11)

Instrumented with `[QWEN4EXP-PREFILL-WINDOW]` in
`core/execution_layer.cpp` around the prefill build / mtp_begin / run.

Measured (16K, warm rep):

```
[GGML-QWEN-FULL-TIME] total=7613.1 ms       <- what the graph reports
[QWEN4EXP-PREFILL-WINDOW] build=63.1 ms mtp_begin=0.008 ms run=7763.7 ms
[PREFILL-DONE] 15,639 tokens in 8.022 s (1949.44 tok/s)
```

So the reported prefill wall is 8.022 s while the graph accounts for 7.613 s.
The 409 ms splits as:

| window | ms | what |
|---|---:|---|
| before `build()` | ~195 | caller-side prep before graph construction |
| `build()` | 63 | prefill graph construction (warm; 687 ms cold) |
| inside `run()` before `t_compute_start` | **151** | pre-graph staging |
| graph compute + state | 7,613 | `submit+sync+output_get+state_cache_get` |

## The 151 ms is a single memcpy

`qwen4exp_full_graph_run()` copies the batch input into the graph's staging
buffer:

```cpp
std::memcpy(g.host_inputs[0], prefill_input, D * HC * S * sizeof(float));
```

For the 15,639-token prompt that is **2560 x 4 x 15,639 x 4 B = 640 MB**, and
`prefill_input` is `engine.hc_stream_buf.data()` -- the very buffer that already
holds the input in that exact layout.

## Why the obvious fix does not apply

Binding the graph input straight to `hc_stream_buf` removes the copy, but
`hc_stream_buf` is a `std::vector<float>` (16-byte aligned) and ggml requires
64-byte `TENSOR_ALIGNMENT` buffer pointers:

```
ggml-backend.cpp:3089: GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0
                       && "buffer pointer must be aligned") failed
```

So the fix is an aligned home for that buffer: allocate `hc_stream_buf` with a
64-byte-aligned base (or route `hc_expand_embedding()` to write into an aligned
buffer the graph binds). `hc_stream_buf` is read in the decode input path and
`hc_collapse_output()` too, so the logical start must move with it -- ~4 call
sites, all bit-exact, worth ~151 ms (1.9%: 1976 -> ~2010 tok/s).

The other ~195 ms (before `build()`) is not yet attributed.
