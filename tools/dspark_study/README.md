# Offline DSpark studies

These tools retain the draft acceptance study and historical route-cost model.
They do not enable an engine verifier. Measured T(2), T(4), and T(6) passes lost
at every block size, including with a free draft; the batch executor and its
runtime switches are excluded. See `docs/design/dsv41-multitoken-verify.md`.

`study.py` needs NumPy, PyTorch with CUDA, and llama.cpp's `gguf` Python package
(on PYTHONPATH or installed). Supply `--draft`, `--dump`, and `--target-dir`;
`--steps-out` saves the confidence and match arrays consumed by
`schedule_sim.py`. The target shard pattern currently expects the six-shard
IQ2_XXS study model. `verify_cost_model.py ROUTE_LOG USAGE [RESIDENT_COUNT]`
replays the recorded expert routes. Cost-model outputs are hypotheses, not
measured runtime throughput.

One-off hypothesis probes and the invalid prefill-proxy marginal-cost simulator
were excluded during integration. Their original sources remain in commit
`6f5d94e` for historical inspection.
