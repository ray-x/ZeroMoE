# Benchmark profiles and results

- [`perf-baselines.md`](perf-baselines.md): every recorded measurement. It starts with an index of the current baseline per model.
- The TOML files here produced those measurements. Each is tied to one machine, model file, prompt and set of memory sizes. They are not general defaults: to
  just run a model, use [`zeromoe --model`](../../docs/running.md).
- `*_pins.txt`: expert use counts that decide which experts start in VRAM.
- [`glm53/`](glm53/) and [`ling/`](ling/): profiles used by the scripts in `bench/glm53/` and `bench/ling/`.

Results in the report can name profiles that are not here. Those were local experiments or have been removed since.

[Model pages](../../docs/models/README.md) explain the recipes; [performance measurement](../../docs/performance-measurement.md) explains how to measure.
