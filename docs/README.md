# Documentation

## Use ZeroMoE

| Page | Contents |
|---|---|
| [Install](install.md) | requirements, download, build on Linux, macOS and Windows |
| [Run a model](running.md) | options, config file, API server, draft models, two PCs |
| [Supported models and benchmarks](supported-models.md) | models, speeds, comparisons with other engines |
| [Configuration](configuration.md) | every user setting and its llama.cpp name |
| [CLI reference](cli-reference.md) | every command-line option |
| [API server](api-server.md) | endpoints, tools, limits |
| [Live telemetry](live-telemetry.md) | watching a running engine |
| [Binary releases](binary-releases.md) | which archive to download, supported GPUs |
| [Model pages](models/README.md) | setup, baselines and known limits per model |

## Develop ZeroMoE

| Page | Contents |
|---|---|
| [Validation](validation.md) | checking a model's output against llama.cpp |
| [Performance measurement](performance-measurement.md) | `zeromoe bench`, reports, pitfalls |
| [Performance baselines](../configs/bench/perf-baselines.md) | every recorded measurement |
| [Runtime behavior](runtime-settings.md) | CPU threads, first request, Qwen4 sparse attention |
| [Environment variables](env-vars.md) | test and trace switches |
| [Building ggml](build-ggml.md) | the pinned version and ZeroMoE's patches |
| [Tools](../tools/README.md) | GGUF packing and checks |

## Design

| Page | Contents |
|---|---|
| [Full-graph framework](graph-framework-architecture.md) | code structure and how to add a model |
| [Onboarding a model](design/full-graph-model-onboarding.md) | required checks and memory rules |
| [Model-family framework](design/model-family-framework.md) | what is shared and what a model adds |
| [Automatic setup](design/automatic-setup.md) | how ZeroMoE plans a model for a machine |
| [Settings review](design/settings-review.md) | why each setting exists or was removed |
| [Two-host pipeline](design/cluster-pipeline.md) | splitting a model over two PCs |
| [Expert promotion](design/expert-promotion.md) | moving experts into VRAM while running |
| [Page-reusing eviction](offload-retarget.md) | replacing experts in RAM without new page faults |
| [MLX backend](design/mlx-mac-backend.md) | the engine for Apple Silicon |

## History

Everything else in this folder is a dated record: audits, experiments, refactoring steps and results that explain past decisions. File names, settings and speeds in them were right on their date and may not be now. [`experiments/`](experiments/) has measured experiments, including the ones that brought no gain.
