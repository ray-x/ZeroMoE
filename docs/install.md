# Installing ZeroMoE

Either [download a binary](#download) or [build from source](#build-on-linux). Then [run a model](running.md).

## Requirements

| | |
|---|---|
| System | Linux with an NVIDIA GPU is the main target. Windows and macOS are described below. |
| CPU | x86-64 with AVX-512 F/CD/BW/DQ/VL. The downloads also need AVX-512 VNNI. Most Intel desktop CPUs from the 12th generation on do **not** have AVX-512; AMD has it from Zen 4 on. |
| GPU | The downloads include code for Pascal to Blackwell. Development and testing use an RTX 3090, RTX 5060 Ti and RTX 2080 Ti. |
| RAM and disk | Enough for the model. Experts that fit in neither VRAM nor RAM are read from the SSD, which is much slower. |

Check your CPU with `grep -o 'avx512[a-z_]*' /proc/cpuinfo | sort -u`.

ZeroMoE does not download models. Get a GGUF listed under [supported models](supported-models.md) and keep it outside the repository.

## Download

The [releases page](https://github.com/ray-x/ZeroMoE/releases) has tagged releases and a rolling nightly for Ubuntu 24.04+, Arch Linux, Windows and macOS. [Binary releases](binary-releases.md) says which archive to take and how to unpack it.

## Build on Linux

You need:

- the CUDA toolkit with `nvcc`
- a C++23 compiler (GCC), CMake 3.25 or newer, `make`, GNU `patch`, Python 3
- the PCRE2 development files (`libpcre2-dev` on Debian and Ubuntu, `pcre2` on Arch). Without them the build works, but Inkling 2, MiniCPM5 and NemoChonk Flash do not start.

Clone with Git instead of downloading a ZIP, because the build records the commit. The first build downloads pinned dependencies.

```bash
git clone https://github.com/ray-x/ZeroMoE && cd ZeroMoE
./setup.sh
./build/zeromoe --version
```

`setup.sh --jobs N` limits the parallel jobs, `--build-dir DIR` changes the output directory. The same with CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

or with a preset, which writes to `build-cuda/`:

```bash
cmake --preset cuda
cmake --build --preset cuda --parallel "$(nproc)"
```

Always set the build type to `Release`. Without it, CMake compiles without optimization and the engine is far slower.

VNNI is used when the build machine has it. `-DGGML_AVX512_VNNI=OFF` leaves it out, for a binary that has to run on an older CPU. ggml comes from a pinned llama.cpp commit with ZeroMoE's patches; [building ggml separately](build-ggml.md) is only needed for development.

### Without an NVIDIA GPU

```bash
./setup.sh --cpu-only --build-dir build-cpu      # or: cmake --preset cpu && cmake --build --preset cpu
./build-cpu/zeromoe_cpu --help
```

This engine supports fewer models and has fewer options.

## Build on macOS

There are two engines:

| Command | Program | Use |
|---|---|---|
| `make mlx` | `build-mlx/zeromoe_mlx` | Apple Silicon GPU, for Qwen4-35B-A3B, MiniCPM5 and Inkling 2. Needs MLX from Homebrew or its Python package. |
| `make build` | `build-macos/zeromoe_cpu` | CPU only |

```bash
make mlx
./build-mlx/zeromoe_mlx --model ~/models/Qwen4-35B-A3B-GGUF --chat --prompt "Hello" --ctx-size 4096 --predict 512 --draft mtp
```

The macOS download contains the CPU engine only. Options and results of the MLX engine are in [its design page](design/mlx-mac-backend.md).

## Build on Windows

See [building on Windows](binary-releases.md#building-on-windows). The Windows build is checked for every release, but no model has been run on it yet.

## If something fails

| Message or symptom | Cause |
|---|---|
| "illegal instruction" at the start | The CPU lacks AVX-512, or VNNI for a downloaded binary. |
| CMake lists missing AVX-512 flags | Same, found while configuring. |
| CMake cannot find CUDA | `nvcc` is not installed or not on `PATH`. |
| An Inkling, MiniCPM5 or NemoChonk model does not start | Built without PCRE2; install it, then configure and build again. |
| Everything is very slow | Built without `-DCMAKE_BUILD_TYPE=Release`; `--version` shows the build type. |
