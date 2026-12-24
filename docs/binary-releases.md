# Binary releases

Prebuilt binaries are published on the [releases page](https://github.com/ray-x/ZeroMoE/releases):

- **Releases** are built from `v*` tags.
- **Nightly** is one rolling prerelease (tag `nightly`), rebuilt each night when `master` has changed. File names carry
  the date and commit.

## Which archive

| System | Download | Engine |
|---|---|---|
| Ubuntu 24.04 or newer, or another distribution with glibc 2.39+ | `ubuntu-x86_64-cuda12` and `cuda12-runtime-linux-x86_64` | CUDA |
| Arch Linux | `arch-x86_64-cuda13` | CUDA |
| Windows 10/11 x64 | `windows-x86_64-cuda12` and `cuda12-runtime-windows-x86_64` | CUDA |
| macOS 14 or newer, Apple Silicon | `macos-arm64` | CPU |
| Linux or Windows without an NVIDIA GPU | `linux-x86_64-cpu` or `windows-x86_64-cpu` | CPU |

The CPU engine supports fewer model families than the CUDA engine; see [supported models](models/README.md).

### CPU requirement

All x86-64 binaries need a CPU with **AVX-512 F/CD/BW/DQ/VL and VNNI**: Intel Cascade Lake or Ice Lake server and
newer, Intel desktop and laptop parts that have AVX-512, or AMD Zen 4 and newer. On any other CPU they stop with an
illegal-instruction error. Most Intel 12th-generation and newer desktop CPUs do **not** have AVX-512.

### Supported NVIDIA GPUs

The CUDA binaries contain native code for each of these architectures:

| Architecture | Examples | CUDA 12 archives (Ubuntu, Windows) | CUDA 13 archive (Arch) |
|---|---|:---:|:---:|
| Pascal (sm_60, sm_61) | Tesla P100, P40, P4; GTX 10 series; Quadro P series | yes | no |
| Volta (sm_70) | V100, Titan V | yes | no |
| Turing (sm_75) | RTX 20 and GTX 16 series, T4, Quadro RTX | yes | yes |
| Ampere (sm_80, sm_86) | A100; RTX 30 series, A10, A40, RTX A2000 to A6000 | yes | yes |
| Ada (sm_89) | RTX 40 series, L4, L40, RTX 2000 to 6000 Ada | yes | yes |
| Hopper (sm_90) | H100, H200, H800 | yes | yes |
| Blackwell (sm_100, sm_103) | B100, B200, B300 | yes | yes |
| Blackwell (sm_120) | RTX 50 series, RTX PRO Blackwell | yes | yes |

Newer GPUs fall back to embedded PTX, which the driver compiles on first use. That path is untested.

"Contains native code" means that it is compiled and checked for in every build. It does not mean that every model has
been tested on every card; [validation](validation.md) and the [model pages](models/README.md) say what was measured on
which hardware. Pascal and Volta in particular are compiled but have not been run by the project. ARM systems (Jetson,
Grace, DGX Spark) have no prebuilt binary.

The CUDA 12 archives need NVIDIA driver 525 or newer on Linux and 528 or newer on Windows; the CUDA 13 archive needs 580
or newer. Blackwell and other recent cards need the first driver that supports them, which may be newer.

## Install

Every archive has a line in `SHA256SUMS`.

### Ubuntu

The CUDA libraries are a separate download because they are large and rarely change. Unpack them into the engine's
directory; they land in its `lib/` folder:

```bash
tar -xzf zeromoe-VERSION-ubuntu-x86_64-cuda12.tar.gz
tar -xzf zeromoe-VERSION-cuda12-runtime-linux-x86_64.tar.gz -C zeromoe-VERSION-ubuntu-x86_64-cuda12
cd zeromoe-VERSION-ubuntu-x86_64-cuda12
./zeromoe --version
```

### Arch Linux

```bash
sudo pacman -S --needed cuda nvidia-utils
tar -xzf zeromoe-VERSION-arch-x86_64-cuda13.tar.gz
./zeromoe-VERSION-arch-x86_64-cuda13/zeromoe --version
```

Pascal and Volta owners on Arch can use the Ubuntu archives instead.

### Windows

Install the [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe), then in
PowerShell:

```powershell
Expand-Archive zeromoe-VERSION-windows-x86_64-cuda12.zip .
Expand-Archive zeromoe-VERSION-cuda12-runtime-windows-x86_64.zip zeromoe-VERSION-windows-x86_64-cuda12
cd zeromoe-VERSION-windows-x86_64-cuda12
.\zeromoe.exe --version
```

The Windows port is new. The build is checked, but inference on Windows has not been validated yet. Multi-machine
(cluster) execution and the remote expert lane are Linux only.

### macOS

The binaries are not signed or notarized, so remove the download quarantine first:

```bash
tar -xzf zeromoe-VERSION-macos-arm64.tar.gz
xattr -dr com.apple.quarantine zeromoe-VERSION-macos-arm64
./zeromoe-VERSION-macos-arm64/zeromoe_cpu --version
```

## Building on Windows

The Windows build uses `clang-cl` for C++ and `nvcc` with Visual Studio's `cl.exe` for the CUDA kernels. In a
"x64 Native Tools" environment with Git Bash, CMake, Ninja, Python 3, LLVM and CUDA 12.9 installed:

```bash
git config core.autocrlf false   # before checkout: the ggml patches need LF line endings
CUDA_ROOT="$(cygpath -m "$CUDA_PATH")" scripts/ci/configure_release.sh windows-cuda build-release
cmake --build build-release --target zeromoe gguf_tool
```

For one GPU only, append for example `-DCMAKE_CUDA_ARCHITECTURES=89-real` to the configure command. It takes a fraction
of the time.

## How the workflow works

`.github/workflows/release.yml` builds everything. A manual run takes a `publish` choice:

- `build-only` keeps the archives as workflow artifacts.
- `draft` also creates an unpublished draft release, to test publishing.
- `nightly` replaces the nightly release.

| Script | Purpose |
|---|---|
| `scripts/ci/install_cuda.py` | installs the needed toolkit parts from NVIDIA's archives, checked by SHA-256 |
| `scripts/ci/configure_release.sh` | build options and the GPU architecture list |
| `scripts/ci/build_cuda_shard.py` | compiles one share of the CUDA objects into a ccache |
| `scripts/ci/check_cuda_archs.py` | fails when the binary lacks code for a listed architecture |
| `scripts/ci/package.py`, `smoke_test.sh`, `publish.sh` | archive, start the unpacked binary, publish |

Hosted runners have no GPU, so the workflow proves that a binary starts and what device code it contains, not that it
runs a model. Some hosted runners also lack AVX-512; the job then shows a warning instead of starting the binary, and
rerunning it may land on a different machine.
