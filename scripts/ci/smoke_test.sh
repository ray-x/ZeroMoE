#!/usr/bin/env bash
# Unpack a release archive somewhere else and start the engine and gguf_tool from it.
#
#   scripts/ci/smoke_test.sh ARCHIVE          # also unpacks the matching cuda-runtime archive next to ARCHIVE
#   scripts/ci/smoke_test.sh --run PROGRAM    # just run one program under the same rules
#
# Hosted runners have no NVIDIA driver and not all of them have AVX-512. A missing driver library is replaced by the
# toolkit's stub. On a CPU without AVX-512 an illegal-instruction exit is reported as a warning: rerun the job to get
# another machine.
set -euo pipefail

has_avx512=unknown
if [[ -r /proc/cpuinfo ]]; then
    has_avx512=no
    if grep -qw avx512_vnni /proc/cpuinfo; then has_avx512=yes; fi
fi

# Python reports the real exit status everywhere; Git Bash turns every Windows crash code into 127.
run() {
    python3 - "$has_avx512" "$@" <<'PY'
import os, platform, subprocess, sys
has_avx512, *cmd = sys.argv[1:]
code = subprocess.run([os.path.abspath(cmd[0]), *cmd[1:]]).returncode
if code == 0:
    sys.exit(0)
illegal = code in (-4, 0xC000001D)  # SIGILL, STATUS_ILLEGAL_INSTRUCTION
if illegal and has_avx512 != "yes" and platform.machine() != "arm64":
    print(f"::warning title=Runner CPU lacks AVX-512::{os.path.basename(cmd[0])} was not verified on this machine.")
    sys.exit(0)
print(f"{cmd[0]} failed with {code} ({code & 0xFFFFFFFF:#x})", file=sys.stderr)
sys.exit(1)
PY
}

if [[ "$1" == --run ]]; then
    shift
    run "$@"
    exit
fi

archive="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
unpack() {
    case "$1" in
        *.zip) python3 -m zipfile -e "$1" "$2" ;;
        *) tar -C "$2" -xzf "$1" ;;
    esac
}
unpack "$archive" "$work"
dir="$(echo "$work"/zeromoe-*)"
for runtime in "$(dirname "$archive")"/*-runtime-*.tar.gz "$(dirname "$archive")"/*-runtime-*.zip; do
    if [[ -f "$runtime" ]]; then unpack "$runtime" "$dir"; fi
done

if [[ -n "${CUDA_ROOT:-}" && "$(uname -s)" == Linux ]]; then
    mkdir "$work/driver"
    if ! ldconfig -p | grep -q 'libcuda\.so\.1'; then
        cp -L "$CUDA_ROOT/lib/stubs/libcuda.so" "$work/driver/libcuda.so.1"
    fi
    export LD_LIBRARY_PATH="$work/driver"
    # Arch users get these from the cuda package; the build used the same major version.
    if ! compgen -G "$dir/lib/libcublas.so.*" >/dev/null; then LD_LIBRARY_PATH+=":$CUDA_ROOT/lib"; fi
    ldd "$dir/zeromoe"
    if ldd "$dir/zeromoe" | grep 'not found'; then exit 1; fi
fi

cd "$dir"
for engine in zeromoe zeromoe.exe zeromoe_cpu zeromoe_cpu.exe; do
    if [[ -f "$engine" ]]; then
        run "./$engine" --version | tee "$work/version.txt"
        if [[ -n "${ZEROMOE_RELEASE_VERSION:-}" ]] && ! grep -q '::warning' "$work/version.txt"; then
            grep -F "$ZEROMOE_RELEASE_VERSION" "$work/version.txt" >/dev/null
        fi
    fi
done
tool=./gguf_tool
if [[ -f gguf_tool.exe ]]; then tool=./gguf_tool.exe; fi
run "$tool" --help
