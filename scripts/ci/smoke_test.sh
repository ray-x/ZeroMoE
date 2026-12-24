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

run() {
    local status=0
    "$@" || status=$?
    # SIGILL on Unix; STATUS_ILLEGAL_INSTRUCTION as Git Bash reports it (0xC000001D, truncated or mapped to a signal).
    if [[ "$has_avx512" != yes && "$(uname -m)" != arm64 && ( "$status" -eq 132 || "$status" -eq 29 ) ]]; then
        echo "::warning title=Runner CPU lacks AVX-512::$(basename "$1") was not verified on this machine."
        return 0
    fi
    return "$status"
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
            grep -qF "$ZEROMOE_RELEASE_VERSION" "$work/version.txt"
        fi
    fi
done
tool=./gguf_tool
if [[ -f gguf_tool.exe ]]; then tool=./gguf_tool.exe; fi
run "$tool" --help
