#!/usr/bin/env python3
"""Fail unless a CUDA binary contains device code for every architecture its build was configured for.

    python3 scripts/ci/check_cuda_archs.py --binary build-release/zeromoe --cuobjdump $CUDA_ROOT/bin/cuobjdump
"""
import argparse
import collections
import re
import subprocess
import sys
from pathlib import Path


def count(cuobjdump: str, flag: str, binary: Path) -> collections.Counter:
    out = subprocess.run([cuobjdump, flag, str(binary)], check=True, capture_output=True, text=True).stdout
    return collections.Counter(re.findall(r"\.sm_(\d+[a-z]?)\.", out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--cuobjdump", default="cuobjdump")
    a = ap.parse_args()

    cache = (a.binary.parent / "CMakeCache.txt").read_text(errors="replace")
    match = re.search(r"^CMAKE_CUDA_ARCHITECTURES:\w+=(.+)$", cache, re.M)
    if not match:
        sys.exit("CMAKE_CUDA_ARCHITECTURES is not in CMakeCache.txt")
    wanted = match.group(1).strip().split(";")
    elf = count(a.cuobjdump, "--list-elf", a.binary)
    ptx = count(a.cuobjdump, "--list-ptx", a.binary)

    failed = False
    # Every translation unit is compiled for every architecture, so the counts must agree as well.
    most = max(elf.values(), default=0)
    for entry in wanted:
        arch, _, kind = entry.partition("-")
        if kind != "virtual":
            ok = elf[arch] == most > 0
            failed |= not ok
            print(f"{'ok  ' if ok else 'FAIL'} sm_{arch}: {elf[arch]} of {most} code objects")
        if kind != "real":
            ok = ptx[arch] > 0
            failed |= not ok
            print(f"{'ok  ' if ok else 'FAIL'} sm_{arch}: {ptx[arch]} PTX modules")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
