#!/usr/bin/env python3
"""Compile one share of the CUDA objects of a configured Ninja build.

    python3 scripts/ci/build_cuda_shard.py --build-dir build-release --shard 2 --shards 6

A binary with code for every GPU generation takes longer to compile than one hosted runner may run. Each shard fills its
own ccache; the link job merges the caches and finds every CUDA object already compiled.
"""
import argparse
import re
import subprocess
import sys

# Relative compile times, measured on a seven-architecture build. Only the ratios matter.
WEIGHTS = [
    (r"/mmvq\.cu", 2500),
    (r"mmq-instance-nvfp4", 1700),
    (r"mmq-instance-mxfp4", 1100),
    (r"fattn-mma-f16-instance", 900),
    (r"/mmvf\.cu", 900),
    (r"mmq-instance", 780),
    (r"fattn-tile-instance", 650),
]


def weight(obj: str) -> int:
    path = obj.replace("\\", "/")
    return next((w for pattern, w in WEIGHTS if re.search(pattern, path)), 60)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--target", default="zeromoe")
    ap.add_argument("--shard", type=int, required=True, help="1-based")
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--list", action="store_true", help="print the objects instead of building them")
    a = ap.parse_args()
    if not 1 <= a.shard <= a.shards:
        ap.error("--shard must be between 1 and --shards")

    inputs = subprocess.run(["ninja", "-C", a.build_dir, "-t", "inputs", a.target],
                            check=True, capture_output=True, text=True).stdout.splitlines()
    objects = sorted({line.strip() for line in inputs if re.search(r"\.cu\.o(bj)?$", line.strip())})
    if not objects:
        sys.exit(f"no CUDA objects found for target {a.target}")

    # Longest first onto the least loaded shard; identical in every job because the input order is.
    loads = [0] * a.shards
    shards: list[list[str]] = [[] for _ in range(a.shards)]
    for obj in sorted(objects, key=lambda o: (-weight(o), o)):
        i = loads.index(min(loads))
        loads[i] += weight(obj)
        shards[i].append(obj)
    mine = shards[a.shard - 1]
    print(f"shard {a.shard}/{a.shards}: {len(mine)} of {len(objects)} objects, loads {loads}", flush=True)
    if a.list:
        print("\n".join(mine))
        return 0
    return subprocess.run(["ninja", "-C", a.build_dir, *mine]).returncode


if __name__ == "__main__":
    sys.exit(main())
