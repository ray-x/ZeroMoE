#!/usr/bin/env python3
"""Aggregate CUPTI activity text traces by kernel name.

The CUPTI injection library used for these measurements writes one line per
launched kernel (`CONCURRENT_KERNEL [ start, end ] duration <ns>, "<symbol>"`).
This turns that into total time, call count and mean cost per kernel, which is
how `docs/models/inkling2-loop.md` ranks the decode and prefill hot spots.

usage: cupti_kernel_breakdown.py trace.log [--start NS] [--end NS] [--top N] [--group]
"""
import argparse
import collections
import re

LINE = re.compile(r'CONCURRENT_KERNEL \[ (\d+), (\d+) \] duration (\d+), "([^"]+)"')


def base_name(symbol):
    """Strip the parameter list and template arguments so variants group."""
    return re.sub(r'<.*', '', re.sub(r'\(.*$', '', symbol))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--start", type=int, default=0, help="ignore kernels starting before this ns")
    parser.add_argument("--end", type=int, default=0, help="ignore kernels starting after this ns")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--group", action="store_true", help="group by demangled base name")
    args = parser.parse_args()

    total = count = 0
    first = last = None
    by = collections.defaultdict(lambda: [0, 0])
    with open(args.path, errors="replace") as stream:
        for line in stream:
            match = LINE.search(line)
            if not match:
                continue
            start, end, duration, symbol = (int(match.group(1)), int(match.group(2)),
                                            int(match.group(3)), match.group(4))
            if args.start and start < args.start:
                continue
            if args.end and start > args.end:
                continue
            key = base_name(symbol) if args.group else symbol
            entry = by[key]
            entry[0] += duration
            entry[1] += 1
            total += duration
            count += 1
            first = start if first is None else first
            last = end
    if not count:
        print("no kernels matched", file=__import__("sys").stderr)
        return 1
    print(f"kernels={count} total_ms={total / 1e6:.3f} span_ms={(last - first) / 1e6:.3f}")
    print(f"{'ms':>10} {'%':>6} {'count':>7} {'us/call':>8}  name")
    for key, (duration, calls) in sorted(by.items(), key=lambda kv: -kv[1][0])[:args.top]:
        print(f"{duration / 1e6:10.3f} {100 * duration / total:6.2f} {calls:7d} "
              f"{duration / calls / 1e3:8.2f}  {key[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
