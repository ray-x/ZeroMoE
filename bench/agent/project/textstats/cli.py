"""Command line entry point: python -m textstats.cli FILE"""
import sys

from .report import format_report


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m textstats.cli FILE", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        print(format_report(f.read()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
