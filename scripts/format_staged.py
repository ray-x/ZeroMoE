#!/usr/bin/env python3
"""Format what is staged: changed C++/CUDA lines with clang-format 18 (as CI checks them)
and the whitespace of Markdown files. The index is updated; a working file is updated too
when that is safe. Run by scripts/git-hooks/pre-commit."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

VERSION = "18.1.3"
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "zeromoe/clang-format-18"
SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh"}
SKIP = ("third_party/", "build/", "build-macos/", "patches/")


def git(*args, data=None):
    return subprocess.run(["git", *args], input=data, capture_output=True, check=True).stdout


def staged():
    out = git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR").decode()
    return [p for p in out.split("\0") if p and not p.startswith(SKIP)]


def format_cpp(files):
    binary = CACHE / "bin/clang-format"
    if not binary.exists():
        sys.exit("pre-commit: clang-format 18 is missing; install it once with:\n"
                 f"  uv venv {CACHE} && uv pip install --python {CACHE}/bin/python "
                 f"clang-format=={VERSION}")
    run = subprocess.run(
        [CACHE / "bin/python", CACHE / "bin/git-clang-format", "--binary", binary,
         "--staged", "--diff", "--", *files], capture_output=True)
    if b"diff --git " not in run.stdout:
        if run.returncode not in (0, 1) or run.stderr:
            sys.exit("pre-commit: git-clang-format failed:\n" + run.stderr.decode())
        return
    patch = run.stdout[run.stdout.index(b"diff --git "):]
    git("apply", "--cached", "-", data=patch)
    print("pre-commit: formatted staged C++/CUDA lines")
    try:
        git("apply", "-", data=patch)
    except subprocess.CalledProcessError:
        print("pre-commit: working files have other edits and were left as they are")


def tidy_markdown(text):
    """Strip trailing spaces (two spaces stay, as a line break) and repeated blank lines,
    outside fenced code; end with one newline."""
    out, fence = [], None
    for line in text.split("\n"):
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if fence:
            out.append(line)
            if mark and mark[1].startswith(fence) and not line.strip().strip(fence[0]):
                fence = None
            continue
        body = line.rstrip()
        if body and line[len(body):].startswith("  "):
            body += "  "
        if not body and out and not out[-1]:
            continue
        out.append(body)
        if mark:
            fence = mark[1]
    return "\n".join(out).rstrip("\n") + "\n"


def format_docs(files):
    for path in files:
        entry = git("ls-files", "-s", "--", path).decode().split()
        if entry[0] == "120000":
            continue
        old = git("cat-file", "blob", entry[1])
        new = tidy_markdown(old.decode("utf-8", "surrogateescape")).encode("utf-8", "surrogateescape")
        if new == old:
            continue
        sha = git("hash-object", "-w", "--stdin", data=new).decode().strip()
        git("update-index", "--cacheinfo", f"{entry[0]},{sha},{path}")
        if Path(path).read_bytes() == old:
            Path(path).write_bytes(new)
        print(f"pre-commit: formatted {path}")


def main():
    os.chdir(git("rev-parse", "--show-toplevel").decode().strip())
    files = staged()
    cpp = [p for p in files if Path(p).suffix in SUFFIXES]
    if cpp:
        format_cpp(cpp)
    docs = [p for p in files if p.endswith(".md")]
    if docs:
        format_docs(docs)
        if Path("scripts/check_docs_links.py").exists():
            if subprocess.run([sys.executable, "scripts/check_docs_links.py"]).returncode:
                sys.exit("pre-commit: broken Markdown links (CI fails on these)")


if __name__ == "__main__":
    main()
