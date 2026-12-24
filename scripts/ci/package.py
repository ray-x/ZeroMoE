#!/usr/bin/env python3
"""Pack a release build into an archive, or pack the CUDA libraries it needs.

    python3 scripts/ci/package.py app --build-dir build-release --name zeromoe-1.0-linux-x86_64-cpu [--lib FILE ...]
    python3 scripts/ci/package.py cuda-runtime --cuda-root $CUDA_ROOT --name zeromoe-1.0-cuda12-runtime-linux-x86_64

Archives go to dist/, with a .sha256 file next to each. Names ending in a Windows platform become .zip, others .tar.gz.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ["README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"]
GITHUB_ASSET_LIMIT = 2 * 1024**3


def stage_app(stage: Path, a: argparse.Namespace) -> None:
    exe = ".exe" if a.windows else ""
    engines = [n for n in ("zeromoe", "zeromoe_cpu") if (a.build_dir / f"{n}{exe}").is_file()]
    if len(engines) != 1:
        sys.exit(f"expected one engine binary in {a.build_dir}, found {engines}")
    for name in (engines[0], "gguf_tool"):
        shutil.copy2(a.build_dir / f"{name}{exe}", stage)
    manifest = a.build_dir / f"{engines[0]}{exe}.build-info.json"
    if manifest.is_file():
        shutil.copy2(manifest, stage)
    for name in DOCS:
        shutil.copy2(ROOT / name, stage)
    # Tracked files only, so nothing generated on the build machine is shipped.
    tracked = subprocess.run(["git", "ls-files", "-z", "configs", "docs", "patches", "tools/README.md"],
                             cwd=ROOT, check=True, capture_output=True, text=True).stdout
    for name in filter(None, tracked.split("\0")):
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, stage / name)
    # The loader finds DLLs next to the .exe, and shared objects through the $ORIGIN/lib rpath.
    lib_dir = stage if a.windows else stage / "lib"
    for lib in a.lib:
        lib_dir.mkdir(exist_ok=True)
        shutil.copy(lib.resolve(), lib_dir / lib.name)


def stage_runtime(stage: Path, a: argparse.Namespace) -> None:
    names = ("cudart", "cublas", "cublasLt")
    if a.windows:
        found = [next(iter((a.cuda_root / "bin").glob(f"{n}64_*.dll")), None) for n in names]
        lib_dir = stage
    else:
        # The SONAME links (libcublas.so.12), stored as regular files under that name.
        found = [next(iter((a.cuda_root / "lib").glob(f"lib{n}.so.[0-9][0-9]")), None) for n in names]
        lib_dir = stage / "lib"
    if None in found:
        sys.exit(f"CUDA libraries missing in {a.cuda_root}: {dict(zip(names, found))}")
    lib_dir.mkdir(exist_ok=True)
    for lib in found:
        shutil.copy(lib.resolve(), lib_dir / lib.name)
    shutil.copy(a.cuda_root / "LICENSE", lib_dir / "NVIDIA-CUDA-LICENSE.txt")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["app", "cuda-runtime"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--build-dir", type=Path)
    ap.add_argument("--cuda-root", type=Path)
    ap.add_argument("--lib", type=Path, action="append", default=[], help="extra runtime library to include")
    ap.add_argument("--dist", type=Path, default=ROOT / "dist")
    a = ap.parse_args()
    a.windows = "-windows-" in a.name

    stage = a.dist / a.name
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    if a.kind == "app":
        if not a.build_dir:
            ap.error("app needs --build-dir")
        stage_app(stage, a)
    else:
        if not a.cuda_root:
            ap.error("cuda-runtime needs --cuda-root")
        stage_runtime(stage, a)

    # The runtime unpacks over the engine's directory, so it has no top-level directory of its own.
    prefix = Path(a.name) if a.kind == "app" else Path()
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if a.windows:
        archive = a.dist / f"{a.name}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in files:
                z.write(p, prefix / p.relative_to(stage))
    else:
        archive = a.dist / f"{a.name}.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=6) as t:
            for p in files:
                t.add(p, prefix / p.relative_to(stage))
    size = archive.stat().st_size
    if size >= GITHUB_ASSET_LIMIT:
        sys.exit(f"{archive.name} is {size} bytes; GitHub accepts release assets below 2 GiB")
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (a.dist / f"{archive.name}.sha256").write_text(f"{digest}  {archive.name}\n", newline="\n")
    print(f"{archive} {size / 1e6:.1f} MB sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
