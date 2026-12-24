#!/usr/bin/env python3
"""Install the parts of a CUDA toolkit that ZeroMoE needs, from NVIDIA's redistributable archives.

    python3 scripts/ci/install_cuda.py --version 12.9.1 --dest /opt/cuda-12.9

No installer, no root, the same procedure on Linux and Windows, and about a tenth of the full toolkit. Every archive is
checked against the SHA-256 in NVIDIA's release manifest. Use of the files is subject to the CUDA Toolkit EULA.
"""
import argparse
import hashlib
import json
import platform
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
# cuda_crt and libnvvm are separate archives since CUDA 13; before that cuda_nvcc contains them.
COMPONENTS = ["cuda_nvcc", "cuda_cudart", "cuda_nvtx", "cuda_profiler_api", "cuda_cuobjdump",
              "cuda_nvml_dev", "libcublas"]
# CCCL (Thrust, CUB) is called cuda_cccl in CUDA 12 and cccl in CUDA 13.
OPTIONAL = ["cuda_crt", "libnvvm", "cuda_cccl", "cccl"]


def fetch(url: str, dest: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, dest.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except OSError as e:
            if attempt == 3:
                raise
            print(f"  retrying {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="toolkit release, e.g. 12.9.1")
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--platform", default="windows-x86_64" if platform.system() == "Windows" else "linux-x86_64")
    a = ap.parse_args()

    a.dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.dest) as tmp:
        tmp = Path(tmp)
        fetch(f"{BASE}redistrib_{a.version}.json", tmp / "manifest.json")
        manifest = json.loads((tmp / "manifest.json").read_text())
        names = COMPONENTS + [c for c in OPTIONAL if c in manifest]
        for name in names:
            entry = manifest[name][a.platform]
            archive = tmp / Path(entry["relative_path"]).name
            print(f"{name} {manifest[name]['version']} ({int(entry['size']) / 1e6:.0f} MB)", flush=True)
            fetch(BASE + entry["relative_path"], archive)
            with archive.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != entry["sha256"]:
                sys.exit(f"{archive.name}: SHA-256 is {digest}, manifest says {entry['sha256']}")
            out = tmp / name
            if archive.suffix == ".zip":
                with zipfile.ZipFile(archive) as z:
                    z.extractall(out)
            else:
                with tarfile.open(archive) as t:
                    t.extractall(out, filter="tar")
            archive.unlink()
            (root,) = out.iterdir()
            # libcublas_static.a alone is over 1 GB, and nothing here links it.
            for big in root.rglob("libcublas*_static*.a"):
                big.unlink()
            shutil.copytree(root, a.dest, symlinks=True, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("LICENSE") if name != "libcublas" else None)
            shutil.rmtree(out)
    # nvcc's own search path uses lib64, which the archives do not have.
    if a.platform.startswith("linux") and not (a.dest / "lib64").exists():
        (a.dest / "lib64").symlink_to("lib")
    # CMake's FindCUDAToolkit reads the version from this file.
    (a.dest / "version.json").write_text(json.dumps({"cuda": {"name": "CUDA SDK", "version": a.version}}))
    print(f"CUDA {a.version} installed in {a.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
