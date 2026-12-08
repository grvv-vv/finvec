"""Cross-platform build script compiling src/c_engine/minivec.c into a native shared library."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
SOURCE_FILE = ENGINE_DIR / "minivec.c"


def shared_library_name() -> str:
    """Return the platform-native shared library filename."""
    system = platform.system().lower()
    if system == "windows":
        return "minivec.dll"
    if system == "darwin":
        return "libminivec.dylib"
    return "libminivec.so"


def shared_library_path() -> Path:
    """Return the expected absolute path to the compiled shared library."""
    return ENGINE_DIR / shared_library_name()


def find_compiler() -> str | None:
    """Locate an available C compiler (gcc, clang, or cc)."""
    for candidate in ("gcc", "clang", "cc"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def build_c_engine(verbose: bool = True) -> Path:
    """Compile minivec.c with -O3 optimizations and strict warnings."""
    compiler = find_compiler()
    if not compiler:
        raise RuntimeError(
            "No C compiler (gcc/clang/cc) found on PATH. Install GCC or MinGW-w64 to compile the native C engine."
        )

    out_path = shared_library_path()
    system = platform.system().lower()

    cmd = [
        compiler,
        "-O3",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
    ]
    if system != "windows":
        cmd.append("-fPIC")
    cmd.extend([str(SOURCE_FILE), "-o", str(out_path), "-lm"])

    if verbose:
        print(f"Compiling C engine: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"C compilation failed ({result.returncode}):\n{result.stderr}\n{result.stdout}")

    if verbose:
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Built {out_path} ({size_kb:.1f} KB)")
    return out_path


if __name__ == "__main__":
    try:
        build_c_engine(verbose=True)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
