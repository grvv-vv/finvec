"""Native C11 vector similarity search engine (`minivec-c`) with Python ctypes bindings."""

from src.c_engine.bindings import MiniVecEngine, is_c_engine_available, load_c_library
from src.c_engine.build import build_c_engine, shared_library_path

__all__ = [
    "MiniVecEngine",
    "build_c_engine",
    "is_c_engine_available",
    "load_c_library",
    "shared_library_path",
]
