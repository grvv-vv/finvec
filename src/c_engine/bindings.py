"""Python ctypes bindings for the native C11 MiniVec vector similarity engine."""

from __future__ import annotations

import array
import ctypes
from collections.abc import Sequence
from pathlib import Path
from typing import Self

from src.c_engine.build import shared_library_path

_C_LIB: ctypes.CDLL | None = None
_C_LIB_TRIED = False


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Attach strict C argument and return types to every exported symbol."""
    lib.minivec_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.minivec_create.restype = ctypes.c_void_p

    lib.minivec_free.argtypes = [ctypes.c_void_p]
    lib.minivec_free.restype = None

    lib.minivec_add.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.minivec_add.restype = ctypes.c_int32

    lib.minivec_add_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.minivec_add_batch.restype = ctypes.c_int32

    lib.minivec_count.argtypes = [ctypes.c_void_p]
    lib.minivec_count.restype = ctypes.c_int32

    lib.minivec_dim.argtypes = [ctypes.c_void_p]
    lib.minivec_dim.restype = ctypes.c_int32

    lib.minivec_is_quantized.argtypes = [ctypes.c_void_p]
    lib.minivec_is_quantized.restype = ctypes.c_int32

    lib.minivec_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.minivec_memory_bytes.restype = ctypes.c_size_t

    lib.minivec_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.minivec_search.restype = ctypes.c_int32

    lib.minivec_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.minivec_save.restype = ctypes.c_int32

    lib.minivec_load.argtypes = [ctypes.c_char_p]
    lib.minivec_load.restype = ctypes.c_void_p
    return lib


def load_c_library(lib_path: Path | None = None, reload: bool = False) -> ctypes.CDLL | None:
    """Load the compiled MiniVec shared library if present, else return None gracefully."""
    global _C_LIB, _C_LIB_TRIED
    if not reload and lib_path is None and _C_LIB_TRIED:
        return _C_LIB

    target = lib_path or shared_library_path()
    if not target.exists():
        if lib_path is None:
            _C_LIB_TRIED = True
            _C_LIB = None
        return None

    try:
        loaded = _configure_signatures(ctypes.CDLL(str(target)))
    except OSError:
        if lib_path is None:
            _C_LIB_TRIED = True
            _C_LIB = None
        return None

    if lib_path is None:
        _C_LIB = loaded
        _C_LIB_TRIED = True
    return loaded


def is_c_engine_available() -> bool:
    """Return True when the native C vector shared library is compiled and loadable."""
    return load_c_library() is not None


def _as_float32_buffer(values: Sequence[float] | array.array) -> tuple[array.array, ctypes.POINTER(ctypes.c_float)]:
    """Convert any Python sequence or float array into a zero-copy ctypes float* pointer."""
    buf = values if isinstance(values, array.array) and values.typecode == "f" else array.array("f", values)
    ptr = (ctypes.c_float * len(buf)).from_buffer(buf)
    return buf, ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))


class MiniVecEngine:
    """
    Python wrapper around the native C11 MiniVec vector search engine.

    Supports Float32 and symmetric Int8 (4x RAM compression) storage, batch ingestion,
    native per-item filter masks, O(N log K) Top-K cosine search, and binary persistence.
    """

    def __init__(
        self,
        dim: int,
        initial_capacity: int = 64,
        quantized: bool = False,
        _handle: int | None = None,
    ) -> None:
        lib = load_c_library()
        if lib is None:
            raise RuntimeError(
                "Native C vector library not built. Run `python src/c_engine/build.py` to compile it."
            )
        self._lib = lib
        if _handle is not None:
            self._handle: int | None = _handle
            self._dim = int(self._lib.minivec_dim(self._handle))
            self._quantized = bool(self._lib.minivec_is_quantized(self._handle))
        else:
            if dim <= 0:
                raise ValueError("dim must be > 0")
            handle = self._lib.minivec_create(int(dim), max(16, int(initial_capacity)), 1 if quantized else 0)
            if not handle:
                raise MemoryError("Failed to allocate MiniVecIndex in C.")
            self._handle = int(handle)
            self._dim = int(dim)
            self._quantized = bool(quantized)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def quantized(self) -> bool:
        return self._quantized

    @property
    def count(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.minivec_count(self._handle))

    @property
    def memory_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.minivec_memory_bytes(self._handle))

    def __len__(self) -> int:
        return self.count

    def close(self) -> None:
        """Explicitly release underlying C memory."""
        if getattr(self, "_handle", None):
            self._lib.minivec_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _require_open(self) -> int:
        if not self._handle:
            raise RuntimeError("MiniVecEngine index has been closed.")
        return self._handle

    def add(self, vector: Sequence[float] | array.array) -> int:
        """Add a single float32 vector of length `dim` and return its integer ID."""
        handle = self._require_open()
        if len(vector) != self._dim:
            raise ValueError(f"Expected vector of length {self._dim}, got {len(vector)}.")
        _buf, ptr = _as_float32_buffer(vector)
        vec_id = int(self._lib.minivec_add(handle, ptr))
        if vec_id < 0:
            raise RuntimeError("C engine failed to insert vector.")
        return vec_id

    def add_batch(self, flat_vectors: Sequence[float] | array.array, count: int) -> int:
        """Bulk-insert `count` contiguous vectors (total length = count * dim) in one C call."""
        handle = self._require_open()
        if count < 0:
            raise ValueError("count must be >= 0")
        if count == 0:
            return self.count
        expected = count * self._dim
        if len(flat_vectors) != expected:
            raise ValueError(f"Expected {expected} floats for {count}x{self._dim} batch, got {len(flat_vectors)}.")
        _buf, ptr = _as_float32_buffer(flat_vectors)
        new_count = int(self._lib.minivec_add_batch(handle, ptr, int(count)))
        if new_count < 0:
            raise RuntimeError("C engine failed during batch insert.")
        return new_count

    def search(
        self,
        query: Sequence[float] | array.array,
        top_k: int = 5,
        allowed_mask: bytes | bytearray | Sequence[int] | None = None,
    ) -> list[tuple[int, float]]:
        """
        Search top_k nearest neighbors by cosine similarity.
        Optional `allowed_mask` (length == count, non-zero = allowed) filters natively inside C.
        """
        handle = self._require_open()
        if top_k <= 0:
            raise ValueError("top_k must be > 0")
        if len(query) != self._dim:
            raise ValueError(f"Expected query vector of length {self._dim}, got {len(query)}.")
        n = self.count
        if n == 0:
            return []

        k = min(int(top_k), n)
        _qbuf, q_ptr = _as_float32_buffer(query)

        mask_ptr: ctypes.POINTER(ctypes.c_uint8) | None
        _mask_buf: bytearray | None = None
        if allowed_mask is not None:
            if len(allowed_mask) != n:
                raise ValueError(f"allowed_mask length ({len(allowed_mask)}) must match index count ({n}).")
            _mask_buf = bytearray(allowed_mask)
            mask_arr = (ctypes.c_uint8 * n).from_buffer(_mask_buf)
            mask_ptr = ctypes.cast(mask_arr, ctypes.POINTER(ctypes.c_uint8))
        else:
            mask_ptr = None

        out_ids = (ctypes.c_int32 * k)()
        out_scores = (ctypes.c_float * k)()

        found = int(self._lib.minivec_search(handle, q_ptr, k, mask_ptr, out_ids, out_scores))
        if found < 0:
            raise RuntimeError("C engine search returned an error.")

        return [(int(out_ids[i]), float(out_scores[i])) for i in range(found)]

    def save(self, path: str | Path) -> None:
        """Serialize the vector index to a compact binary file."""
        handle = self._require_open()
        rc = int(self._lib.minivec_save(handle, str(path).encode("utf-8")))
        if rc != 0:
            raise OSError(f"Failed to save MiniVec index to {path}.")

    @classmethod
    def load(cls, path: str | Path) -> MiniVecEngine:
        """Load a previously serialized binary MiniVec index."""
        lib = load_c_library()
        if lib is None:
            raise RuntimeError("Native C vector library not built.")
        handle = lib.minivec_load(str(path).encode("utf-8"))
        if not handle:
            raise OSError(f"Failed to load MiniVec index from {path}.")
        return cls(dim=1, _handle=int(handle))
