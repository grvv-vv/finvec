/*
 * minivec.h — Lightweight C11 Vector Similarity Search Engine
 *
 * Features:
 *   - Contiguous cache-friendly Float32 & symmetric Int8 (4x RAM compression) storage
 *   - L2-normalized cosine similarity via 4-way unrolled dot product (-O3 auto-vectorizable)
 *   - Exact O(N log K) Top-K min-heap selection
 *   - Native per-vector filter mask support (e.g., SEC section / filing isolation)
 *   - Portable binary serialization (save / load)
 *
 * Author: Gaurav Chaudhary (github.com/grvv-vv)
 */

#ifndef MINIVEC_H
#define MINIVEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define MINIVEC_API __declspec(dllexport)
#else
#define MINIVEC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MiniVecIndex MiniVecIndex;

/* Create a new vector index. quantized=0 -> Float32, quantized=1 -> symmetric Int8 (4x smaller). */
MINIVEC_API MiniVecIndex *minivec_create(int32_t dim, int32_t initial_capacity, int32_t quantized);

/* Release all memory owned by the index. Safe on NULL. */
MINIVEC_API void minivec_free(MiniVecIndex *idx);

/* Append a single float32 vector of length dim. Returns vector ID (>=0) or -1 on error. */
MINIVEC_API int32_t minivec_add(MiniVecIndex *idx, const float *vec);

/* Bulk-append n contiguous float32 vectors (n * dim floats). Returns new count or -1 on error. */
MINIVEC_API int32_t minivec_add_batch(MiniVecIndex *idx, const float *vecs, int32_t n);

/* Return number of indexed vectors. */
MINIVEC_API int32_t minivec_count(const MiniVecIndex *idx);

/* Return dimensionality of indexed vectors. */
MINIVEC_API int32_t minivec_dim(const MiniVecIndex *idx);

/* Return 1 if quantized (Int8), 0 if Float32. */
MINIVEC_API int32_t minivec_is_quantized(const MiniVecIndex *idx);

/* Return total vector payload bytes allocated for stored vectors. */
MINIVEC_API size_t minivec_memory_bytes(const MiniVecIndex *idx);

/*
 * Search top_k nearest neighbors by cosine similarity.
 *   - query: float32 array of length dim
 *   - top_k: requested number of results (>0)
 *   - allowed_mask: optional uint8 array of length count (NULL = allow all; non-zero = allowed)
 *   - out_indices: caller-allocated int32 array of length >= top_k
 *   - out_scores: caller-allocated float array of length >= top_k
 * Returns number of hits written (0..top_k), sorted descending by cosine similarity, or -1 on error.
 */
MINIVEC_API int32_t minivec_search(
    const MiniVecIndex *idx,
    const float *query,
    int32_t top_k,
    const uint8_t *allowed_mask,
    int32_t *out_indices,
    float *out_scores
);

/* Persist index to binary file. Returns 0 on success, -1 on error. */
MINIVEC_API int32_t minivec_save(const MiniVecIndex *idx, const char *path);

/* Load index from binary file. Returns NULL on error. */
MINIVEC_API MiniVecIndex *minivec_load(const char *path);

#ifdef __cplusplus
}
#endif

#endif /* MINIVEC_H */
