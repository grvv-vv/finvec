/*
 * minivec.c — Native C11 Vector Similarity Search Engine
 *
 * Compiles cleanly with:
 *   Windows (MinGW): gcc -O3 -std=c11 -Wall -Wextra -Werror -shared -o minivec.dll minivec.c -lm
 *   Linux:           gcc -O3 -std=c11 -Wall -Wextra -Werror -shared -fPIC -o libminivec.so minivec.c -lm
 *
 * Author: Gaurav Chaudhary (github.com/grvv-vv)
 */

#include "minivec.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MINIVEC_MAGIC 0x4345564DU /* 'MVEC' */
#define MINIVEC_VERSION 1U
#define MINIVEC_EPSILON 1e-12f

struct MiniVecIndex {
    int32_t dim;
    int32_t count;
    int32_t capacity;
    int32_t quantized; /* 0 = float32, 1 = symmetric int8 */
    float *f_vectors;  /* length = capacity * dim (when quantized == 0) */
    int8_t *q_vectors; /* length = capacity * dim (when quantized == 1) */
    float *q_scales;   /* length = capacity       (when quantized == 1) */
    uint8_t *is_zero;  /* length = capacity (1 if source vector had zero norm) */
};

typedef struct {
    int32_t id;
    float score;
} HeapItem;

static inline float vec_l2_norm(const float *v, int32_t dim) {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int32_t i = 0;
    for (; i + 3 < dim; i += 4) {
        sum0 += v[i] * v[i];
        sum1 += v[i + 1] * v[i + 1];
        sum2 += v[i + 2] * v[i + 2];
        sum3 += v[i + 3] * v[i + 3];
    }
    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        total += v[i] * v[i];
    }
    return sqrtf(total);
}

static inline float dot_f32(const float *restrict a, const float *restrict b, int32_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int32_t i = 0;
    for (; i + 3 < dim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

static inline float dot_f32_i8(const float *restrict q, const int8_t *restrict v, float scale, int32_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int32_t i = 0;
    for (; i + 3 < dim; i += 4) {
        s0 += q[i] * (float)v[i];
        s1 += q[i + 1] * (float)v[i + 1];
        s2 += q[i + 2] * (float)v[i + 2];
        s3 += q[i + 3] * (float)v[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        total += q[i] * (float)v[i];
    }
    return total * scale;
}

/* Min-heap helpers for O(N log K) Top-K selection */
static inline void heap_sift_up(HeapItem *heap, int32_t pos) {
    while (pos > 0) {
        int32_t parent = (pos - 1) >> 1;
        if (heap[pos].score < heap[parent].score ||
            (heap[pos].score == heap[parent].score && heap[pos].id > heap[parent].id)) {
            HeapItem tmp = heap[pos];
            heap[pos] = heap[parent];
            heap[parent] = tmp;
            pos = parent;
        } else {
            break;
        }
    }
}

static inline void heap_sift_down(HeapItem *heap, int32_t size, int32_t pos) {
    for (;;) {
        int32_t left = (pos << 1) + 1;
        int32_t right = left + 1;
        int32_t smallest = pos;

        if (left < size &&
            (heap[left].score < heap[smallest].score ||
             (heap[left].score == heap[smallest].score && heap[left].id > heap[smallest].id))) {
            smallest = left;
        }
        if (right < size &&
            (heap[right].score < heap[smallest].score ||
             (heap[right].score == heap[smallest].score && heap[right].id > heap[smallest].id))) {
            smallest = right;
        }
        if (smallest != pos) {
            HeapItem tmp = heap[pos];
            heap[pos] = heap[smallest];
            heap[smallest] = tmp;
            pos = smallest;
        } else {
            break;
        }
    }
}

static int32_t ensure_capacity(MiniVecIndex *idx, int32_t needed) {
    if (needed <= idx->capacity) {
        return 0;
    }
    int32_t new_cap = idx->capacity > 0 ? idx->capacity : 16;
    while (new_cap < needed) {
        if (new_cap > INT32_MAX / 2) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }

    size_t total_elems = (size_t)new_cap * (size_t)idx->dim;
    if (idx->quantized) {
        int8_t *new_q = (int8_t *)realloc(idx->q_vectors, total_elems * sizeof(int8_t));
        if (!new_q) return -1;
        idx->q_vectors = new_q;

        float *new_scales = (float *)realloc(idx->q_scales, (size_t)new_cap * sizeof(float));
        if (!new_scales) return -1;
        idx->q_scales = new_scales;
    } else {
        float *new_f = (float *)realloc(idx->f_vectors, total_elems * sizeof(float));
        if (!new_f) return -1;
        idx->f_vectors = new_f;
    }

    uint8_t *new_zero = (uint8_t *)realloc(idx->is_zero, (size_t)new_cap * sizeof(uint8_t));
    if (!new_zero) return -1;
    idx->is_zero = new_zero;
    idx->capacity = new_cap;
    return 0;
}

MINIVEC_API MiniVecIndex *minivec_create(int32_t dim, int32_t initial_capacity, int32_t quantized) {
    if (dim <= 0) {
        return NULL;
    }
    if (initial_capacity < 16) {
        initial_capacity = 16;
    }

    MiniVecIndex *idx = (MiniVecIndex *)calloc(1, sizeof(MiniVecIndex));
    if (!idx) {
        return NULL;
    }

    idx->dim = dim;
    idx->count = 0;
    idx->capacity = 0;
    idx->quantized = quantized ? 1 : 0;

    if (ensure_capacity(idx, initial_capacity) != 0) {
        minivec_free(idx);
        return NULL;
    }
    return idx;
}

MINIVEC_API void minivec_free(MiniVecIndex *idx) {
    if (!idx) {
        return;
    }
    free(idx->f_vectors);
    free(idx->q_vectors);
    free(idx->q_scales);
    free(idx->is_zero);
    free(idx);
}

static void store_normalized_vector(MiniVecIndex *idx, int32_t slot, const float *vec) {
    const int32_t dim = idx->dim;
    const float norm = vec_l2_norm(vec, dim);
    const size_t offset = (size_t)slot * (size_t)dim;

    if (norm <= MINIVEC_EPSILON) {
        idx->is_zero[slot] = 1;
        if (idx->quantized) {
            memset(idx->q_vectors + offset, 0, (size_t)dim * sizeof(int8_t));
            idx->q_scales[slot] = 0.0f;
        } else {
            memset(idx->f_vectors + offset, 0, (size_t)dim * sizeof(float));
        }
        return;
    }

    idx->is_zero[slot] = 0;
    const float inv_norm = 1.0f / norm;

    if (!idx->quantized) {
        float *dst = idx->f_vectors + offset;
        for (int32_t i = 0; i < dim; ++i) {
            dst[i] = vec[i] * inv_norm;
        }
    } else {
        /* Symmetric per-vector int8 quantization of the L2-normalized unit vector */
        float max_abs = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            float v = fabsf(vec[i] * inv_norm);
            if (v > max_abs) {
                max_abs = v;
            }
        }
        float scale = (max_abs > MINIVEC_EPSILON) ? (max_abs / 127.0f) : 1.0f;
        float inv_scale = 1.0f / scale;
        int8_t *dst = idx->q_vectors + offset;
        for (int32_t i = 0; i < dim; ++i) {
            float scaled = (vec[i] * inv_norm) * inv_scale;
            int32_t q = (int32_t)lrintf(scaled);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[i] = (int8_t)q;
        }
        idx->q_scales[slot] = scale;
    }
}

MINIVEC_API int32_t minivec_add(MiniVecIndex *idx, const float *vec) {
    if (!idx || !vec) {
        return -1;
    }
    if (ensure_capacity(idx, idx->count + 1) != 0) {
        return -1;
    }
    int32_t slot = idx->count;
    store_normalized_vector(idx, slot, vec);
    idx->count += 1;
    return slot;
}

MINIVEC_API int32_t minivec_add_batch(MiniVecIndex *idx, const float *vecs, int32_t n) {
    if (!idx || !vecs || n < 0) {
        return -1;
    }
    if (n == 0) {
        return idx->count;
    }
    if (ensure_capacity(idx, idx->count + n) != 0) {
        return -1;
    }
    for (int32_t i = 0; i < n; ++i) {
        store_normalized_vector(idx, idx->count + i, vecs + (size_t)i * (size_t)idx->dim);
    }
    idx->count += n;
    return idx->count;
}

MINIVEC_API int32_t minivec_count(const MiniVecIndex *idx) {
    return idx ? idx->count : 0;
}

MINIVEC_API int32_t minivec_dim(const MiniVecIndex *idx) {
    return idx ? idx->dim : 0;
}

MINIVEC_API int32_t minivec_is_quantized(const MiniVecIndex *idx) {
    return idx ? idx->quantized : 0;
}

MINIVEC_API size_t minivec_memory_bytes(const MiniVecIndex *idx) {
    if (!idx) {
        return 0;
    }
    size_t n = (size_t)idx->count;
    size_t d = (size_t)idx->dim;
    if (idx->quantized) {
        return n * d * sizeof(int8_t) + n * sizeof(float);
    }
    return n * d * sizeof(float);
}

MINIVEC_API int32_t minivec_search(
    const MiniVecIndex *idx,
    const float *query,
    int32_t top_k,
    const uint8_t *allowed_mask,
    int32_t *out_indices,
    float *out_scores
) {
    if (!idx || !query || !out_indices || !out_scores || top_k <= 0) {
        return -1;
    }
    if (idx->count == 0) {
        return 0;
    }

    const int32_t dim = idx->dim;
    const float q_norm = vec_l2_norm(query, dim);
    if (q_norm <= MINIVEC_EPSILON) {
        return 0;
    }

    float *q_unit = (float *)malloc((size_t)dim * sizeof(float));
    if (!q_unit) {
        return -1;
    }
    const float inv_q_norm = 1.0f / q_norm;
    for (int32_t i = 0; i < dim; ++i) {
        q_unit[i] = query[i] * inv_q_norm;
    }

    int32_t k = top_k < idx->count ? top_k : idx->count;
    HeapItem *heap = (HeapItem *)malloc((size_t)k * sizeof(HeapItem));
    if (!heap) {
        free(q_unit);
        return -1;
    }
    int32_t heap_size = 0;

    for (int32_t i = 0; i < idx->count; ++i) {
        if (allowed_mask && !allowed_mask[i]) {
            continue;
        }
        if (idx->is_zero[i]) {
            continue;
        }

        float score;
        if (!idx->quantized) {
            score = dot_f32(q_unit, idx->f_vectors + (size_t)i * (size_t)dim, dim);
        } else {
            score = dot_f32_i8(q_unit, idx->q_vectors + (size_t)i * (size_t)dim, idx->q_scales[i], dim);
        }

        if (heap_size < k) {
            heap[heap_size].id = i;
            heap[heap_size].score = score;
            heap_sift_up(heap, heap_size);
            heap_size += 1;
        } else if (score > heap[0].score || (score == heap[0].score && i < heap[0].id)) {
            heap[0].id = i;
            heap[0].score = score;
            heap_sift_down(heap, heap_size, 0);
        }
    }

    const int32_t found = heap_size;

    /* Extract from min-heap in descending order into output buffers */
    for (int32_t pos = found - 1; pos >= 0; --pos) {
        out_indices[pos] = heap[0].id;
        out_scores[pos] = heap[0].score;
        heap_size -= 1;
        if (heap_size > 0) {
            heap[0] = heap[heap_size];
            heap_sift_down(heap, heap_size, 0);
        }
    }

    free(heap);
    free(q_unit);
    return found;
}

MINIVEC_API int32_t minivec_save(const MiniVecIndex *idx, const char *path) {
    if (!idx || !path) {
        return -1;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return -1;
    }

    uint32_t header[5] = {
        MINIVEC_MAGIC,
        MINIVEC_VERSION,
        (uint32_t)idx->dim,
        (uint32_t)idx->count,
        (uint32_t)idx->quantized,
    };

    if (fwrite(header, sizeof(uint32_t), 5, fp) != 5) {
        fclose(fp);
        return -1;
    }

    const size_t n = (size_t)idx->count;
    const size_t elems = n * (size_t)idx->dim;

    if (n > 0) {
        if (fwrite(idx->is_zero, sizeof(uint8_t), n, fp) != n) {
            fclose(fp);
            return -1;
        }
        if (idx->quantized) {
            if (fwrite(idx->q_scales, sizeof(float), n, fp) != n ||
                fwrite(idx->q_vectors, sizeof(int8_t), elems, fp) != elems) {
                fclose(fp);
                return -1;
            }
        } else {
            if (fwrite(idx->f_vectors, sizeof(float), elems, fp) != elems) {
                fclose(fp);
                return -1;
            }
        }
    }

    if (fclose(fp) != 0) {
        return -1;
    }
    return 0;
}

MINIVEC_API MiniVecIndex *minivec_load(const char *path) {
    if (!path) {
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }

    uint32_t header[5];
    if (fread(header, sizeof(uint32_t), 5, fp) != 5) {
        fclose(fp);
        return NULL;
    }

    if (header[0] != MINIVEC_MAGIC || header[1] != MINIVEC_VERSION) {
        fclose(fp);
        return NULL;
    }

    const int32_t dim = (int32_t)header[2];
    const int32_t count = (int32_t)header[3];
    const int32_t quantized = header[4] ? 1 : 0;

    if (dim <= 0 || count < 0) {
        fclose(fp);
        return NULL;
    }

    MiniVecIndex *idx = minivec_create(dim, count > 16 ? count : 16, quantized);
    if (!idx) {
        fclose(fp);
        return NULL;
    }

    const size_t n = (size_t)count;
    const size_t elems = n * (size_t)dim;

    if (n > 0) {
        if (fread(idx->is_zero, sizeof(uint8_t), n, fp) != n) {
            minivec_free(idx);
            fclose(fp);
            return NULL;
        }
        if (quantized) {
            if (fread(idx->q_scales, sizeof(float), n, fp) != n ||
                fread(idx->q_vectors, sizeof(int8_t), elems, fp) != elems) {
                minivec_free(idx);
                fclose(fp);
                return NULL;
            }
        } else {
            if (fread(idx->f_vectors, sizeof(float), elems, fp) != elems) {
                minivec_free(idx);
                fclose(fp);
                return NULL;
            }
        }
    }

    idx->count = count;
    fclose(fp);
    return idx;
}
