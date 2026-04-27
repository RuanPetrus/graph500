/* Copyright (C) 2009-2010 The Trustees of Indiana University.             */
/*                                                                         */
/* Use, modification and distribution is subject to the Boost Software     */
/* License, Version 1.0. (See accompanying file LICENSE_1_0.txt or copy at */
/* http://www.boost.org/LICENSE_1_0.txt)                                   */
/*                                                                         */
/*  Authors: Jeremiah Willcock                                             */
/*           Andrew Lumsdaine                                              */

#include <stdlib.h>
#include <stdint.h>
#include <assert.h>
#include <stdio.h>
#include <cuda_runtime.h>

#ifndef __STDC_FORMAT_MACROS
#define __STDC_FORMAT_MACROS
#endif
#include <inttypes.h>

#include "user_settings.h"
#include "splittable_mrg.h"
#include "graph_generator.h"

extern int rank;

#define CHECK_CUDA_GRAPHGEN(call) do { \
  cudaError_t err_ = (call); \
  if (err_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err_)); \
    abort(); \
  } \
} while (0)

typedef struct mrg_transition_matrix {
  uint_fast32_t s, t, u, v, w;
  uint_fast32_t a, b, c, d;
} mrg_transition_matrix;

/* CUDA port of the MRG skip table from generator/mrg_transitions.c. */
#define mrg_skip_matrices cuda_mrg_skip_matrices
#define const __device__ const
#include "mrg_transitions.c"
#undef const
#undef mrg_skip_matrices

/* CUDA ports of modular arithmetic helpers from generator/mod_arith_32bit.h. */
__device__ static uint_fast32_t cuda_mod_add(uint_fast32_t a, uint_fast32_t b) {
  uint_fast32_t x = a + b;
  return (x >= 0x7FFFFFFF) ? (x - 0x7FFFFFFF) : x;
}

__device__ static uint_fast32_t cuda_mod_mul(uint_fast32_t a, uint_fast32_t b) {
  uint_fast64_t temp = (uint_fast64_t)a * b;
  uint_fast32_t temp2 = (uint_fast32_t)(temp & 0x7FFFFFFF) + (uint_fast32_t)(temp >> 31);
  return (temp2 >= 0x7FFFFFFF) ? (temp2 - 0x7FFFFFFF) : temp2;
}

__device__ static uint_fast32_t cuda_mod_mac(uint_fast32_t sum, uint_fast32_t a, uint_fast32_t b) {
  uint_fast64_t temp = (uint_fast64_t)a * b + sum;
  uint_fast32_t temp2 = (uint_fast32_t)(temp & 0x7FFFFFFF) + (uint_fast32_t)(temp >> 31);
  return (temp2 >= 0x7FFFFFFF) ? (temp2 - 0x7FFFFFFF) : temp2;
}

__device__ static uint_fast32_t cuda_mod_mac2(uint_fast32_t sum, uint_fast32_t a, uint_fast32_t b, uint_fast32_t c, uint_fast32_t d) {
  return cuda_mod_mac(cuda_mod_mac(sum, a, b), c, d);
}

__device__ static uint_fast32_t cuda_mod_mac3(uint_fast32_t sum, uint_fast32_t a, uint_fast32_t b, uint_fast32_t c, uint_fast32_t d, uint_fast32_t e, uint_fast32_t f) {
  return cuda_mod_mac2(cuda_mod_mac(sum, a, b), c, d, e, f);
}

__device__ static uint_fast32_t cuda_mod_mac4(uint_fast32_t sum, uint_fast32_t a, uint_fast32_t b, uint_fast32_t c, uint_fast32_t d, uint_fast32_t e, uint_fast32_t f, uint_fast32_t g, uint_fast32_t h) {
  return cuda_mod_mac2(cuda_mod_mac2(sum, a, b, c, d), e, f, g, h);
}

__device__ static uint_fast32_t cuda_mod_mul_x(uint_fast32_t a) {
  int_fast32_t result = (int_fast32_t)(a) / 20;
  result = 107374182 * ((int_fast32_t)(a) - result * 20) - result * 7;
  result += (result < 0 ? 0x7FFFFFFF : 0);
  return (uint_fast32_t)result;
}

__device__ static uint_fast32_t cuda_mod_mul_y(uint_fast32_t a) {
  int_fast32_t result = (int_fast32_t)(a) / 20554;
  result = 104480 * ((int_fast32_t)(a) - result * 20554) - result * 1727;
  result += (result < 0 ? 0x7FFFFFFF : 0);
  return (uint_fast32_t)result;
}

__device__ static uint_fast32_t cuda_mod_mac_y(uint_fast32_t sum, uint_fast32_t a) {
  return cuda_mod_add(sum, cuda_mod_mul_y(a));
}

/* CUDA ports of the MRG state helpers from generator/splittable_mrg.c. */
__device__ static void cuda_mrg_apply_transition(const mrg_transition_matrix* mat, const mrg_state* st, mrg_state* r) {
  uint_fast32_t o1 = cuda_mod_mac_y(cuda_mod_mul(mat->d, st->z1), cuda_mod_mac4(0, mat->s, st->z2, mat->a, st->z3, mat->b, st->z4, mat->c, st->z5));
  uint_fast32_t o2 = cuda_mod_mac_y(cuda_mod_mac2(0, mat->c, st->z1, mat->w, st->z2), cuda_mod_mac3(0, mat->s, st->z3, mat->a, st->z4, mat->b, st->z5));
  uint_fast32_t o3 = cuda_mod_mac_y(cuda_mod_mac3(0, mat->b, st->z1, mat->v, st->z2, mat->w, st->z3), cuda_mod_mac2(0, mat->s, st->z4, mat->a, st->z5));
  uint_fast32_t o4 = cuda_mod_mac_y(cuda_mod_mac4(0, mat->a, st->z1, mat->u, st->z2, mat->v, st->z3, mat->w, st->z4), cuda_mod_mul(mat->s, st->z5));
  uint_fast32_t o5 = cuda_mod_mac2(cuda_mod_mac3(0, mat->s, st->z1, mat->t, st->z2, mat->u, st->z3), mat->v, st->z4, mat->w, st->z5);
  r->z1 = o1;
  r->z2 = o2;
  r->z3 = o3;
  r->z4 = o4;
  r->z5 = o5;
}

__device__ static void cuda_mrg_step(const mrg_transition_matrix* mat, mrg_state* state) {
  cuda_mrg_apply_transition(mat, state, state);
}

__device__ static void cuda_mrg_orig_step(mrg_state* state) {
  uint_fast32_t new_elt = cuda_mod_mac_y(cuda_mod_mul_x(state->z1), state->z5);
  state->z5 = state->z4;
  state->z4 = state->z3;
  state->z3 = state->z2;
  state->z2 = state->z1;
  state->z1 = new_elt;
}

__device__ static uint_fast32_t cuda_mrg_get_uint_orig(mrg_state* state) {
  cuda_mrg_orig_step(state);
  return state->z1;
}

__device__ static float cuda_mrg_get_float_orig(mrg_state* state) {
  return (float)cuda_mrg_get_uint_orig(state) * .000000000465661287524579692f;
}

__device__ static void cuda_mrg_skip(mrg_state* state, uint_least64_t exponent_high, uint_least64_t exponent_middle, uint_least64_t exponent_low) {
  int byte_index;
  for (byte_index = 0; exponent_low; ++byte_index, exponent_low >>= 8) {
    uint_least8_t val = (uint_least8_t)(exponent_low & 0xFF);
    if (val != 0) cuda_mrg_step(&cuda_mrg_skip_matrices[byte_index][val], state);
  }
  for (byte_index = 8; exponent_middle; ++byte_index, exponent_middle >>= 8) {
    uint_least8_t val = (uint_least8_t)(exponent_middle & 0xFF);
    if (val != 0) cuda_mrg_step(&cuda_mrg_skip_matrices[byte_index][val], state);
  }
  for (byte_index = 16; exponent_high; ++byte_index, exponent_high >>= 8) {
    uint_least8_t val = (uint_least8_t)(exponent_high & 0xFF);
    if (val != 0) cuda_mrg_step(&cuda_mrg_skip_matrices[byte_index][val], state);
  }
}

/* Initiator settings: for faster random number generation, the initiator
 * probabilities are defined as fractions (a = INITIATOR_A_NUMERATOR /
 * INITIATOR_DENOMINATOR, b = c = INITIATOR_BC_NUMERATOR /
 * INITIATOR_DENOMINATOR, d = 1 - a - b - c. */
#define INITIATOR_A_NUMERATOR 5700
#define INITIATOR_BC_NUMERATOR 1900
#define INITIATOR_DENOMINATOR 10000

/* If this macro is defined to a non-zero value, use SPK_NOISE_LEVEL /
 * INITIATOR_DENOMINATOR as the noise parameter to use in introducing noise
 * into the graph parameters.  The approach used is from "A Hitchhiker's Guide
 * to Choosing Parameters of Stochastic Kronecker Graphs" by C. Seshadhri, Ali
 * Pinar, and Tamara G. Kolda (http://arxiv.org/abs/1102.5046v1), except that
 * the adjustment here is chosen based on the current level being processed
 * rather than being chosen randomly. */
#define SPK_NOISE_LEVEL 0
/* #define SPK_NOISE_LEVEL 1000 -- in INITIATOR_DENOMINATOR units */

static int generate_4way_bernoulli(mrg_state* st, int level, int nlevels) {
#if SPK_NOISE_LEVEL == 0
  /* Avoid warnings */
  (void)level;
  (void)nlevels;
#endif
  /* Generate a pseudorandom number in the range [0, INITIATOR_DENOMINATOR)
   * without modulo bias. */
  static const uint32_t limit = (UINT32_C(0x7FFFFFFF) % INITIATOR_DENOMINATOR);
  uint32_t val = mrg_get_uint_orig(st);
  if (/* Unlikely */ val < limit) {
    do {
      val = mrg_get_uint_orig(st);
    } while (val < limit);
  }
#if SPK_NOISE_LEVEL == 0
  int spk_noise_factor = 0;
#else
  int spk_noise_factor = 2 * SPK_NOISE_LEVEL * level / nlevels - SPK_NOISE_LEVEL;
#endif
  unsigned int adjusted_bc_numerator = (unsigned int)(INITIATOR_BC_NUMERATOR + spk_noise_factor);
  val %= INITIATOR_DENOMINATOR;
  if (val < adjusted_bc_numerator) return 1;
  val = (uint32_t)(val - adjusted_bc_numerator);
  if (val < adjusted_bc_numerator) return 2;
  val = (uint32_t)(val - adjusted_bc_numerator);
#if SPK_NOISE_LEVEL == 0
  if (val < INITIATOR_A_NUMERATOR) return 0;
#else
  if (val < INITIATOR_A_NUMERATOR * (INITIATOR_DENOMINATOR - 2 * INITIATOR_BC_NUMERATOR) / (INITIATOR_DENOMINATOR - 2 * adjusted_bc_numerator)) return 0;
#endif
#if SPK_NOISE_LEVEL == 0
  /* Avoid warnings */
  (void)level;
  (void)nlevels;
#endif
  return 3;
}

/* Reverse bits in a number; this should be optimized for performance
 * (including using bit- or byte-reverse intrinsics if your platform has them).
 * */
static inline uint64_t bitreverse(uint64_t x) {
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 3)
#define USE_GCC_BYTESWAP /* __builtin_bswap* are in 4.3 but not 4.2 */
#endif

#ifdef FAST_64BIT_ARITHMETIC

  /* 64-bit code */
#ifdef USE_GCC_BYTESWAP
  x = __builtin_bswap64(x);
#else
  x = (x >> 32) | (x << 32);
  x = ((x >> 16) & UINT64_C(0x0000FFFF0000FFFF)) | ((x & UINT64_C(0x0000FFFF0000FFFF)) << 16);
  x = ((x >>  8) & UINT64_C(0x00FF00FF00FF00FF)) | ((x & UINT64_C(0x00FF00FF00FF00FF)) <<  8);
#endif
  x = ((x >>  4) & UINT64_C(0x0F0F0F0F0F0F0F0F)) | ((x & UINT64_C(0x0F0F0F0F0F0F0F0F)) <<  4);
  x = ((x >>  2) & UINT64_C(0x3333333333333333)) | ((x & UINT64_C(0x3333333333333333)) <<  2);
  x = ((x >>  1) & UINT64_C(0x5555555555555555)) | ((x & UINT64_C(0x5555555555555555)) <<  1);
  return x;

#else

  /* 32-bit code */
  uint32_t h = (uint32_t)(x >> 32);
  uint32_t l = (uint32_t)(x & UINT32_MAX);
#ifdef USE_GCC_BYTESWAP
  h = __builtin_bswap32(h);
  l = __builtin_bswap32(l);
#else
  h = (h >> 16) | (h << 16);
  l = (l >> 16) | (l << 16);
  h = ((h >> 8) & UINT32_C(0x00FF00FF)) | ((h & UINT32_C(0x00FF00FF)) << 8);
  l = ((l >> 8) & UINT32_C(0x00FF00FF)) | ((l & UINT32_C(0x00FF00FF)) << 8);
#endif
  h = ((h >> 4) & UINT32_C(0x0F0F0F0F)) | ((h & UINT32_C(0x0F0F0F0F)) << 4);
  l = ((l >> 4) & UINT32_C(0x0F0F0F0F)) | ((l & UINT32_C(0x0F0F0F0F)) << 4);
  h = ((h >> 2) & UINT32_C(0x33333333)) | ((h & UINT32_C(0x33333333)) << 2);
  l = ((l >> 2) & UINT32_C(0x33333333)) | ((l & UINT32_C(0x33333333)) << 2);
  h = ((h >> 1) & UINT32_C(0x55555555)) | ((h & UINT32_C(0x55555555)) << 1);
  l = ((l >> 1) & UINT32_C(0x55555555)) | ((l & UINT32_C(0x55555555)) << 1); return ((uint64_t)l << 32) | h; /* Swap halves */

#endif
}

/* Apply a permutation to scramble vertex numbers; a randomly generated
 * permutation is not used because applying it at scale is too expensive. */
static inline int64_t scramble(int64_t v0, int lgN, uint64_t val0, uint64_t val1) {
  uint64_t v = (uint64_t)v0;
  v += val0 + val1;
  v *= (val0 | UINT64_C(0x4519840211493211));
  v = (bitreverse(v) >> (64 - lgN));
  assert ((v >> lgN) == 0);
  v *= (val1 | UINT64_C(0x3050852102C843A5));
  v = (bitreverse(v) >> (64 - lgN));
  assert ((v >> lgN) == 0);
  return (int64_t)v;
}

/* Make a single graph edge using a pre-set MRG state. */
static
void make_one_edge(int64_t nverts, int level, int lgN, mrg_state* st, packed_edge* result, uint64_t val0, uint64_t val1) {
  int64_t base_src = 0, base_tgt = 0;
  while (nverts > 1) {
    int square = generate_4way_bernoulli(st, level, lgN);
    int src_offset = square / 2;
    int tgt_offset = square % 2;
    assert (base_src <= base_tgt);
    if (base_src == base_tgt) {
      /* Clip-and-flip for undirected graph */
      if (src_offset > tgt_offset) {
        int temp = src_offset;
        src_offset = tgt_offset;
        tgt_offset = temp;
      }
    }
    nverts /= 2;
    ++level;
    base_src += nverts * src_offset;
    base_tgt += nverts * tgt_offset;
  }
  write_edge(result,
             scramble(base_src, lgN, val0, val1),
             scramble(base_tgt, lgN, val0, val1));
}

/* CUDA ports of the Kronecker edge generation helpers from generator/graph_generator.c. */
__device__ static int cuda_generate_4way_bernoulli(mrg_state* st, int level, int nlevels) {
#if SPK_NOISE_LEVEL == 0
  (void)level;
  (void)nlevels;
#endif
  static const uint32_t limit = (UINT32_C(0x7FFFFFFF) % INITIATOR_DENOMINATOR);
  uint32_t val = cuda_mrg_get_uint_orig(st);
  if (val < limit) {
    do {
      val = cuda_mrg_get_uint_orig(st);
    } while (val < limit);
  }
#if SPK_NOISE_LEVEL == 0
  int spk_noise_factor = 0;
#else
  int spk_noise_factor = 2 * SPK_NOISE_LEVEL * level / nlevels - SPK_NOISE_LEVEL;
#endif
  unsigned int adjusted_bc_numerator = (unsigned int)(INITIATOR_BC_NUMERATOR + spk_noise_factor);
  val %= INITIATOR_DENOMINATOR;
  if (val < adjusted_bc_numerator) return 1;
  val = (uint32_t)(val - adjusted_bc_numerator);
  if (val < adjusted_bc_numerator) return 2;
  val = (uint32_t)(val - adjusted_bc_numerator);
#if SPK_NOISE_LEVEL == 0
  if (val < INITIATOR_A_NUMERATOR) return 0;
#else
  if (val < INITIATOR_A_NUMERATOR * (INITIATOR_DENOMINATOR - 2 * INITIATOR_BC_NUMERATOR) / (INITIATOR_DENOMINATOR - 2 * adjusted_bc_numerator)) return 0;
#endif
  return 3;
}

__device__ static uint64_t cuda_bitreverse(uint64_t x) {
#ifdef FAST_64BIT_ARITHMETIC
  x = ((x & UINT64_C(0x00000000FFFFFFFF)) << 32) | ((x >> 32) & UINT64_C(0x00000000FFFFFFFF));
  x = ((x & UINT64_C(0x0000FFFF0000FFFF)) << 16) | ((x >> 16) & UINT64_C(0x0000FFFF0000FFFF));
  x = ((x & UINT64_C(0x00FF00FF00FF00FF)) << 8) | ((x >> 8) & UINT64_C(0x00FF00FF00FF00FF));
  x = ((x & UINT64_C(0x0F0F0F0F0F0F0F0F)) << 4) | ((x >> 4) & UINT64_C(0x0F0F0F0F0F0F0F0F));
  x = ((x & UINT64_C(0x3333333333333333)) << 2) | ((x >> 2) & UINT64_C(0x3333333333333333));
  x = ((x & UINT64_C(0x5555555555555555)) << 1) | ((x >> 1) & UINT64_C(0x5555555555555555));
  return x;
#else
  uint32_t h = (uint32_t)(x >> 32);
  uint32_t l = (uint32_t)(x & UINT32_MAX);
  h = (h >> 16) | (h << 16);
  l = (l >> 16) | (l << 16);
  h = ((h >> 8) & UINT32_C(0x00FF00FF)) | ((h & UINT32_C(0x00FF00FF)) << 8);
  l = ((l >> 8) & UINT32_C(0x00FF00FF)) | ((l & UINT32_C(0x00FF00FF)) << 8);
  h = ((h >> 4) & UINT32_C(0x0F0F0F0F)) | ((h & UINT32_C(0x0F0F0F0F)) << 4);
  l = ((l >> 4) & UINT32_C(0x0F0F0F0F)) | ((l & UINT32_C(0x0F0F0F0F)) << 4);
  h = ((h >> 2) & UINT32_C(0x33333333)) | ((h & UINT32_C(0x33333333)) << 2);
  l = ((l >> 2) & UINT32_C(0x33333333)) | ((l & UINT32_C(0x33333333)) << 2);
  h = ((h >> 1) & UINT32_C(0x55555555)) | ((h & UINT32_C(0x55555555)) << 1);
  l = ((l >> 1) & UINT32_C(0x55555555)) | ((l & UINT32_C(0x55555555)) << 1);
  return ((uint64_t)l << 32) | h;
#endif
}

__device__ static int64_t cuda_scramble(int64_t v0, int lgN, uint64_t val0, uint64_t val1) {
  uint64_t v = (uint64_t)v0;
  v += val0 + val1;
  v *= (val0 | UINT64_C(0x4519840211493211));
  v = (cuda_bitreverse(v) >> (64 - lgN));
  v *= (val1 | UINT64_C(0x3050852102C843A5));
  v = (cuda_bitreverse(v) >> (64 - lgN));
  return (int64_t)v;
}

__device__ static void cuda_write_edge(packed_edge* p, int64_t v0, int64_t v1) {
#ifdef GENERATOR_USE_PACKED_EDGE_TYPE
  p->v0_low = (uint32_t)v0;
  p->v1_low = (uint32_t)v1;
  p->high = (uint32_t)(((v0 >> 32) & 0xFFFF) | (((v1 >> 32) & 0xFFFF) << 16));
#else
  p->v0 = v0;
  p->v1 = v1;
#endif
}

__device__ static void cuda_make_one_edge(int64_t nverts, int level, int lgN, mrg_state* st, packed_edge* result, uint64_t val0, uint64_t val1) {
  int64_t base_src = 0, base_tgt = 0;
  while (nverts > 1) {
    int square = cuda_generate_4way_bernoulli(st, level, lgN);
    int src_offset = square / 2;
    int tgt_offset = square % 2;
    if (base_src == base_tgt) {
      if (src_offset > tgt_offset) {
        int temp = src_offset;
        src_offset = tgt_offset;
        tgt_offset = temp;
      }
    }
    nverts /= 2;
    ++level;
    base_src += nverts * src_offset;
    base_tgt += nverts * tgt_offset;
  }
  cuda_write_edge(result,
                  cuda_scramble(base_src, lgN, val0, val1),
                  cuda_scramble(base_tgt, lgN, val0, val1));
}

__global__ static void generate_kronecker_kernel(mrg_state base_state, int logN,
    int64_t start_edge, int64_t edge_count, packed_edge* edges, uint64_t val0, uint64_t val1
#ifdef SSSP
    , float* weights
#endif
    ) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)blockDim.x * gridDim.x;
  int64_t nverts = (int64_t)1 << logN;

  for (int64_t i = tid; i < edge_count; i += stride) {
    int64_t ei = start_edge + i;
    mrg_state new_state = base_state;
    cuda_mrg_skip(&new_state, 0, (uint64_t)ei, 0);
    cuda_make_one_edge(nverts, 0, logN, &new_state, edges + i, val0, val1);
#ifdef SSSP
    weights[i] = cuda_mrg_get_float_orig(&new_state);
#endif
  }
}

/* Generate a range of edges (from start_edge to end_edge of the total graph),
 * writing into elements [0, end_edge - start_edge) of the edges array.  This
 * code is parallel on OpenMP and XMT; it must be used with
 * separately-implemented SPMD parallelism for MPI. */
void generate_kronecker_range(
       const uint_fast32_t seed[5] /* All values in [0, 2^31 - 1), not all zero */,
       int logN /* In base 2 */,
       int64_t start_edge, int64_t end_edge,
       packed_edge* edges
#ifdef SSSP
       , float* weights
#endif
) {
  mrg_state state;
  int64_t edge_count = end_edge - start_edge;
  packed_edge* device_edges = NULL;
#ifdef SSSP
  float* device_weights = NULL;
#endif

  if (edge_count <= 0) return;

  int device_count = 0;
  CHECK_CUDA_GRAPHGEN(cudaGetDeviceCount(&device_count));
  if (device_count <= 0) {
    fprintf(stderr, "Rank %d: no CUDA devices available for graph generation\n", rank);
    abort();
  }
  CHECK_CUDA_GRAPHGEN(cudaSetDevice(rank % device_count));

  mrg_seed(&state, seed);

  uint64_t val0, val1; /* Values for scrambling */
  {
    mrg_state new_state = state;
    mrg_skip(&new_state, 50, 7, 0);
    val0 = mrg_get_uint_orig(&new_state);
    val0 *= UINT64_C(0xFFFFFFFF);
    val0 += mrg_get_uint_orig(&new_state);
    val1 = mrg_get_uint_orig(&new_state);
    val1 *= UINT64_C(0xFFFFFFFF);
    val1 += mrg_get_uint_orig(&new_state);
  }

  CHECK_CUDA_GRAPHGEN(cudaMalloc((void**)&device_edges, edge_count * sizeof(packed_edge)));
#ifdef SSSP
  CHECK_CUDA_GRAPHGEN(cudaMalloc((void**)&device_weights, edge_count * sizeof(float)));
#endif

  int threads_per_block = 256;
  int64_t blocks_needed = (edge_count + threads_per_block - 1) / threads_per_block;
  int blocks = (blocks_needed > 65535) ? 65535 : (int)blocks_needed;

  generate_kronecker_kernel<<<blocks, threads_per_block>>>(state, logN, start_edge,
      edge_count, device_edges, val0, val1
#ifdef SSSP
      , device_weights
#endif
      );
  CHECK_CUDA_GRAPHGEN(cudaGetLastError());
  CHECK_CUDA_GRAPHGEN(cudaDeviceSynchronize());
  CHECK_CUDA_GRAPHGEN(cudaMemcpy(edges, device_edges, edge_count * sizeof(packed_edge), cudaMemcpyDeviceToHost));
#ifdef SSSP
  CHECK_CUDA_GRAPHGEN(cudaMemcpy(weights, device_weights, edge_count * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA_GRAPHGEN(cudaFree(device_weights));
#endif
  CHECK_CUDA_GRAPHGEN(cudaFree(device_edges));
}
