// src/ds4/ds4_gguf.cu - a GGUF's BF16 matrices and MXFP4 experts on the device (see ds4_gguf.cuh).
#include "ds4_gguf.cuh"
#include "ds4_pdl.cuh"
#include "maya/kernels/lane_xor.hpp"   // warp sums in registers on RDNA

#include "ds4_iq.cuh"
#include "ds4_numerics.cuh"
#include "ds4_par_exp.h"   // (DS4_LANE_PARITY: the CPU lane's MXFP4 rows reproduce this SwiGLU bit for bit)

#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>
#include <thread>
#include <string>
#include <chrono>

namespace maya::ds4::gguf {
namespace {

std::atomic<int> g_errors{0};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ds4 gguf %s: %s\n", what, cudaGetErrorString(e));
        g_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
void fail(const char* what) {
    std::fprintf(stderr, "ds4 gguf %s\n", what);
    g_errors.fetch_add(1, std::memory_order_relaxed);
}

constexpr int kWarps = 8, kThreads = kWarps * 32;
constexpr int kMaxEnt = 16;   // a group's entries in one pass (a window's tokens at most)

__device__ __forceinline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    return v;
#else   // (the shuffle's xor order 16, 8, 4, 2, 1; maya_lane_xor: in registers on RDNA, the same bits)
    v += maya_lane_xor<16>(v);
    v += maya_lane_xor<8>(v);
    v += maya_lane_xor<4>(v);
    v += maya_lane_xor<2>(v);
    v += maya_lane_xor<1>(v);
    return v;
#endif
}

// ---------------------------------------------------------------- BF16 matrices
struct BfJob {
    const void* w;
    size_t ld;          // values a row (BF16), bytes a row (MXFP4)
    const float* x;
    size_t xcs;
    float* y;
    size_t ycs;
    const float* bias;
    float alpha;
    int k, n, ncol;
    const int8_t* xq;   // (Q8_0: the activations rounded to int8, q8_quant's)
    const float* xd;
};
struct BfJobs {
    BfJob j[x3::kMaxMvJobs];
};

// grid (max rows / 8, jobs): a warp a row, each of its activations' dot in F32 - a lane 8 BF16 weights (16 bytes) and
// 8 activations a step (VEC), or one of each (rows or activations not 16-byte aligned)
template <int NC, bool VEC>
__global__ void __launch_bounds__(kThreads) bf16_mv_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint16_t* w = (const uint16_t*) b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    if (VEC) {
        for (int i = lane * 8; i < b.k; i += 256) {
            const uint4 q = *(const uint4*) (w + i);
            const float wf[8] = {__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                                 __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u),
                                 __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
                                 __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u)};
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float4* xp = (const float4*) (b.x + c * b.xcs + i);
                    const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    float a = acc[c];
                    a = fmaf(wf[0], x0.x, a);
                    a = fmaf(wf[1], x0.y, a);
                    a = fmaf(wf[2], x0.z, a);
                    a = fmaf(wf[3], x0.w, a);
                    a = fmaf(wf[4], x1.x, a);
                    a = fmaf(wf[5], x1.y, a);
                    a = fmaf(wf[6], x1.z, a);
                    a = fmaf(wf[7], x1.w, a);
                    acc[c] = a;
                }
        }
    } else {
        for (int i = lane; i < b.k; i += 32) {
            const float wf = __uint_as_float((uint32_t) w[i] << 16);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) acc[c] = fmaf(wf, b.x[c * b.xcs + i], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// #6: BF16 GEMV R=2 rows/warp + uint4 vectorized loads (reuses x0/x1 across 2 rows, bit-exact)
template <int NC, bool VEC>
__global__ void __launch_bounds__(kThreads) bf16_mv_rows_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 2;
    if (row0 >= b.n) return;
    const bool has1 = row0 + 1 < b.n;
    const uint16_t* w0 = (const uint16_t*) b.w + (size_t) row0 * b.ld;
    const uint16_t* w1 = has1 ? w0 + b.ld : w0;
    float acc0[NC], acc1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc0[c] = acc1[c] = 0.0f;
    if (VEC) {
        for (int i = lane * 8; i < b.k; i += 256) {
            const uint4 q0 = *(const uint4*) (w0 + i);
            const float wf0[8] = {__uint_as_float(q0.x << 16), __uint_as_float(q0.x & 0xffff0000u),
                                  __uint_as_float(q0.y << 16), __uint_as_float(q0.y & 0xffff0000u),
                                  __uint_as_float(q0.z << 16), __uint_as_float(q0.z & 0xffff0000u),
                                  __uint_as_float(q0.w << 16), __uint_as_float(q0.w & 0xffff0000u)};
            float wf1[8];
            if (has1) {
                const uint4 q1 = *(const uint4*) (w1 + i);
                wf1[0] = __uint_as_float(q1.x << 16); wf1[1] = __uint_as_float(q1.x & 0xffff0000u);
                wf1[2] = __uint_as_float(q1.y << 16); wf1[3] = __uint_as_float(q1.y & 0xffff0000u);
                wf1[4] = __uint_as_float(q1.z << 16); wf1[5] = __uint_as_float(q1.z & 0xffff0000u);
                wf1[6] = __uint_as_float(q1.w << 16); wf1[7] = __uint_as_float(q1.w & 0xffff0000u);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float4* xp = (const float4*) (b.x + c * b.xcs + i);
                    const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    float a0 = acc0[c];
                    a0 = fmaf(wf0[0], x0.x, a0); a0 = fmaf(wf0[1], x0.y, a0);
                    a0 = fmaf(wf0[2], x0.z, a0); a0 = fmaf(wf0[3], x0.w, a0);
                    a0 = fmaf(wf0[4], x1.x, a0); a0 = fmaf(wf0[5], x1.y, a0);
                    a0 = fmaf(wf0[6], x1.z, a0); a0 = fmaf(wf0[7], x1.w, a0);
                    acc0[c] = a0;
                    if (has1) {
                        float a1 = acc1[c];
                        a1 = fmaf(wf1[0], x0.x, a1); a1 = fmaf(wf1[1], x0.y, a1);
                        a1 = fmaf(wf1[2], x0.z, a1); a1 = fmaf(wf1[3], x0.w, a1);
                        a1 = fmaf(wf1[4], x1.x, a1); a1 = fmaf(wf1[5], x1.y, a1);
                        a1 = fmaf(wf1[6], x1.z, a1); a1 = fmaf(wf1[7], x1.w, a1);
                        acc1[c] = a1;
                    }
                }
        }
    } else {
        for (int i = lane; i < b.k; i += 32) {
            const float wf0 = __uint_as_float((uint32_t) w0[i] << 16);
            const float wf1 = has1 ? __uint_as_float((uint32_t) w1[i] << 16) : 0.0f;
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float xv = b.x[c * b.xcs + i];
                    acc0[c] = fmaf(wf0, xv, acc0[c]);
                    if (has1) acc1[c] = fmaf(wf1, xv, acc1[c]);
                }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v0 = warp_sum(acc0[c]);
            if (lane == 0) b.y[c * b.ycs + row0] = b.alpha * v0 + (b.bias != nullptr ? b.bias[row0] : 0.0f);
            if (has1) {
                const float v1 = warp_sum(acc1[c]);
                if (lane == 0) b.y[c * b.ycs + row0 + 1] = b.alpha * v1 + (b.bias != nullptr ? b.bias[row0 + 1] : 0.0f);
            }
        }
}

// #10: BF16 GEMV R=4 rows/warp + uint4 for large-vocab heads (e.g., markov_head 129,280 x 256)
template <int NC>
__global__ void __launch_bounds__(kThreads) bf16_mv_rows4_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 4;
    if (row0 >= b.n) return;
    const int nr = min(4, b.n - row0);
    const uint16_t* w[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) w[r] = (const uint16_t*) b.w + (size_t) (row0 + (r < nr ? r : 0)) * b.ld;
    float acc[4][NC];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    for (int i = lane * 8; i < b.k; i += 256) {
        float wf[4][8];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (r < nr) {
                const uint4 q = *(const uint4*) (w[r] + i);
                wf[r][0] = __uint_as_float(q.x << 16); wf[r][1] = __uint_as_float(q.x & 0xffff0000u);
                wf[r][2] = __uint_as_float(q.y << 16); wf[r][3] = __uint_as_float(q.y & 0xffff0000u);
                wf[r][4] = __uint_as_float(q.z << 16); wf[r][5] = __uint_as_float(q.z & 0xffff0000u);
                wf[r][6] = __uint_as_float(q.w << 16); wf[r][7] = __uint_as_float(q.w & 0xffff0000u);
            }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float4* xp = (const float4*) (b.x + c * b.xcs + i);
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (r < nr) {
                        float a = acc[r][c];
                        a = fmaf(wf[r][0], x0.x, a); a = fmaf(wf[r][1], x0.y, a);
                        a = fmaf(wf[r][2], x0.z, a); a = fmaf(wf[r][3], x0.w, a);
                        a = fmaf(wf[r][4], x1.x, a); a = fmaf(wf[r][5], x1.y, a);
                        a = fmaf(wf[r][6], x1.z, a); a = fmaf(wf[r][7], x1.w, a);
                        acc[r][c] = a;
                    }
            }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
        if (r < nr) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float v = warp_sum(acc[r][c]);
                    if (lane == 0)
                        b.y[c * b.ycs + row0 + r] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
                }
        }
}


__global__ void q8_rows_kernel(const uint8_t* __restrict__ w, size_t ld, int k, int n, uint16_t* __restrict__ dst,
                               bool bf16) {
    pdl_wait();
    pdl_trigger();
    const size_t total = (size_t) n * (size_t) k;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) k, c = i - r * (size_t) k;
        const uint8_t* p = w + r * ld + (c / 32) * kQ8Bytes;
        const float v = __half2float(__ushort_as_half(*(const uint16_t*) p)) * (float) (int8_t) p[2 + c % 32];
        dst[i] = bf16 ? maya::ds4::bf16_rn(v) : __half_as_ushort(__float2half_rn(v));
    }
}

__global__ void bf16_rows_kernel(const uint16_t* __restrict__ w, size_t ld, int k, int n, uint16_t* __restrict__ dst,
                                 bool bf16) {
    pdl_wait();
    pdl_trigger();
    const size_t total = (size_t) n * (size_t) k;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) k, c = i - r * (size_t) k;
        const uint16_t b = w[r * ld + c];
        dst[i] = bf16 ? b : __half_as_ushort(__float2half_rn(__uint_as_float((uint32_t) b << 16)));
    }
}

// ---------------------------------------------------------------- MXFP4 experts
__device__ __forceinline__ float e8m0_half(uint32_t e) {   // 2^(e - 128), ggml's GGML_E8M0_TO_FP32_HALF
    return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}
__device__ __forceinline__ void lut_init(float* lut) {
    if (threadIdx.x < 16) {
        const float v[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
        lut[threadIdx.x] = threadIdx.x < 8 ? v[threadIdx.x] : -v[threadIdx.x - 8];
    }
}
// block p's 32 values, exactly (a code times a power of two)
__device__ __forceinline__ void mx_block(const uint8_t* __restrict__ p, const float* lut, float* w) {
    const float d = e8m0_half(p[0]);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t q = p[1 + j];
        w[j] = lut[q & 15u] * d;
        w[j + 16] = lut[q >> 4] * d;
    }
}
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}
__device__ __forceinline__ float combine(const float* plan_w, const float* p, int k, const float* cpu_part, float sh) {
    float m = 0.0f;
    for (int i = 0; i < k; ++i) m = __fmaf_rn(plan_w[i], p[i], m);
    if (cpu_part != nullptr) m = __fadd_rn(m, *cpu_part);
    return __fadd_rn(m, sh);
}

// a Q8_0 block's 32 values, exactly (an FP16 scale times an int8; the block is only 2-byte aligned)
__device__ __forceinline__ void q8_block(const uint8_t* __restrict__ p, float* w) {
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) p));
    const uint16_t* q = (const uint16_t*) (p + 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint16_t v = q[j];
        w[2 * j] = d * (float) (int8_t) (v & 0xff);
        w[2 * j + 1] = d * (float) (int8_t) (v >> 8);
    }
}

// ---- int8 activations (llama.cpp's MMVQ: its q8_1 blocks' rounding)
// rows of k F32 values (row r at x + r ldx; k % 32 == 0) -> q[r][k] int8 and d[r][k / 32] = max|x| / 127 per 32
// (a warp a 32-block: row r's block b)
__device__ __forceinline__ void q8_quant_block(const float* __restrict__ x, size_t ldx, int k, int8_t* __restrict__ q,
                                               float* __restrict__ d, int r, int b, int lane) {
    if (b * 32 >= k) return;
    const float v = x[(size_t) r * ldx + (size_t) b * 32 + lane];
    float am = fabsf(v);
    am = fmaxf(am, maya_lane_xor<16>(am));
    am = fmaxf(am, maya_lane_xor<8>(am));
    am = fmaxf(am, maya_lane_xor<4>(am));
    am = fmaxf(am, maya_lane_xor<2>(am));
    am = fmaxf(am, maya_lane_xor<1>(am));
    const float sc = am / 127.0f;
    q[(size_t) r * k + (size_t) b * 32 + lane] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) d[(size_t) r * (k / 32) + b] = sc;
}
__global__ void __launch_bounds__(kThreads) q8_quant_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                            int8_t* __restrict__ q, float* __restrict__ d) {
    pdl_wait();
    pdl_trigger();
    q8_quant_block(x, ldx, k, q, d, blockIdx.y, blockIdx.x * kWarps + (threadIdx.x >> 5), threadIdx.x & 31);
}
void q8_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    const dim3 grid((unsigned) ((k / 32 + kWarps - 1) / kWarps), (unsigned) rows);
    pdl_launch(q8_quant_kernel, grid, kThreads, 0, s, x, ldx, k, q, d);
}
// (DS4_Q8_BATCH) a mv call's int8 inputs in one launch: job z's rows as q8_quant_kernel rounds them, bit for bit -
// the same warp a 32-block; a job's blocks past its k and rows past its rows end at once
struct Q8Job {
    const float* x;
    size_t ldx;
    int8_t* q;
    float* d;
    int k, rows;
};
struct Q8Jobs {
    Q8Job j[x3::kMaxMvJobs];
};
__global__ void __launch_bounds__(kThreads) q8_quant_jobs_kernel(const Q8Jobs J) {
    pdl_wait();
    pdl_trigger();
    const Q8Job& a = J.j[blockIdx.z];
    if ((int) blockIdx.y >= a.rows) return;
    q8_quant_block(a.x, a.ldx, a.k, a.q, a.d, blockIdx.y, blockIdx.x * kWarps + (threadIdx.x >> 5), threadIdx.x & 31);
}
void q8_quant_jobs(const Q8Jobs& J, int n, cudaStream_t s) {
    int bx = 1, by = 1;
    for (int i = 0; i < n; ++i) {
        bx = std::max(bx, (J.j[i].k / 32 + kWarps - 1) / kWarps);
        by = std::max(by, J.j[i].rows);
    }
    pdl_launch(q8_quant_jobs_kernel, dim3((unsigned) bx, (unsigned) by, (unsigned) n), kThreads, 0, s, J);
}
// a mv call's int8 inputs: each job's rows rounded into its own scratch, in one launch before the GEMVs (batch) or a
// launch at each job; share: a job whose input an earlier one's is (the same x, stride, rows and k - wq_a, wkv and the
// compressor's two on one x, the shared expert's w1 and w3) reads that job's rows instead of rounding them again
struct Q8Round {
    Q8Jobs J;
    int n = 0;   // (<= kMaxMvJobs: a job adds one at most)
    bool batch = true, share = true;
    // (rq, rd): where the job reads its rows - (q, d), or the earlier job's
    void add(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, const int8_t*& rq, const float*& rd,
             cudaStream_t s) {
        for (int i = 0; share && i < n; ++i) {
            const Q8Job& a = J.j[i];
            if (a.x == x && a.ldx == ldx && a.rows == rows && a.k == k) {
                rq = a.q;
                rd = a.d;
                return;
            }
        }
        J.j[n++] = {x, ldx, q, d, k, rows};
        rq = q;
        rd = d;
        if (!batch) q8_quant(x, ldx, rows, k, q, d, s);
    }
    void flush(cudaStream_t s) const {
        if (batch && n > 0) q8_quant_jobs(J, n, s);
    }
};

// ---- the low-bit experts' activations as the CPU lane rounds them (ggml's Q8_K, quantize_row_q8_K_ref, ggml-cpu's
// on x86): per 256 values max = the signed value of the largest magnitude (the first one), iscale = -127 / max, q =
// min(127, nearest_int(iscale x)) - the product rounded to F32 before the magic-number rounding, as the source does
// (src/kernels/cuda/quantize_act.cu's note) - and d = 1 / iscale, written to each of the 256's eight 32-blocks of d:
// the kernels' sums then take the CPU lane's int8 values and scale, so an expert gives the same sums on either lane
// (up to their order, as MXFP4's do) wherever the placement, the expert cache or the PCIe lane puts it: Maya-S's
// tokens no longer depend on the placement (Strix Halo, --vram-experts 1.0 vs 0.85: 96 of 96 tokens the same, 50 with
// the per-32 rounding), the KL against the FP8 reference the same (0.162 against 0.171, two sequences), the kernels
// as fast (6 IQ2_XXS / IQ3_XXS experts 275 against 280 us).  DS4_IQ_Q8K=0: the per-32 rounding (q8_1's), as before
__device__ __forceinline__ int q8k_nearest(float fval) {   // ggml's nearest_int
    const float val = __fadd_rn(fval, 12582912.0f);
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}
__global__ void __launch_bounds__(256) q8k_quant_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                        int8_t* __restrict__ q, float* __restrict__ d) {
    pdl_wait();
    pdl_trigger();
    __shared__ float s_am[8];
    __shared__ int s_at[8];
    const int r = blockIdx.y, j = (int) threadIdx.x, lane = j & 31, w = j >> 5;
    const size_t at = (size_t) blockIdx.x * 256 + (size_t) j;
    const float v = x[(size_t) r * ldx + at];
    float am = fabsf(v);
    int ix = j;   // (the first index of the largest magnitude: ties keep the lower one)
    auto max_step = [&]<int M>() {
        const float oa = maya_lane_xor<M>(am);
        const int oi = __float_as_int(maya_lane_xor<M>(__int_as_float(ix)));
        if (oa > am || (oa == am && oi < ix)) am = oa, ix = oi;
    };
    max_step.template operator()<16>();
    max_step.template operator()<8>();
    max_step.template operator()<4>();
    max_step.template operator()<2>();
    max_step.template operator()<1>();
    if (lane == 0) s_am[w] = am, s_at[w] = ix;
    __syncthreads();
    if (j == 0) {
        for (int i = 1; i < 8; ++i)
            if (s_am[i] > s_am[0] || (s_am[i] == s_am[0] && s_at[i] < s_at[0])) s_am[0] = s_am[i], s_at[0] = s_at[i];
    }
    __syncthreads();
    const float amax = s_am[0];
    int8_t qv = 0;
    float dv = 0.0f;
    if (amax > 0.0f) {
        const float mx = x[(size_t) r * ldx + (size_t) blockIdx.x * 256 + (size_t) s_at[0]];
        const float iscale = __fdiv_rn(-127.0f, mx);
        qv = (int8_t) min(127, q8k_nearest(__fmul_rn(iscale, v)));
        dv = __fdiv_rn(1.0f, iscale);
    }
    q[(size_t) r * k + at] = qv;
    if (lane == 0) d[(size_t) r * (k / 32) + at / 32] = dv;
}
void q8k_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    pdl_launch(q8k_quant_kernel, dim3((unsigned) (k / 256), (unsigned) rows), 256, 0, s, x, ldx, k, q, d);
}
// the low-bit experts' activations: Q8_K's rounding (the CPU lane's; DS4_IQ_Q8K=0: q8_1's, per 32)
bool iq_q8k() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_IQ_Q8K");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// DS4_LANE_PARITY (MAYA_DS4_LANE_PARITY=1; off by default): see lane_parity in ds4_gguf.cuh
std::atomic<int> g_lane_par{-1};   // (tests: lane_parity_mode)
bool lane_parity_on() {
#if defined(MAYA_USE_HIP)
    return false;   // (an AMD build keeps its own sums: the parity rows are the CUDA kernels', not run on AMD yet)
#else
    static const bool env = [] {
        const char* v = std::getenv("MAYA_DS4_LANE_PARITY");
        if (v == nullptr) v = std::getenv("DS4_LANE_PARITY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const int m = g_lane_par.load(std::memory_order_relaxed);
    return (m >= 0 ? m != 0 : env) && iq_q8k();
#endif
}
void iq_act_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    if (iq_q8k() && k % 256 == 0) q8k_quant(x, ldx, rows, k, q, d, s);
    else q8_quant(x, ldx, rows, k, q, d, s);
}

// 8 E2M1 codes (a word of 4 code bytes) -> their values as int8: .x the low nibbles' (values 0..3 of the word's bytes),
// .y the high nibbles' - llama.cpp's get_int_from_table_16 (MIT), the table kvalues_mxfp4
__device__ __forceinline__ int2 e2m1_x8(uint32_t q4) {
    const uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t idx = (q4 >> (16 * i)) & 0x7777u;
        const uint32_t lo = __byte_perm(t0, t1, idx), hi = __byte_perm(t2, t3, idx);
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
// an MXFP4 block's codes (4 words) against 32 int8 activations (xa: values 0..15, xb: 16..31)
__device__ __forceinline__ int mx_dot(const uint4& q, const int4& xa, const int4& xb) {
    int sum = 0;
    int2 v = e2m1_x8(q.x);
    sum = __dp4a(v.x, xa.x, sum);
    sum = __dp4a(v.y, xb.x, sum);
    v = e2m1_x8(q.y);
    sum = __dp4a(v.x, xa.y, sum);
    sum = __dp4a(v.y, xb.y, sum);
    v = e2m1_x8(q.z);
    sum = __dp4a(v.x, xa.z, sum);
    sum = __dp4a(v.y, xb.z, sum);
    v = e2m1_x8(q.w);
    sum = __dp4a(v.x, xa.w, sum);
    sum = __dp4a(v.y, xb.w, sum);
    return sum;
}
// the warp copies the blocks [b0, b0 + nbk) of a row (BB bytes each; the row 4-byte aligned, nbk BB % 4 == 0) into its
// stage in 4-byte words; every lane calls it
template <int BB>
__device__ __forceinline__ void stage_chunk(const uint8_t* row, int b0, int nbk, uint32_t* st) {
    const uint32_t* src = (const uint32_t*) (row + (size_t) b0 * BB);
    __syncwarp();   // (the lanes are done with the chunk before)
    for (int i = threadIdx.x & 31; i < nbk * BB / 4; i += 32) st[i] = src[i];
    __syncwarp();
}
// a row's next chunk of 32 blocks (BB bytes each) in the lanes' registers, then into the warp's stage
template <int BB>
struct Fetch {
    static constexpr int W = (32 * BB / 4 + 31) / 32;   // words a lane
    uint32_t r[W];
    int n = 0;
    __device__ __forceinline__ void load(const uint8_t* row, int b0, int nbk) {
        const uint32_t* src = (const uint32_t*) (row + (size_t) b0 * BB);
        n = nbk * BB / 4;
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            r[j] = i < n ? src[i] : 0u;
        }
    }
    __device__ __forceinline__ void store(uint32_t* st) const {
        __syncwarp();   // (the lanes are done with the chunk before)
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            if (i < n) st[i] = r[j];
        }
        __syncwarp();
    }
};

__device__ __forceinline__ uint32_t mx_words_s(const uint32_t* st, int i, uint4& q) {
    const int o = 17 * i, o1 = o + 1, w1 = o1 >> 2, sh1 = (o1 & 3) * 8;
    const uint32_t scale = (st[o >> 2] >> ((o & 3) * 8)) & 0xffu;
    const uint32_t b0 = st[w1], b1 = st[w1 + 1], b2 = st[w1 + 2], b3 = st[w1 + 3];
    if (sh1 == 0) { q = make_uint4(b0, b1, b2, b3); }
    else {
        const uint32_t b4 = st[w1 + 4];
        q.x = __funnelshift_r(b0, b1, sh1); q.y = __funnelshift_r(b1, b2, sh1);
        q.z = __funnelshift_r(b2, b3, sh1); q.w = __funnelshift_r(b3, b4, sh1);
    }
    return scale;
}
__device__ __forceinline__ uint32_t mx_words_a(const uint8_t* __restrict__ p, uint4& q) {
    const uint32_t scale = p[0];
    const uint8_t* p1 = p + 1;
    const uint32_t sh1 = 8u * (uint32_t) ((uintptr_t) p1 & 3u);
    const uint32_t* a = (const uint32_t*) ((uintptr_t) p1 & ~(uintptr_t) 3);
    const uint32_t b0 = a[0], b1 = a[1], b2 = a[2], b3 = a[3];
    if (sh1 == 0) { q = make_uint4(b0, b1, b2, b3); }
    else {
        const uint32_t b4 = a[4];
        q.x = __funnelshift_r(b0, b1, sh1); q.y = __funnelshift_r(b1, b2, sh1);
        q.z = __funnelshift_r(b2, b3, sh1); q.w = __funnelshift_r(b3, b4, sh1);
    }
    return scale;
}
__device__ __forceinline__ float q8_words_a(const uint8_t* __restrict__ p, int* v) {
    const uint32_t* a = (const uint32_t*) ((uintptr_t) p & ~(uintptr_t) 3);
    const uint32_t a0 = a[0];
    if (((uintptr_t) p & 2u) != 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = (int) a[1 + j];
        return __half2float(__ushort_as_half((uint16_t) (a0 >> 16)));
    } else {
        uint32_t prev = a0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t next = a[1 + j];
            v[j] = (int) __funnelshift_r(prev, next, 16);
            prev = next;
        }
        return __half2float(__ushort_as_half((uint16_t) (a0 & 0xffffu)));
    }
}
__device__ __forceinline__ uint32_t mx_words_g(const uint8_t* __restrict__ p, uint4& q) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        w[j] = (uint32_t) p[1 + 4 * j] | (uint32_t) p[2 + 4 * j] << 8 | (uint32_t) p[3 + 4 * j] << 16 |
               (uint32_t) p[4 + 4 * j] << 24;
    q = make_uint4(w[0], w[1], w[2], w[3]);
    return p[0];
}
__device__ __forceinline__ float q8_words_s(const uint32_t* st, int i, int* v) {
    const int o = 34 * i, w = o >> 2;
    const uint32_t a0 = st[w];
    if ((o & 2) != 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = (int) st[w + 1 + j];
        return __half2float(__ushort_as_half((uint16_t) (a0 >> 16)));
    } else {
        uint32_t prev = a0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t next = st[w + 1 + j];
            v[j] = (int) __funnelshift_r(prev, next, 16);
            prev = next;
        }
        return __half2float(__ushort_as_half((uint16_t) (a0 & 0xffffu)));
    }
}
__device__ __forceinline__ float q8_words_g(const uint8_t* __restrict__ p, int* v) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = (int) ((uint32_t) p[2 + 4 * j] | (uint32_t) p[3 + 4 * j] << 8 | (uint32_t) p[4 + 4 * j] << 16 |
                      (uint32_t) p[5 + 4 * j] << 24);
    return __half2float(__ushort_as_half((uint16_t) (p[0] | p[1] << 8)));
}

// grid (max rows / 8, jobs): a Q8_0 matrix's rows against the jobs' int8 activations (q8_quant's: activation c of job
// j at xq + c k, its scales at xd + c k / 32) - a warp a row, a lane a block a step, the blocks staged (ST) or read
template <int NC, bool ST>
__global__ void __launch_bounds__(kThreads) q8_mv_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    const int nb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        int v[8];
        const float dw = ST ? q8_words_a(w + (size_t) kb * kQ8Bytes, v) : q8_words_g(w + (size_t) kb * kQ8Bytes, v);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                int sum = __dp4a(v[0], xa.x, 0);
                sum = __dp4a(v[1], xa.y, sum);
                sum = __dp4a(v[2], xa.z, sum);
                sum = __dp4a(v[3], xa.w, sum);
                sum = __dp4a(v[4], xb.x, sum);
                sum = __dp4a(v[5], xb.y, sum);
                sum = __dp4a(v[6], xb.z, sum);
                sum = __dp4a(v[7], xb.w, sum);
                acc[c] = fmaf(dw * b.xd[(size_t) c * nb + kb], (float) sum, acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

template <int NC, bool ST>
__global__ void __launch_bounds__(kThreads) q8_mv_rows_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 2;
    if (row0 >= b.n) return;
    const bool has1 = row0 + 1 < b.n;
    const uint8_t* w0 = (const uint8_t*) b.w + (size_t) row0 * b.ld;
    const uint8_t* w1 = has1 ? w0 + b.ld : w0;
    const int nb = b.k / 32;
    float acc0[NC], acc1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc0[c] = acc1[c] = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        int v0[8], v1[8];
        const float dw0 = ST ? q8_words_a(w0 + (size_t) kb * kQ8Bytes, v0) : q8_words_g(w0 + (size_t) kb * kQ8Bytes, v0);
        const float dw1 = has1 ? (ST ? q8_words_a(w1 + (size_t) kb * kQ8Bytes, v1) : q8_words_g(w1 + (size_t) kb * kQ8Bytes, v1)) : 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float xd = b.xd[(size_t) c * nb + kb];
                int s0 = __dp4a(v0[0], xa.x, 0);
                s0 = __dp4a(v0[1], xa.y, s0); s0 = __dp4a(v0[2], xa.z, s0); s0 = __dp4a(v0[3], xa.w, s0);
                s0 = __dp4a(v0[4], xb.x, s0); s0 = __dp4a(v0[5], xb.y, s0); s0 = __dp4a(v0[6], xb.z, s0); s0 = __dp4a(v0[7], xb.w, s0);
                acc0[c] = fmaf(dw0 * xd, (float) s0, acc0[c]);
                if (has1) {
                    int s1 = __dp4a(v1[0], xa.x, 0);
                    s1 = __dp4a(v1[1], xa.y, s1); s1 = __dp4a(v1[2], xa.z, s1); s1 = __dp4a(v1[3], xa.w, s1);
                    s1 = __dp4a(v1[4], xb.x, s1); s1 = __dp4a(v1[5], xb.y, s1); s1 = __dp4a(v1[6], xb.z, s1); s1 = __dp4a(v1[7], xb.w, s1);
                    acc1[c] = fmaf(dw1 * xd, (float) s1, acc1[c]);
                }
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float u0 = warp_sum(acc0[c]);
            if (lane == 0) b.y[c * b.ycs + row0] = b.alpha * u0 + (b.bias != nullptr ? b.bias[row0] : 0.0f);
            if (has1) {
                const float u1 = warp_sum(acc1[c]);
                if (lane == 0) b.y[c * b.ycs + row0 + 1] = b.alpha * u1 + (b.bias != nullptr ? b.bias[row0 + 1] : 0.0f);
            }
        }
}
// #10: Q8_0 GEMV R=4 rows/warp, zero-LDS, 4x activation reuse (targets lm_head 129,280 x 5,120 on GPU4)
template <int NC, bool ST>
__global__ void __launch_bounds__(kThreads) q8_mv_rows4_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 4;
    if (row0 >= b.n) return;
    const int nr = min(4, b.n - row0);
    const uint8_t* w[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) w[r] = (const uint8_t*) b.w + (size_t) (row0 + (r < nr ? r : 0)) * b.ld;
    const int nb = b.k / 32;
    float acc[4][NC];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        int v[4][8];
        float dw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < nr)
                dw[r] = ST ? q8_words_a(w[r] + (size_t) kb * kQ8Bytes, v[r]) : q8_words_g(w[r] + (size_t) kb * kQ8Bytes, v[r]);
            else dw[r] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float xd = b.xd[(size_t) c * nb + kb];
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (r < nr) {
                        int s = __dp4a(v[r][0], xa.x, 0);
                        s = __dp4a(v[r][1], xa.y, s); s = __dp4a(v[r][2], xa.z, s); s = __dp4a(v[r][3], xa.w, s);
                        s = __dp4a(v[r][4], xb.x, s); s = __dp4a(v[r][5], xb.y, s); s = __dp4a(v[r][6], xb.z, s);
                        s = __dp4a(v[r][7], xb.w, s);
                        acc[r][c] = fmaf(dw[r] * xd, (float) s, acc[r][c]);
                    }
            }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
        if (r < nr) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float u = warp_sum(acc[r][c]);
                    if (lane == 0)
                        b.y[c * b.ycs + row0 + r] = b.alpha * u + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
                }
        }
}

// (DS4_HEAD_SHARD) the fused Q8_0 GEMV + blockwise top-k epilogue: q8_mv_rows4_kernel's sums (four rows a warp, the
// same q8_words_a / dp4a / fmaf and warp_sum order - the same bits), then the block keeps its kk largest (value, row)
// pairs in shared memory instead of writing kTopkTile logits.  no logits buffer is written.
__device__ __forceinline__ void topk_arg(float v, int id, float& bv, int& bi) {
    if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
    }
}
template <bool ST>
__global__ void __launch_bounds__(kThreads) q8_mv_topk_kernel(const BfJob b, const int8_t* __restrict__ xq,
                                                              const float* __restrict__ xd, float* __restrict__ out_val,
                                                              int* __restrict__ out_idx, int v0, int kk) {
    pdl_wait();
    pdl_trigger();
    const int tile = blockIdx.x, base = tile * kTopkTile, nrow = min(kTopkTile, b.n - base);
    __shared__ float sv[kTopkTile];
    __shared__ int si[kTopkTile];
    __shared__ float wv[kWarps];
    __shared__ int wi[kWarps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb = b.k / 32;
    const uint8_t* W = (const uint8_t*) b.w + (size_t) base * b.ld;
    const float NEG = __int_as_float(0xff800000);
    for (int r0 = warp * 4; r0 < nrow; r0 += kWarps * 4) {
        const int nr = min(4, nrow - r0);
        const uint8_t* w[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) w[r] = W + (size_t) (r0 + (r < nr ? r : 0)) * b.ld;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int kb = lane; kb < nb; kb += 32) {
            int v[4][8];
            float dw[4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
                dw[r] = r < nr ? (ST ? q8_words_a(w[r] + (size_t) kb * kQ8Bytes, v[r])
                                     : q8_words_g(w[r] + (size_t) kb * kQ8Bytes, v[r]))
                               : 0.0f;
            const int4* xp = (const int4*) (xq + (size_t) kb * 32);
            const int4 xa = xp[0], xb = xp[1];
            const float xs = xd[kb];
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (r < nr) {
                    int s = __dp4a(v[r][0], xa.x, 0);
                    s = __dp4a(v[r][1], xa.y, s);
                    s = __dp4a(v[r][2], xa.z, s);
                    s = __dp4a(v[r][3], xa.w, s);
                    s = __dp4a(v[r][4], xb.x, s);
                    s = __dp4a(v[r][5], xb.y, s);
                    s = __dp4a(v[r][6], xb.z, s);
                    s = __dp4a(v[r][7], xb.w, s);
                    acc[r] = fmaf(dw[r] * xs, (float) s, acc[r]);
                }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (r < nr) {
                const float u = warp_sum(acc[r]);
                if (lane == 0) {
                    sv[r0 + r] = u;
                    si[r0 + r] = v0 + base + r0 + r;
                }
            }
    }
    for (int i = tid; i < kTopkTile; i += blockDim.x)
        if (i >= nrow) {
            sv[i] = NEG;
            si[i] = 0x7fffffff;
        }
    __syncthreads();
    // kk rounds of the block's largest (ties: the lower row), the one taken set to -inf
    for (int r = 0; r < kk; ++r) {
        float bv = NEG;
        int bi = 0x7fffffff;
        for (int i = tid; i < nrow; i += blockDim.x) topk_arg(sv[i], si[i], bv, bi);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            topk_arg(ov, oi, bv, bi);
        }
        if (lane == 0) {
            wv[warp] = bv;
            wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            const int nw = (int) (blockDim.x >> 5);
            float fv = lane < nw ? wv[lane] : NEG;
            int fi = lane < nw ? wi[lane] : 0x7fffffff;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, fv, o);
                const int oi = __shfl_down_sync(0xffffffffu, fi, o);
                topk_arg(ov, oi, fv, fi);
            }
            if (lane == 0) {
                out_val[(size_t) tile * kTopkCand + r] = fv;
                out_idx[(size_t) tile * kTopkCand + r] = fi;
                for (int i = 0; i < nrow; ++i)
                    if (si[i] == fi) {
                        sv[i] = NEG;
                        break;
                    }
            }
        }
        __syncthreads();
    }
}

// DS4_Q8MV_TC=1 (default off): q8_mv on the tensor cores (sm_80+ mma m16n8k32 s8): a CTA 16 MT rows of a job, 8 warps.  A block's int32 sums are
// the mma's (exact, the dp4a chain's); the float part is q8_mv_kernel's: class L = kb mod 32 (q8_mv's lane) its blocks in
// order, fmaf(dw * xd, (float) sum, acc), then warp_sum's tree (pairs L, L^16 first, then ^8, ^4, ^2, ^1).  A warp
// takes 4 classes: bitrev5(4 w + i), the tree's leaves 4w..4w+3, so a warp's partial is the subtree (L, L^16, L^8,
// L^24) and the 8 warps' partials meet as ^4, ^2, ^1 - the same bits as q8_mv_kernel.  Rows nb % 8 == 0 (16-byte
// chunks), the row base 16-byte aligned.
// staged bytes a row: CH blocks + 16 (no bank conflicts on the A loads); CH 16: a chunk holds half the classes, a warp
// two of its four
template <int CH>
__host__ __device__ constexpr int tc_str() { return CH == 32 ? 1104 : 560; }
// (cp.async and mma.sync's int8 m16n8k32: sm_80+, CUDA; elsewhere the kernel is empty and never launched - q8_tc_dev)
__device__ __forceinline__ void tc_cp16(void* s, const void* g) {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
#endif
}
__device__ __forceinline__ void tc_commit() {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void tc_wait() {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
// 4 bytes at a 2-byte aligned shared offset (ODD: the offset 4-byte aligned)
template <bool AL>
__device__ __forceinline__ uint32_t tc_ld32(const uint8_t* p) {
    if (AL) return *(const uint32_t*) p;
    const uint32_t lo = *(const uint32_t*) (p - 2), hi = *(const uint32_t*) (p + 2);
    return __byte_perm(lo, hi, 0x5432);
}
template <int NC, int MT, int STG, int CH>
__global__ void __launch_bounds__(256) q8_mv_tc_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) uint8_t tc_sm[];
    constexpr int R = 16 * MT, NT = NC > 8 ? 2 : 1;   // (NT: 8-column tiles, 9..16 columns two)
    const BfJob& b = J.j[blockIdx.y];
    const int row0 = blockIdx.x * R;
    if (row0 >= b.n) return;
    constexpr int kTcStr = tc_str<CH>();
    const int nb = b.k / 32, nch = (nb + CH - 1) / CH, nr = min(R, b.n - row0), ncol = b.ncol;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint8_t* W0 = (const uint8_t*) b.w + (size_t) row0 * b.ld;
    auto issue = [&](int ch) {
        if (ch < nch) {
            const int nbk = min(CH, nb - ch * CH), pieces = nbk * 34 / 16;
            uint8_t* dst = tc_sm + (ch % STG) * R * kTcStr;
            const uint8_t* src = W0 + (size_t) ch * (CH * 34);
            for (int i = tid; i < nr * pieces; i += 256) {
                const int r = i / pieces, p = i - r * pieces;
                tc_cp16(dst + r * kTcStr + p * 16, src + (size_t) r * b.ld + p * 16);
            }
        }
        tc_commit();
    };
#pragma unroll
    for (int s = 0; s < STG - 1; ++s) issue(s);
    int cls[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cls[i] = (int) (__brev((unsigned) (4 * warp + i)) >> 27);
    const bool al = (cls[0] & 1) != 0;   // (the classes of a warp share their parity)
    float acc[4][MT][NT][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][m][n][e] = 0.0f;
    const uint32_t* xq = (const uint32_t*) (b.xq + (size_t) g * b.k) + t;   // (tile n: + 8 n k bytes)
    // a class's place in chunk ch (-1: none) - CH 32 every class, CH 16 the half (c >> 4) == (ch & 1)
    auto where = [&](int ch, int c) {
        const int nbk = min(CH, nb - ch * CH);
        if (CH == 16 && (c >> 4) != (ch & 1)) return -1;
        const int j = c & (CH - 1);
        return j < nbk ? j : -1;
    };
    // the activations of a chunk's classes, a chunk ahead (registers)
    uint32_t B0[4][NT], B1[4][NT];
    float X0[4][NT], X1[4][NT];
    auto ldB = [&](int ch) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = ch < nch ? where(ch, cls[i]) : -1;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                B0[i][n] = B1[i][n] = 0u;
                X0[i][n] = X1[i][n] = 0.0f;
                if (j < 0) continue;
                const int kb = ch * CH + j, c0 = 8 * n;
                if (c0 + g < ncol) {
                    B0[i][n] = xq[(size_t) c0 * (b.k / 4) + kb * 8];
                    B1[i][n] = xq[(size_t) c0 * (b.k / 4) + kb * 8 + 4];
                }
                if (c0 + 2 * t < ncol) X0[i][n] = b.xd[(size_t) (c0 + 2 * t) * nb + kb];
                if (c0 + 2 * t + 1 < ncol) X1[i][n] = b.xd[(size_t) (c0 + 2 * t + 1) * nb + kb];
            }
        }
    };
    ldB(0);
    for (int ch = 0; ch < nch; ++ch) {
        issue(ch + STG - 1);
        uint32_t b0r[4][NT], b1r[4][NT];
        float x0r[4][NT], x1r[4][NT];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < NT; ++n) b0r[i][n] = B0[i][n], b1r[i][n] = B1[i][n], x0r[i][n] = X0[i][n], x1r[i][n] = X1[i][n];
        ldB(ch + 1);
        tc_wait<STG - 1>();
        __syncthreads();
        const uint8_t* st = tc_sm + (ch % STG) * R * kTcStr;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = where(ch, cls[i]);
            if (c < 0) continue;   // (warp-uniform)
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint8_t* ra = st + (m * 16 + g) * kTcStr + c * 34;
                const uint8_t* rb = ra + 8 * kTcStr;
                uint32_t a0, a1, a2, a3;
                if (al) {
                    a0 = tc_ld32<true>(ra + 2 + 4 * t); a1 = tc_ld32<true>(rb + 2 + 4 * t);
                    a2 = tc_ld32<true>(ra + 18 + 4 * t); a3 = tc_ld32<true>(rb + 18 + 4 * t);
                } else {
                    a0 = tc_ld32<false>(ra + 2 + 4 * t); a1 = tc_ld32<false>(rb + 2 + 4 * t);
                    a2 = tc_ld32<false>(ra + 18 + 4 * t); a3 = tc_ld32<false>(rb + 18 + 4 * t);
                }
                const float dw0 = __half2float(*(const __half*) ra), dw1 = __half2float(*(const __half*) rb);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    int d0, d1, d2, d3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%10,%10,%10,%10};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0r[i][n]), "r"(b1r[i][n]), "r"(0));
                    const float xs0 = x0r[i][n], xs1 = x1r[i][n];
                    acc[i][m][n][0] = fmaf(dw0 * xs0, (float) d0, acc[i][m][n][0]);
                    acc[i][m][n][1] = fmaf(dw0 * xs1, (float) d1, acc[i][m][n][1]);
                    acc[i][m][n][2] = fmaf(dw1 * xs0, (float) d2, acc[i][m][n][2]);
                    acc[i][m][n][3] = fmaf(dw1 * xs1, (float) d3, acc[i][m][n][3]);
                }
            }
        }
        __syncthreads();
    }
    tc_wait<0>();
    __syncthreads();
    constexpr int CW = 8 * NT;
    float* red = (float*) tc_sm;   // [warp][row][CW columns]
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = m * 16 + g + (e >= 2 ? 8 : 0), col = 8 * n + 2 * t + (e & 1);
                red[(warp * R + row) * CW + col] =
                    (acc[0][m][n][e] + acc[1][m][n][e]) + (acc[2][m][n][e] + acc[3][m][n][e]);
            }
    __syncthreads();
    for (int i = tid; i < R * CW; i += 256) {
        const int row = i / CW, col = i % CW;
        if (row >= nr || col >= ncol) continue;
        float p[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) p[w] = red[(w * R + row) * CW + col];
        const float v = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        b.y[col * b.ycs + row0 + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + row] : 0.0f);
    }
#elif defined(MAYA_USE_HIP) && (defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__))
    // #1: RDNA 4 (gfx12) wave32 int8 WMMA (16x16x16_iu8_w32_gfx12): bit-identical to q8_mv_kernel!
    typedef int q8_i2 __attribute__((ext_vector_type(2)));
    typedef int q8_i8 __attribute__((ext_vector_type(8)));
    extern __shared__ __align__(16) uint8_t tc_sm[];
    constexpr int R = 16 * MT, CW = NC <= 8 ? 8 : 16;
    const BfJob& b = J.j[blockIdx.y];
    const int row0 = blockIdx.x * R;
    if (row0 >= b.n) return;
    constexpr int kTcStr = tc_str<CH>();
    const int nb = b.k / 32, nch = (nb + CH - 1) / CH, nr = min(R, b.n - row0), ncol = b.ncol;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, m16 = lane & 15, hi = lane >> 4;
    const uint8_t* W0 = (const uint8_t*) b.w + (size_t) row0 * b.ld;
    int cls[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cls[i] = (int) (__brev((unsigned) (4 * warp + i)) >> 27);
    const bool al = (cls[0] & 1) != 0;   // (c * 34 + 2 is 4-byte aligned iff c is odd)
    float acc[4][MT][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[i][m][r] = 0.0f;
    auto where = [&](int ch, int c) {
        const int nbk = min(CH, nb - ch * CH);
        if (CH == 16 && (c >> 4) != (ch & 1)) return -1;
        const int j = c & (CH - 1);
        return j < nbk ? j : -1;
    };
    auto ld32_sm = [](const uint8_t* p, bool aligned) __attribute__((always_inline)) -> uint32_t {
        if (aligned) return *(const uint32_t*) p;
        const uint32_t lo = *(const uint32_t*) (p - 2), hiw = *(const uint32_t*) (p + 2);
        return __funnelshift_r(lo, hiw, 16);
    };
    for (int ch = 0; ch < nch; ++ch) {
        const int nbk = min(CH, nb - ch * CH), pieces = nbk * 34 / 16;
        const uint8_t* src = W0 + (size_t) ch * (CH * 34);
        for (int i = tid; i < nr * pieces; i += 256) {
            const int r = i / pieces, p = i - r * pieces;
            *(uint4*) (tc_sm + r * kTcStr + p * 16) = *(const uint4*) (src + (size_t) r * b.ld + p * 16);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = where(ch, cls[i]);
            if (c < 0) continue;
            const int kb = ch * CH + c;
            q8_i2 b0 = {0, 0}, b1 = {0, 0};
            float xs = 0.0f;
            if (m16 < ncol) {
                const uint32_t* xp = (const uint32_t*) (b.xq + (size_t) m16 * b.k + (size_t) kb * 32);
                b0 = {(int) xp[2 * hi], (int) xp[2 * hi + 1]};
                b1 = {(int) xp[4 + 2 * hi], (int) xp[4 + 2 * hi + 1]};
                xs = b.xd[(size_t) m16 * nb + kb];
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int ar = m * 16 + m16;
                const uint8_t* rp = tc_sm + (ar < nr ? ar : 0) * kTcStr + c * 34;
                const q8_i2 a0 = {(int) ld32_sm(rp + 2 + 8 * hi, al), (int) ld32_sm(rp + 6 + 8 * hi, al)};
                const q8_i2 a1 = {(int) ld32_sm(rp + 18 + 8 * hi, al), (int) ld32_sm(rp + 22 + 8 * hi, al)};
                q8_i8 d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d, false);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rr = m * 16 + 8 * hi + r;
                    const float dw = rr < nr ? __half2float(*(const __half*) (tc_sm + rr * kTcStr + c * 34)) : 0.0f;
                    acc[i][m][r] = fmaf(dw * xs, (float) d[r], acc[i][m][r]);
                }
            }
        }
        __syncthreads();
    }
    float* red = (float*) tc_sm;
    if (m16 < CW) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m * 16 + 8 * hi + r;
                red[(warp * R + row) * CW + m16] =
                    (acc[0][m][r] + acc[1][m][r]) + (acc[2][m][r] + acc[3][m][r]);
            }
    }
    __syncthreads();
    for (int i = tid; i < R * CW; i += 256) {
        const int row = i / CW, col = i % CW;
        if (row >= nr || col >= ncol) continue;
        float p[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) p[w] = red[(w * R + row) * CW + col];
        const float v = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        b.y[col * b.ycs + row0 + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + row] : 0.0f);
    }
#endif
}
template <int MT, int STG, int CH>
constexpr int q8_tc_smem() { return STG * 16 * MT * tc_str<CH>() > 8 * 16 * MT * 16 * 4 ? STG * 16 * MT * tc_str<CH>() : 8 * 16 * MT * 16 * 4; }

// grid (max rows / 8, jobs): bf16_mv_kernel for MXFP4 (Q8 false) or Q8_0 (Q8 true) matrices - a lane a 32-value block
// a step, dequantised once for the job's activations
template <int NC, bool VEC, bool Q8>
__global__ void __launch_bounds__(kThreads) mx_mv_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    __shared__ float lut[16];
    lut_init(lut);
    __syncthreads();
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < b.k / kMxBlock; kb += 32) {
        float wv[32];
        if (Q8) q8_block(w + (size_t) kb * kQ8Bytes, wv);
        else mx_block(w + (size_t) kb * kMxBytes, lut, wv);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float* x = b.x + c * b.xcs + kb * kMxBlock;
                float a = acc[c];
                if (VEC) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 xv = __ldg((const float4*) x + q);
                        a = fmaf(wv[4 * q], xv.x, a);
                        a = fmaf(wv[4 * q + 1], xv.y, a);
                        a = fmaf(wv[4 * q + 2], xv.z, a);
                        a = fmaf(wv[4 * q + 3], xv.w, a);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 32; ++j) a = fmaf(wv[j], x[j], a);
                }
                acc[c] = a;
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// a token's experts (grp_ptr null: group i = expert i of the plan, plan_ptr[i] its blob or 0 off the device, its one
// entry i, every entry's input x) or a window's groups (group g: one expert, blob grp_ptr[g], entries e = t * 8 + i at
// grp_ent[grp_start[g] ..), entry e's input x + (e >> 3) x_stride)
struct MxArgs {
    const unsigned long long* plan_ptr;
    const unsigned long long* grp_ptr;
    const int *grp_start, *grp_ent, *n_groups;
    const float* x;
    size_t x_stride;
    float* h;      // [entries][n_ff]
    float* part;   // [entries][n_embd]
    size_t tr[3];
    int n_embd, n_ff;
    float limit;
    const int8_t* xq;   // x rounded to int8 (a token's: row 0; a window's: row t), q8_quant's rows of n_embd
    const float* xd;
    const int8_t* hq;   // h rounded to int8, row e = the entry, rows of n_ff
    const float* hd;
    int pexp;           // (DS4_LANE_PARITY) the SwiGLU's exp in plain IEEE operations, as the CPU lane's rows
};

__device__ __forceinline__ bool mx_group(const MxArgs& a, int grp, const uint8_t*& blob, int& m0, int& m1) {
    if (a.grp_ptr == nullptr) {
        const unsigned long long p = a.plan_ptr[grp];
        if (p == 0ull) return false;
        blob = (const uint8_t*) p;
        m0 = grp;
        m1 = grp + 1;
        return true;
    }
    if (grp >= *a.n_groups) return false;
    blob = (const uint8_t*) a.grp_ptr[grp];
    m0 = a.grp_start[grp];
    m1 = a.grp_start[grp + 1];
    return true;
}

// grid (n_ff / 8, groups): a warp a row of the gate and of the up, for NE of the group's entries a pass (each weight
// block decoded once for them) against the entries' int8 x -> h = the clamped swiglu
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_gate_up_kernel(const MxArgs a) {
    pdl_wait();
    pdl_trigger();
    __shared__ int es[NE], xr[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;   // (uniform)
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t rb = mx_row_bytes(a.n_embd);
    const uint8_t* g = blob + a.tr[0] + (size_t) row * rb;
    const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;
    const int nb = a.n_embd / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
            es[threadIdx.x] = e;
            xr[threadIdx.x] = a.grp_ptr != nullptr ? e >> 3 : 0;
        }
        __syncthreads();
        if (row >= a.n_ff) continue;
        float ag[NE], au[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ag[i] = au[i] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            uint4 qg, qu;
            const uint32_t eg = ST ? mx_words_a(g + (size_t) b * kMxBytes, qg) : mx_words_g(g + (size_t) b * kMxBytes, qg);
            const uint32_t eu = ST ? mx_words_a(u + (size_t) b * kMxBytes, qu) : mx_words_g(u + (size_t) b * kMxBytes, qu);
            const float dg = e8m0_half(eg), du = e8m0_half(eu);
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* xp = (const int4*) (a.xq + (size_t) xr[i] * a.n_embd + (size_t) b * kMxBlock);
                    const int4 xa = xp[0], xb = xp[1];
                    const float dx = a.xd[(size_t) xr[i] * nb + b];
                    ag[i] = fmaf(dg * dx, (float) mx_dot(qg, xa, xb), ag[i]);
                    au[i] = fmaf(du * dx, (float) mx_dot(qu, xa, xb), au[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float gv = warp_sum(ag[i]), uv = warp_sum(au[i]);
                if (lane == 0)
                    a.h[(size_t) es[i] * a.n_ff + row] =
                        a.pexp ? maya::ds4::par::swiglu_portable(gv, uv, a.limit) : swiglu(gv, uv, a.limit);
            }
    }
}

// #3: MXFP4 gate/up R=2 rows/warp, zero-LDS (halves a.xq/a.xd activation loads across 29% of routed experts, bit-exact)
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_gate_up_rows_kernel(const MxArgs a) {
    pdl_wait();
    pdl_trigger();
    __shared__ int es[NE], xr[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 2;
    const size_t rb = mx_row_bytes(a.n_embd);
    const bool has1 = row0 + 1 < a.n_ff;
    const uint8_t* g0 = blob + a.tr[0] + (size_t) row0 * rb;
    const uint8_t* u0 = blob + a.tr[1] + (size_t) row0 * rb;
    const uint8_t* g1 = has1 ? g0 + rb : g0;
    const uint8_t* u1 = has1 ? u0 + rb : u0;
    const int nb = a.n_embd / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
            es[threadIdx.x] = e;
            xr[threadIdx.x] = a.grp_ptr != nullptr ? e >> 3 : 0;
        }
        __syncthreads();
        if (row0 >= a.n_ff) continue;
        float ag0[NE], au0[NE], ag1[NE], au1[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ag0[i] = au0[i] = ag1[i] = au1[i] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            uint4 qg0, qu0, qg1, qu1;
            const float dg0 = e8m0_half(ST ? mx_words_a(g0 + (size_t) b * kMxBytes, qg0) : mx_words_g(g0 + (size_t) b * kMxBytes, qg0));
            const float du0 = e8m0_half(ST ? mx_words_a(u0 + (size_t) b * kMxBytes, qu0) : mx_words_g(u0 + (size_t) b * kMxBytes, qu0));
            const float dg1 = has1 ? e8m0_half(ST ? mx_words_a(g1 + (size_t) b * kMxBytes, qg1) : mx_words_g(g1 + (size_t) b * kMxBytes, qg1)) : 0.0f;
            const float du1 = has1 ? e8m0_half(ST ? mx_words_a(u1 + (size_t) b * kMxBytes, qu1) : mx_words_g(u1 + (size_t) b * kMxBytes, qu1)) : 0.0f;
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* xp = (const int4*) (a.xq + (size_t) xr[i] * a.n_embd + (size_t) b * kMxBlock);
                    const int4 xa = xp[0], xb = xp[1];
                    const float dx = a.xd[(size_t) xr[i] * nb + b];
                    ag0[i] = fmaf(dg0 * dx, (float) mx_dot(qg0, xa, xb), ag0[i]);
                    au0[i] = fmaf(du0 * dx, (float) mx_dot(qu0, xa, xb), au0[i]);
                    if (has1) {
                        ag1[i] = fmaf(dg1 * dx, (float) mx_dot(qg1, xa, xb), ag1[i]);
                        au1[i] = fmaf(du1 * dx, (float) mx_dot(qu1, xa, xb), au1[i]);
                    }
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float gv0 = warp_sum(ag0[i]), uv0 = warp_sum(au0[i]);
                if (lane == 0)
                    a.h[(size_t) es[i] * a.n_ff + row0] =
                        a.pexp ? maya::ds4::par::swiglu_portable(gv0, uv0, a.limit) : swiglu(gv0, uv0, a.limit);
                if (has1) {
                    const float gv1 = warp_sum(ag1[i]), uv1 = warp_sum(au1[i]);
                    if (lane == 0)
                        a.h[(size_t) es[i] * a.n_ff + row0 + 1] =
                            a.pexp ? maya::ds4::par::swiglu_portable(gv1, uv1, a.limit) : swiglu(gv1, uv1, a.limit);
                }
            }
    }
}

// grid (n_embd / 8, groups): a warp a row of the down for NE entries a pass, against their int8 h -> part
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_down_kernel(const MxArgs a) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kMxBytes / 4];
    __shared__ int es[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint8_t* d = blob + a.tr[2] + (size_t) row * mx_row_bytes(a.n_ff);
    const int nb = a.n_ff / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
        __syncthreads();
        if (row >= a.n_embd) continue;
        float ad[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ad[i] = 0.0f;
        Fetch<kMxBytes> FD;
        if (ST) FD.load(d, 0, min(32, nb));
        for (int b0 = 0; b0 < nb; b0 += 32) {
            const int nbk = min(32, nb - b0), b = b0 + lane;
            if (ST) {
                FD.store(stage[wp]);
                if (b0 + 32 < nb) FD.load(d, b0 + 32, min(32, nb - b0 - 32));
            }
            if (lane >= nbk) continue;
            uint4 q;
            const float dd = e8m0_half(ST ? mx_words_s(stage[wp], lane, q) : mx_words_g(d + (size_t) b * kMxBytes, q));
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) b * kMxBlock);
                    const int4 ha = hp[0], hb = hp[1];
                    ad[i] = fmaf(dd * a.hd[(size_t) es[i] * nb + b], (float) mx_dot(q, ha, hb), ad[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v = warp_sum(ad[i]);
                if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
            }
    }
}

template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_down_rows_kernel(const MxArgs a) {
    pdl_wait();
    pdl_trigger();
    __shared__ int es[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 2;
    const size_t rb = mx_row_bytes(a.n_ff);
    const uint8_t* d0 = blob + a.tr[2] + (size_t) row0 * rb;
    const bool has1 = row0 + 1 < a.n_embd;
    const uint8_t* d1 = has1 ? d0 + rb : d0;
    const int nb = a.n_ff / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
        __syncthreads();
        if (row0 >= a.n_embd) continue;
        float ad0[NE], ad1[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ad0[i] = ad1[i] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            uint4 q0, q1;
            const float dd0 = e8m0_half(ST ? mx_words_a(d0 + (size_t) b * kMxBytes, q0) : mx_words_g(d0 + (size_t) b * kMxBytes, q0));
            const float dd1 = has1 ? e8m0_half(ST ? mx_words_a(d1 + (size_t) b * kMxBytes, q1) : mx_words_g(d1 + (size_t) b * kMxBytes, q1)) : 0.0f;
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) b * kMxBlock);
                    const int4 ha = hp[0], hb = hp[1];
                    const float hd = a.hd[(size_t) es[i] * nb + b];
                    ad0[i] = fmaf(dd0 * hd, (float) mx_dot(q0, ha, hb), ad0[i]);
                    if (has1) ad1[i] = fmaf(dd1 * hd, (float) mx_dot(q1, ha, hb), ad1[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v0 = warp_sum(ad0[i]);
                if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row0] = v0;
                if (has1) {
                    const float v1 = warp_sum(ad1[i]);
                    if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row0 + 1] = v1;
                }
            }
    }
}
struct CombArgs {
    const unsigned long long* plan_ptr;   // [T][8]
    const float* plan_w;                  // [T][8]
    const float* part;                    // [T * 8][n_embd]
    const float* cpu_part;
    size_t cpu_stride;
    const int* cpu_flag;
    const float* cpu_picks;               // (DS4_LANE_PARITY) [T * 8][cpu_pick_stride]: the CPU lane's own picks
    size_t cpu_pick_stride;
    const int* cpu_pmask;                 // [T]: bit i - pick i's part is cpu_picks' row t * 8 + i
    const float* sh_out;                  // [T][n_embd]
    float* out;
    size_t out_stride;
    int k, n_embd;
};
// grid (n_embd / 128, T): each token's outputs - the experts in plan order (an expert off the device adds 0, or its
// CPU-lane part when cpu_pmask says the lane answered it: the same place in the sum either way), then the CPU lane's
// summed part and the shared expert's (x3's combine)
__global__ void __launch_bounds__(128) mx_combine_kernel(const CombArgs a) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, r = blockIdx.x * 128 + threadIdx.x;
    // (the pick mask from the host's answer, read once a block: host-mapped, every thread's own read of it cost the
    //  kernel ~10x its time on two RTX PRO 6000s)
    __shared__ int s_pm, s_cf;
    if (threadIdx.x == 0) {
        s_pm = a.cpu_pmask != nullptr ? a.cpu_pmask[t] : 0;
        s_cf = a.cpu_flag != nullptr ? a.cpu_flag[t] : 0;
    }
    __syncthreads();
    if (r >= a.n_embd) return;
    float p[8];
    const int pm = s_pm;
    for (int i = 0; i < a.k; ++i) {
        const int e = t * 8 + i;
        p[i] = a.plan_ptr[e] != 0ull ? a.part[(size_t) e * a.n_embd + r]
               : (pm >> i) & 1  ? a.cpu_picks[(size_t) e * a.cpu_pick_stride + r]
                                : 0.0f;
    }
    a.out[(size_t) t * a.out_stride + r] =
        combine(a.plan_w + t * 8, p, a.k,
                s_cf ? a.cpu_part + (size_t) t * a.cpu_stride + r : nullptr,
                a.sh_out != nullptr ? a.sh_out[(size_t) t * a.n_embd + r] : 0.0f);
}

// #7a: Fused MXFP4 down + combine epilogue (R=2 rows/warp, zero sc->part round trip, bit-exact plan-order sum!)
template <bool ST>
__global__ void __launch_bounds__(kThreads) mx_down_combine_kernel(const MxArgs m, const CombArgs c) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 2;
    __shared__ int s_pm, s_cf;
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    if (threadIdx.x == 0) {
        s_pm = c.cpu_pmask != nullptr ? c.cpu_pmask[t] : 0;
        s_cf = c.cpu_flag != nullptr ? c.cpu_flag[t] : 0;
    }
    if ((int) threadIdx.x < c.k) {
        const int e = t * 8 + (int) threadIdx.x;
        s_ptr[threadIdx.x] = c.plan_ptr[e];
        s_w[threadIdx.x] = c.plan_w[e];
    }
    __syncthreads();
    if (row0 >= m.n_embd) return;
    const bool has1 = row0 + 1 < m.n_embd;
    const size_t rb = mx_row_bytes(m.n_ff);
    const int nb = m.n_ff / kMxBlock;
    const int pm = s_pm;
    float p0[8], p1[8];
    for (int i = 0; i < c.k; ++i) {
        const int e = t * 8 + i;
        const unsigned long long bp = s_ptr[i];
        if (bp != 0ull) {
            const uint8_t* d0 = (const uint8_t*) bp + m.tr[2] + (size_t) row0 * rb;
            const uint8_t* d1 = has1 ? d0 + rb : d0;
            float a0 = 0.0f, a1 = 0.0f;
            for (int b = lane; b < nb; b += 32) {
                uint4 q0, q1;
                const float dd0 = e8m0_half(ST ? mx_words_a(d0 + (size_t) b * kMxBytes, q0) : mx_words_g(d0 + (size_t) b * kMxBytes, q0));
                const float dd1 = has1 ? e8m0_half(ST ? mx_words_a(d1 + (size_t) b * kMxBytes, q1) : mx_words_g(d1 + (size_t) b * kMxBytes, q1)) : 0.0f;
                const int4* hp = (const int4*) (m.hq + (size_t) e * m.n_ff + (size_t) b * kMxBlock);
                const int4 ha = hp[0], hb = hp[1];
                const float hd = m.hd[(size_t) e * nb + b];
                a0 = fmaf(dd0 * hd, (float) mx_dot(q0, ha, hb), a0);
                if (has1) a1 = fmaf(dd1 * hd, (float) mx_dot(q1, ha, hb), a1);
            }
            p0[i] = warp_sum(a0);
            if (has1) p1[i] = warp_sum(a1);
        } else if ((pm >> i) & 1) {
            if (lane == 0) {
                p0[i] = c.cpu_picks[(size_t) e * c.cpu_pick_stride + row0];
                if (has1) p1[i] = c.cpu_picks[(size_t) e * c.cpu_pick_stride + row0 + 1];
            }
        } else {
            p0[i] = 0.0f;
            p1[i] = 0.0f;
        }
    }
    if (lane == 0) {
        const float* cp = s_cf ? c.cpu_part + (size_t) t * c.cpu_stride : nullptr;
        c.out[(size_t) t * c.out_stride + row0] =
            combine(s_w, p0, c.k, cp != nullptr ? cp + row0 : nullptr,
                    c.sh_out != nullptr ? c.sh_out[(size_t) t * c.n_embd + row0] : 0.0f);
        if (has1)
            c.out[(size_t) t * c.out_stride + row0 + 1] =
                combine(s_w, p1, c.k, cp != nullptr ? cp + row0 + 1 : nullptr,
                        c.sh_out != nullptr ? c.sh_out[(size_t) t * c.n_embd + row0 + 1] : 0.0f);
    }
}

// #7b: Multi-token (T>1) fused MXFP4 down + atomicAdd epilogue (when CPU lane empty / host-free; Class N opt-in via DS4_MX_DOWN_ATOMIC=1)
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_down_atomic_rows_kernel(const MxArgs a, const float* __restrict__ plan_w,
                                                                       float* __restrict__ out, size_t out_stride) {
    pdl_wait();
    pdl_trigger();
    __shared__ int es[NE];
    __shared__ float ew[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 2;
    const size_t rb = mx_row_bytes(a.n_ff);
    const uint8_t* d0 = blob + a.tr[2] + (size_t) row0 * rb;
    const bool has1 = row0 + 1 < a.n_embd;
    const uint8_t* d1 = has1 ? d0 + rb : d0;
    const int nb = a.n_ff / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
            es[threadIdx.x] = e;
            ew[threadIdx.x] = plan_w[e];
        }
        __syncthreads();
        if (row0 >= a.n_embd) continue;
        float ad0[NE], ad1[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ad0[i] = ad1[i] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            uint4 q0, q1;
            const float dd0 = e8m0_half(ST ? mx_words_a(d0 + (size_t) b * kMxBytes, q0) : mx_words_g(d0 + (size_t) b * kMxBytes, q0));
            const float dd1 = has1 ? e8m0_half(ST ? mx_words_a(d1 + (size_t) b * kMxBytes, q1) : mx_words_g(d1 + (size_t) b * kMxBytes, q1)) : 0.0f;
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) b * kMxBlock);
                    const int4 ha = hp[0], hb = hp[1];
                    const float hd = a.hd[(size_t) es[i] * nb + b];
                    ad0[i] = fmaf(dd0 * hd, (float) mx_dot(q0, ha, hb), ad0[i]);
                    if (has1) ad1[i] = fmaf(dd1 * hd, (float) mx_dot(q1, ha, hb), ad1[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const int t = es[i] >> 3;
                const float v0 = warp_sum(ad0[i]);
                if (lane == 0) atomicAdd(out + (size_t) t * out_stride + row0, ew[i] * v0);
                if (has1) {
                    const float v1 = warp_sum(ad1[i]);
                    if (lane == 0) atomicAdd(out + (size_t) t * out_stride + row0 + 1, ew[i] * v1);
                }
            }
    }
}

__global__ void mx_wait_kernel(const unsigned* p, unsigned v) {
    pdl_wait();
    if (threadIdx.x != 0) return;
    while (*(volatile const unsigned*) p != v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#elif defined(MAYA_USE_HIP) && !defined(DS4_HIP_NO_SLEEP) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
        __builtin_amdgcn_s_sleep(2);
#endif
    }
    __threadfence_system();
    pdl_trigger();   // (only after the wait: ds4_pdl.cuh)
}

// ---------------------------------------------------------------- the prompt path's expert sets
// a set's expert i (blob wbase + i stride) owns the sorted rows [bounds[i], bounds[i + 1]); local row = sorted row -
// row0.  A block: BM of its rows x BN outputs, the weights dequantised a 32-value block at a time into shared memory,
// F32 FMAs (each thread TM x TN outputs)
constexpr int BM = 64, BN = 64, TM = 4, TN = 4;
static_assert((BM / TM) * (BN / TN) == kThreads, "one output tile a thread");

struct SetK {
    const uint8_t* wbase;
    size_t stride;
    size_t tr[3];
    const int* bounds;
    int row0;
    int n_embd, n_ff;
    float limit;
    const float* xf;      // gate / up: F32 input rows x[idx[local]] (ldx)
    const int* idx;
    const __half* xh;     // down: F16 rows (ldx)
    int ldx;
    __half* h;            // gate / up: F16 out
    float* y;             // down: F32 out
    int ldo;
    int skip_le;          // the experts of at most this many rows left out (the light kernels took them; ds4_iq.cuh)
    int xh_vec;           // (AMD's tiles) xh 16-byte aligned F16 rows - gate / up too when the caller gave them (x16, the
                          // rows_f16 of xf: the same bits) - read 8 values a load
};

// one 32-value block of BN weight rows (rows c0 .., row bytes rb, block kb) -> ws[32][BN + 1]
__device__ __forceinline__ void mx_tile(const uint8_t* w, size_t rb, int c0, int kb, const float* lut,
                                        float (*ws)[BN + 1]) {
    const int r = threadIdx.x >> 2, q = threadIdx.x & 3;   // row r of the tile, values [8 q, 8 q + 8)
    const uint8_t* p = w + (size_t) (c0 + r) * rb + (size_t) kb * kMxBytes;
    const float d = e8m0_half(p[0]);
    const int b0 = (q & 1) * 8, hi = q >> 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t c = p[1 + b0 + j];
        ws[q * 8 + j][r] = lut[hi ? (c >> 4) : (c & 15u)] * d;
    }
}

template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_kernel(const SetK a) {
    pdl_wait();
    pdl_trigger();
    __shared__ float lut[16];
    __shared__ float wg[32][BN + 1];
    __shared__ float wu[GATE_UP ? 32 : 1][BN + 1];
    __shared__ float xs[BM][33];
    __shared__ int src[BM];
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform: before any barrier but lut_init's writes, which nobody
                                                    // reads then; skip_le: the light kernels' experts)
    const int nr = min(BM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int ty = threadIdx.x / (BN / TN), tx = threadIdx.x % (BN / TN);
    float ag[TM][TN], au[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ag[i][j] = au[i][j] = 0.0f;
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        mx_tile(blob + a.tr[GATE_UP ? 0 : 2], rb, c0, kb, lut, wg);
        if (GATE_UP) mx_tile(blob + a.tr[1], rb, c0, kb, lut, wu);
        for (int i = threadIdx.x; i < BM * kMxBlock; i += kThreads) {   // the rows' 32 inputs
            const int r = i / kMxBlock, c = i % kMxBlock, sr = src[r];
            float v = 0.0f;
            if (sr >= 0) {
                const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + c;
                v = GATE_UP ? a.xf[at] : __half2float(a.xh[at]);
            }
            xs[r][c] = v;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < kMxBlock; ++kk) {
            float xv[TM], gw[TN], uw[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) xv[i] = xs[ty * TM + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                gw[j] = wg[kk][tx * TN + j];
                if (GATE_UP) uw[j] = wu[kk][tx * TN + j];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    ag[i][j] = fmaf(xv[i], gw[j], ag[i][j]);
                    if (GATE_UP) au[i][j] = fmaf(xv[i], uw[j], au[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = ty * TM + i;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = c0 + tx * TN + j;
            if (GATE_UP) a.h[lr * a.ldo + c] = __float2half_rn(swiglu(ag[i][j], au[i][j], a.limit));
            else a.y[lr * a.ldo + c] = ag[i][j];
        }
    }
}

// the same on the tensor cores: a block BM rows x BN outputs, 8 warps each 16 rows x 32 outputs (2 fragments, gate and
// up: 4), a 32-value MXFP4 block of K a step (2 WMMA k-steps), the tiles in shared memory as F16
#if !defined(MAYA_USE_HIP)
namespace wm = nvcuda::wmma;
constexpr int kLdT = 40;   // halves a tile row (32 + 8: WMMA wants a multiple of 8; the pad spreads the banks)
template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_tc_kernel(const SetK a) {
    pdl_wait();
    pdl_trigger();
    struct Tiles {
        __half x[BM][kLdT], wg[BN][kLdT], wu[GATE_UP ? BN : 1][kLdT];
    };
    struct Out {
        float g[BM][BN + 4], u[GATE_UP ? BM : 1][BN + 4];
    };
    __shared__ __align__(32) unsigned char smem[sizeof(Tiles) > sizeof(Out) ? sizeof(Tiles) : sizeof(Out)];
    __shared__ float lut[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    Out& O = *reinterpret_cast<Out*>(smem);
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    const int nr = min(BM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the warp's 16 rows, its 2 x 16 outputs
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[2], fu[2];
    for (int j = 0; j < 2; ++j) {
        wm::fill_fragment(fg[j], 0.0f);
        wm::fill_fragment(fu[j], 0.0f);
    }
    const int tr = tid >> 2, tq = tid & 3;   // the thread's tile row, its 8 values [8 tq, 8 tq + 8)
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        {   // the weights: row tr of the outputs, values 8 tq ..
            for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {
                const uint8_t* q = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) kb * kMxBytes;
                const float d = e8m0_half(q[0]);
                const int b0 = (tq & 1) * 8, hn = tq >> 1;
                __half* dst = m == 0 ? &T.wg[tr][tq * 8] : &T.wu[tr][tq * 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = q[1 + b0 + j];
                    dst[j] = __float2half_rn(lut[hn ? (c >> 4) : (c & 15u)] * d);
                }
            }
            // the inputs: row tr, values 8 tq ..
            const int sr = src[tr];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                __half v = __float2half_rn(0.0f);
                if (sr >= 0) {
                    const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8 + j;
                    v = GATE_UP ? __float2half_rn(a.xf[at]) : a.xh[at];
                }
                T.x[tr][tq * 8 + j] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::load_matrix_sync(fa, &T.x[wm_ * 16][kk], kLdT);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fb, &T.wg[(wn + j) * 16][kk], kLdT);
                wm::mma_sync(fg[j], fa, fb, fg[j]);
                if (GATE_UP) {
                    wm::load_matrix_sync(fb, &T.wu[(wn + j) * 16][kk], kLdT);
                    wm::mma_sync(fu[j], fa, fb, fu[j]);
                }
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j) {
        wm::store_matrix_sync(&O.g[wm_ * 16][(wn + j) * 16], fg[j], BN + 4, wm::mem_row_major);
        if (GATE_UP) wm::store_matrix_sync(&O.u[wm_ * 16][(wn + j) * 16], fu[j], BN + 4, wm::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < BM * BN; i += kThreads) {
        const int r = i / BN, c = i % BN;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
        if (GATE_UP) a.h[lr * a.ldo + c0 + c] = __float2half_rn(swiglu(O.g[r][c], O.u[r][c], a.limit));
        else a.y[lr * a.ldo + c0 + c] = O.g[r][c];
    }
}
#endif
#if defined(MAYA_USE_HIP)
// the same on an AMD wave32 GPU's WMMA (RDNA3 / RDNA3.5 gfx11, RDNA4 gfx12): 8 waves each 16 rows x 32 outputs, the
// tiles in shared memory as F16, F32 accumulation - each lane gives its row / column's 16 values of a k-step (gfx12:
// its half of them), and holds 8 of the 16 x 16 results (rows 2 i + hi on gfx11, 8 hi + i on gfx12; column lane % 16)
using h16v = _Float16 __attribute__((ext_vector_type(16)));
using f8v = float __attribute__((ext_vector_type(8)));
using v2i = int __attribute__((ext_vector_type(2)));   // (the FP8 WMMA's 8 bytes an operand a lane)
__device__ __forceinline__ f8v set_wmma(h16v a, h16v b, f8v c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ int set_wmma_row(int i, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
constexpr int kLdH = 40;   // halves a tile row (32 + 8: the pad spreads the banks)
template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_wmma_kernel(const SetK a) {
    pdl_wait();
    pdl_trigger();
    struct Tiles {
        _Float16 x[BM][kLdH], wg[BN][kLdH], wu[GATE_UP ? BN : 1][kLdH];
    };
    // (the results go out from the accumulators, whose rows set_wmma_row knows: no 64 x 64 staging of them - 15 KB of
    // shared memory a block, not 35, so more blocks a CU)
    __shared__ __align__(16) unsigned char smem[sizeof(Tiles)];
    __shared__ float lut[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi_r = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi_r || hi_r - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    const int nr = min(BM, hi_r - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the wave's 16 rows, its 2 x 16 outputs
    f8v fg[2], fu[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) fg[j][i] = fu[j][i] = 0.0f;
    const int tr = tid >> 2, tq = tid & 3;   // the thread's tile row, its 8 values [8 tq, 8 tq + 8)
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {
            const uint8_t* q = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) kb * kMxBytes;
            const float d = e8m0_half(q[0]);
            const int b0 = (tq & 1) * 8, hn = tq >> 1;
            _Float16* dst = m == 0 ? &T.wg[tr][tq * 8] : &T.wu[tr][tq * 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t cc = q[1 + b0 + j];
                dst[j] = (_Float16) (lut[hn ? (cc >> 4) : (cc & 15u)] * d);
            }
        }
        const int sr = src[tr];
        if (a.xh_vec) {   // (F16 rows: 8 values in one 16-byte load)
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (sr >= 0) v = *reinterpret_cast<const uint4*>(a.xh + (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8);
            *reinterpret_cast<uint4*>(&T.x[tr][tq * 8]) = v;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = 0.0f;
                if (sr >= 0) {
                    const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8 + j;
                    v = GATE_UP ? a.xf[at] : __half2float(a.xh[at]);
                }
                T.x[tr][tq * 8 + j] = (_Float16) v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            h16v av;
#pragma unroll
            for (int i = 0; i < 16; ++i) av[i] = T.x[wm_ * 16 + l16][kk + i];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                h16v bv;
#pragma unroll
                for (int i = 0; i < 16; ++i) bv[i] = T.wg[(wn + j) * 16 + l16][kk + i];
                fg[j] = set_wmma(av, bv, fg[j]);
                if (GATE_UP) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) bv[i] = T.wu[(wn + j) * 16 + l16][kk + i];
                    fu[j] = set_wmma(av, bv, fu[j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm_ * 16 + set_wmma_row(i, hi), cc = (wn + j) * 16 + l16;
            if (r >= nr) continue;
            const size_t lr = (size_t) (r0 + r);
            if (GATE_UP) a.h[lr * a.ldo + c0 + cc] = __float2half_rn(swiglu(fg[j][i], fu[j][i], a.limit));
            else a.y[lr * a.ldo + c0 + cc] = fg[j][i];
        }
}
// the same set on RDNA4's FP8 WMMA (gfx1200 / gfx1201, ROCm 10): every MXFP4 E2M1 weight value (lut_init's {0,
// +-0.5, .., +-6} x 2^(e - 128)) is exact in OCP E4M3FN (bytes 0x00 0x30 0x38 0x3c 0x40 0x44 0x48 0x4c, 0x80 the
// sign), so a block's 16 bytes become its 32 exact FP8 bytes through a 16-entry LUT (no F32 dequantisation at all)
// and each 32-value activation block is quantized to FP8 with its own scale (sx = amax / 448).  The tiles are FP8:
// 8.7 KB of shared memory a block against the F16 kernel's 15.7, and the k steps run at the FP8 matrix rate - but a
// block's F32 results have to be scaled by dw * sx before they accumulate (dw is a weight row's E8M0 scale, sx an
// activation row's: neither folds into an operand), so a block is two WMMAs and a multiply and an FMA a result value.
// fp8_set() picks it.
constexpr int kLdQ = 40;   // FP8 bytes a tile row (32 + 8: the pad spreads the banks; 8 bytes a lane's operand)
__device__ __forceinline__ f8v set_wmma_fp8(uint2 a, uint2 b, f8v c) {
#if defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(*reinterpret_cast<const v2i*>(&a),
                                                              *reinterpret_cast<const v2i*>(&b), c);
#else
    __builtin_trap();   // (gfx11 has no FP8 matrix pipe: fp8_set() never picks this kernel there)
    return c;
#endif
}
// two F32 -> two OCP E4M3FN bytes in the low 16 bits (v_cvt_pk_fp8_f32: round to nearest even like the hardware's
// own, but a value past 448 becomes 0x7f - an E4M3FN NaN, not 448 - so the callers clamp first)
__device__ __forceinline__ uint32_t set_pk_fp8(float x0, float x1) {
#if defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
#else
    __builtin_trap();
    return 0u;
#endif
}
template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_wmma_fp8_kernel(const SetK a) {
    pdl_wait();
    pdl_trigger();
    struct Tiles {
        uint8_t xq[BM][kLdQ], wg[BN][kLdQ], wu[GATE_UP ? BN : 1][kLdQ];
        float xs[BM], wgd[BN], wud[GATE_UP ? BN : 1];   // (the block's scales: the activation rows', the weight rows')
    };
    __shared__ __align__(16) unsigned char smem[sizeof(Tiles)];
    __shared__ uint8_t lut8[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    if (threadIdx.x < 16) {   // lut_init's magnitudes as their exact E4M3FN bytes, and their negatives
        const uint8_t v[8] = {0x00, 0x38, 0x40, 0x44, 0x48, 0x4c, 0x50, 0x54};
        lut8[threadIdx.x] = threadIdx.x < 8 ? v[threadIdx.x] : (uint8_t) (v[threadIdx.x - 8] | 0x80u);
    }
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi_r = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi_r || hi_r - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    const int nr = min(BM, hi_r - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the wave's 16 rows, its 2 x 16 outputs
    const f8v zf = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f8v fg[2], fu[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) fg[j] = fu[j] = zf;
    const int tr = tid >> 2, tq = tid & 3;   // the thread's tile row, its 8 values [8 tq, 8 tq + 8)
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {   // the weights: 16 MXFP4 bytes -> 32 exact FP8 bytes
            const uint8_t* q = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) kb * kMxBytes;
            const int b0 = (tq & 1) * 8, hn = tq >> 1;
            uint8_t* dst = m == 0 ? &T.wg[tr][tq * 8] : &T.wu[tr][tq * 8];
            float* ds = m == 0 ? &T.wgd[tr] : &T.wud[tr];
            if (tq == 0) *ds = e8m0_half(q[0]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t cc = q[1 + b0 + j];
                dst[j] = lut8[hn ? (cc >> 4) : (cc & 15u)];
            }
        }
        {   // the inputs: row tr, values 8 tq .. (rounded to F16 first, the F16 tile's own precision)
            float v[8];
            const int sr = src[tr];
            if (a.xh_vec) {   // (F16 rows: 8 values in one 16-byte load)
                uint4 u = make_uint4(0u, 0u, 0u, 0u);
                if (sr >= 0) u = *reinterpret_cast<const uint4*>(a.xh + (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8);
                const _Float16* h = reinterpret_cast<const _Float16*>(&u);
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = (float) h[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float f = 0.0f;
                    if (sr >= 0) {
                        const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8 + j;
                        f = GATE_UP ? a.xf[at] : __half2float(a.xh[at]);
                    }
                    v[j] = (float) (_Float16) f;
                }
            }
            float am = 0.0f;   // the block's amax: 8 values a thread, the four of the row a shuffle apart
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(v[j]));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float sx = am * (1.0f / 448.0f), r = am > 0.0f ? 448.0f / am : 0.0f;
            if (tq == 0) T.xs[tr] = sx;
            uint32_t pk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                pk[j] = set_pk_fp8(fminf(fmaxf(v[2 * j] * r, -448.0f), 448.0f),
                                   fminf(fmaxf(v[2 * j + 1] * r, -448.0f), 448.0f));
            uint2 q8;
            q8.x = pk[0] | pk[1] << 16;
            q8.y = pk[2] | pk[3] << 16;
            *reinterpret_cast<uint2*>(&T.xq[tr][tq * 8]) = q8;
        }
        __syncthreads();
        // (a lane's operand: 8 bytes of row / column lane % 16 at k = 8 (lane / 16); its 8 results: rows 8 (lane /
        // 16) + i, column lane % 16)
        const uint2 ax0 = *reinterpret_cast<const uint2*>(&T.xq[wm_ * 16 + l16][8 * hi]);
        const uint2 ax1 = *reinterpret_cast<const uint2*>(&T.xq[wm_ * 16 + l16][16 + 8 * hi]);
        const float4 s0 = *reinterpret_cast<const float4*>(&T.xs[wm_ * 16 + 8 * hi]);
        const float4 s1 = *reinterpret_cast<const float4*>(&T.xs[wm_ * 16 + 8 * hi + 4]);
        const float sxl[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint2 bg0 = *reinterpret_cast<const uint2*>(&T.wg[(wn + j) * 16 + l16][8 * hi]);
            const uint2 bg1 = *reinterpret_cast<const uint2*>(&T.wg[(wn + j) * 16 + l16][16 + 8 * hi]);
            const float dw = T.wgd[(wn + j) * 16 + l16];
            f8v c = set_wmma_fp8(ax0, bg0, zf);
            c = set_wmma_fp8(ax1, bg1, c);
#pragma unroll
            for (int i = 0; i < 8; ++i) fg[j][i] = fmaf(c[i] * sxl[i], dw, fg[j][i]);
            if (GATE_UP) {
                const uint2 bu0 = *reinterpret_cast<const uint2*>(&T.wu[(wn + j) * 16 + l16][8 * hi]);
                const uint2 bu1 = *reinterpret_cast<const uint2*>(&T.wu[(wn + j) * 16 + l16][16 + 8 * hi]);
                const float du = T.wud[(wn + j) * 16 + l16];
                f8v cu = set_wmma_fp8(ax0, bu0, zf);
                cu = set_wmma_fp8(ax1, bu1, cu);
#pragma unroll
                for (int i = 0; i < 8; ++i) fu[j][i] = fmaf(cu[i] * sxl[i], du, fu[j][i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm_ * 16 + set_wmma_row(i, hi), cc = (wn + j) * 16 + l16;
            if (r >= nr) continue;
            const size_t lr = (size_t) (r0 + r);
            if (GATE_UP) a.h[lr * a.ldo + c0 + cc] = __float2half_rn(swiglu(fg[j][i], fu[j][i], a.limit));
            else a.y[lr * a.ldo + c0 + cc] = fg[j][i];
        }
}
#endif
// sm_70 and later (WMMA F16) / AMD gfx11, gfx12 (wave32 WMMA); MAYA_DS4_NO_TC=1 keeps the F32 kernel - per device
// (the GPUs of a run need not be of one generation: a card before sm_70 beside newer ones keeps its F32 kernel)
bool tc_ok() {
    static const bool off = [] {
        const char* v = std::getenv("MAYA_DS4_NO_TC");
        return v != nullptr && v[0] == '1';
    }();
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        bool ok = false;
#if defined(MAYA_USE_HIP)
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            for (const char* p : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201"})
                ok = ok || std::strncmp(prop.gcnArchName, p, 7) == 0;
#else
        int major = 0;
        ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 7;
#endif
        k = ok ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
}

#if defined(MAYA_USE_HIP)
// the gfx12 FP8 WMMA set of a set's experts: DS4_MX_SET_FP8 / MAYA_DS4_MX_SET_FP8 = 1 on a gfx1200 / gfx1201 device.
// Off by default: the FP8 tiles quantize each 32-value activation block to E4M3's 3 mantissa bits, and ds4_gguf_test's
// MXFP4 sets measure 4.8e-2 .. 5.6e-2 (gate / up) and 1.6e-2 .. 2.6e-2 (down) of their largest output at its D 512 /
// F 256, 1.76e-1 and 1.95e-2 at its D 5120 / F 2304 - against <= 1e-6 for the F16 set.  It is the faster set where
// that rounding is acceptable.
bool fp8_set() {
    static const int on = [] {
        const char* v = std::getenv("DS4_MX_SET_FP8");
        if (v == nullptr) v = std::getenv("MAYA_DS4_MX_SET_FP8");
        return v != nullptr && std::atoi(v) != 0 ? 1 : 0;
    }();
    if (on == 0) return false;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        bool ok = false;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            ok = std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0;
        k = ok ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
}
#endif

// ---------------------------------------------------------------- scratch
constexpr int kMaxEmbd = 8192;
constexpr int kMaxQK = 32768;   // a Q8_0 GEMV's inputs at most
struct Scratch {
    float* part = nullptr;   // [8][kMaxEmbd]: a token's experts' down outputs
    int8_t *xq = nullptr, *hq = nullptr, *mq = nullptr;   // int8 rows: x [kMaxEnt], h [kMaxEnt * 8], the GEMVs'
    float *xd = nullptr, *hd = nullptr, *md = nullptr;     // [kMaxMvJobs * kMaxMvCols] inputs; their scales
};
std::mutex g_mu;
// (by device and stream: the default stream is one handle on every device, and a destroyed stream's handle may come
// back on another)
std::map<std::pair<int, cudaStream_t>, Scratch> g_scratch;

Scratch* scratch(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(g_mu);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    auto it = g_scratch.find({dev, s});
    if (it != g_scratch.end()) return &it->second;
    Scratch sc;
    const size_t nx = (size_t) kMaxEnt * kMaxEmbd, nh = (size_t) kMaxEnt * 8 * kMaxEmbd,
                 nm = (size_t) x3::kMaxMvJobs * x3::kMaxMvCols * kMaxQK;
    if (cudaMalloc(&sc.part, (size_t) 8 * kMaxEmbd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.xq, nx) != cudaSuccess || cudaMalloc(&sc.xd, nx / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.hq, nh) != cudaSuccess || cudaMalloc(&sc.hd, nh / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.mq, nm) != cudaSuccess || cudaMalloc(&sc.md, nm / 32 * 4) != cudaSuccess) {
        fail("scratch: cudaMalloc failed");
        return nullptr;
    }
    return &g_scratch.emplace(std::make_pair(dev, s), sc).first->second;
}

bool mx_geometry(const char* who, int k, int n_embd, int n_ff) {
    if (k < 1 || k > 8 || n_embd % BN != 0 || n_ff % BN != 0 || n_embd > kMaxEmbd || n_ff % kMxBlock != 0) {
        std::fprintf(stderr, "ds4 gguf %s: geometry not covered (k %d n_embd %d n_ff %d)\n", who, k, n_embd, n_ff);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------- entry points
bool prepare(cudaStream_t s) { return scratch(s) != nullptr; }

namespace {
std::atomic<int> g_q8_mode{-1};   // (tests: q8_mode)
bool q8_env(const char* name) {   // (unset: on)
    const char* v = std::getenv((std::string("MAYA_") + name).c_str());
    if (v == nullptr) v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}
}  // namespace
bool q8_batch() {   // a mv call's int8 inputs in one launch (DS4_Q8_BATCH=0: a launch a job, as before)
    const int m = g_q8_mode.load(std::memory_order_relaxed);
    if (m >= 0) return (m & 1) != 0;
    static const bool on = [] {
        const bool b = q8_env("DS4_Q8_BATCH");
        if (!b) std::fprintf(stderr, "ds4: a GEMV call's int8 inputs rounded a launch a job (DS4_Q8_BATCH=0)\n");
        return b;
    }();
    return on;
}
bool q8_share() {   // jobs on one input share its rounding (DS4_Q8_SHARE=0: each job its own, as before)
    const int m = g_q8_mode.load(std::memory_order_relaxed);
    if (m >= 0) return (m & 2) != 0;
    static const bool on = [] {
        const bool b = q8_env("DS4_Q8_SHARE");
        if (!b) std::fprintf(stderr, "ds4: each GEMV job rounds its own int8 input (DS4_Q8_SHARE=0)\n");
        return b;
    }();
    return on;
}
void q8_mode(int m) { g_q8_mode.store(m, std::memory_order_relaxed); }

// DS4_Q8_CHECK=1 (at load, before any request): eight jobs - k 5120 / 2304 / 256 / 32, rows 1 / 4 / 16, strided rows,
// two jobs reading one input with other k, two of the same input, stride, rows and k, values with zero blocks,
// negative zeros, halves at the rounding, tiny and large magnitudes - rounded by the per-job launches, each job its own
// (no sharing), into a set of outputs filled 0xA5, then by mv's batched launch with sharing (Q8Round) into a second
// set filled 0xA5 and a third filled 0x5A, each job's int8 rows and scales between 256 guard bytes.  Only the last job
// may share (the second's twin): every other one reads its own rows.  What each job reads must be the same as the
// first set's rows of that job byte for byte (every int8, every scale's bits); the guards stay 0xA5 / 0x5A (none
// touched past a job's rows or k), and the sharing job's own rows and scales are never written.  The uploads, the
// fills and the launches on one stream of its own, their end waited for, bounded; a CUDA error, a mismatch or no clean
// end in time fails the load (without a clean end everything is kept).  No tolerance: the batched kernel runs the
// per-job one's code
bool q8_batch_check(int dev, std::string& err) {
    struct Spec {
        int k, rows, ldx, input;
    };
    static const Spec spec[x3::kMaxMvJobs] = {{5120, 1, 5120, 0}, {2304, 4, 2368, 1}, {256, 16, 288, 2},
                                              {32, 1, 32, 3},     {5120, 4, 5248, 4}, {2304, 1, 5120, 0},
                                              {32, 16, 64, 5},    {2304, 4, 2368, 1}};
    constexpr int kInputs = 6;
    constexpr int kTwin = 7, kTwinOf = 1;   // (the job that shares, the one it shares)
    constexpr size_t kGuard = 256;
    const char* where = "";
    auto fail_at = [&](const std::string& why) {
        err = "Q8 batch check on CUDA" + std::to_string(dev) + ": " + why;
        std::fprintf(stderr, "ds4: CUDA%d Q8 batch check FAILED: %s\n", dev, why.c_str());
        return false;
    };
    // the inputs (host): a fixed generator; block kinds by the block's index
    std::vector<std::vector<float>> in((size_t) kInputs);
    for (int i = 0; i < x3::kMaxMvJobs; ++i) {
        const Spec& p = spec[i];
        std::vector<float>& v = in[(size_t) p.input];
        v.resize(std::max(v.size(), (size_t) p.rows * (size_t) p.ldx), 0.0f);
    }
    uint32_t st = 0x9e3779b9u;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st; };
    for (auto& v : in)
        for (size_t c = 0; c < v.size(); ++c) {
            const size_t blk = c / 32;
            const int lane = (int) (c % 32);
            const float u = (float) (int) (rnd() % 2001u - 1000u) / 250.0f;   // -4 .. 4
            switch (blk % 8) {
                case 0: v[c] = 0.0f; break;                                     // a block of zeros (scale 0)
                case 1: v[c] = lane == 0 ? -127.0f : (float) (lane - 16) + 0.5f; break;   // halves at scale 1
                case 2: v[c] = lane % 3 == 0 ? -0.0f : u * 1e-30f; break;       // tiny, negative zeros
                case 3: v[c] = u * 1e30f; break;                                // large
                case 4: v[c] = lane == 5 ? 127.0f * 3.0f : u; break;            // a lone maximum
                default: v[c] = u * (float) (1 + blk % 5); break;
            }
        }
    int cur = 0;
    cudaGetDevice(&cur);
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return fail_at("cudaSetDevice");
    }
    // the outputs: each job's int8 rows then its scales, each between guards; three sets in one allocation
    size_t qat[x3::kMaxMvJobs], dat[x3::kMaxMvJobs], set_bytes = 0, payload_q = 0, payload_d = 0;
    for (int i = 0; i < x3::kMaxMvJobs; ++i) {
        const size_t qn = (size_t) spec[i].rows * (size_t) spec[i].k, dn = qn / 32 * sizeof(float);
        qat[i] = set_bytes + kGuard;
        set_bytes = qat[i] + qn + kGuard;
        dat[i] = set_bytes + kGuard;
        set_bytes = dat[i] + dn + kGuard;
        payload_q += qn;
        payload_d += dn / sizeof(float);
    }
    // the inputs held until their uploads are known to have ended: uploaded on the check's own stream, before its
    // kernels on that stream (no default-stream ordering relied on)
    auto* held = new std::vector<std::vector<float>>(std::move(in));
    std::vector<float*> dx((size_t) kInputs, nullptr);
    uint8_t *out = nullptr, *back = nullptr;   // (back: the three sets read back, pinned, on the same stream)
    cudaStream_t s = nullptr;
    cudaEvent_t ev = nullptr;
    bool ok = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess &&
              cudaMalloc((void**) &out, 3 * set_bytes) == cudaSuccess &&
              cudaMallocHost((void**) &back, 3 * set_bytes) == cudaSuccess;
    bool submitted = false;   // (anything enqueued on s: waited for before any free)
    for (int j = 0; ok && j < kInputs; ++j) {
        const std::vector<float>& v = (*held)[(size_t) j];
        ok = cudaMalloc((void**) &dx[(size_t) j], v.size() * sizeof(float)) == cudaSuccess;
        if (ok) {
            submitted = true;
            ok = cudaMemcpyAsync(dx[(size_t) j], v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, s) ==
                 cudaSuccess;
        }
    }
    where = "setup";
    int reads[3][x3::kMaxMvJobs];   // (sets 1 and 2: the job whose rows job i reads)
    for (int b = 0; b < 3; ++b)
        for (int i = 0; i < x3::kMaxMvJobs; ++i) reads[b][i] = i;
    if (ok) {
        uint8_t* set[3] = {out, out + set_bytes, out + 2 * set_bytes};
        ok = cudaMemsetAsync(set[0], 0xA5, set_bytes, s) == cudaSuccess &&
             cudaMemsetAsync(set[1], 0xA5, set_bytes, s) == cudaSuccess &&
             cudaMemsetAsync(set[2], 0x5A, set_bytes, s) == cudaSuccess;
        for (int i = 0; ok && i < x3::kMaxMvJobs; ++i)
            q8_quant(dx[(size_t) spec[i].input], (size_t) spec[i].ldx, spec[i].rows, spec[i].k,
                     (int8_t*) (set[0] + qat[i]), (float*) (set[0] + dat[i]), s);
        for (int b = 1; ok && b < 3; ++b) {
            Q8Round R;
            R.batch = true;
            R.share = true;
            for (int i = 0; i < x3::kMaxMvJobs; ++i) {
                const int8_t* rq = nullptr;
                const float* rd = nullptr;
                R.add(dx[(size_t) spec[i].input], (size_t) spec[i].ldx, spec[i].rows, spec[i].k,
                      (int8_t*) (set[b] + qat[i]), (float*) (set[b] + dat[i]), rq, rd, s);
                int j = 0;   // (the job whose rows these are; kMaxMvJobs: none of them)
                while (j < x3::kMaxMvJobs &&
                       !((const uint8_t*) rq == set[b] + qat[j] && (const uint8_t*) rd == set[b] + dat[j]))
                    ++j;
                reads[b][i] = j;
            }
            R.flush(s);
        }
        const bool launched = cudaGetLastError() == cudaSuccess;
        ok = ok && launched &&
             cudaMemcpyAsync(back, out, 3 * set_bytes, cudaMemcpyDeviceToHost, s) == cudaSuccess;   // (before the event)
        where = launched ? "completion" : "launch";
    }
    // the end of whatever went in (the uploads, the fills, the launches, the readback): its event, else the stream
    // itself, bounded; only a clean end frees anything (an error or no end in time: everything kept - the inputs, the
    // device outputs, the pinned readback, the stream - and the load fails)
    bool done = !submitted;
    if (submitted) {
        const bool recorded = cudaEventRecord(ev, s) == cudaSuccess;
        ok = ok && recorded;
        const auto t0 = std::chrono::steady_clock::now();
        cudaError_t q;
        while ((q = recorded ? cudaEventQuery(ev) : cudaStreamQuery(s)) == cudaErrorNotReady &&
               std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10))
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        done = q == cudaSuccess;
        if (q == cudaErrorNotReady) where = "no end in 10 s";
        else if (!done) where = "an error at the end";
        ok = ok && done;
    }
    std::vector<uint8_t> h;
    if (ok) h.assign(back, back + 3 * set_bytes);
    else (void) cudaGetLastError();
    if (done) {
        for (float* p : dx)
            if (p != nullptr) cudaFree(p);
        if (out != nullptr) cudaFree(out);
        if (back != nullptr) cudaFreeHost(back);
        if (ev != nullptr) cudaEventDestroy(ev);
        if (s != nullptr) cudaStreamDestroy(s);
        delete held;
    }
    cudaSetDevice(cur);
    if (!ok) return fail_at(std::string("a CUDA error or no end (") + where + ")");
    for (int b = 1; b < 3; ++b)   // (the twin reads its original's rows, every other job its own)
        for (int i = 0; i < x3::kMaxMvJobs; ++i)
            if (reads[b][i] != (i == kTwin ? kTwinOf : i)) {
                char m[160];
                std::snprintf(m, sizeof m, "job %d reads job %d's rows (expected %d's)", i, reads[b][i],
                              i == kTwin ? kTwinOf : i);
                return fail_at(m);
            }
    const uint8_t *a = h.data(), *b = a + set_bytes, *c = b + set_bytes;
    for (int i = 0; i < x3::kMaxMvJobs; ++i) {
        const size_t qn = (size_t) spec[i].rows * (size_t) spec[i].k, dn = qn / 32 * sizeof(float);
        const size_t lo[4] = {qat[i] - kGuard, qat[i] + qn, dat[i] - kGuard, dat[i] + dn};   // the guards
        for (size_t g : lo)
            for (size_t o = g; o < g + kGuard; ++o)
                if (a[o] != 0xA5 || b[o] != 0xA5 || c[o] != 0x5A) {
                    char m[160];
                    std::snprintf(m, sizeof m, "job %d: a guard byte at %zu written (per-job 0x%02x, batched 0x%02x / 0x%02x)",
                                  i, o, a[o], b[o], c[o]);
                    return fail_at(m);
                }
        const int j = reads[1][i];   // (what job i reads in the batched sets: job j's rows, at its offsets)
        const size_t body[2][2] = {{qat[i], qat[i] + qn}, {dat[i], dat[i] + dn}};
        const size_t at[2] = {qat[j], dat[j]};
        for (int r = 0; r < 2; ++r)
            for (size_t o = body[r][0]; o < body[r][1]; ++o) {
                const size_t ob = at[r] + (o - body[r][0]);
                if (a[o] != b[ob] || a[o] != c[ob]) {
                    char m[160];
                    std::snprintf(m, sizeof m, "job %d: %s byte %zu (per-job 0x%02x, batched 0x%02x / 0x%02x)", i,
                                  r == 0 ? "an int8" : "a scale", o - body[r][0], a[o], b[ob], c[ob]);
                    return fail_at(m);
                }
                if (j != i && (b[o] != 0xA5 || c[o] != 0x5A)) {   // (a sharing job's own rows: never written)
                    char m[160];
                    std::snprintf(m, sizeof m, "job %d (sharing job %d's rows): its own %s byte %zu written", i, j,
                                  r == 0 ? "int8" : "scale", o - body[r][0]);
                    return fail_at(m);
                }
            }
    }
    std::fprintf(stderr,
                 "ds4: CUDA%d Q8 batch check: 8 jobs (k 32 .. 5120, rows 1 .. 16, strided, one input read with two k, "
                 "two jobs sharing a rounding): %zu int8 and %zu scales the per-job launches' bit for bit, every guard "
                 "intact (DS4_Q8_CHECK)\n",
                 dev, payload_q, payload_d);
    return true;
}

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }
bool lane_parity() { return lane_parity_on(); }
void lane_parity_mode(int m) { g_lane_par.store(m, std::memory_order_relaxed); }

void q8_round(const float* x, int k, int8_t* q, float* d, cudaStream_t s) {
    if (q8_batch()) {
        Q8Jobs J;
        J.j[0] = {x, (size_t) k, q, d, k, 1};
        q8_quant_jobs(J, 1, s);
    } else
        q8_quant(x, (size_t) k, 1, k, q, d, s);
}

bool mv_topk(const x3::Mat& m, const int8_t* xq, const float* xd, int kk, int v0, float* out_val, int* out_idx,
             cudaStream_t s) {
    if (m.fmt != kFmtQ8_0 || m.raw == nullptr || xq == nullptr || xd == nullptr || out_val == nullptr ||
        out_idx == nullptr || m.n <= 0 || m.k <= 0 || m.k % 32 != 0 || kk < 1 || kk > kTopkCand || v0 < 0 ||
        (size_t) m.ld != q8_row_bytes(m.k)) {
        std::fprintf(stderr, "ds4 gguf mv_topk: not a Q8_0 matrix this kernel covers (fmt %d k %d n %d ld %zu kk %d)\n",
                     m.fmt, m.k, m.n, (size_t) m.ld, kk);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    BfJob b{};
    b.w = m.raw;
    b.ld = m.ld;
    b.k = m.k;
    b.n = m.n;
    // (q8_words_a reads 4-byte aligned: rows 16-byte aligned, an even number of 32-value blocks - the head's 160)
    const bool st = (m.k / 32) % 2 == 0 && (b.ld & 3) == 0 && ((uintptr_t) m.raw & 15) == 0;
    const dim3 grid((unsigned) ((m.n + kTopkTile - 1) / kTopkTile));
    if (st) pdl_launch(q8_mv_topk_kernel<true>, grid, kThreads, 0, s, b, xq, xd, out_val, out_idx, v0, kk);
    else pdl_launch(q8_mv_topk_kernel<false>, grid, kThreads, 0, s, b, xq, xd, out_val, out_idx, v0, kk);
    check("mv_topk");
    return true;
}

// (the low-bit types ds4_iq's GEMVs take: the routed experts' and the dense matrices' beside them - Q6_K, as
//  orcarouter's mixes and maya-mm3's GGUFs hold some; a routed expert's own: expert_type_ok)
size_t type_row_bytes(int type, int64_t k) {
    if (type == kTypeMXFP4) return k % kMxBlock == 0 ? mx_row_bytes(k) : 0;
    return iq::mv_supported(type) && k % iq::block_values(type) == 0 ? iq::row_bytes(type, k) : 0;
}
int type_block(int type) { return type == kTypeMXFP4 ? kMxBlock : iq::mv_supported(type) ? iq::block_values(type) : 0; }
bool expert_type_ok(int type) { return type == kTypeMXFP4 || iq::supported(type); }
const char* type_name(int type) { return type == kTypeMXFP4 ? "MXFP4" : iq::name(type); }

namespace {
size_t row_stride(const x3::Mat& m) {   // values (BF16) or bytes (MXFP4, Q8_0, a low-bit type) a row
    if (m.ld > 0) return (size_t) m.ld;
    return m.fmt == kFmtMXFP4 ? mx_row_bytes(m.k)
           : m.fmt == kFmtQ8_0 ? q8_row_bytes(m.k)
           : m.fmt == kFmtGG   ? type_row_bytes(m.gg_type, m.k)
                               : (size_t) m.k;
}
// whether a layer's gate / up (gu) or its down is MXFP4 - these kernels - or a low-bit type (ds4_iq's)
bool mx_role(const x3::ExpertLayout& lay, bool gu) { return expert_type(lay, gu ? 0 : 2) == kTypeMXFP4; }
// a layer's low-bit gate / up (gu) or down as ds4_iq's arguments - the other role may be MXFP4, which takes these
// kernels (false: the role's types not covered - printed)
bool iq_args(const x3::ExpertLayout& lay, int n_embd, int n_ff, float limit, iq::Args& ia, const char* who, bool gu) {
    ia = iq::Args{};
    for (int r = 0; r < 3; ++r) ia.tr[r] = lay.trellis[r];
    ia.n_embd = n_embd;
    ia.n_ff = n_ff;
    ia.limit = limit;
    ia.tg = expert_type(lay, 0);
    ia.td = expert_type(lay, 2);
    ia.pexp = lane_parity_on() ? 1 : 0;
    // (a row of the role's inputs in whole blocks: 256 values, IQ4_NL's 32)
    if (gu ? ia.tg != expert_type(lay, 1) || !iq::supported(ia.tg) || n_embd % iq::block_values(ia.tg) != 0
           : !iq::supported(ia.td) || n_ff % iq::block_values(ia.td) != 0) {
        std::fprintf(stderr, "ds4 gguf %s: expert types %s / %s / %s (n_embd %d, n_ff %d) not covered\n", who,
                     type_name(expert_type(lay, 0)), type_name(expert_type(lay, 1)), type_name(expert_type(lay, 2)),
                     n_embd, n_ff);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}
// the tensor-core q8_mv's terms: whole 8-block pieces a row (16-byte chunks), the rows 16-byte aligned, 4-byte int8
// activations and scales, at most 16 columns
bool q8_tc_ok(const BfJobs& J, int nj) {
    for (int i = 0; i < nj; ++i) {
        const BfJob& b = J.j[i];
        if (b.k % 256 != 0 || b.ld % 16 != 0 || ((uintptr_t) b.w & 15) != 0 || ((uintptr_t) b.xq & 3) != 0 ||
            ((uintptr_t) b.xd & 3) != 0 || b.ncol > 16)
            return false;
    }
    return true;
}
// the tensor-core q8_mv's device: compute capability 8.0+ (cp.async, mma.sync's int8 m16n8k32), CUDA; asked once a device
bool q8_tc_dev() {
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
#if !defined(MAYA_USE_HIP)
        int major = 0;
        v = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 ? 2 : 1;
#else
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 2 : 1;
#endif
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}
template <int NC>
void mv_launch(int f, const BfJobs& J, int nj, int max_n, bool vec, cudaStream_t s) {
    const dim3 grid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
    if (f == 1) {
        if (vec) pdl_launch(mx_mv_kernel<NC, true, false>, grid, kThreads, 0, s, J);
        else pdl_launch(mx_mv_kernel<NC, false, false>, grid, kThreads, 0, s, J);
    } else if (f == 2) {   // (vec here: every row 4-byte aligned, so staged)
        // DS4_Q8MV_TC=1: the tensor-core kernel for 3..16 columns (2: also 2), the same bits; 32 rows a CTA in
        // 16-block chunks when that still gives 128+ CTAs, else 16 a CTA in 32-block chunks - the microbench's best
        // (MAYA_DS4_Q8MV_TC, else DS4_Q8MV_TC; compute capability 8.0+, CUDA - q8_tc_dev)
        static const int tc = [] {
            const char* v = std::getenv("MAYA_DS4_Q8MV_TC");
            if (v == nullptr) v = std::getenv("DS4_Q8MV_TC");
#if defined(MAYA_USE_HIP)
            return v != nullptr ? std::atoi(v) : 1;   // #1: RDNA 4 int8 WMMA on by default for NC>=4
#else
            return v != nullptr ? std::atoi(v) : 0;
#endif
        }();
        static const bool q8_r4 = !(std::getenv("DS4_Q8MV_R4") && std::atoi(std::getenv("DS4_Q8MV_R4")) == 0);
        if (vec && tc > 0 && (NC >= 4 || (tc >= 2 && NC == 2)) && q8_tc_ok(J, nj) && q8_tc_dev()) {
            if ((max_n + 31) / 32 * nj >= 128)
                pdl_launch(q8_mv_tc_kernel<NC, 2, 2, 16>, dim3((unsigned) ((max_n + 31) / 32), (unsigned) nj), 256,
                           (size_t) q8_tc_smem<2, 2, 16>(), s, J);
            else
                pdl_launch(q8_mv_tc_kernel<NC, 1, 2, 32>, dim3((unsigned) ((max_n + 15) / 16), (unsigned) nj), 256,
                           (size_t) q8_tc_smem<1, 2, 32>(), s, J);
        } else if (q8_r4 && NC <= 4 && max_n >= 32768) {
            const dim3 g4((unsigned) ((max_n + kWarps * 4 - 1) / (kWarps * 4)), (unsigned) nj);
            if (vec) pdl_launch(q8_mv_rows4_kernel<NC, true>, g4, kThreads, 0, s, J);
            else pdl_launch(q8_mv_rows4_kernel<NC, false>, g4, kThreads, 0, s, J);
        } else if (NC >= 2 && max_n >= 1024 && !(std::getenv("DS4_Q8MV_ROWS") && std::atoi(std::getenv("DS4_Q8MV_ROWS")) == 1)) {
            const dim3 g2((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
            if (vec) pdl_launch(q8_mv_rows_kernel<NC, true>, g2, kThreads, 0, s, J);
            else pdl_launch(q8_mv_rows_kernel<NC, false>, g2, kThreads, 0, s, J);
        } else if (vec) pdl_launch(q8_mv_kernel<NC, true>, grid, kThreads, 0, s, J);
        else pdl_launch(q8_mv_kernel<NC, false>, grid, kThreads, 0, s, J);
    } else {
        static const bool bf_rows = !(std::getenv("DS4_BF16_MV_ROWS") && std::atoi(std::getenv("DS4_BF16_MV_ROWS")) == 0);
        if (bf_rows && vec && NC <= 4 && max_n >= 32768) {
            const dim3 g4((unsigned) ((max_n + kWarps * 4 - 1) / (kWarps * 4)), (unsigned) nj);
            pdl_launch(bf16_mv_rows4_kernel<NC>, g4, kThreads, 0, s, J);
        } else if (bf_rows && max_n >= 256) {
            const dim3 g2((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
            if (vec) pdl_launch(bf16_mv_rows_kernel<NC, true>, g2, kThreads, 0, s, J);
            else pdl_launch(bf16_mv_rows_kernel<NC, false>, g2, kThreads, 0, s, J);
        } else if (vec) pdl_launch(bf16_mv_kernel<NC, true>, grid, kThreads, 0, s, J);
        else pdl_launch(bf16_mv_kernel<NC, false>, grid, kThreads, 0, s, J);
    }
}
void mv_set(int f, const BfJobs& J, int nj, int max_n, int max_c, bool vec, cudaStream_t s) {
    if (nj == 0) return;
    if (max_c <= 1) mv_launch<1>(f, J, nj, max_n, vec, s);
    else if (max_c <= 2) mv_launch<2>(f, J, nj, max_n, vec, s);
    else if (max_c <= 4) mv_launch<4>(f, J, nj, max_n, vec, s);
    else if (max_c <= 8) mv_launch<8>(f, J, nj, max_n, vec, s);
    else mv_launch<16>(f, J, nj, max_n, vec, s);
}
}  // namespace

x3::Mat view(const x3::Mat& m, int c0, int nc) {
    x3::Mat v = m;
    const size_t ld = row_stride(m);
    v.ld = (int) ld;
    v.raw = m.fmt != kFmtBF16 ? (const void*) ((const uint8_t*) m.raw + (size_t) c0 * ld)
                              : (const void*) ((const uint16_t*) m.raw + (size_t) c0 * ld);
    v.n = nc;
    return v;
}

bool mv(const x3::MvJob* jobs, int n, cudaStream_t s) { return mv(jobs, n, s, nullptr); }

bool mv(const x3::MvJob* jobs, int n, cudaStream_t s, const PreQ8* pre) {
    if (n <= 0 || n > x3::kMaxMvJobs) return false;
    BfJobs J[3] = {};   // the BF16 jobs, the MXFP4 ones, the Q8_0 ones: a launch each
    int nj[3] = {0, 0, 0}, max_n[3] = {0, 0, 0}, max_c[3] = {1, 1, 1};
    bool vec[3] = {true, true, true};
    iq::MvJob IJ[x3::kMaxMvJobs];   // the low-bit ones (ds4_iq: a launch a type)
    int nij = 0;
    Q8Round QR;   // (the jobs' int8 inputs: one launch before the GEMVs, an input read by several jobs rounded once)
    QR.batch = q8_batch();
    QR.share = q8_share();
    for (int i = 0; i < n; ++i) {
        const x3::MvJob& q = jobs[i];
        const x3::Mat& m = *q.m;
        if (m.fmt == kFmtGG) {   // the activations rounded to int8 (job i's rows of the scratch), then ds4_iq's GEMV
            Scratch* sc = scratch(s);
            if (sc == nullptr || m.raw == nullptr || q.xf == nullptr || q.y == nullptr || q.ncol < 1 ||
                q.ncol > x3::kMaxMvCols || m.k > kMaxQK || type_row_bytes(m.gg_type, m.k) == 0) {
                std::fprintf(stderr, "ds4 gguf mv: job %d unsupported (type %s k %d n %d)\n", i, type_name(m.gg_type), m.k,
                             m.n);
                g_errors.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            const size_t at = (size_t) i * x3::kMaxMvCols * kMaxQK;
            // (per 32: a dense matrix - the CPU lane computes only experts, so Q8_K's rounding, a scale per 256, would only
            //  lose precision here)
            iq::MvJob& b = IJ[nij++];
            if (pre != nullptr && q.xf == pre->x && m.k == pre->k && q.ncol == pre->rows &&
                (q.ncol == 1 || q.xf_cs == (size_t) m.k)) {
                b.xq = pre->q;   // #9a: reuse fused q8 output for Q5_K/Q6_K dense jobs (wq_a, wkv, wq_b, wo_b)
                b.xd = pre->d;
            } else {
                QR.add(q.xf, q.ncol > 1 ? q.xf_cs : (size_t) m.k, q.ncol, m.k, sc->mq + at, sc->md + at / 32, b.xq, b.xd,
                       s);
            }
            b.w = (const uint8_t*) m.raw;
            b.ld = row_stride(m);
            b.type = m.gg_type;
            b.k = m.k;
            b.n = m.n;
            b.ncol = q.ncol;
            b.y = q.y;
            b.ycs = q.y_cs;
            b.bias = q.bias;
            b.alpha = q.alpha;
            continue;
        }
        const int f = m.fmt == kFmtMXFP4 ? 1 : m.fmt == kFmtQ8_0 ? 2 : 0;
        if ((m.fmt != kFmtBF16 && m.fmt != kFmtMXFP4 && m.fmt != kFmtQ8_0) || m.raw == nullptr || q.xf == nullptr ||
            q.y == nullptr || q.ncol < 1 || q.ncol > x3::kMaxMvCols || m.k <= 0 || m.n <= 0 ||
            (f != 0 && m.k % kMxBlock != 0)) {
            std::fprintf(stderr, "ds4 gguf mv: job %d unsupported (fmt %d k %d n %d, %d activations)\n", i, m.fmt, m.k,
                         m.n, q.ncol);
            g_errors.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        BfJob& b = J[f].j[nj[f]++];
        b.w = m.raw;
        b.ld = row_stride(m);
        b.x = q.xf;
        b.xcs = q.xf_cs;
        b.y = q.y;
        b.ycs = q.y_cs;
        b.bias = q.bias;
        b.alpha = q.alpha;
        b.k = m.k;
        b.n = m.n;
        b.ncol = q.ncol;
        max_n[f] = std::max(max_n[f], m.n);
        max_c[f] = std::max(max_c[f], q.ncol);
        const bool xa = ((uintptr_t) b.x & 15u) == 0 && (q.ncol == 1 || b.xcs % 4 == 0);
        if (f == 2 && pre != nullptr && q.xf == pre->x && m.k == pre->k && q.ncol == pre->rows &&
            (q.ncol == 1 || q.xf_cs == (size_t) m.k)) {
            b.xq = pre->q;   // (DS4_HC_FUSE: x rounded where it was made, q8_quant_block's bits)
            b.xd = pre->d;
            vec[f] = vec[f] && b.ld % 4 == 0 && ((uintptr_t) b.w & 3u) == 0 && (m.k / 32) % 2 == 0;
        } else if (f == 2) {   // the activations rounded to int8 first (each job its own rows of the scratch)
            Scratch* sc = scratch(s);
            if (sc == nullptr || m.k > kMaxQK) {
                fail("mv: Q8_0 inputs past the scratch");
                return false;
            }
            const size_t at = (size_t) i * x3::kMaxMvCols * kMaxQK;
            QR.add(q.xf, q.ncol > 1 ? q.xf_cs : (size_t) m.k, q.ncol, m.k, sc->mq + at, sc->md + at / 32, b.xq, b.xd,
                   s);
            vec[f] = vec[f] && b.ld % 4 == 0 && ((uintptr_t) b.w & 3u) == 0 && (m.k / 32) % 2 == 0;
        } else {
            vec[f] = vec[f] && xa && (f != 0 || (m.k % 8 == 0 && b.ld % 8 == 0 && ((uintptr_t) b.w & 15u) == 0));
        }
    }
    QR.flush(s);
    for (int f = 0; f < 3; ++f) mv_set(f, J[f], nj[f], max_n[f], max_c[f], vec[f], s);
    if (nij > 0 && !iq::mv(IJ, nij, s)) {
        fail("mv: a low-bit job not covered");
        return false;
    }
    check("mv");
    return true;
}

void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (m.fmt == kFmtGG && m.raw != nullptr && !bf16) {   // (a low-bit dense matrix: ds4_iq's FP16 values of it)
        if (!iq::f16_rows(m.gg_type, (const uint8_t*) m.raw, m.k, m.n, dst, m.k, s)) fail("rows: a low-bit type not covered");
        check("rows");
        return;
    }
    if ((m.fmt != kFmtBF16 && m.fmt != kFmtQ8_0) || m.raw == nullptr) {
        fail("rows: not a BF16 or Q8_0 matrix");
        return;
    }
    const size_t ld = row_stride(m);
    const size_t total = (size_t) m.n * (size_t) m.k;
    const unsigned blocks = (unsigned) std::min<size_t>((total + 255) / 256, 65535);
    if (m.fmt == kFmtQ8_0) pdl_launch(q8_rows_kernel, blocks, 256, 0, s, (const uint8_t*) m.raw, ld, m.k, m.n, dst, bf16);
    else pdl_launch(bf16_rows_kernel, blocks, 256, 0, s, (const uint16_t*) m.raw, ld, m.k, m.n, dst, bf16);
    check("rows");
}

namespace {
// (staged when the matrix's rows are 4-byte aligned: 17 nb % 4 == 0; the blobs' offsets are)
template <int NE>
struct GateUpK {
    static void run(const MxArgs& m, dim3 grid, cudaStream_t s) {
        static const int gu_rows = [] {
            const char* e = std::getenv("DS4_MX_GU_ROWS");
            return e ? std::atoi(e) : 1;   // 0: off, 1: R=2 for NE<=4, 2: R=2 for NE<=8
        }();
        const bool st = mx_row_bytes(m.n_embd) % 4 == 0;
        if (((gu_rows == 1 && NE <= 4) || (gu_rows >= 2 && NE <= 8)) && grid.x >= 16) {
            const dim3 g2((grid.x + 1) / 2, grid.y);
            if (st) pdl_launch(mx_gate_up_rows_kernel<NE, true>, g2, kThreads, 0, s, m);
            else pdl_launch(mx_gate_up_rows_kernel<NE, false>, g2, kThreads, 0, s, m);
            return;
        }
        if (st) pdl_launch(mx_gate_up_kernel<NE, true>, grid, kThreads, 0, s, m);
        else pdl_launch(mx_gate_up_kernel<NE, false>, grid, kThreads, 0, s, m);
    }
};
template <int NE>
struct DownK {
    static void run(const MxArgs& m, dim3 grid, cudaStream_t s) {
        static const bool rows2 = !(std::getenv("DS4_MX_DN_ROWS") && std::atoi(std::getenv("DS4_MX_DN_ROWS")) == 1);
        const bool st = mx_row_bytes(m.n_ff) % 4 == 0;
        if (rows2 && grid.x >= 16) {
            const dim3 g2((grid.x + 1) / 2, grid.y);
            if (st) pdl_launch(mx_down_rows_kernel<NE, true>, g2, kThreads, 0, s, m);
            else pdl_launch(mx_down_rows_kernel<NE, false>, g2, kThreads, 0, s, m);
            return;
        }
        if (st) pdl_launch(mx_down_kernel<NE, true>, grid, kThreads, 0, s, m);
        else pdl_launch(mx_down_kernel<NE, false>, grid, kThreads, 0, s, m);
    }
};
template <template <int> class Kern>
void launch_groups(const MxArgs& m, int rows, int groups, int ne_max, cudaStream_t s) {
    const dim3 grid((unsigned) ((rows + kWarps - 1) / kWarps), (unsigned) groups);
    if (ne_max <= 1) Kern<1>::run(m, grid, s);
    else if (ne_max <= 4) Kern<4>::run(m, grid, s);
    else if (ne_max <= 8) Kern<8>::run(m, grid, s);
    else Kern<16>::run(m, grid, s);
}
MxArgs mx_args(const x3::ExpertLayout& lay, int n_embd, int n_ff, float limit) {
    MxArgs m{};
    for (int r = 0; r < 3; ++r) m.tr[r] = lay.trellis[r];
    m.n_embd = n_embd;
    m.n_ff = n_ff;
    m.limit = limit;
    m.pexp = lane_parity_on() ? 1 : 0;
    return m;
}
}  // namespace

void act_q8k(const float* x, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    q8k_quant(x, (size_t) k, rows, k, q, d, s);
    check("act_q8k");
}

void moe_gate_up(const x3::MoeArgs& a, const float* x, float* h, cudaStream_t s, const PreQ8* pre) {
    if (!mx_geometry("moe_gate_up", a.k, a.n_embd, a.n_ff) || h == nullptr) return;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return;
    const bool use_pre = pre != nullptr && x == pre->x && a.n_embd == pre->k && pre->rows >= 1;
    if (!mx_role(a.lay, true)) {
        iq::Args ia;
        if (!iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "moe_gate_up", true)) return;
        ia.plan_ptr = a.plan_ptr;
        ia.h = h;
        if (use_pre && !iq_q8k()) {
            ia.xq = pre->q; ia.xd = pre->d;
        } else {
            ia.xq = sc->xq; ia.xd = sc->xd;
            iq_act_quant(x, (size_t) a.n_embd, 1, a.n_embd, sc->xq, sc->xd, s);
        }
        iq::gate_up(ia, a.k, 1, s);
        check("moe_gate_up");
        return;
    }
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.plan_ptr = a.plan_ptr;
    m.x = x;
    m.h = h;
    if (use_pre) {
        m.xq = pre->q; m.xd = pre->d;
    } else {
        m.xq = sc->xq; m.xd = sc->xd;
        q8_quant(x, (size_t) a.n_embd, 1, a.n_embd, sc->xq, sc->xd, s);
    }
    launch_groups<GateUpK>(m, a.n_ff, a.k, 1, s);
    check("moe_gate_up");
}

void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s) {
    if (!mx_geometry("moe_down", a.k, a.n_embd, a.n_ff) || h == nullptr) return;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return;
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.plan_ptr = a.plan_ptr;
    m.h = const_cast<float*>(h);
    m.part = sc->part;
    m.hq = sc->hq;
    m.hd = sc->hd;
    const bool mx = mx_role(a.lay, false);
    (mx ? q8_quant : iq_act_quant)(h, (size_t) a.n_ff, a.k, a.n_ff, sc->hq, sc->hd, s);
    CombArgs c{};
    c.plan_ptr = a.plan_ptr;
    c.plan_w = a.plan_w;
    c.part = sc->part;
    c.cpu_part = a.cpu_part;
    c.cpu_stride = (size_t) a.n_embd;
    c.cpu_flag = a.cpu_flag;
    c.cpu_picks = a.cpu_picks;
    c.cpu_pick_stride = a.cpu_pick_stride;
    c.cpu_pmask = a.cpu_pmask;
    c.sh_out = sh_out;
    c.out = out;
    c.out_stride = (size_t) a.n_embd;
    c.k = a.k;
    c.n_embd = a.n_embd;
    static const bool fuse_dn = !(std::getenv("DS4_MX_DOWN_FUSE") && std::atoi(std::getenv("DS4_MX_DOWN_FUSE")) == 0);
    if (mx && fuse_dn) {
        const dim3 gf((unsigned) ((a.n_embd + kWarps * 2 - 1) / (kWarps * 2)), 1);
        if (mx_row_bytes(a.n_ff) % 4 == 0) pdl_launch(mx_down_combine_kernel<true>, gf, kThreads, 0, s, m, c);
        else pdl_launch(mx_down_combine_kernel<false>, gf, kThreads, 0, s, m, c);
        check("moe_down");
        return;
    }
    if (!mx) {
        iq::Args ia;
        if (!iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "moe_down", false)) return;
        ia.plan_ptr = a.plan_ptr;
        ia.part = sc->part;
        ia.hq = sc->hq;
        ia.hd = sc->hd;
        iq::down(ia, a.k, 1, s);
    } else {
        launch_groups<DownK>(m, a.n_embd, a.k, 1, s);
    }
    pdl_launch(mx_combine_kernel, dim3((unsigned) ((a.n_embd + 127) / 128), 1), 128, 0, s, c);
    check("moe_down");
}

bool win_experts(const x3::WinArgs& a, cudaStream_t s, const PreQ8* pre) {
    if (a.T < 1 || a.T > kMaxEnt || !mx_geometry("win_experts", a.k, a.n_embd, a.n_ff) || a.h == nullptr ||
        a.part == nullptr || a.out == nullptr) {
        std::fprintf(stderr, "ds4 gguf win_experts: not covered (T %d)\n", a.T);
        return false;
    }
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.grp_ptr = a.grp_ptr;
    m.grp_start = a.grp_start;
    m.grp_ent = a.grp_ent;
    m.n_groups = a.n_groups;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    m.x = a.x;
    m.x_stride = a.x_stride;
    m.h = a.h;
    m.part = a.part;
    m.xq = sc->xq;
    m.xd = sc->xd;
    m.hq = sc->hq;
    m.hd = sc->hd;
    const int groups = a.T * a.k;
    const bool mx_gu = mx_role(a.lay, true), mx_d = mx_role(a.lay, false);
    const bool use_pre = pre != nullptr && a.x == pre->x && a.n_embd == pre->k && a.T == pre->rows &&
                         (a.T == 1 || a.x_stride == (size_t) a.n_embd);
    iq::Args ia;
    if (!mx_gu || !mx_d) {
        if ((!mx_gu && !iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "win_experts", true)) ||
            (!mx_d && !iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "win_experts", false)))
            return false;
        ia.grp_ptr = a.grp_ptr;
        ia.grp_start = a.grp_start;
        ia.grp_ent = a.grp_ent;
        ia.n_groups = a.n_groups;
        ia.h = a.h;
        ia.part = a.part;
        ia.xq = sc->xq;
        ia.xd = sc->xd;
        ia.hq = sc->hq;
        ia.hd = sc->hd;
    }
    if (use_pre && (mx_gu || !iq_q8k())) {
        m.xq = pre->q; m.xd = pre->d;
        ia.xq = pre->q; ia.xd = pre->d;
    } else {
        (mx_gu ? q8_quant : iq_act_quant)(a.x, a.x_stride, a.T, a.n_embd, sc->xq, sc->xd, s);
    }
    if (mx_gu) launch_groups<GateUpK>(m, a.n_ff, groups, a.T, s);
    else iq::gate_up(ia, groups, a.T, s);
    (mx_d ? q8_quant : iq_act_quant)(a.h, (size_t) a.n_ff, a.T * 8, a.n_ff, sc->hq, sc->hd, s);
    CombArgs c{};
    c.plan_ptr = a.plan_ptr;
    c.plan_w = a.plan_w;
    c.part = a.part;
    c.cpu_part = a.cpu_part;
    c.cpu_stride = a.cpu_stride != 0 ? a.cpu_stride : (size_t) a.n_embd;
    c.cpu_flag = a.cpu_flag;
    c.cpu_picks = a.cpu_picks;
    c.cpu_pick_stride = a.cpu_pick_stride;
    c.cpu_pmask = a.cpu_pmask;
    c.sh_out = a.sh_out;
    c.out = a.out;
    c.out_stride = a.out_stride;
    c.k = a.k;
    c.n_embd = a.n_embd;
    static const bool fuse_dn = !(std::getenv("DS4_MX_DOWN_FUSE") && std::atoi(std::getenv("DS4_MX_DOWN_FUSE")) == 0);
    static const bool fuse_atom = std::getenv("DS4_MX_DOWN_ATOMIC") && std::atoi(std::getenv("DS4_MX_DOWN_ATOMIC")) != 0;
    if (mx_d && fuse_dn && a.T == 1) {
        if (a.wait_ptr != nullptr) pdl_launch(mx_wait_kernel, 1, 32, 0, s, a.wait_ptr, a.wait_val);
        const dim3 gf((unsigned) ((a.n_embd + kWarps * 2 - 1) / (kWarps * 2)), 1);
        if (mx_row_bytes(a.n_ff) % 4 == 0) pdl_launch(mx_down_combine_kernel<true>, gf, kThreads, 0, s, m, c);
        else pdl_launch(mx_down_combine_kernel<false>, gf, kThreads, 0, s, m, c);
        check("win_experts");
        return true;
    }
    if (mx_d && fuse_atom && a.T > 1 && a.wait_ptr == nullptr && a.cpu_flag == nullptr && a.cpu_pmask == nullptr) {
        if (a.sh_out != nullptr) {
            if (a.out_stride == (size_t) a.n_embd)
                cudaMemcpyAsync(a.out, a.sh_out, (size_t) a.T * a.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, s);
            else
                cudaMemcpy2DAsync(a.out, a.out_stride * sizeof(float), a.sh_out, (size_t) a.n_embd * sizeof(float),
                                  (size_t) a.n_embd * sizeof(float), (size_t) a.T, cudaMemcpyDeviceToDevice, s);
        } else {
            cudaMemsetAsync(a.out, 0, (size_t) a.T * a.out_stride * sizeof(float), s);
        }
        const dim3 g2((unsigned) ((a.n_embd + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) groups);
        const bool st = mx_row_bytes(a.n_ff) % 4 == 0;
#define MXAT_(NE) do { if (st) pdl_launch(mx_down_atomic_rows_kernel<NE, true>, g2, kThreads, 0, s, m, a.plan_w, a.out, a.out_stride);                        else pdl_launch(mx_down_atomic_rows_kernel<NE, false>, g2, kThreads, 0, s, m, a.plan_w, a.out, a.out_stride); } while (0)
        if (a.T <= 4) MXAT_(4);
        else if (a.T <= 8) MXAT_(8);
        else MXAT_(16);
#undef MXAT_
        check("win_experts");
        return true;
    }
    if (mx_d) launch_groups<DownK>(m, a.n_embd, groups, a.T, s);
    else iq::down(ia, groups, a.T, s);
    if (a.wait_ptr != nullptr) pdl_launch(mx_wait_kernel, 1, 32, 0, s, a.wait_ptr, a.wait_val);
    pdl_launch(mx_combine_kernel, dim3((unsigned) ((a.n_embd + 127) / 128), (unsigned) a.T), 128, 0, s, c);
    check("win_experts");
    return true;
}

namespace {
iq::SetArgs iq_set(const x3::SetArgs& sa) {   // a set as ds4_iq's arguments (the inputs / outputs and types to fill in)
    iq::SetArgs q;
    q.wbase = sa.wbase;
    q.stride = sa.stride;
    for (int r = 0; r < 3; ++r) q.tr[r] = sa.lay.trellis[r];
    q.bounds = sa.bounds;
    q.row0 = sa.row0;
    q.max_rows = sa.max_rows;
    q.n_exp = sa.n_exp;
    q.n_embd = sa.n_embd;
    q.n_ff = sa.n_ff;
    q.limit = sa.limit;
    q.skip_ge = sa.skip_ge;
    return q;
}
}  // namespace

void set_gate_up(const x3::SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s, const uint16_t* x16) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (!mx_geometry("set_gate_up", 1, sa.n_embd, sa.n_ff)) return;
    if (!mx_role(sa.lay, true)) {   // a low-bit gate / up: ds4_iq's sets
        iq::Args ia;
        if (!iq_args(sa.lay, sa.n_embd, sa.n_ff, sa.limit, ia, "set_gate_up", true)) return;
        iq::SetArgs q = iq_set(sa);
        q.xf = x;
        q.xh = x16;   // (the tensor-core tiles' FP16 rows; the light kernels keep xf)
        q.idx = row_idx;
        q.ldx = ldx;
        q.h = h16;
        q.ldo = ldh;
        q.tg = ia.tg;
        q.td = ia.td;
        if (!iq::set_gate_up(q, s)) fail("set_gate_up: not covered");
        check("set_gate_up");
        return;
    }
    int skip = 0;
    {   // the experts of at most 16 rows: the light kernels (each weight read once; ds4_iq.cuh), the others the tiles
        iq::SetArgs q = iq_set(sa);
        q.xf = x;
        q.idx = row_idx;
        q.ldx = ldx;
        q.h = h16;
        q.ldo = ldh;
        q.tg = q.td = kTypeMXFP4;
        if (iq::light_gate_up(q, s)) {
            if (sa.max_rows <= 16) {
                check("set_gate_up");
                return;
            }
            skip = 16;
        }
    }
    SetK k{};
    k.skip_le = skip;
    k.wbase = sa.wbase;
    k.stride = sa.stride;
    for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
    k.bounds = sa.bounds;
    k.row0 = sa.row0;
    k.n_embd = sa.n_embd;
    k.n_ff = sa.n_ff;
    k.limit = sa.limit;
    k.xf = x;
    k.idx = row_idx;
    k.xh = (const __half*) x16;
    k.ldx = ldx;
    k.h = (__half*) h16;
    k.ldo = ldh;
    k.xh_vec = x16 != nullptr && ((uintptr_t) x16 & 15) == 0 && (ldx & 7) == 0;
    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_ff / BN), (unsigned) sa.n_exp);
#if !defined(MAYA_USE_HIP)
    if (tc_ok()) pdl_launch(mx_set_tc_kernel<true>, grid, kThreads, 0, s, k);
#else
    if (fp8_set()) pdl_launch(mx_set_wmma_fp8_kernel<true>, grid, kThreads, 0, s, k);
    else if (tc_ok()) pdl_launch(mx_set_wmma_kernel<true>, grid, kThreads, 0, s, k);
#endif
    else
        pdl_launch(mx_set_kernel<true>, grid, kThreads, 0, s, k);
    check("set_gate_up");
}

void set_down(const x3::SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (!mx_geometry("set_down", 1, sa.n_embd, sa.n_ff)) return;
    if (!mx_role(sa.lay, false)) {   // a low-bit down: ds4_iq's sets
        iq::Args ia;
        if (!iq_args(sa.lay, sa.n_embd, sa.n_ff, sa.limit, ia, "set_down", false)) return;
        iq::SetArgs q = iq_set(sa);
        q.xh = h16;
        q.ldx = ldh;
        q.y = y;
        q.ldo = ldy;
        q.tg = ia.tg;
        q.td = ia.td;
        if (!iq::set_down(q, s)) fail("set_down: not covered");
        check("set_down");
        return;
    }
    int skip = 0;
    {   // (as set_gate_up's)
        iq::SetArgs q = iq_set(sa);
        q.xh = h16;
        q.ldx = ldh;
        q.y = y;
        q.ldo = ldy;
        q.tg = q.td = kTypeMXFP4;
        if (iq::light_down(q, s)) {
            if (sa.max_rows <= 16) {
                check("set_down");
                return;
            }
            skip = 16;
        }
    }
    SetK k{};
    k.skip_le = skip;
    k.wbase = sa.wbase;
    k.stride = sa.stride;
    for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
    k.bounds = sa.bounds;
    k.row0 = sa.row0;
    k.n_embd = sa.n_embd;
    k.n_ff = sa.n_ff;
    k.xh = (const __half*) h16;
    k.ldx = ldh;
    k.y = y;
    k.ldo = ldy;
    k.xh_vec = ((uintptr_t) h16 & 15) == 0 && (ldh & 7) == 0;
    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_embd / BN), (unsigned) sa.n_exp);
#if !defined(MAYA_USE_HIP)
    if (tc_ok()) pdl_launch(mx_set_tc_kernel<false>, grid, kThreads, 0, s, k);
#else
    if (fp8_set()) pdl_launch(mx_set_wmma_fp8_kernel<false>, grid, kThreads, 0, s, k);
    else if (tc_ok()) pdl_launch(mx_set_wmma_kernel<false>, grid, kThreads, 0, s, k);
#endif
    else
        pdl_launch(mx_set_kernel<false>, grid, kThreads, 0, s, k);
    check("set_down");
}

}  // namespace maya::ds4::gguf
