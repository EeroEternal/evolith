"""Offline-container SM120 GPU worker for single-GPU Qwen4-35B-A3B megakernel evolution.

Runs inside `harbor.cloud.com/sglang/sglang:v0.5.23` with `--network=none --ipc=private`
and a single visible SM120 GPU (`RTX 6000D` / `RTX 5090`). Implements four isolated subcommands:
  - `prepare`: verify SM120 capability, read-only checkpoint, and precompile SM120 CUDA `.so`
  - `observe`: profile steady-state CUDA kernels under the given policy and attribute family shares
  - `micro`: run DRAM-cold rotating-weight paired AB/BA CUDA-Graph microbenchmarks + accuracy gate
  - `abba`: run frozen-weight full-model 64-token alternating AB/BA CUDA-Graph trials
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import mmap
import os
import shutil
import struct
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CUDA_EXTENSION_NAME = "evolith_sm120_qwen4_ext_v18"

# Shared by the model hooks and the isolated component benchmark.
GEMV_MODES = {
    "sm120_gemv_mlp8": 0,
    "sm120_gemv_r1": 1,
    "sm120_gemv_r2": 2,
    "sm120_gemv_cg": 3,
}

# These isolated variants are for controlled comparisons. Each hook
# accepts only its own variant plus the historical joint modes.
GDN_GEMV_MODES = {**GEMV_MODES, "sm120_gemv_cg_gdn": GEMV_MODES["sm120_gemv_cg"]}
QSA_GEMV_MODES = {**GEMV_MODES, "sm120_gemv_cg_qsa": GEMV_MODES["sm120_gemv_cg"]}

GATED_OUTPROJ_MODES = {
    "sm120_gated_outproj_v2": 0,
    "sm120_gated_outproj_early4": 1,
}

CPP_SOURCE = r"""
void run_hc_fused(
    torch::Tensor block_out, torch::Tensor residual, torch::Tensor normed_res,
    torch::Tensor w_inject, torch::Tensor w_next_norm, torch::Tensor w_down, torch::Tensor w_up,
    torch::Tensor combined_out, torch::Tensor next_normed_out, torch::Tensor next_mixed_out,
    torch::Tensor ws_gate_partials, torch::Tensor ws_act, torch::Tensor cta_epochs, torch::Tensor barriers,
    double eps, bool do_combine_norm, torch::Tensor hw_counter);

void run_hc_2bar(
    torch::Tensor block_out, torch::Tensor residual, torch::Tensor normed_res,
    torch::Tensor w_inject, torch::Tensor w_next_norm, torch::Tensor w_down, torch::Tensor w_up,
    torch::Tensor combined_out, torch::Tensor next_normed_out, torch::Tensor next_mixed_out,
    torch::Tensor ws_act, torch::Tensor cta_epochs, torch::Tensor barriers,
    double eps, bool do_combine_norm, torch::Tensor hw_counter, bool early_up);

void run_megamoe(
    torch::Tensor x, torch::Tensor w_router, torch::Tensor w_sh_gate_up,
    torch::Tensor w_sh_down, torch::Tensor w_sh_scalar,
    torch::Tensor w13_q, torch::Tensor w13_sf, torch::Tensor a1, torch::Tensor g1,
    torch::Tensor w2_q, torch::Tensor w2_sf, torch::Tensor a2, torch::Tensor g2,
    torch::Tensor out, torch::Tensor ws_router_logits, torch::Tensor ws_sh_inter,
    torch::Tensor ws_sh_scale, torch::Tensor ws_xq, torch::Tensor ws_xs,
    torch::Tensor ws_z, torch::Tensor ws_zsf, torch::Tensor cta_epochs, torch::Tensor barriers,
    torch::Tensor hw_counter);

void run_megamoe_asymmetric(
    torch::Tensor x, torch::Tensor w_router, torch::Tensor w_sh_gate_up,
    torch::Tensor w_sh_down, torch::Tensor w_sh_scalar,
    torch::Tensor w13_q, torch::Tensor w13_sf, torch::Tensor a1, torch::Tensor g1,
    torch::Tensor w2_q, torch::Tensor w2_sf, torch::Tensor a2, torch::Tensor g2,
    torch::Tensor out, torch::Tensor ws_router_logits, torch::Tensor ws_sh_inter,
    torch::Tensor ws_sh_scale, torch::Tensor ws_xq, torch::Tensor ws_xs,
    torch::Tensor ws_z, torch::Tensor ws_zsf, torch::Tensor cta_epochs, torch::Tensor barriers,
    torch::Tensor hw_counter, bool packed);

torch::Tensor run_gemv_k2048(torch::Tensor x, torch::Tensor w, int mode, torch::Tensor hw_counter);

void run_gated_outproj(
    torch::Tensor x, torch::Tensor gate, torch::Tensor norm_w, torch::Tensor w_out,
    torch::Tensor out, double eps, int gate_mode, torch::Tensor hw_counter, int schedule);

void run_qsa_index_gemv(
    torch::Tensor x, torch::Tensor w_qk, torch::Tensor out, torch::Tensor hw_counter);
"""

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace evolith_sm120 {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ void grid_barrier_epoch(uint32_t* barrier_slot, uint32_t target) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t old;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(barrier_slot) : "memory");
        uint32_t cur;
        do {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(barrier_slot) : "memory");
        } while (cur < target);
    }
    __syncthreads();
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 af = __bfloat1622float2(ap[i]);
        float2 bf = __bfloat1622float2(bp[i]);
        s = fmaf(af.x, bf.x, s);
        s = fmaf(af.y, bf.y, s);
    }
    return s;
}

__device__ __forceinline__ uint4 ld_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

// ============================================================================
// MEGAKERNEL 1: SM120 Persistent Fused HyperConnection (Combine + Norm + Mix)
// 128 CTAs x 256 threads (MLP=4 register prefetch, monotonic per-CTA epoch)
// ============================================================================
__global__ __launch_bounds__(256) void sm120_hc_combine_norm_mix_kernel(
    const __nv_bfloat16* __restrict__ block_out,      // [2048]
    const __nv_bfloat16* __restrict__ residual,       // [8192]
    const __nv_bfloat16* __restrict__ normed_res,     // [8192]
    const __nv_bfloat16* __restrict__ w_inject,       // [4, 8192]
    const __nv_bfloat16* __restrict__ w_next_norm,    // [8192]
    const __nv_bfloat16* __restrict__ w_down,         // [256, 8192]
    const __nv_bfloat16* __restrict__ w_up,           // [8192, 256]
    __nv_bfloat16* __restrict__ combined_out,         // [8192]
    __nv_bfloat16* __restrict__ next_normed_out,      // [8192]
    __nv_bfloat16* __restrict__ next_mixed_out,       // [2048]
    float* __restrict__ ws_gate_partials,             // [32]
    __nv_bfloat16* __restrict__ ws_act,               // [256]
    uint32_t* __restrict__ cta_epochs,                // [256]: [0..127]=mix, [128..255]=comb
    uint32_t* __restrict__ barriers,                  // [3]: [0..1]=comb, [2]=mix
    float eps,
    bool do_combine_norm,
    uint32_t* __restrict__ hw_counter
) {
    constexpr int kNumCtas = 128;
    const uint32_t pid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31;

    __shared__ union {
        uint4 sx_vec[1024];
        uint4 sact_vec[32];
    } smem;
    __shared__ uint32_t s_target_mix;
    __shared__ uint32_t s_target_comb;
    __shared__ float s_reduce[16];
    __shared__ float s_gate_val, s_inv_rms_val;

    if (tid == 0) {
        if (pid == 0) atomicAdd(hw_counter, 1u);
        uint32_t ep_mix = cta_epochs[pid] + 1;
        cta_epochs[pid] = ep_mix;
        s_target_mix = ep_mix * kNumCtas;
        if (do_combine_norm) {
            uint32_t ep_comb = cta_epochs[kNumCtas + pid] + 1;
            cta_epochs[kNumCtas + pid] = ep_comb;
            s_target_comb = ep_comb * kNumCtas;
        } else {
            s_target_comb = 0u;
        }
    }
    __syncthreads();
    const uint32_t target_mix = s_target_mix;
    const uint32_t target_comb = s_target_comb;

    const __nv_bfloat16* x_norm_src = normed_res;
    if (do_combine_norm) {
        if (pid < 32) {
            const uint32_t c = pid >> 3;
            const uint32_t sp = pid & 7;
            const uint4* nr_v = reinterpret_cast<const uint4*>(normed_res) + sp * 128;
            const uint4* wi_v = reinterpret_cast<const uint4*>(w_inject + c * 8192) + sp * 128;
            float dot = 0.f;
            if (tid < 128) {
                dot = dot8_bf16(nr_v[tid], ld_nc_u4(wi_v + tid));
            }
            dot = warp_sum(dot);
            if (lane == 0 && warp < 4) s_reduce[warp] = dot;
            __syncthreads();
            if (tid == 0) {
                ws_gate_partials[c * 8 + sp] = s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3];
            }
        }
        grid_barrier_epoch(&barriers[0], target_comb);

        if (pid < 4) {
            const uint32_t c = pid;
            if (tid < 8) s_reduce[tid] = ws_gate_partials[c * 8 + tid];
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) tot += s_reduce[i];
                s_gate_val = 2.0f / (1.0f + expf(-tot * 0.25f));
            }
            __syncthreads();
            const float gate = s_gate_val;

            const uint4 rv = reinterpret_cast<const uint4*>(residual + c * 2048)[tid];
            const uint4 bv = reinterpret_cast<const uint4*>(block_out)[tid];
            const uint4 wv = reinterpret_cast<const uint4*>(w_next_norm + c * 2048)[tid];

            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 cv;
            __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&cv);
            float sq = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 rf = __bfloat1622float2(rp[i]);
                float2 bf = __bfloat1622float2(bp[i]);
                __nv_bfloat162 cb = __floats2bfloat162_rn(fmaf(gate, bf.x, rf.x), fmaf(gate, bf.y, rf.y));
                cp[i] = cb;
                float2 cf = __bfloat1622float2(cb);
                sq = fmaf(cf.x, cf.x, sq);
                sq = fmaf(cf.y, cf.y, sq);
            }
            reinterpret_cast<uint4*>(combined_out + c * 2048)[tid] = cv;
            sq = warp_sum(sq);
            if (lane == 0) s_reduce[warp] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot_sq = 0.f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot_sq += s_reduce[w];
                s_inv_rms_val = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_inv_rms_val;

            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 nv;
            __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&nv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 cf = __bfloat1622float2(cp[i]);
                float2 wf = __bfloat1622float2(wp[i]);
                np[i] = __floats2bfloat162_rn(
                    cf.x * inv_rms * (1.0f + wf.x),
                    cf.y * inv_rms * (1.0f + wf.y));
            }
            reinterpret_cast<uint4*>(next_normed_out + c * 2048)[tid] = nv;
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
        grid_barrier_epoch(&barriers[1], target_comb);
        x_norm_src = next_normed_out;
    }

    const uint4* xn_v = reinterpret_cast<const uint4*>(x_norm_src);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        smem.sx_vec[tid + p * 256] = xn_v[tid + p * 256];
    }
    __syncthreads();

    const uint32_t row_pair = warp >> 2;
    const uint32_t tid_in_row = (warp & 3) * 32 + lane;
    const uint32_t d_row = pid * 2 + row_pair;
    const uint4* wd_v = reinterpret_cast<const uint4*>(w_down + d_row * 8192);

    uint4 w0 = ld_nc_u4(wd_v + tid_in_row);
    uint4 w1 = ld_nc_u4(wd_v + tid_in_row + 128);
    uint4 w2 = ld_nc_u4(wd_v + tid_in_row + 256);
    uint4 w3 = ld_nc_u4(wd_v + tid_in_row + 384);
    uint4 w4 = ld_nc_u4(wd_v + tid_in_row + 512);
    uint4 w5 = ld_nc_u4(wd_v + tid_in_row + 640);
    uint4 w6 = ld_nc_u4(wd_v + tid_in_row + 768);
    uint4 w7 = ld_nc_u4(wd_v + tid_in_row + 896);

    float d_acc = 0.f;
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row], w0);
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row + 128], w1);
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row + 256], w2);
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row + 384], w3);
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row + 512], w4);
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row + 640], w5);
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row + 768], w6);
    d_acc += dot8_bf16(smem.sx_vec[tid_in_row + 896], w7);

    d_acc = warp_sum(d_acc);
    if (lane == 0) s_reduce[warp] = d_acc;
    __syncthreads();
    if (tid < 2) {
        float full = s_reduce[tid * 4 + 0] + s_reduce[tid * 4 + 1] +
                     s_reduce[tid * 4 + 2] + s_reduce[tid * 4 + 3];
        float a = full * 0.25f;
        ws_act[pid * 2 + tid] = __float2bfloat16(a / (1.0f + expf(-a)));
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }

    grid_barrier_epoch(&barriers[2], target_mix);

    if (tid < 32) {
        smem.sact_vec[tid] = reinterpret_cast<const uint4*>(ws_act)[tid];
    }
    __syncthreads();

    const uint32_t g = tid >> 4;
    const uint32_t sub = tid & 15;
    const uint32_t j = pid * 16 + g;
    uint4 a0 = smem.sact_vec[sub];
    uint4 a1 = smem.sact_vec[sub + 16];

    const uint4* wu0 = reinterpret_cast<const uint4*>(w_up + (0 * 2048 + j) * 256);
    const uint4* wu1 = reinterpret_cast<const uint4*>(w_up + (1 * 2048 + j) * 256);
    const uint4* wu2 = reinterpret_cast<const uint4*>(w_up + (2 * 2048 + j) * 256);
    const uint4* wu3 = reinterpret_cast<const uint4*>(w_up + (3 * 2048 + j) * 256);

    uint4 u0a = ld_nc_u4(wu0 + sub), u0b = ld_nc_u4(wu0 + sub + 16);
    uint4 u1a = ld_nc_u4(wu1 + sub), u1b = ld_nc_u4(wu1 + sub + 16);
    uint4 u2a = ld_nc_u4(wu2 + sub), u2b = ld_nc_u4(wu2 + sub + 16);
    uint4 u3a = ld_nc_u4(wu3 + sub), u3b = ld_nc_u4(wu3 + sub + 16);

    float d0 = dot8_bf16(a0, u0a) + dot8_bf16(a1, u0b);
    float d1 = dot8_bf16(a0, u1a) + dot8_bf16(a1, u1b);
    float d2 = dot8_bf16(a0, u2a) + dot8_bf16(a1, u2b);
    float d3 = dot8_bf16(a0, u3a) + dot8_bf16(a1, u3b);

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        d3 += __shfl_xor_sync(0xffffffffu, d3, off);
    }
    if (sub == 0) {
        float g0 = 1.0f / (1.0f + expf(-d0));
        float g1 = 1.0f / (1.0f + expf(-d1));
        float g2 = 1.0f / (1.0f + expf(-d2));
        float g3 = 1.0f / (1.0f + expf(-d3));
        float bsum = g0 * __bfloat162float(x_norm_src[0 * 2048 + j]) +
                     g1 * __bfloat162float(x_norm_src[1 * 2048 + j]) +
                     g2 * __bfloat162float(x_norm_src[2 * 2048 + j]) +
                     g3 * __bfloat162float(x_norm_src[3 * 2048 + j]);
        next_mixed_out[j] = __float2bfloat16(bsum * 0.25f);
    }
}

// ============================================================================
// MEGAKERNEL 2: SM120 Persistent Qwen4-MegaMoE Decode (IEEE-Exact Scaling)
// ============================================================================
__device__ __forceinline__ uint32_t fp4x2_cvt(float hi, float lo) {
    uint32_t d;
    asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ float rcp_approx_ftz(float a) {
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}
__device__ __forceinline__ void quantize16_sm120(const float* v, uint32_t& q0, uint32_t& q1, uint8_t& sf, float global) {
    float vb[16];
    float amax = 0.f;
    #pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        vb[i] = __bfloat162float(__float2bfloat16(v[i]));
        amax = fmaxf(amax, fabsf(vb[i]));
    }
    float sf_val = global * (amax * rcp_approx_ftz(6.0f));
    __nv_fp8_e4m3 f(sf_val);
    sf = f.__x;
    float dec_scale = static_cast<float>(f);
    float scale = (amax != 0.f) ? rcp_approx_ftz(dec_scale * rcp_approx_ftz(global)) : 0.f;
    q0 = 0; q1 = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        q0 |= fp4x2_cvt(vb[2 * i + 1] * scale, vb[2 * i] * scale) << (8 * i);
        q1 |= fp4x2_cvt(vb[8 + 2 * i + 1] * scale, vb[8 + 2 * i] * scale) << (8 * i);
    }
}
template <uint32_t G>
__device__ __forceinline__ uint32_t sf_index_sm120(uint32_t row, uint32_t group) {
    return (row / 128) * (128 * G) + (row % 32) * 16 + ((row % 128) / 32) * 4 + (group / 4) * 512 + group % 4;
}
__device__ __forceinline__ void mma_nvfp4_sm120(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
template <uint32_t K>
__device__ __forceinline__ void prefetch_nvfp4(uint8_t* shared, const uint8_t* weights, uint32_t tile, uint32_t step, uint32_t lane) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        uint32_t row = lane / 8 + 4 * j, col = (lane % 8) * 16;
        uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared + row * 144 + col));
        uint32_t source_col = step * 128 + col;
        uint32_t bytes = source_col < K / 2 ? 16 : 0;
        const uint8_t* src = weights + (tile + row) * (K / 2) + (bytes ? source_col : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void load_a_nvfp4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const uint8_t* shared, uint32_t lane) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(shared + (lane % 16) * 144 + (lane / 16) * 16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
}

__global__ __launch_bounds__(128) void sm120_qwen4_megamoe_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_router,
    const __nv_bfloat16* __restrict__ w_sh_gate_up,
    const __nv_bfloat16* __restrict__ w_sh_down,
    const __nv_bfloat16* __restrict__ w_sh_scalar,
    const uint8_t* __restrict__ w13_q,
    const uint8_t* __restrict__ w13_sf,
    const float* __restrict__ a1,
    const float* __restrict__ g1,
    const uint8_t* __restrict__ w2_q,
    const uint8_t* __restrict__ w2_sf,
    const float* __restrict__ a2,
    const float* __restrict__ g2,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ ws_router_logits,
    __nv_bfloat16* __restrict__ ws_sh_inter,
    float* __restrict__ ws_sh_scale,
    uint32_t* __restrict__ ws_xq,
    uint8_t* __restrict__ ws_xs,
    uint32_t* __restrict__ ws_z,
    uint8_t* __restrict__ ws_zsf,
    uint32_t* __restrict__ cta_epochs,
    uint32_t* __restrict__ barriers,
    uint32_t* __restrict__ hw_counter
) {
    constexpr uint32_t kNumCtas = 128;
    constexpr uint32_t H = 2048;
    constexpr uint32_t I = 512;
    constexpr uint32_t N1 = 1024;

    const uint32_t pid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31;

    __shared__ uint32_t s_target;
    __shared__ int32_t s_topk_ids[8];
    __shared__ float s_topk_weights[8];
    __shared__ float s_sh_scale;
    __shared__ __align__(16) uint8_t s_ws[4][2][2304];
    __shared__ union {
        uint4 sx_vec[256];
        struct {
            uint32_t xq[256];
            __align__(16) uint8_t xs[128];
            float up_vals[32];
            float gate_vals[32];
        } stg2;
        struct {
            uint32_t z[512];
            __align__(16) uint8_t zsf[256];
            uint4 sh_inter_vec[64];
            float slot_out[8][16];
        } stg3;
    } smem;

    if (tid == 0) {
        if (pid == 0) atomicAdd(hw_counter, 1u);
        uint32_t ep = cta_epochs[pid] + 1;
        cta_epochs[pid] = ep;
        s_target = ep * kNumCtas;
    }
    __syncthreads();
    const uint32_t target = s_target;

    const uint4* xv = reinterpret_cast<const uint4*>(x);
    smem.sx_vec[tid] = xv[tid];
    smem.sx_vec[tid + 128] = xv[tid + 128];
    __syncthreads();

    const uint32_t gw = pid * 4 + warp;
    {
        const uint4* wg = reinterpret_cast<const uint4*>(w_sh_gate_up + gw * H);
        const uint4* wu = reinterpret_cast<const uint4*>(w_sh_gate_up + (I + gw) * H);
        float g_acc = 0.f, u_acc = 0.f;
        #pragma unroll
        for (int base = 0; base < 256; base += 128) {
            uint4 g0 = ld_nc_u4(wg + base + lane), g1_v = ld_nc_u4(wg + base + 32 + lane);
            uint4 g2_v = ld_nc_u4(wg + base + 64 + lane), g3 = ld_nc_u4(wg + base + 96 + lane);
            uint4 u0 = ld_nc_u4(wu + base + lane), u1 = ld_nc_u4(wu + base + 32 + lane);
            uint4 u2 = ld_nc_u4(wu + base + 64 + lane), u3 = ld_nc_u4(wu + base + 96 + lane);
            g_acc += dot8_bf16(smem.sx_vec[base + lane], g0) + dot8_bf16(smem.sx_vec[base + 32 + lane], g1_v)
                   + dot8_bf16(smem.sx_vec[base + 64 + lane], g2_v) + dot8_bf16(smem.sx_vec[base + 96 + lane], g3);
            u_acc += dot8_bf16(smem.sx_vec[base + lane], u0) + dot8_bf16(smem.sx_vec[base + 32 + lane], u1)
                   + dot8_bf16(smem.sx_vec[base + 64 + lane], u2) + dot8_bf16(smem.sx_vec[base + 96 + lane], u3);
        }
        g_acc = warp_sum(g_acc);
        u_acc = warp_sum(u_acc);
        if (lane == 0) {
            float gb = __bfloat162float(__float2bfloat16(g_acc));
            float ub = __bfloat162float(__float2bfloat16(u_acc));
            ws_sh_inter[gw] = __float2bfloat16((gb / (1.0f + expf(-gb))) * ub);
        }
    }

    if (pid < 64) {
        const uint4* wr = reinterpret_cast<const uint4*>(w_router + gw * H);
        float r_acc = 0.f;
        #pragma unroll
        for (int base = 0; base < 256; base += 128) {
            uint4 r0 = ld_nc_u4(wr + base + lane), r1 = ld_nc_u4(wr + base + 32 + lane);
            uint4 r2 = ld_nc_u4(wr + base + 64 + lane), r3 = ld_nc_u4(wr + base + 96 + lane);
            r_acc += dot8_bf16(smem.sx_vec[base + lane], r0) + dot8_bf16(smem.sx_vec[base + 32 + lane], r1)
                   + dot8_bf16(smem.sx_vec[base + 64 + lane], r2) + dot8_bf16(smem.sx_vec[base + 96 + lane], r3);
        }
        r_acc = warp_sum(r_acc);
        if (lane == 0) ws_router_logits[gw] = __bfloat162float(__float2bfloat16(r_acc));
    } else if (pid == 64 && warp == 0) {
        const uint4* ws = reinterpret_cast<const uint4*>(w_sh_scalar);
        float s_acc = 0.f;
        #pragma unroll
        for (int idx = lane; idx < 256; idx += 32)
            s_acc += dot8_bf16(smem.sx_vec[idx], ld_nc_u4(ws + idx));
        s_acc = warp_sum(s_acc);
        if (lane == 0) {
            ws_sh_scale[0] = 1.0f / (1.0f + expf(-s_acc));
        }
    } else if (pid == 65) {
        const __nv_bfloat16* sx_bf16 = reinterpret_cast<const __nv_bfloat16*>(smem.sx_vec);
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(sx_bf16[tid * 16 + i]);
        uint32_t q0, q1; uint8_t sf;
        quantize16_sm120(v, q0, q1, sf, *g1);
        ws_xq[2 * tid] = q0; ws_xq[2 * tid + 1] = q1; ws_xs[tid] = sf;
    }

    grid_barrier_epoch(&barriers[0], target);

    if (warp == 0) {
        float raw_vals[8];
        float probs[8];
        float local_max = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = ws_router_logits[lane * 8 + i];
            raw_vals[i] = v; local_max = fmaxf(local_max, v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));

        float sum_exp = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { probs[i] = expf(raw_vals[i] - local_max); sum_exp += probs[i]; }
        sum_exp = warp_sum(sum_exp);
        float inv_sum = 1.0f / sum_exp;
        #pragma unroll
        for (int i = 0; i < 8; ++i) probs[i] *= inv_sum;

        float picked_sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_r = -1e38f; float best_p = 0.f; int best_idx = 999999;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane * 8 + i;
                if (raw_vals[i] > best_r || (raw_vals[i] == best_r && idx < best_idx)) {
                    best_r = raw_vals[i]; best_p = probs[i]; best_idx = idx;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float oraw = __shfl_xor_sync(0xffffffffu, best_r, off);
                float oprob = __shfl_xor_sync(0xffffffffu, best_p, off);
                int oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
                if (oraw > best_r || (oraw == best_r && oi < best_idx)) {
                    best_r = oraw; best_p = oprob; best_idx = oi;
                }
            }
            if (lane == 0) { s_topk_ids[k] = best_idx; s_topk_weights[k] = best_p; picked_sum += best_p; }
            if ((best_idx >> 3) == int(lane)) raw_vals[best_idx & 7] = -1e38f;
        }
        if (lane == 0) {
            float inv_p = (picked_sum > 0.f) ? (1.0f / picked_sum) : 1.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_topk_weights[k] *= inv_p;
            s_sh_scale = ws_sh_scale[0];
        }
    }
    smem.stg2.xq[tid] = ws_xq[tid];
    smem.stg2.xq[tid + 128] = ws_xq[tid + 128];
    smem.stg2.xs[tid] = ws_xs[tid];
    __syncthreads();

    const uint32_t slot = pid >> 4;
    const uint32_t sub_cta = pid & 15;
    const uint32_t expert = static_cast<uint32_t>(s_topk_ids[slot]);
    const uint32_t is_gate = warp >> 1;
    const uint32_t half_w = warp & 1;
    const uint32_t tile1 = is_gate * I + sub_cta * 32 + half_w * 16;

    const uint8_t* weights1 = w13_q + static_cast<size_t>(expert) * N1 * (H / 2);
    const uint8_t* scales1 = w13_sf + static_cast<size_t>(expert) * N1 * (H / 16);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    #pragma unroll
    for (uint32_t stage = 0; stage < 2; ++stage)
        prefetch_nvfp4<H>(s_ws[warp][stage], weights1, tile1, stage, lane);

    #pragma unroll 1
    for (uint32_t base = 0; base < H; base += 256) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        #pragma unroll
        for (uint32_t inner = 0; inner < 256; inner += 64) {
            uint32_t k = base + inner;
            uint32_t a0_r, a1_r, a2_r, a3_r;
            load_a_nvfp4(a0_r, a1_r, a2_r, a3_r, s_ws[warp][(base / 256) % 2] + inner / 2, lane);
            uint32_t sa = *reinterpret_cast<const uint32_t*>(
                scales1 + sf_index_sm120<H / 16>(tile1 + lane / 4 + (lane % 2) * 8, k / 16));
            uint32_t sb = *reinterpret_cast<const uint32_t*>(smem.stg2.xs + k / 16);
            mma_nvfp4_sm120(
                d0, d1, d2, d3, a0_r, a1_r, a2_r, a3_r,
                smem.stg2.xq[k / 8 + lane % 4], smem.stg2.xq[k / 8 + lane % 4 + 4], sa, sb);
        }
        __syncwarp();
        if (base + 512 < H + 256)
            prefetch_nvfp4<H>(s_ws[warp][(base / 256) % 2], weights1, tile1, base / 256 + 2, lane);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    const float alpha1 = a1[expert];
    if (lane % 4 == 0) {
        uint32_t r_off = half_w * 16 + (lane >> 2);
        float v0 = __bfloat162float(__float2bfloat16(d0 * alpha1));
        float v1 = __bfloat162float(__float2bfloat16(d2 * alpha1));
        if (is_gate == 0) {
            smem.stg2.up_vals[r_off] = v0;
            smem.stg2.up_vals[r_off + 8] = v1;
        } else {
            smem.stg2.gate_vals[r_off] = v0;
            smem.stg2.gate_vals[r_off + 8] = v1;
        }
    }
    __syncthreads();

    if (tid < 32) {
        float g_v = smem.stg2.gate_vals[tid];
        float u_v = smem.stg2.up_vals[tid];
        smem.stg2.up_vals[tid] = (g_v / (1.0f + expf(-g_v))) * u_v;
    }
    __syncthreads();

    if (tid < 2) {
        uint32_t q0, q1; uint8_t sf;
        quantize16_sm120(&smem.stg2.up_vals[tid * 16], q0, q1, sf, *g2);
        uint32_t qoff = slot * (I / 8) + sub_cta * 4 + tid * 2;
        ws_z[qoff] = q0; ws_z[qoff + 1] = q1;
        smem.stg2.xs[tid] = sf;
    }
    __syncthreads();
    if (tid == 0) {
        uint16_t packed_sf = static_cast<uint16_t>(smem.stg2.xs[0]) |
                             (static_cast<uint16_t>(smem.stg2.xs[1]) << 8);
        reinterpret_cast<uint16_t*>(ws_zsf)[slot * (I / 32) + sub_cta] = packed_sf;
    }

    grid_barrier_epoch(&barriers[1], target);

    #pragma unroll
    for (int idx = tid; idx < 512; idx += 128)
        smem.stg3.z[idx] = ws_z[idx];
    if (tid < 64) {
        reinterpret_cast<uint32_t*>(smem.stg3.zsf)[tid] = reinterpret_cast<const uint32_t*>(ws_zsf)[tid];
        smem.stg3.sh_inter_vec[tid] = reinterpret_cast<const uint4*>(ws_sh_inter)[tid];
    }
    __syncthreads();

    const uint32_t out_tile = pid * 16;

    #pragma unroll
    for (int e_iter = 0; e_iter < 2; ++e_iter) {
        const uint32_t r_slot = warp * 2 + e_iter;
        const uint32_t r_exp = static_cast<uint32_t>(s_topk_ids[r_slot]);
        const float alpha2 = a2[r_exp];
        const uint8_t* weights2 = w2_q + static_cast<size_t>(r_exp) * H * (I / 2);
        const uint8_t* scales2 = w2_sf + static_cast<size_t>(r_exp) * H * (I / 16);
        const uint32_t* z_slot = smem.stg3.z + r_slot * (I / 8);
        const uint8_t* zs_slot = smem.stg3.zsf + r_slot * (I / 16);

        prefetch_nvfp4<I>(s_ws[warp][0], weights2, out_tile, 0, lane);
        prefetch_nvfp4<I>(s_ws[warp][1], weights2, out_tile, 1, lane);

        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
        #pragma unroll
        for (uint32_t stage = 0; stage < 2; ++stage) {
            if (stage == 0) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            uint32_t base = stage * 256;
            #pragma unroll
            for (uint32_t inner = 0; inner < 256; inner += 64) {
                uint32_t k = base + inner;
                uint32_t a0_r, a1_r, a2_r, a3_r;
                load_a_nvfp4(a0_r, a1_r, a2_r, a3_r, s_ws[warp][stage] + inner / 2, lane);
                uint32_t sa = *reinterpret_cast<const uint32_t*>(
                    scales2 + sf_index_sm120<I / 16>(out_tile + lane / 4 + (lane % 2) * 8, k / 16));
                uint32_t sb = *reinterpret_cast<const uint32_t*>(zs_slot + k / 16);
                mma_nvfp4_sm120(
                    f0, f1, f2, f3, a0_r, a1_r, a2_r, a3_r,
                    z_slot[k / 8 + lane % 4], z_slot[k / 8 + lane % 4 + 4], sa, sb);
            }
            __syncwarp();
        }
        if (lane % 4 == 0) {
            smem.stg3.slot_out[r_slot][lane >> 2] = __bfloat162float(__float2bfloat16(f0 * alpha2));
            smem.stg3.slot_out[r_slot][(lane >> 2) + 8] = __bfloat162float(__float2bfloat16(f2 * alpha2));
        }
    }

    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t row_in_tile = warp * 4 + r;
        const uint4* wsd_v = reinterpret_cast<const uint4*>(w_sh_down + (out_tile + row_in_tile) * I);
        uint4 sd0 = ld_nc_u4(wsd_v + lane);
        uint4 sd1 = ld_nc_u4(wsd_v + lane + 32);
        float sh_dot = dot8_bf16(smem.stg3.sh_inter_vec[lane], sd0)
                     + dot8_bf16(smem.stg3.sh_inter_vec[lane + 32], sd1);
        sh_dot = warp_sum(sh_dot);
        if (lane == 0) {
            float sh_bf = __bfloat162float(__float2bfloat16(sh_dot));
            float routed_val = 0.f;
            #pragma unroll
            for (int k_idx = 0; k_idx < 8; ++k_idx) {
                routed_val += s_topk_weights[k_idx] * smem.stg3.slot_out[k_idx][row_in_tile];
            }
            float routed_bf = __bfloat162float(__float2bfloat16(routed_val));
            out[out_tile + row_in_tile] = __float2bfloat16(routed_bf + sh_bf * s_sh_scale);
        }
    }
}

// ============================================================================
// KERNEL 3: SM120 MLP=4 Streaming BF16 GEMV (K=2048)
// ============================================================================
// The weights stream once per token. The CG variant bypasses L1 for
// these loads, keeping activation staging and FP32 accumulation unchanged.
template <bool CacheGlobal>
__device__ __forceinline__ uint4 load_gemv_weight(const uint4* ptr) {
    if constexpr (!CacheGlobal) return ld_nc_u4(ptr);
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

template <int RowsPerWarp, bool CacheGlobal = false>
__global__ __launch_bounds__(256) void sm120_bf16_gemv_k2048_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N,
    uint32_t* __restrict__ hw_counter
) {
    __shared__ uint4 sx_vec[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31;
    if (blockIdx.x == 0 && tid == 0) atomicAdd(hw_counter, 1u);
    sx_vec[tid] = reinterpret_cast<const uint4*>(x)[tid];
    __syncthreads();

    const int row_base = (blockIdx.x * 8 + warp) * RowsPerWarp;
    if (row_base >= N) return;
    float acc[RowsPerWarp];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) acc[r] = 0.f;

    #pragma unroll
    for (int base = 0; base < 256; base += 128) {
        uint4 x0 = sx_vec[base + lane], x1 = sx_vec[base + 32 + lane];
        uint4 x2 = sx_vec[base + 64 + lane], x3 = sx_vec[base + 96 + lane];
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            if (row_base + r < N) {
                const uint4* wr = reinterpret_cast<const uint4*>(w + (row_base + r) * 2048);
                uint4 w0 = load_gemv_weight<CacheGlobal>(wr + base + lane), w1 = load_gemv_weight<CacheGlobal>(wr + base + 32 + lane);
                uint4 w2 = load_gemv_weight<CacheGlobal>(wr + base + 64 + lane), w3 = load_gemv_weight<CacheGlobal>(wr + base + 96 + lane);
                acc[r] += dot8_bf16(x0, w0) + dot8_bf16(x1, w1) + dot8_bf16(x2, w2) + dot8_bf16(x3, w3);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        float s = warp_sum(acc[r]);
        if (lane == 0 && row_base + r < N) out[row_base + r] = __float2bfloat16(s);
    }
}

// ============================================================================
// MEGAKERNEL 4 (Gen-2): SM120 2-Barrier HyperConnection (MLP=4 Stage 1, No Gate-Partials Barrier)
// ============================================================================
template<bool EarlyUp>
__global__ __launch_bounds__(256) void sm120_hc_2bar_kernel(
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ normed_res,
    const __nv_bfloat16* __restrict__ w_inject,
    const __nv_bfloat16* __restrict__ w_next_norm,
    const __nv_bfloat16* __restrict__ w_down,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ combined_out,
    __nv_bfloat16* __restrict__ next_normed_out,
    __nv_bfloat16* __restrict__ next_mixed_out,
    __nv_bfloat16* __restrict__ ws_act,
    uint32_t* __restrict__ cta_epochs,
    uint32_t* __restrict__ barriers,
    float eps,
    bool do_combine_norm,
    uint32_t* __restrict__ hw_counter
) {
    constexpr int kNumCtas = 128;
    const uint32_t pid = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ union { uint4 sx_vec[1024]; uint4 sact_vec[32]; } smem;
    // Keep normalized residuals live in sx_vec through the final mix.
    // The original schedule aliases this storage after barrier 2.
    __shared__ uint4 separate_act[EarlyUp ? 32 : 1];
    __shared__ uint32_t s_target_mix, s_target_comb;
    __shared__ float s_reduce[32];
    __shared__ float s_gate_val, s_inv_rms_val;

    if (tid == 0) {
        if (pid == 0) atomicAdd(hw_counter, 1u);
        uint32_t ep_mix = cta_epochs[pid] + 1;
        cta_epochs[pid] = ep_mix;
        s_target_mix = ep_mix * kNumCtas;
        if (do_combine_norm) {
            uint32_t ep_c = cta_epochs[kNumCtas + pid] + 1;
            cta_epochs[kNumCtas + pid] = ep_c;
            s_target_comb = ep_c * kNumCtas;
        } else {
            s_target_comb = 0u;
        }
    }
    __syncthreads();
    const uint32_t target_mix = s_target_mix, target_comb = s_target_comb;
    const __nv_bfloat16* x_norm_src = normed_res;

    if (do_combine_norm) {
        if (pid < 4) {
            const uint32_t c = pid;
            const uint32_t half = warp >> 2;       // 0 for warps 0..3, 1 for warps 4..7
            const uint32_t sub_w = warp & 3;       // 0..3
            const uint32_t t128 = tid & 127;       // 0..127
            const uint32_t idx0 = (half + 0) * 128 + t128;
            const uint32_t idx1 = (half + 2) * 128 + t128;
            const uint32_t idx2 = (half + 4) * 128 + t128;
            const uint32_t idx3 = (half + 6) * 128 + t128;
            const uint4* nr_v = reinterpret_cast<const uint4*>(normed_res);
            const uint4* wi_v = reinterpret_cast<const uint4*>(w_inject + c * 8192);
            uint4 i0 = ld_nc_u4(wi_v + idx0), i1 = ld_nc_u4(wi_v + idx1);
            uint4 i2 = ld_nc_u4(wi_v + idx2), i3 = ld_nc_u4(wi_v + idx3);
            uint4 n0 = nr_v[idx0], n1 = nr_v[idx1], n2 = nr_v[idx2], n3 = nr_v[idx3];
            const uint4 rv = reinterpret_cast<const uint4*>(residual + c * 2048)[tid];
            const uint4 bv = reinterpret_cast<const uint4*>(block_out)[tid];
            const uint4 wv = reinterpret_cast<const uint4*>(w_next_norm + c * 2048)[tid];

            float d0 = warp_sum(dot8_bf16(n0, i0));
            float d1 = warp_sum(dot8_bf16(n1, i1));
            float d2 = warp_sum(dot8_bf16(n2, i2));
            float d3 = warp_sum(dot8_bf16(n3, i3));
            if (lane == 0) {
                s_reduce[(half + 0) * 4 + sub_w] = d0;
                s_reduce[(half + 2) * 4 + sub_w] = d1;
                s_reduce[(half + 4) * 4 + sub_w] = d2;
                s_reduce[(half + 6) * 4 + sub_w] = d3;
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                #pragma unroll
                for (int sp = 0; sp < 8; ++sp) {
                    tot += (s_reduce[sp * 4 + 0] + s_reduce[sp * 4 + 1] +
                            s_reduce[sp * 4 + 2] + s_reduce[sp * 4 + 3]);
                }
                s_gate_val = 2.0f / (1.0f + expf(-tot * 0.25f));
            }
            __syncthreads();
            const float gate = s_gate_val;
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 cv;
            __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&cv);
            float sq = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 rf = __bfloat1622float2(rp[i]), bf = __bfloat1622float2(bp[i]);
                __nv_bfloat162 cb = __floats2bfloat162_rn(fmaf(gate, bf.x, rf.x), fmaf(gate, bf.y, rf.y));
                cp[i] = cb;
                float2 cf = __bfloat1622float2(cb);
                sq = fmaf(cf.x, cf.x, sq);
                sq = fmaf(cf.y, cf.y, sq);
            }
            reinterpret_cast<uint4*>(combined_out + c * 2048)[tid] = cv;
            sq = warp_sum(sq);
            if (lane == 0) s_reduce[warp] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot_sq = 0.f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot_sq += s_reduce[w];
                s_inv_rms_val = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_inv_rms_val;
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 nv;
            __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&nv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 cf = __bfloat1622float2(cp[i]), wf = __bfloat1622float2(wp[i]);
                np[i] = __floats2bfloat162_rn(cf.x * inv_rms * (1.0f + wf.x), cf.y * inv_rms * (1.0f + wf.y));
            }
            reinterpret_cast<uint4*>(next_normed_out + c * 2048)[tid] = nv;
            // Flush all 8 producer warps' global writes to L2 before CTA bar.sync -> GPU atomic release!
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
        grid_barrier_epoch(&barriers[0], target_comb);
        x_norm_src = next_normed_out;
    }

    const uint4* xn_v = reinterpret_cast<const uint4*>(x_norm_src);
    #pragma unroll
    for (int p = 0; p < 4; ++p) smem.sx_vec[tid + p * 256] = xn_v[tid + p * 256];
    __syncthreads();

    const uint32_t row_pair = warp >> 2, tid_in_row = (warp & 3) * 32 + lane, d_row = pid * 2 + row_pair;
    const uint4* wd_v = reinterpret_cast<const uint4*>(w_down + d_row * 8192);
    uint4 w0 = ld_nc_u4(wd_v + tid_in_row), w1 = ld_nc_u4(wd_v + tid_in_row + 128);
    uint4 w2 = ld_nc_u4(wd_v + tid_in_row + 256), w3 = ld_nc_u4(wd_v + tid_in_row + 384);
    uint4 w4 = ld_nc_u4(wd_v + tid_in_row + 512), w5 = ld_nc_u4(wd_v + tid_in_row + 640);
    uint4 w6 = ld_nc_u4(wd_v + tid_in_row + 768), w7 = ld_nc_u4(wd_v + tid_in_row + 896);

    // Overlap immutable up weights with the down dot product. Only the
    // activations depend on the second grid barrier.
    const uint32_t g = tid >> 4, sub = tid & 15, j = pid * 16 + g;
    const uint4* wu0 = reinterpret_cast<const uint4*>(w_up + (0 * 2048 + j) * 256);
    const uint4* wu1 = reinterpret_cast<const uint4*>(w_up + (1 * 2048 + j) * 256);
    const uint4* wu2 = reinterpret_cast<const uint4*>(w_up + (2 * 2048 + j) * 256);
    const uint4* wu3 = reinterpret_cast<const uint4*>(w_up + (3 * 2048 + j) * 256);
    uint4 u0a, u0b, u1a, u1b, u2a, u2b, u3a, u3b;
    auto load_up = [&]() {
        u0a = ld_nc_u4(wu0 + sub); u0b = ld_nc_u4(wu0 + sub + 16);
        u1a = ld_nc_u4(wu1 + sub); u1b = ld_nc_u4(wu1 + sub + 16);
        u2a = ld_nc_u4(wu2 + sub); u2b = ld_nc_u4(wu2 + sub + 16);
        u3a = ld_nc_u4(wu3 + sub); u3b = ld_nc_u4(wu3 + sub + 16);
    };
    if constexpr (EarlyUp) load_up();

    float d_acc = dot8_bf16(smem.sx_vec[tid_in_row], w0) + dot8_bf16(smem.sx_vec[tid_in_row + 128], w1)
                + dot8_bf16(smem.sx_vec[tid_in_row + 256], w2) + dot8_bf16(smem.sx_vec[tid_in_row + 384], w3)
                + dot8_bf16(smem.sx_vec[tid_in_row + 512], w4) + dot8_bf16(smem.sx_vec[tid_in_row + 640], w5)
                + dot8_bf16(smem.sx_vec[tid_in_row + 768], w6) + dot8_bf16(smem.sx_vec[tid_in_row + 896], w7);
    d_acc = warp_sum(d_acc);
    if (lane == 0) s_reduce[warp] = d_acc;
    __syncthreads();
    if (tid < 2) {
        float full = s_reduce[tid * 4 + 0] + s_reduce[tid * 4 + 1] + s_reduce[tid * 4 + 2] + s_reduce[tid * 4 + 3];
        float a = full * 0.25f;
        ws_act[pid * 2 + tid] = __float2bfloat16(a / (1.0f + expf(-a)));
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    grid_barrier_epoch(&barriers[1], target_mix);

    uint4* activations = EarlyUp ? separate_act : smem.sact_vec;
    if (tid < 32) activations[tid] = reinterpret_cast<const uint4*>(ws_act)[tid];
    __syncthreads();
    uint4 a0 = activations[sub], a1 = activations[sub + 16];
    if constexpr (!EarlyUp) load_up();
    float d0 = dot8_bf16(a0, u0a) + dot8_bf16(a1, u0b), d1 = dot8_bf16(a0, u1a) + dot8_bf16(a1, u1b);
    float d2 = dot8_bf16(a0, u2a) + dot8_bf16(a1, u2b), d3 = dot8_bf16(a0, u3a) + dot8_bf16(a1, u3b);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        d3 += __shfl_xor_sync(0xffffffffu, d3, off);
    }
    if (sub == 0) {
        float g0 = 1.0f / (1.0f + expf(-d0)), g1 = 1.0f / (1.0f + expf(-d1));
        float g2 = 1.0f / (1.0f + expf(-d2)), g3 = 1.0f / (1.0f + expf(-d3));
        const auto* mix_src = EarlyUp
            ? reinterpret_cast<const __nv_bfloat16*>(smem.sx_vec) : x_norm_src;
        float bsum = g0 * __bfloat162float(mix_src[0 * 2048 + j]) + g1 * __bfloat162float(mix_src[1 * 2048 + j]) +
                     g2 * __bfloat162float(mix_src[2 * 2048 + j]) + g3 * __bfloat162float(mix_src[3 * 2048 + j]);
        next_mixed_out[j] = __float2bfloat16(bsum * 0.25f);
    }
}

// ============================================================================
// MEGAKERNEL 5 (Gen-2): SM120 152-CTA Asymmetric Producer-Consumer Qwen4-MegaMoE
// 128 Routed CTAs (16 KB Stage-1 critical path) + 24 Dedicated Shared-Expert CTAs
// ============================================================================
template<bool Packed>
__global__ __launch_bounds__(128) void sm120_qwen4_megamoe_asymmetric_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_router,
    const __nv_bfloat16* __restrict__ w_sh_gate_up,
    const __nv_bfloat16* __restrict__ w_sh_down,
    const __nv_bfloat16* __restrict__ w_sh_scalar,
    const uint8_t* __restrict__ w13_q,
    const uint8_t* __restrict__ w13_sf,
    const float* __restrict__ a1,
    const float* __restrict__ g1,
    const uint8_t* __restrict__ w2_q,
    const uint8_t* __restrict__ w2_sf,
    const float* __restrict__ a2,
    const float* __restrict__ g2,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ ws_router_logits,
    __nv_bfloat16* __restrict__ ws_sh_inter,
    float* __restrict__ ws_sh_scale,
    uint32_t* __restrict__ ws_xq,
    uint8_t* __restrict__ ws_xs,
    uint32_t* __restrict__ ws_z,
    uint8_t* __restrict__ ws_zsf,
    uint32_t* __restrict__ cta_epochs,
    uint32_t* __restrict__ barriers,
    uint32_t* __restrict__ hw_counter
) {
    constexpr uint32_t kRouteCtas = 128, kTotalCtas = 152, H = 2048, I = 512, N1 = 1024;
    const uint32_t pid = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_target_128, s_target_152;
    __shared__ int32_t s_topk_ids[8];
    __shared__ float s_topk_weights[8];
    __shared__ float s_sh_scale;
    __shared__ float s_gu[4];
    __shared__ __align__(16) uint8_t s_ws[4][2][2304];
    __shared__ union {
        uint4 sx_vec[256];
        struct { uint32_t xq[256]; __align__(16) uint8_t xs[128]; float up_vals[32]; float gate_vals[32]; } stg2;
        struct { uint32_t z[512]; __align__(16) uint8_t zsf[256]; uint4 sh_inter_vec[64]; float slot_out[8][16]; } stg3;
    } smem;

    if (tid == 0) {
        if (pid == 0) atomicAdd(hw_counter, 1u);
        uint32_t ep = cta_epochs[pid] + 1;
        cta_epochs[pid] = ep;
        s_target_128 = ep * kRouteCtas;
        s_target_152 = ep * kTotalCtas;
    }
    __syncthreads();
    const uint32_t target_128 = s_target_128, target_152 = s_target_152;

    const uint4* xv = reinterpret_cast<const uint4*>(x);
    smem.sx_vec[tid] = xv[tid];
    smem.sx_vec[tid + 128] = xv[tid + 128];
    __syncthreads();

    if (pid >= kRouteCtas) {
        const uint32_t sh_w = (pid - kRouteCtas) * 4 + warp;
        #pragma unroll 1
        for (uint32_t m = 0; m < 4; ++m) {
            const uint32_t row = 128 + sh_w * 4 + m;
            const uint4* wg = reinterpret_cast<const uint4*>(w_sh_gate_up + row * H);
            const uint4* wu = reinterpret_cast<const uint4*>(w_sh_gate_up + (I + row) * H);
            float g_acc = 0.f, u_acc = 0.f;
            #pragma unroll
            for (int base = 0; base < 256; base += 128) {
                uint4 g0 = ld_nc_u4(wg + base + lane), g1_v = ld_nc_u4(wg + base + 32 + lane);
                uint4 g2_v = ld_nc_u4(wg + base + 64 + lane), g3 = ld_nc_u4(wg + base + 96 + lane);
                uint4 u0 = ld_nc_u4(wu + base + lane), u1 = ld_nc_u4(wu + base + 32 + lane);
                uint4 u2 = ld_nc_u4(wu + base + 64 + lane), u3 = ld_nc_u4(wu + base + 96 + lane);
                g_acc += dot8_bf16(smem.sx_vec[base + lane], g0) + dot8_bf16(smem.sx_vec[base + 32 + lane], g1_v)
                       + dot8_bf16(smem.sx_vec[base + 64 + lane], g2_v) + dot8_bf16(smem.sx_vec[base + 96 + lane], g3);
                u_acc += dot8_bf16(smem.sx_vec[base + lane], u0) + dot8_bf16(smem.sx_vec[base + 32 + lane], u1)
                       + dot8_bf16(smem.sx_vec[base + 64 + lane], u2) + dot8_bf16(smem.sx_vec[base + 96 + lane], u3);
            }
            g_acc = warp_sum(g_acc);
            u_acc = warp_sum(u_acc);
            if (lane == 0) {
                float gb = __bfloat162float(__float2bfloat16(g_acc));
                float ub = __bfloat162float(__float2bfloat16(u_acc));
                ws_sh_inter[row] = __float2bfloat16((gb / (1.0f + expf(-gb))) * ub);
            }
        }
        if (pid == kTotalCtas - 1 && warp == 0) {
            const uint4* ws = reinterpret_cast<const uint4*>(w_sh_scalar);
            float s_acc = 0.f;
            #pragma unroll
            for (int idx = lane; idx < 256; idx += 32)
                s_acc += dot8_bf16(smem.sx_vec[idx], ld_nc_u4(ws + idx));
            s_acc = warp_sum(s_acc);
            if (lane == 0) ws_sh_scale[0] = 1.0f / (1.0f + expf(-s_acc));
        }
        if (lane == 0) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        grid_barrier_epoch(&barriers[1], target_152);
        return;
    }

    if (pid < 64) {
        const uint32_t gw = pid * 4 + warp;
        const uint4* wr = reinterpret_cast<const uint4*>(w_router + gw * H);
        float r_acc = 0.f;
        #pragma unroll
        for (int base = 0; base < 256; base += 128) {
            uint4 r0 = ld_nc_u4(wr + base + lane), r1 = ld_nc_u4(wr + base + 32 + lane);
            uint4 r2 = ld_nc_u4(wr + base + 64 + lane), r3 = ld_nc_u4(wr + base + 96 + lane);
            r_acc += dot8_bf16(smem.sx_vec[base + lane], r0) + dot8_bf16(smem.sx_vec[base + 32 + lane], r1)
                   + dot8_bf16(smem.sx_vec[base + 64 + lane], r2) + dot8_bf16(smem.sx_vec[base + 96 + lane], r3);
        }
        r_acc = warp_sum(r_acc);
        if (lane == 0) {
            ws_router_logits[gw] = __bfloat162float(__float2bfloat16(r_acc));
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
    } else {
        const uint32_t lcta = pid - 64;
        const uint32_t sh_row = lcta * 2 + (warp >> 1);
        const uint32_t is_up = warp & 1;
        const uint4* wp = reinterpret_cast<const uint4*>(w_sh_gate_up + (is_up * I + sh_row) * H);
        float acc = 0.f;
        #pragma unroll
        for (int base = 0; base < 256; base += 128) {
            uint4 v0 = ld_nc_u4(wp + base + lane), v1 = ld_nc_u4(wp + base + 32 + lane);
            uint4 v2 = ld_nc_u4(wp + base + 64 + lane), v3 = ld_nc_u4(wp + base + 96 + lane);
            acc += dot8_bf16(smem.sx_vec[base + lane], v0) + dot8_bf16(smem.sx_vec[base + 32 + lane], v1)
                 + dot8_bf16(smem.sx_vec[base + 64 + lane], v2) + dot8_bf16(smem.sx_vec[base + 96 + lane], v3);
        }
        acc = warp_sum(acc);
        if (lane == 0) s_gu[warp] = __bfloat162float(__float2bfloat16(acc));
        if (pid == 64) {
            const __nv_bfloat16* sx_bf16 = reinterpret_cast<const __nv_bfloat16*>(smem.sx_vec);
            float v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(sx_bf16[tid * 16 + i]);
            uint32_t q0, q1;
            uint8_t sf;
            quantize16_sm120(v, q0, q1, sf, *g1);
            ws_xq[2 * tid] = q0;
            ws_xq[2 * tid + 1] = q1;
            ws_xs[tid] = sf;
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
        __syncthreads();
        if (tid < 2) {
            float gb = s_gu[tid * 2], ub = s_gu[tid * 2 + 1];
            ws_sh_inter[lcta * 2 + tid] = __float2bfloat16((gb / (1.0f + expf(-gb))) * ub);
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
    }

    grid_barrier_epoch(&barriers[0], target_128);

    if (warp == 0) {
        float raw_vals[8], probs[8], local_max = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = ws_router_logits[lane * 8 + i];
            raw_vals[i] = v;
            local_max = fmaxf(local_max, v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        float sum_exp = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            probs[i] = expf(raw_vals[i] - local_max);
            sum_exp += probs[i];
        }
        sum_exp = warp_sum(sum_exp);
        float inv_sum = 1.0f / sum_exp;
        #pragma unroll
        for (int i = 0; i < 8; ++i) probs[i] *= inv_sum;
        float picked_sum = 0.f;
        if constexpr (Packed) {
            // Router outputs are already rounded to BF16. Sort by ordered
            // BF16 bits, then by descending complement of the expert ID.
            // Normalize signed zero so ties always prefer the smaller ID.
            uint32_t keys[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t bits = raw_vals[i] == 0.f ? 0u : __float_as_uint(raw_vals[i]) >> 16;
                uint32_t rank = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
                keys[i] = (rank << 8) | (255u - (lane * 8 + i));
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t local = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) local = max(local, keys[i]);
                uint32_t winner = __reduce_max_sync(0xffffffffu, local);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (keys[i] == winner) keys[i] = 0;
                }
                uint32_t idx = 255u - (winner & 255u);
                float p = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if ((idx & 7u) == i) p = probs[i];
                }
                p = __shfl_sync(0xffffffffu, p, idx >> 3);
                if (lane == 0) {
                    s_topk_ids[k] = idx;
                    s_topk_weights[k] = p;
                    picked_sum += p;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float best_r = -1e38f, best_p = 0.f;
                int best_idx = 999999;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane * 8 + i;
                    if (raw_vals[i] > best_r || (raw_vals[i] == best_r && idx < best_idx)) {
                        best_r = raw_vals[i];
                        best_p = probs[i];
                        best_idx = idx;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float oraw = __shfl_xor_sync(0xffffffffu, best_r, off);
                    float oprob = __shfl_xor_sync(0xffffffffu, best_p, off);
                    int oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
                    if (oraw > best_r || (oraw == best_r && oi < best_idx)) {
                        best_r = oraw;
                        best_p = oprob;
                        best_idx = oi;
                    }
                }
                if (lane == 0) {
                    s_topk_ids[k] = best_idx;
                    s_topk_weights[k] = best_p;
                    picked_sum += best_p;
                }
                if ((best_idx >> 3) == int(lane)) raw_vals[best_idx & 7] = -1e38f;
            }
        }
        if (lane == 0) {
            float inv_p = (picked_sum > 0.f) ? (1.0f / picked_sum) : 1.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_topk_weights[k] *= inv_p;
        }
    }
    smem.stg2.xq[tid] = ws_xq[tid];
    smem.stg2.xq[tid + 128] = ws_xq[tid + 128];
    smem.stg2.xs[tid] = ws_xs[tid];
    __syncthreads();

    const uint32_t slot = pid >> 4, sub_cta = pid & 15, expert = static_cast<uint32_t>(s_topk_ids[slot]);
    const uint32_t is_gate = warp >> 1, half_w = warp & 1, tile1 = is_gate * I + sub_cta * 32 + half_w * 16;
    const uint8_t* weights1 = w13_q + static_cast<size_t>(expert) * N1 * (H / 2);
    const uint8_t* scales1 = w13_sf + static_cast<size_t>(expert) * N1 * (H / 16);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    #pragma unroll
    for (uint32_t stage = 0; stage < 2; ++stage)
        prefetch_nvfp4<H>(s_ws[warp][stage], weights1, tile1, stage, lane);
    #pragma unroll 1
    for (uint32_t base = 0; base < H; base += 256) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        #pragma unroll
        for (uint32_t inner = 0; inner < 256; inner += 64) {
            uint32_t k = base + inner, a0_r, a1_r, a2_r, a3_r;
            load_a_nvfp4(a0_r, a1_r, a2_r, a3_r, s_ws[warp][(base / 256) % 2] + inner / 2, lane);
            uint32_t sa = *reinterpret_cast<const uint32_t*>(
                scales1 + sf_index_sm120<H / 16>(tile1 + lane / 4 + (lane % 2) * 8, k / 16));
            uint32_t sb = *reinterpret_cast<const uint32_t*>(smem.stg2.xs + k / 16);
            mma_nvfp4_sm120(
                d0, d1, d2, d3, a0_r, a1_r, a2_r, a3_r,
                smem.stg2.xq[k / 8 + lane % 4], smem.stg2.xq[k / 8 + lane % 4 + 4], sa, sb);
        }
        __syncwarp();
        if (base + 512 < H + 256)
            prefetch_nvfp4<H>(s_ws[warp][(base / 256) % 2], weights1, tile1, base / 256 + 2, lane);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    const float alpha1 = a1[expert];
    if (lane % 4 == 0) {
        uint32_t r_off = half_w * 16 + (lane >> 2);
        float v0 = __bfloat162float(__float2bfloat16(d0 * alpha1));
        float v1 = __bfloat162float(__float2bfloat16(d2 * alpha1));
        if (is_gate == 0) {
            smem.stg2.up_vals[r_off] = v0;
            smem.stg2.up_vals[r_off + 8] = v1;
        } else {
            smem.stg2.gate_vals[r_off] = v0;
            smem.stg2.gate_vals[r_off + 8] = v1;
        }
    }
    __syncthreads();
    if (tid < 32) {
        float g_v = smem.stg2.gate_vals[tid], u_v = smem.stg2.up_vals[tid];
        smem.stg2.up_vals[tid] = (g_v / (1.0f + expf(-g_v))) * u_v;
    }
    __syncthreads();
    if (tid < 2) {
        uint32_t q0, q1;
        uint8_t sf;
        quantize16_sm120(&smem.stg2.up_vals[tid * 16], q0, q1, sf, *g2);
        uint32_t qoff = slot * (I / 8) + sub_cta * 4 + tid * 2;
        ws_z[qoff] = q0;
        ws_z[qoff + 1] = q1;
        smem.stg2.xs[tid] = sf;
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();
    if (tid == 0)
        reinterpret_cast<uint16_t*>(ws_zsf)[slot * (I / 32) + sub_cta] =
            static_cast<uint16_t>(smem.stg2.xs[0]) | (static_cast<uint16_t>(smem.stg2.xs[1]) << 8);

    grid_barrier_epoch(&barriers[1], target_152);

    #pragma unroll
    for (int idx = tid; idx < 512; idx += 128) smem.stg3.z[idx] = ws_z[idx];
    if (tid < 64) {
        reinterpret_cast<uint32_t*>(smem.stg3.zsf)[tid] = reinterpret_cast<const uint32_t*>(ws_zsf)[tid];
        smem.stg3.sh_inter_vec[tid] = reinterpret_cast<const uint4*>(ws_sh_inter)[tid];
    }
    if (tid == 0) s_sh_scale = ws_sh_scale[0];
    __syncthreads();

    const uint32_t out_tile = pid * 16;
    #pragma unroll
    for (int e_iter = 0; e_iter < 2; ++e_iter) {
        const uint32_t r_slot = warp * 2 + e_iter, r_exp = static_cast<uint32_t>(s_topk_ids[r_slot]);
        const float alpha2 = a2[r_exp];
        const uint8_t* weights2 = w2_q + static_cast<size_t>(r_exp) * H * (I / 2);
        const uint8_t* scales2 = w2_sf + static_cast<size_t>(r_exp) * H * (I / 16);
        const uint32_t* z_slot = smem.stg3.z + r_slot * (I / 8);
        const uint8_t* zs_slot = smem.stg3.zsf + r_slot * (I / 16);
        prefetch_nvfp4<I>(s_ws[warp][0], weights2, out_tile, 0, lane);
        prefetch_nvfp4<I>(s_ws[warp][1], weights2, out_tile, 1, lane);
        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
        #pragma unroll
        for (uint32_t stage = 0; stage < 2; ++stage) {
            if (stage == 0) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            uint32_t base = stage * 256;
            #pragma unroll
            for (uint32_t inner = 0; inner < 256; inner += 64) {
                uint32_t k = base + inner, a0_r, a1_r, a2_r, a3_r;
                load_a_nvfp4(a0_r, a1_r, a2_r, a3_r, s_ws[warp][stage] + inner / 2, lane);
                uint32_t sa = *reinterpret_cast<const uint32_t*>(
                    scales2 + sf_index_sm120<I / 16>(out_tile + lane / 4 + (lane % 2) * 8, k / 16));
                uint32_t sb = *reinterpret_cast<const uint32_t*>(zs_slot + k / 16);
                mma_nvfp4_sm120(
                    f0, f1, f2, f3, a0_r, a1_r, a2_r, a3_r,
                    z_slot[k / 8 + lane % 4], z_slot[k / 8 + lane % 4 + 4], sa, sb);
            }
            __syncwarp();
        }
        if (lane % 4 == 0) {
            smem.stg3.slot_out[r_slot][lane >> 2] = __bfloat162float(__float2bfloat16(f0 * alpha2));
            smem.stg3.slot_out[r_slot][(lane >> 2) + 8] = __bfloat162float(__float2bfloat16(f2 * alpha2));
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t row_in_tile = warp * 4 + r;
        const uint4* wsd_v = reinterpret_cast<const uint4*>(w_sh_down + (out_tile + row_in_tile) * I);
        float sh_dot = dot8_bf16(smem.stg3.sh_inter_vec[lane], ld_nc_u4(wsd_v + lane))
                     + dot8_bf16(smem.stg3.sh_inter_vec[lane + 32], ld_nc_u4(wsd_v + lane + 32));
        sh_dot = warp_sum(sh_dot);
        if (lane == 0) {
            float sh_bf = __bfloat162float(__float2bfloat16(sh_dot));
            float routed_val = 0.f;
            #pragma unroll
            for (int k_idx = 0; k_idx < 8; ++k_idx)
                routed_val += s_topk_weights[k_idx] * smem.stg3.slot_out[k_idx][row_in_tile];
            out[out_tile + row_in_tile] =
                __float2bfloat16(__bfloat162float(__float2bfloat16(routed_val)) + sh_bf * s_sh_scale);
        }
    }
}

// ============================================================================
// MEGAKERNEL 6 (Gen-2): SM120 256-CTA Fused GatedOutProj (RMSNormGated / SigmoidMul + [2048x4096] GEMV)
// ============================================================================
template<int Early>
__global__ __launch_bounds__(256) void sm120_gated_outproj_v2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int gate_mode,
    uint32_t* __restrict__ hw_counter
) {
    __shared__ uint4 sy_vec[512];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (blockIdx.x == 0 && tid == 0) atomicAdd(hw_counter, 1u);

    const uint32_t row = blockIdx.x * 8 + warp;
    const uint4* wr = reinterpret_cast<const uint4*>(w_out + row * 4096);
    // Only immutable weights move above the gate. All reads of the
    // normalized activations still follow the CTA barrier.
    uint4 early[Early ? Early : 1];
    #pragma unroll
    for (int t = 0; t < Early; ++t)
        early[t] = ld_nc_u4(wr + t * 32 + lane);

    if (gate_mode == 2) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t idx = tid + p * 256;
            uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
            uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            uint4 yv;
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(xp[i]), gf = __bfloat1622float2(gp[i]);
                float s0 = 1.0f / (1.0f + expf(-gf.x));
                float s1 = 1.0f / (1.0f + expf(-gf.y));
                yp[i] = __floats2bfloat162_rn(xf.x * s0, xf.y * s1);
            }
            sy_vec[idx] = yv;
        }
    } else {
        const uint32_t grp = tid >> 4, sub = tid & 15;
        const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[sub];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const uint32_t head = grp + hp * 16, vec_idx = head * 16 + sub;
            uint4 xv = reinterpret_cast<const uint4*>(x)[vec_idx];
            uint4 zv = reinterpret_cast<const uint4*>(gate)[vec_idx];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
            float sq = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(xp[i]);
                sq = fmaf(xf.x, xf.x, sq);
                sq = fmaf(xf.y, xf.y, sq);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
            uint4 yv;
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(xp[i]), wf = __bfloat1622float2(wp[i]), zf = __bfloat1622float2(zp[i]);
                float y0 = (xf.x * rstd) * wf.x, y1 = (xf.y * rstd) * wf.y;
                float g0 = 1.0f / (1.0f + expf(-zf.x)), g1 = 1.0f / (1.0f + expf(-zf.y));
                if (gate_mode == 1) {
                    g0 *= zf.x;
                    g1 *= zf.y;
                }
                yp[i] = __floats2bfloat162_rn(y0 * g0, y1 * g1);
            }
            sy_vec[vec_idx] = yv;
        }
    }
    __syncthreads();

    float acc = 0.f;
    #pragma unroll
    for (int base = 0; base < 512; base += 256) {
        uint4 weights[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            weights[t] = (base == 0 && t < Early)
                ? early[t] : ld_nc_u4(wr + base + t * 32 + lane);
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            acc += dot8_bf16(sy_vec[base + t * 32 + lane], weights[t]);
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] = __float2bfloat16(acc);
}

// ============================================================================
// KERNEL 7 (Gen-2): SM120 Single-Pass MLP=8 BF16 GEMV (K=2048, 1 row/warp)
// ============================================================================
__global__ __launch_bounds__(256) void sm120_bf16_gemv_mlp8_k2048_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N,
    uint32_t* __restrict__ hw_counter
) {
    __shared__ uint4 sx_vec[256];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (blockIdx.x == 0 && tid == 0) atomicAdd(hw_counter, 1u);
    sx_vec[tid] = reinterpret_cast<const uint4*>(x)[tid];
    __syncthreads();

    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const uint4* wr = reinterpret_cast<const uint4*>(w + row * 2048);
    uint4 a0 = ld_nc_u4(wr + lane), a1 = ld_nc_u4(wr + 32 + lane);
    uint4 a2 = ld_nc_u4(wr + 64 + lane), a3 = ld_nc_u4(wr + 96 + lane);
    uint4 a4 = ld_nc_u4(wr + 128 + lane), a5 = ld_nc_u4(wr + 160 + lane);
    uint4 a6 = ld_nc_u4(wr + 192 + lane), a7 = ld_nc_u4(wr + 224 + lane);
    float acc = 0.f;
    acc += dot8_bf16(sx_vec[lane], a0);
    acc += dot8_bf16(sx_vec[32 + lane], a1);
    acc += dot8_bf16(sx_vec[64 + lane], a2);
    acc += dot8_bf16(sx_vec[96 + lane], a3);
    acc += dot8_bf16(sx_vec[128 + lane], a4);
    acc += dot8_bf16(sx_vec[160 + lane], a5);
    acc += dot8_bf16(sx_vec[192 + lane], a6);
    acc += dot8_bf16(sx_vec[224 + lane], a7);
    acc = warp_sum(acc);
    if (lane == 0) out[row] = __float2bfloat16(acc);
}

} // namespace evolith_sm120

void run_hc_fused(
    torch::Tensor block_out, torch::Tensor residual, torch::Tensor normed_res,
    torch::Tensor w_inject, torch::Tensor w_next_norm, torch::Tensor w_down, torch::Tensor w_up,
    torch::Tensor combined_out, torch::Tensor next_normed_out, torch::Tensor next_mixed_out,
    torch::Tensor ws_gate_partials, torch::Tensor ws_act, torch::Tensor cta_epochs, torch::Tensor barriers,
    double eps, bool do_combine_norm, torch::Tensor hw_counter
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    evolith_sm120::sm120_hc_combine_norm_mix_kernel<<<128, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(block_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(normed_res.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_inject.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_next_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(combined_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(next_normed_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(next_mixed_out.data_ptr()),
        reinterpret_cast<float*>(ws_gate_partials.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ws_act.data_ptr()),
        reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        reinterpret_cast<uint32_t*>(barriers.data_ptr()),
        static_cast<float>(eps),
        do_combine_norm,
        reinterpret_cast<uint32_t*>(hw_counter.data_ptr())
    );
}

void run_hc_2bar(
    torch::Tensor block_out, torch::Tensor residual, torch::Tensor normed_res,
    torch::Tensor w_inject, torch::Tensor w_next_norm, torch::Tensor w_down, torch::Tensor w_up,
    torch::Tensor combined_out, torch::Tensor next_normed_out, torch::Tensor next_mixed_out,
    torch::Tensor ws_act, torch::Tensor cta_epochs, torch::Tensor barriers,
    double eps, bool do_combine_norm, torch::Tensor hw_counter, bool early_up
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto kernel = early_up ? evolith_sm120::sm120_hc_2bar_kernel<true>
                           : evolith_sm120::sm120_hc_2bar_kernel<false>;
    kernel<<<128, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(block_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(normed_res.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_inject.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_next_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(combined_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(next_normed_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(next_mixed_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ws_act.data_ptr()),
        reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        reinterpret_cast<uint32_t*>(barriers.data_ptr()),
        static_cast<float>(eps),
        do_combine_norm,
        reinterpret_cast<uint32_t*>(hw_counter.data_ptr())
    );
}

void run_megamoe(
    torch::Tensor x, torch::Tensor w_router, torch::Tensor w_sh_gate_up,
    torch::Tensor w_sh_down, torch::Tensor w_sh_scalar,
    torch::Tensor w13_q, torch::Tensor w13_sf, torch::Tensor a1, torch::Tensor g1,
    torch::Tensor w2_q, torch::Tensor w2_sf, torch::Tensor a2, torch::Tensor g2,
    torch::Tensor out, torch::Tensor ws_router_logits, torch::Tensor ws_sh_inter,
    torch::Tensor ws_sh_scale, torch::Tensor ws_xq, torch::Tensor ws_xs,
    torch::Tensor ws_z, torch::Tensor ws_zsf, torch::Tensor cta_epochs, torch::Tensor barriers,
    torch::Tensor hw_counter
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    evolith_sm120::sm120_qwen4_megamoe_kernel<<<128, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_router.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_sh_gate_up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_sh_down.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_sh_scalar.data_ptr()),
        reinterpret_cast<const uint8_t*>(w13_q.data_ptr()),
        reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
        reinterpret_cast<const float*>(a1.data_ptr()),
        reinterpret_cast<const float*>(g1.data_ptr()),
        reinterpret_cast<const uint8_t*>(w2_q.data_ptr()),
        reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()),
        reinterpret_cast<const float*>(a2.data_ptr()),
        reinterpret_cast<const float*>(g2.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<float*>(ws_router_logits.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ws_sh_inter.data_ptr()),
        reinterpret_cast<float*>(ws_sh_scale.data_ptr()),
        reinterpret_cast<uint32_t*>(ws_xq.data_ptr()),
        reinterpret_cast<uint8_t*>(ws_xs.data_ptr()),
        reinterpret_cast<uint32_t*>(ws_z.data_ptr()),
        reinterpret_cast<uint8_t*>(ws_zsf.data_ptr()),
        reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        reinterpret_cast<uint32_t*>(barriers.data_ptr()),
        reinterpret_cast<uint32_t*>(hw_counter.data_ptr())
    );
}

void run_megamoe_asymmetric(
    torch::Tensor x, torch::Tensor w_router, torch::Tensor w_sh_gate_up,
    torch::Tensor w_sh_down, torch::Tensor w_sh_scalar,
    torch::Tensor w13_q, torch::Tensor w13_sf, torch::Tensor a1, torch::Tensor g1,
    torch::Tensor w2_q, torch::Tensor w2_sf, torch::Tensor a2, torch::Tensor g2,
    torch::Tensor out, torch::Tensor ws_router_logits, torch::Tensor ws_sh_inter,
    torch::Tensor ws_sh_scale, torch::Tensor ws_xq, torch::Tensor ws_xs,
    torch::Tensor ws_z, torch::Tensor ws_zsf, torch::Tensor cta_epochs, torch::Tensor barriers,
    torch::Tensor hw_counter, bool packed
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto kernel = packed ? evolith_sm120::sm120_qwen4_megamoe_asymmetric_kernel<true>
                         : evolith_sm120::sm120_qwen4_megamoe_asymmetric_kernel<false>;
    kernel<<<152, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_router.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_sh_gate_up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_sh_down.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_sh_scalar.data_ptr()),
        reinterpret_cast<const uint8_t*>(w13_q.data_ptr()),
        reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
        reinterpret_cast<const float*>(a1.data_ptr()),
        reinterpret_cast<const float*>(g1.data_ptr()),
        reinterpret_cast<const uint8_t*>(w2_q.data_ptr()),
        reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()),
        reinterpret_cast<const float*>(a2.data_ptr()),
        reinterpret_cast<const float*>(g2.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<float*>(ws_router_logits.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ws_sh_inter.data_ptr()),
        reinterpret_cast<float*>(ws_sh_scale.data_ptr()),
        reinterpret_cast<uint32_t*>(ws_xq.data_ptr()),
        reinterpret_cast<uint8_t*>(ws_xs.data_ptr()),
        reinterpret_cast<uint32_t*>(ws_z.data_ptr()),
        reinterpret_cast<uint8_t*>(ws_zsf.data_ptr()),
        reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        reinterpret_cast<uint32_t*>(barriers.data_ptr()),
        reinterpret_cast<uint32_t*>(hw_counter.data_ptr())
    );
}

torch::Tensor run_gemv_k2048(torch::Tensor x, torch::Tensor w, int mode, torch::Tensor hw_counter) {
    int N = w.size(0);
    auto out = torch::empty({x.size(0), N}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (mode == 2) {
        int blocks = (N + 15) / 16;
        evolith_sm120::sm120_bf16_gemv_k2048_kernel<2><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), N,
            reinterpret_cast<uint32_t*>(hw_counter.data_ptr()));
    } else if (mode == 0) {
        int blocks = (N + 7) / 8;
        evolith_sm120::sm120_bf16_gemv_mlp8_k2048_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), N,
            reinterpret_cast<uint32_t*>(hw_counter.data_ptr()));
    } else {
        int blocks = (N + 7) / 8;
        TORCH_CHECK(mode == 1 || mode == 3, "Invalid SM120 GEMV mode");
        auto kernel = mode == 3 ? evolith_sm120::sm120_bf16_gemv_k2048_kernel<1, true>
                                : evolith_sm120::sm120_bf16_gemv_k2048_kernel<1>;
        kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), N,
            reinterpret_cast<uint32_t*>(hw_counter.data_ptr()));
    }
    return out;
}

void run_gated_outproj(
    torch::Tensor x, torch::Tensor gate, torch::Tensor norm_w, torch::Tensor w_out,
    torch::Tensor out, double eps, int gate_mode, torch::Tensor hw_counter, int schedule
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(schedule == 0 || schedule == 1, "Unknown gated projection schedule");
    auto kernel = schedule == 1 ? evolith_sm120::sm120_gated_outproj_v2_kernel<4>
                                : evolith_sm120::sm120_gated_outproj_v2_kernel<0>;
    kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<float>(eps),
        gate_mode,
        reinterpret_cast<uint32_t*>(hw_counter.data_ptr()));
}

void run_qsa_index_gemv(
    torch::Tensor x, torch::Tensor w_qk, torch::Tensor out, torch::Tensor hw_counter
) {
    int N = w_qk.size(0);
    int blocks = (N + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    evolith_sm120::sm120_bf16_gemv_mlp8_k2048_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_qk.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        N,
        reinterpret_cast<uint32_t*>(hw_counter.data_ptr()));
}
"""

_EXT_CACHE = None


def emit_json(payload: dict) -> None:
    print("EVOLITH_QWEN4_JSON:" + json.dumps(payload, allow_nan=False), flush=True)


def get_sm120_ext():
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    from torch.utils.cpp_extension import load_inline

    _EXT_CACHE = load_inline(
        name=CUDA_EXTENSION_NAME,
        cpp_sources=CPP_SOURCE,
        cuda_sources=CUDA_SOURCE,
        functions=[
            "run_hc_fused",
            "run_hc_2bar",
            "run_megamoe",
            "run_megamoe_asymmetric",
            "run_gemv_k2048",
            "run_gated_outproj",
            "run_qsa_index_gemv",
        ],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"],
        verbose=False,
    )
    return _EXT_CACHE


def prepare_ro_model_view(src: str = "/model", dst: str | None = None) -> str:
    if dst is None:
        dst = tempfile.mkdtemp(prefix=f"evolith_qwen4_ro_view_{os.getpid()}_")
        os.chmod(dst, 0o700)
    else:
        os.makedirs(dst, mode=0o700, exist_ok=True)
    for name in os.listdir(src):
        if name == "config.json":
            continue
        target = os.path.join(dst, name)
        if not os.path.lexists(target):
            os.symlink(os.path.join(src, name), target)
    with open(os.path.join(src, "config.json")) as f_cfg:
        cfg = json.load(f_cfg)
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    cfg["model_type"] = "qwen4_exp"
    if "text_config" in cfg:
        cfg["text_config"]["model_type"] = "qwen4_exp_text"
    if "vision_config" in cfg:
        cfg["vision_config"]["model_type"] = "qwen4_exp"
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return dst


# Shared-memory layout (64 bytes) for zero-IPC parent <-> scheduler arm control & GPU hw counters:
#   int32 arm (0=incumbent, 1=candidate)
#   int32 reset_seq (incremented before a timed window to zero GPU device counters)
#   int32 sync_seq  (incremented after a timed window to flush GPU device counters into shm)
#   int32 megamoe_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 hc_fused_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 gdn_inproj_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 gated_outproj_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 qsa_index_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 graph_recaptures
#   int32 qsa_qkv_dispatches
SHM_STRUCT = struct.Struct("<10i")


def init_control_shm(path: str) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.write(fd, b"\x00" * 64)
    finally:
        os.close(fd)


class IsolatedWorkerIPC:
    """Per-invocation private 0o700 SHM and scratch workspace preventing cross-run interference."""

    def __init__(
        self,
        tag: str,
        *,
        shm_base: str | None = None,
        tmp_base: str | None = None,
    ) -> None:
        self.tag = "".join(ch for ch in tag if ch.isalnum() or ch in ("-", "_")) or "run"
        if shm_base is not None:
            self._shm_base: str | None = shm_base
        elif os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            self._shm_base = "/dev/shm"
        else:
            self._shm_base = None
        self._tmp_base = tmp_base
        self.shm_dir: str = ""
        self.work_dir: str = ""
        self.shm_path: str = ""
        self.site_dir: str = ""
        self.prof_dir: str = ""
        self.model_view_dir: str = ""

    def __enter__(self) -> IsolatedWorkerIPC:
        run_tok = os.environ.get("EVOLITH_QWEN4_RUN_ID", "local")
        safe_tok = (
            "".join(ch for ch in run_tok if ch.isalnum() or ch in ("-", "_"))[:32]
            or "local"
        )
        prefix = f"evolith_qwen4_{safe_tok}_{self.tag}_{os.getpid()}_"
        self.shm_dir = tempfile.mkdtemp(prefix=prefix, dir=self._shm_base)
        os.chmod(self.shm_dir, 0o700)
        self.work_dir = tempfile.mkdtemp(prefix=prefix, dir=self._tmp_base)
        os.chmod(self.work_dir, 0o700)
        self.shm_path = os.path.join(self.shm_dir, "ctrl.shm")
        self.site_dir = os.path.join(self.work_dir, "site")
        self.prof_dir = os.path.join(self.work_dir, "prof")
        self.model_view_dir = os.path.join(self.work_dir, "ro_model_view")
        os.makedirs(self.site_dir, mode=0o700, exist_ok=True)
        os.makedirs(self.prof_dir, mode=0o700, exist_ok=True)
        os.makedirs(self.model_view_dir, mode=0o700, exist_ok=True)
        init_control_shm(self.shm_path)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.shm_dir:
            shutil.rmtree(self.shm_dir, ignore_errors=True)
        if self.work_dir:
            shutil.rmtree(self.work_dir, ignore_errors=True)


MICRO_ACCURACY_BOUNDS: dict[str, dict[str, float]] = {
    "moe_sublayer": {
        "max_abs_vs_incumbent": 0.05,
        "rel_l2_vs_incumbent": 0.02,
        "min_cos_vs_incumbent": 0.9995,
        "max_abs_vs_fp64": 0.75,
        "rel_l2_vs_fp64": 0.25,
        "min_norm_ratio_vs_fp64": 0.85,
        "max_norm_ratio_vs_fp64": 1.15,
        "min_cos_vs_fp64": 0.985,
    },
    "default_bf16": {
        "max_abs_vs_incumbent": 0.05,
        "rel_l2_vs_incumbent": 0.02,
        "min_cos_vs_incumbent": 0.9995,
        "max_abs_vs_fp64": 0.05,
        "rel_l2_vs_fp64": 0.02,
        "min_norm_ratio_vs_fp64": 0.98,
        "max_norm_ratio_vs_fp64": 1.02,
        "min_cos_vs_fp64": 0.9995,
    },
}


def compute_micro_accuracy_metrics(
    candidate_vals: object,
    incumbent_vals: object,
    ref64_vals: object,
    *,
    family: str,
    immutable_ok: bool,
    finite_ok: bool,
) -> dict[str, Any]:
    """Compute magnitude-sensitive + directional errors against both incumbent and FP64 reference."""
    cnd = np.asarray(candidate_vals, dtype=np.float64).reshape(-1)
    inc = np.asarray(incumbent_vals, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref64_vals, dtype=np.float64).reshape(-1)
    if cnd.shape != inc.shape or cnd.shape != ref.shape or cnd.size == 0:
        raise ValueError(
            f"Mismatched accuracy tensor shapes: cnd={cnd.shape}, inc={inc.shape}, ref={ref.shape}"
        )

    all_finite = bool(
        finite_ok
        and np.isfinite(cnd).all()
        and np.isfinite(inc).all()
        and np.isfinite(ref).all()
    )
    if not all_finite:
        return {
            "correct": False,
            "immutable_preserved": bool(immutable_ok),
            "finite": False,
            "max_abs_vs_incumbent": float("inf"),
            "rel_l2_vs_incumbent": float("inf"),
            "cos_vs_incumbent": 0.0,
            "max_abs_vs_fp64": float("inf"),
            "rel_l2_vs_fp64": float("inf"),
            "norm_ratio_vs_fp64": 0.0,
            "cos_vs_fp64": 0.0,
        }

    cnd_norm = float(np.linalg.norm(cnd))
    inc_norm = float(np.linalg.norm(inc))
    ref_norm = float(np.linalg.norm(ref))

    diff_inc = cnd - inc
    diff_ref = cnd - ref
    max_abs_vs_inc = float(np.max(np.abs(diff_inc)))
    max_abs_vs_fp64 = float(np.max(np.abs(diff_ref)))

    if inc_norm > 1e-12:
        rel_l2_vs_inc = float(np.linalg.norm(diff_inc) / inc_norm)
        cos_vs_inc = (
            float(np.dot(cnd, inc) / (cnd_norm * inc_norm)) if cnd_norm > 1e-12 else 0.0
        )
    else:
        rel_l2_vs_inc = max_abs_vs_inc
        cos_vs_inc = 1.0 if cnd_norm <= 1e-12 else 0.0

    if ref_norm > 1e-12:
        rel_l2_vs_fp64 = float(np.linalg.norm(diff_ref) / ref_norm)
        norm_ratio_vs_fp64 = float(cnd_norm / ref_norm)
        cos_vs_fp64 = (
            float(np.dot(cnd, ref) / (cnd_norm * ref_norm)) if cnd_norm > 1e-12 else 0.0
        )
    else:
        rel_l2_vs_fp64 = max_abs_vs_fp64
        norm_ratio_vs_fp64 = 1.0 if cnd_norm <= 1e-12 else float("inf")
        cos_vs_fp64 = 1.0 if cnd_norm <= 1e-12 else 0.0

    bounds = MICRO_ACCURACY_BOUNDS.get(family, MICRO_ACCURACY_BOUNDS["default_bf16"])
    correct = bool(
        immutable_ok
        and all_finite
        and math.isfinite(rel_l2_vs_inc)
        and math.isfinite(rel_l2_vs_fp64)
        and math.isfinite(norm_ratio_vs_fp64)
        and max_abs_vs_inc <= bounds["max_abs_vs_incumbent"]
        and rel_l2_vs_inc <= bounds["rel_l2_vs_incumbent"]
        and cos_vs_inc >= bounds["min_cos_vs_incumbent"]
        and max_abs_vs_fp64 <= bounds["max_abs_vs_fp64"]
        and rel_l2_vs_fp64 <= bounds["rel_l2_vs_fp64"]
        and bounds["min_norm_ratio_vs_fp64"]
        <= norm_ratio_vs_fp64
        <= bounds["max_norm_ratio_vs_fp64"]
        and cos_vs_fp64 >= bounds["min_cos_vs_fp64"]
    )
    return {
        "correct": correct,
        "immutable_preserved": bool(immutable_ok),
        "finite": True,
        "max_abs_vs_incumbent": round(max_abs_vs_inc, 6),
        "rel_l2_vs_incumbent": round(rel_l2_vs_inc, 6),
        "cos_vs_incumbent": round(cos_vs_inc, 7),
        "max_abs_vs_fp64": round(max_abs_vs_fp64, 6),
        "rel_l2_vs_fp64": round(rel_l2_vs_fp64, 6),
        "norm_ratio_vs_fp64": round(norm_ratio_vs_fp64, 6),
        "cos_vs_fp64": round(cos_vs_fp64, 7),
    }


def write_control_arm(path: str, arm: int, reset_counters: bool = True) -> None:
    with open(path, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 64)
        _, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt = SHM_STRUCT.unpack_from(mm, 0)
        if reset_counters:
            rst_seq += 1
            SHM_STRUCT.pack_into(mm, 0, arm, rst_seq, syn_seq, 0, 0, 0, 0, 0, r_cnt, 0)
        else:
            SHM_STRUCT.pack_into(mm, 0, arm, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt)
        mm.flush()
        mm.close()


def read_control_counters(path: str) -> dict:
    with open(path, "rb") as f:
        data = f.read(64)
    arm, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt = SHM_STRUCT.unpack_from(data, 0)
    return {
        "arm": arm,
        "reset_seq": rst_seq,
        "sync_seq": syn_seq,
        "megamoe": m_cnt,
        "hc_fused": h_cnt,
        "wide_gemv": g_cnt + qkv_cnt,
        "gdn_inproj": g_cnt,
        "qsa_qkv": qkv_cnt,
        "gated_outproj": o_cnt,
        "qsa_index": q_cnt,
        "graph_recaptures": r_cnt,
    }


def sync_and_read_counters(path: str, llm, probe_input=None) -> dict:
    """Trigger an untimed 1-token forward so scheduler snapshots GPU device counters into shm."""
    with open(path, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 64)
        arm, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt = SHM_STRUCT.unpack_from(mm, 0)
        SHM_STRUCT.pack_into(mm, 0, arm, rst_seq, syn_seq + 1, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt)
        mm.flush()
        mm.close()
    llm.flush_cache()
    if isinstance(probe_input, list):
        _ = llm.generate(
            input_ids=probe_input[:2] or [1],
            sampling_params={"temperature": 0.0, "max_new_tokens": 1},
        )
    else:
        _ = llm.generate(
            str(probe_input or "Hi"),
            {"temperature": 0.0, "max_new_tokens": 1},
        )
    llm.flush_cache()
    return read_control_counters(path)


def install_scheduler_hooks() -> None:
    """Lazy scheduler-only hook invoked via sitecustomize inside sglang::scheduler."""
    cfg_raw = os.environ.get("EVOLITH_QWEN4_HOOK_CONFIG")
    if not cfg_raw:
        return
    hook_cfg = json.loads(cfg_raw)
    policies = [hook_cfg["arm0_policy"], hook_cfg["arm1_policy"]]
    shm_path = hook_cfg["shm_path"]

    from sglang.srt.model_executor import model_runner as mr_mod
    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        capture_decode_graph,
    )

    orig_load_model = mr_mod.ModelRunner.load_model
    orig_forward_raw = mr_mod.ModelRunner._forward_raw

    state = {
        "active_arm": 0,
        "active_policy": policies[0],
        "last_reset_seq": 0,
        "last_sync_seq": 0,
        "capturing": False,
        "mm": None,
        "ext": None,
        "gpu_counters": None,
        "hc_modules": [],
        "gdn_modules": [],
        "qsa_modules": [],
        "active_qsa_layer": None,
    }

    def _has_hc_mix(hc_mod) -> bool:
        return (
            hc_mod is not None
            and getattr(hc_mod, "hidden_size", 0) == 2048
            and getattr(hc_mod, "hc_count", 0) == 4
            and getattr(hc_mod, "input_mix_weight_down", None) is not None
            and getattr(hc_mod, "input_mix_weight_up", None) is not None
        )

    def patched_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        import torch
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
            grouped_gemma_rmsnorm,
        )
        from sglang.srt.layers.hyperconnection import GatedResidual
        from sglang.srt.models import qwen4_exp as qwen4_exp_mod
        from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
        from sglang.srt.models.qwen3_5 import (
            Qwen3_5AttentionDecoderLayer,
            Qwen3_5GatedDeltaNet,
        )

        f_shm = open(shm_path, "r+b")
        state["shm_file"] = f_shm
        state["mm"] = mmap.mmap(f_shm.fileno(), 64)
        ext = get_sm120_ext()
        state["ext"] = ext
        dev = self.device
        gpu_counters = torch.zeros((6,), dtype=torch.int32, device=dev)
        state["gpu_counters"] = gpu_counters

        # Resolve language model decoder layers to wire `next_hc` across layer boundaries
        lm = getattr(self.model, "language_model", self.model)
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            lm = lm.model
        layers = list(getattr(lm, "layers", []))
        final_mixer = getattr(lm, "hyper_connection_mixer", None)

        all_hcs = []
        for idx, lyr in enumerate(layers):
            ahc = getattr(lyr, "attn_hyper_connection", None)
            mhc = getattr(lyr, "mlp_hyper_connection", None)
            if ahc is not None and mhc is not None:
                ahc._evolith_next_hc = mhc if _has_hc_mix(mhc) else None
                all_hcs.extend([ahc, mhc])
                if idx + 1 < len(layers):
                    nlyr = layers[idx + 1]
                    target_nhc = getattr(nlyr, "attn_hyper_connection", None)
                    mhc._evolith_next_hc = (
                        target_nhc
                        if getattr(nlyr, "ple", None) is None and _has_hc_mix(target_nhc)
                        else None
                    )
                else:
                    mhc._evolith_next_hc = final_mixer if _has_hc_mix(final_mixer) else None
        if final_mixer is not None:
            final_mixer._evolith_next_hc = None
            all_hcs.append(final_mixer)

        for hc in all_hcs:
            if _has_hc_mix(hc):
                hc._evolith_ws = {
                    "comb": torch.empty((1, 8192), dtype=torch.bfloat16, device=dev),
                    "norm": torch.empty((1, 8192), dtype=torch.bfloat16, device=dev),
                    "mix": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "solo_mix": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "gp": torch.empty((32,), dtype=torch.float32, device=dev),
                    "act": torch.empty((256,), dtype=torch.bfloat16, device=dev),
                    "epochs": torch.zeros((256,), dtype=torch.int32, device=dev),
                    "bars": torch.zeros((3,), dtype=torch.int32, device=dev),
                    "epochs_2b": torch.zeros((256,), dtype=torch.int32, device=dev),
                    "bars_2b": torch.zeros((2,), dtype=torch.int32, device=dev),
                    "dummy_1": torch.zeros((1, 2048), dtype=torch.bfloat16, device=dev),
                    "dummy_4": torch.zeros((4, 8192), dtype=torch.bfloat16, device=dev),
                    "dummy_8": torch.zeros((1, 8192), dtype=torch.bfloat16, device=dev),
                    "hw_cnt": gpu_counters[1:2],
                }
                hc._evolith_precomputed = None
                state["hc_modules"].append(hc)

        for mod in self.model.modules():
            if isinstance(mod, Qwen2MoeSparseMoeBlock) and getattr(mod, "shared_expert", None) is not None:
                exp = mod.experts
                if hasattr(exp, "w13_blockscale_swizzled") and exp.w13_weight.shape[0] == 256:
                    mod._evolith_moe_ws = {
                        "out": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                        "rl": torch.empty((256,), dtype=torch.float32, device=dev),
                        "shi": torch.empty((512,), dtype=torch.bfloat16, device=dev),
                        "shs": torch.empty((1,), dtype=torch.float32, device=dev),
                        "xq": torch.empty((256,), dtype=torch.int32, device=dev),
                        "xs": torch.empty((128,), dtype=torch.uint8, device=dev),
                        "z": torch.empty((512,), dtype=torch.int32, device=dev),
                        "zsf": torch.empty((256,), dtype=torch.uint8, device=dev),
                        "epochs": torch.zeros((128,), dtype=torch.int32, device=dev),
                        "bars": torch.zeros((2,), dtype=torch.int32, device=dev),
                        "epochs_asym": torch.zeros((152,), dtype=torch.int32, device=dev),
                        "bars_asym": torch.zeros((2,), dtype=torch.int32, device=dev),
                        "w13_u8": exp.w13_weight.view(torch.uint8),
                        "w13_sf_u8": exp.w13_blockscale_swizzled.view(torch.uint8).reshape(-1),
                        "g1": exp.w13_input_scale_quant.reshape(1),
                        "w2_u8": exp.w2_weight.view(torch.uint8),
                        "w2_sf_u8": exp.w2_blockscale_swizzled.view(torch.uint8).reshape(-1),
                        "g2": exp.w2_input_scale_quant.reshape(1),
                        "sh_scalar": mod.shared_expert_gate.weight.squeeze(0),
                        "hw_cnt": gpu_counters[0:1],
                    }

        if not getattr(GatedResidual, "_evolith_patched", False):
            orig_comb_norm = GatedResidual.combine_and_normalize
            orig_mix = GatedResidual.mix

            def patched_comb_norm(hc_self, block_output, residuals, next_norm):
                pol = state["active_policy"]
                hc_bk = pol.get("hc_backend", "stock_3kernel")
                ws = getattr(hc_self, "_evolith_ws", None)
                nhc = getattr(hc_self, "_evolith_next_hc", None)
                if (
                    hc_bk in ("sm120_hc_fused_persistent", "sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix")
                    and ws is not None
                    and nhc is not None
                    and next_norm is not None
                    and block_output.ndim == 2
                    and block_output.shape[0] == 1
                    and block_output.dtype == torch.bfloat16
                ):
                    hyper_input, hyper_input_normed, _ = residuals
                    if hc_bk in ("sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix"):
                        ext.run_hc_2bar(
                            block_output,
                            hyper_input,
                            hyper_input_normed,
                            hc_self.block_inject_weight.weight,
                            next_norm.weight,
                            nhc.input_mix_weight_down.weight,
                            nhc.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["mix"],
                            ws["act"],
                            ws["epochs_2b"],
                            ws["bars_2b"],
                            float(next_norm.variance_epsilon),
                            True,
                            ws["hw_cnt"],
                            hc_bk == "sm120_hc_2bar_shared_mix",
                        )
                    else:
                        ext.run_hc_fused(
                            block_output,
                            hyper_input,
                            hyper_input_normed,
                            hc_self.block_inject_weight.weight,
                            next_norm.weight,
                            nhc.input_mix_weight_down.weight,
                            nhc.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["mix"],
                            ws["gp"],
                            ws["act"],
                            ws["epochs"],
                            ws["bars"],
                            float(next_norm.variance_epsilon),
                            True,
                            ws["hw_cnt"],
                        )
                    nhc._evolith_precomputed = (ws["norm"].data_ptr(), ws["mix"])
                    return ws["comb"], ws["norm"]
                return orig_comb_norm(hc_self, block_output, residuals, next_norm)

            def patched_mix(hc_self, hyper_input, normalized_input=None):
                pol = state["active_policy"]
                hc_bk = pol.get("hc_backend", "stock_3kernel")
                ws = getattr(hc_self, "_evolith_ws", None)
                if (
                    hc_bk in ("sm120_hc_fused_persistent", "sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix")
                    and ws is not None
                    and hyper_input.ndim == 2
                    and hyper_input.shape[0] == 1
                    and hyper_input.dtype == torch.bfloat16
                ):
                    pre = getattr(hc_self, "_evolith_precomputed", None)
                    if (
                        normalized_input is not None
                        and pre is not None
                        and normalized_input.data_ptr() == pre[0]
                    ):
                        hc_self._evolith_precomputed = None
                        return pre[1], (hyper_input, normalized_input, None)

                    normed = (
                        normalized_input
                        if normalized_input is not None
                        else grouped_gemma_rmsnorm(
                            hyper_input,
                            hc_self.hc_norm.weight,
                            2048,
                            float(hc_self.hc_norm.variance_epsilon),
                        )
                    )
                    if hc_bk in ("sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix"):
                        ext.run_hc_2bar(
                            ws["dummy_1"],
                            ws["dummy_8"],
                            normed,
                            ws["dummy_4"],
                            ws["dummy_8"].squeeze(0),
                            hc_self.input_mix_weight_down.weight,
                            hc_self.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["solo_mix"],
                            ws["act"],
                            ws["epochs_2b"],
                            ws["bars_2b"],
                            1e-6,
                            False,
                            ws["hw_cnt"],
                            hc_bk == "sm120_hc_2bar_shared_mix",
                        )
                    else:
                        ext.run_hc_fused(
                            ws["dummy_1"],
                            ws["dummy_8"],
                            normed,
                            ws["dummy_4"],
                            ws["dummy_8"].squeeze(0),
                            hc_self.input_mix_weight_down.weight,
                            hc_self.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["solo_mix"],
                            ws["gp"],
                            ws["act"],
                            ws["epochs"],
                            ws["bars"],
                            1e-6,
                            False,
                            ws["hw_cnt"],
                        )
                    return ws["solo_mix"], (hyper_input, normed, None)
                return orig_mix(hc_self, hyper_input, normalized_input=normalized_input)

            GatedResidual.combine_and_normalize = patched_comb_norm
            GatedResidual.mix = patched_mix
            GatedResidual._evolith_patched = True

        if not getattr(Qwen2MoeSparseMoeBlock, "_evolith_patched", False):
            orig_moe_fwd = Qwen2MoeSparseMoeBlock.forward

            def patched_moe_fwd(moe_self, hidden_states, forward_batch=None, **kw):
                pol = state["active_policy"]
                moe_bk = pol.get("moe_backend", "stock_cutlass")
                ws = getattr(moe_self, "_evolith_moe_ws", None)
                if (
                    moe_bk in ("sm120_megamoe_persistent", "sm120_megamoe_asymmetric", "sm120_megamoe_packed")
                    and ws is not None
                    and not kw.get("defer_finalize", False)
                    and hidden_states.ndim == 2
                    and hidden_states.shape[0] == 1
                    and hidden_states.shape[1] == 2048
                    and hidden_states.dtype == torch.bfloat16
                ):
                    if moe_bk in ("sm120_megamoe_asymmetric", "sm120_megamoe_packed"):
                        ext.run_megamoe_asymmetric(
                            hidden_states,
                            moe_self.gate.weight,
                            moe_self.shared_expert.gate_up_proj.weight,
                            moe_self.shared_expert.down_proj.weight,
                            ws["sh_scalar"],
                            ws["w13_u8"],
                            ws["w13_sf_u8"],
                            moe_self.experts.g1_alphas,
                            ws["g1"],
                            ws["w2_u8"],
                            ws["w2_sf_u8"],
                            moe_self.experts.g2_alphas,
                            ws["g2"],
                            ws["out"],
                            ws["rl"],
                            ws["shi"],
                            ws["shs"],
                            ws["xq"],
                            ws["xs"],
                            ws["z"],
                            ws["zsf"],
                            ws["epochs_asym"],
                            ws["bars_asym"],
                            ws["hw_cnt"],
                            moe_bk == "sm120_megamoe_packed",
                        )
                    else:
                        ext.run_megamoe(
                            hidden_states,
                            moe_self.gate.weight,
                            moe_self.shared_expert.gate_up_proj.weight,
                            moe_self.shared_expert.down_proj.weight,
                            ws["sh_scalar"],
                            ws["w13_u8"],
                            ws["w13_sf_u8"],
                            moe_self.experts.g1_alphas,
                            ws["g1"],
                            ws["w2_u8"],
                            ws["w2_sf_u8"],
                            moe_self.experts.g2_alphas,
                            ws["g2"],
                            ws["out"],
                            ws["rl"],
                            ws["shi"],
                            ws["shs"],
                            ws["xq"],
                            ws["xs"],
                            ws["z"],
                            ws["zsf"],
                            ws["epochs"],
                            ws["bars"],
                            ws["hw_cnt"],
                        )
                    return ws["out"]
                return orig_moe_fwd(moe_self, hidden_states, forward_batch=forward_batch, **kw)

            Qwen2MoeSparseMoeBlock.forward = patched_moe_fwd
            Qwen2MoeSparseMoeBlock._evolith_patched = True

        if not getattr(Qwen3_5GatedDeltaNet, "_evolith_patched", False):
            orig_in_proj = Qwen3_5GatedDeltaNet._forward_input_proj

            def patched_in_proj(gdn_self, hidden_states):
                pol = state["active_policy"]
                gemv_bk = pol.get("wide_gemv_backend", "stock_cublas")
                w_fused = getattr(gdn_self, "_fused_in_proj_weight", None)
                if (
                    gemv_bk in GDN_GEMV_MODES
                    and w_fused is not None
                    and state["gpu_counters"] is not None
                    and isinstance(hidden_states, torch.Tensor)
                    and hidden_states.ndim == 2
                    and hidden_states.shape[0] == 1
                    and hidden_states.shape[1] == 2048
                    and hidden_states.is_contiguous()
                    and hidden_states.dtype == torch.bfloat16
                ):
                    mode = GDN_GEMV_MODES[gemv_bk]
                    w_mat = w_fused if w_fused.shape[1] == 2048 else w_fused.t().contiguous()
                    fused_out = ext.run_gemv_k2048(
                        hidden_states, w_mat, mode, state["gpu_counters"][2:3]
                    )
                    sp = gdn_self._fused_in_proj_qkvz_width
                    return fused_out[:, :sp], fused_out[:, sp:]
                return orig_in_proj(gdn_self, hidden_states)

            Qwen3_5GatedDeltaNet._forward_input_proj = patched_in_proj
            Qwen3_5GatedDeltaNet._evolith_patched = True

        # Wire per-instance GDN norm+out_proj fusion, QSA gate+o_proj / qkv_proj, and QSAIndexer index_qk_proj
        for mod in self.model.modules():
            if (
                isinstance(mod, Qwen3_5GatedDeltaNet)
                and not getattr(mod, "_evolith_outp_hooked", False)
                and hasattr(mod, "norm")
                and hasattr(mod, "out_proj")
                and getattr(mod.out_proj, "weight", None) is not None
                and tuple(mod.out_proj.weight.shape) == (2048, 4096)
                and tuple(mod.norm.weight.shape) == (128,)
            ):
                d4096 = torch.zeros((1, 4096), dtype=torch.bfloat16, device=dev)
                gdn_ws = {
                    "out": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "dummy_4096": d4096,
                    "dummy_32_128": d4096.view(32, 128),
                    "eps": float(getattr(mod.norm, "eps", 1e-6)),
                    "gate_mode": (
                        1 if getattr(mod.norm, "activation", "sigmoid") in ("silu", "swish") else 0
                    ),
                    "hw_cnt": gpu_counters[3:4],
                }
                mod._evolith_gdn_ws = gdn_ws
                mod._evolith_precomputed_out = None
                state["gdn_modules"].append(mod)
                orig_gdn_norm_fwd = mod.norm.forward
                orig_gdn_outp_fwd = mod.out_proj.forward

                def _make_gdn_hooks(m_ref, ws_ref, orig_nf, orig_of):
                    def _norm_fwd(x, z=None, *a, **kw):
                        pol = state["active_policy"]
                        if (
                            pol.get("gated_outproj_backend", "stock_separate") in GATED_OUTPROJ_MODES
                            and z is not None
                            and not a
                            and not kw
                            and isinstance(x, torch.Tensor)
                            and isinstance(z, torch.Tensor)
                            and tuple(x.shape) == (32, 128)
                            and tuple(z.shape) == (32, 128)
                            and x.is_contiguous()
                            and z.is_contiguous()
                            and x.dtype == torch.bfloat16
                            and z.dtype == torch.bfloat16
                        ):
                            ext.run_gated_outproj(
                                x,
                                z,
                                m_ref.norm.weight,
                                m_ref.out_proj.weight,
                                ws_ref["out"],
                                ws_ref["eps"],
                                ws_ref["gate_mode"],
                                ws_ref["hw_cnt"],
                                GATED_OUTPROJ_MODES[pol["gated_outproj_backend"]],
                            )
                            m_ref._evolith_precomputed_out = (
                                ws_ref["dummy_4096"].data_ptr(),
                                ws_ref["out"],
                            )
                            return ws_ref["dummy_32_128"]
                        return orig_nf(x, z, *a, **kw)

                    def _outp_fwd(inp, *a, **kw):
                        pre = m_ref._evolith_precomputed_out
                        if (
                            pre is not None
                            and isinstance(inp, torch.Tensor)
                            and inp.data_ptr() == pre[0]
                        ):
                            m_ref._evolith_precomputed_out = None
                            return pre[1], None
                        m_ref._evolith_precomputed_out = None
                        return orig_of(inp, *a, **kw)

                    return _norm_fwd, _outp_fwd

                mod.norm.forward, mod.out_proj.forward = _make_gdn_hooks(
                    mod, gdn_ws, orig_gdn_norm_fwd, orig_gdn_outp_fwd
                )
                mod._evolith_outp_hooked = True

            if (
                isinstance(mod, Qwen3_5AttentionDecoderLayer)
                and not getattr(mod, "_evolith_qsa_hooked", False)
                and hasattr(mod, "o_proj")
                and getattr(mod.o_proj, "weight", None) is not None
                and tuple(mod.o_proj.weight.shape) == (2048, 4096)
            ):
                qsa_ws = {
                    "out": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "dummy_4096": torch.zeros((1, 4096), dtype=torch.bfloat16, device=dev),
                    "dummy_norm_w": torch.ones((128,), dtype=torch.bfloat16, device=dev),
                    "hw_cnt_outp": gpu_counters[3:4],
                    "hw_cnt_gemv": gpu_counters[5:6],
                }
                mod._evolith_qsa_ws = qsa_ws
                mod._evolith_precomputed_o = None
                state["qsa_modules"].append(mod)
                orig_sa = mod.self_attention
                orig_oproj_fwd = mod.o_proj.forward

                def _make_qsa_hooks(m_ref, ws_ref, orig_sa_fn, orig_op_fn):
                    def _sa_wrapped(*a, **kw):
                        prev = state["active_qsa_layer"]
                        state["active_qsa_layer"] = m_ref
                        try:
                            return orig_sa_fn(*a, **kw)
                        finally:
                            state["active_qsa_layer"] = prev

                    def _op_fwd(inp, *a, **kw):
                        pre = m_ref._evolith_precomputed_o
                        if (
                            pre is not None
                            and isinstance(inp, torch.Tensor)
                            and inp.data_ptr() == pre[0]
                        ):
                            m_ref._evolith_precomputed_o = None
                            return pre[1], None
                        m_ref._evolith_precomputed_o = None
                        return orig_op_fn(inp, *a, **kw)

                    return _sa_wrapped, _op_fwd

                mod.self_attention, mod.o_proj.forward = _make_qsa_hooks(
                    mod, qsa_ws, orig_sa, orig_oproj_fwd
                )

                if (
                    hasattr(mod, "qkv_proj")
                    and getattr(mod.qkv_proj, "weight", None) is not None
                    and mod.qkv_proj.weight.ndim == 2
                    and mod.qkv_proj.weight.shape[1] == 2048
                ):
                    orig_qkv_fwd = mod.qkv_proj.forward

                    def _make_qkv_hook(m_ref, ws_ref, orig_qf):
                        def _qkv_fwd(inp, *a, **kw):
                            pol = state["active_policy"]
                            gbk = pol.get("wide_gemv_backend", "stock_cublas")
                            if (
                                gbk in QSA_GEMV_MODES
                                and not a
                                and not kw
                                and isinstance(inp, torch.Tensor)
                                and tuple(inp.shape) == (1, 2048)
                                and inp.is_contiguous()
                                and inp.dtype == torch.bfloat16
                            ):
                                mode = QSA_GEMV_MODES[gbk]
                                return (
                                    ext.run_gemv_k2048(
                                        inp, m_ref.qkv_proj.weight, mode, ws_ref["hw_cnt_gemv"]
                                    ),
                                    None,
                                )
                            return orig_qf(inp, *a, **kw)

                        return _qkv_fwd

                    mod.qkv_proj.forward = _make_qkv_hook(mod, qsa_ws, orig_qkv_fwd)

                idx_mod = getattr(mod, "indexer", None)
                if (
                    idx_mod is not None
                    and hasattr(idx_mod, "index_qk_proj")
                    and getattr(idx_mod.index_qk_proj, "weight", None) is not None
                    and tuple(idx_mod.index_qk_proj.weight.shape) == (640, 2048)
                ):
                    qidx_ws = {
                        "out": torch.empty((1, 640), dtype=torch.bfloat16, device=dev),
                        "hw_cnt": gpu_counters[4:5],
                    }
                    orig_qidx_fwd = idx_mod.index_qk_proj.forward

                    def _make_qidx_hook(im_ref, qw_ref, orig_if):
                        def _qidx_fwd(inp, *a, **kw):
                            pol = state["active_policy"]
                            if (
                                pol.get("qsa_index_backend", "stock_cublas") == "sm120_qsa_index_gemv"
                                and not a
                                and not kw
                                and isinstance(inp, torch.Tensor)
                                and tuple(inp.shape) == (1, 2048)
                                and inp.is_contiguous()
                                and inp.dtype == torch.bfloat16
                            ):
                                ext.run_qsa_index_gemv(
                                    inp,
                                    im_ref.index_qk_proj.weight,
                                    qw_ref["out"],
                                    qw_ref["hw_cnt"],
                                )
                                return qw_ref["out"], None
                            return orig_if(inp, *a, **kw)

                        return _qidx_fwd

                    idx_mod.index_qk_proj.forward = _make_qidx_hook(
                        idx_mod, qidx_ws, orig_qidx_fwd
                    )

                mod._evolith_qsa_hooked = True

        if not getattr(qwen4_exp_mod, "_evolith_sigmul_patched", False):
            orig_sigmul = qwen4_exp_mod.fused_sigmoid_mul

            def patched_qsa_sigmul(x, gate, inplace=False, *a, **kw):
                qsa_lyr = state["active_qsa_layer"]
                pol = state["active_policy"]
                if (
                    qsa_lyr is not None
                    and pol.get("gated_outproj_backend", "stock_separate") in GATED_OUTPROJ_MODES
                    and not a
                    and not kw
                    and isinstance(x, torch.Tensor)
                    and isinstance(gate, torch.Tensor)
                    and x.shape[0] == 1
                    and x.numel() == 4096
                    and gate.numel() == 4096
                    and x.is_contiguous()
                    and gate.is_contiguous()
                    and x.dtype == torch.bfloat16
                    and gate.dtype == torch.bfloat16
                ):
                    ws_q = qsa_lyr._evolith_qsa_ws
                    ext.run_gated_outproj(
                        x,
                        gate,
                        ws_q["dummy_norm_w"],
                        qsa_lyr.o_proj.weight,
                        ws_q["out"],
                        1e-6,
                        2,
                        ws_q["hw_cnt_outp"],
                        GATED_OUTPROJ_MODES[pol["gated_outproj_backend"]],
                    )
                    qsa_lyr._evolith_precomputed_o = (
                        ws_q["dummy_4096"].data_ptr(),
                        ws_q["out"],
                    )
                    return ws_q["dummy_4096"]
                return orig_sigmul(x, gate, *a, inplace=inplace, **kw)

            qwen4_exp_mod.fused_sigmoid_mul = patched_qsa_sigmul
            qwen4_exp_mod._evolith_sigmul_patched = True

        return res

    def patched_forward_raw(self, forward_batch, *args, **kwargs):
        mm = state["mm"]
        if mm is not None and not self.is_draft_worker and not state["capturing"]:
            arm, rst_seq, syn_seq, m_c, h_c, g_c, o_c, q_c, r_c, qkv_c = SHM_STRUCT.unpack_from(mm, 0)
            dirty = False
            if syn_seq != state["last_sync_seq"]:
                state["last_sync_seq"] = syn_seq
                if state["gpu_counters"] is not None:
                    g_vals = state["gpu_counters"].cpu().tolist()
                    m_c, h_c, g_c, o_c, q_c, qkv_c = (
                        int(g_vals[0]),
                        int(g_vals[1]),
                        int(g_vals[2]),
                        int(g_vals[3]),
                        int(g_vals[4]),
                        int(g_vals[5]),
                    )
                dirty = True
            if arm != state["active_arm"]:
                state["active_arm"] = arm
                state["active_policy"] = policies[arm]
                for hc in state["hc_modules"]:
                    hc._evolith_precomputed = None
                for gm in state["gdn_modules"]:
                    gm._evolith_precomputed_out = None
                for qm in state["qsa_modules"]:
                    qm._evolith_precomputed_o = None
                if self.decode_cuda_graph_runner is not None:
                    import gc

                    import torch

                    state["capturing"] = True
                    try:
                        torch.cuda.synchronize()
                        self.decode_cuda_graph_runner = None
                        gc.collect()
                        cap = capture_decode_graph(model_runner=self)
                        self.decode_cuda_graph_runner = cap.runner
                        torch.cuda.synchronize()
                    finally:
                        state["capturing"] = False
                        for hc in state["hc_modules"]:
                            hc._evolith_precomputed = None
                        for gm in state["gdn_modules"]:
                            gm._evolith_precomputed_out = None
                        for qm in state["qsa_modules"]:
                            qm._evolith_precomputed_o = None
                    r_c += 1
                    dirty = True
            if rst_seq != state["last_reset_seq"]:
                state["last_reset_seq"] = rst_seq
                if state["gpu_counters"] is not None:
                    state["gpu_counters"].zero_()
            if dirty:
                SHM_STRUCT.pack_into(mm, 0, arm, rst_seq, syn_seq, m_c, h_c, g_c, o_c, q_c, r_c, qkv_c)
        return orig_forward_raw(self, forward_batch, *args, **kwargs)

    mr_mod.ModelRunner.load_model = patched_load_model
    mr_mod.ModelRunner._forward_raw = patched_forward_raw


def setup_sitecustomize_env(
    arm0_policy: dict,
    arm1_policy: dict,
    shm_path: str,
    *,
    site_dir: str,
) -> None:
    os.makedirs(site_dir, mode=0o700, exist_ok=True)
    worker_dir = str(Path(__file__).resolve().parent)
    site_code = (
        "import os, sys\n"
        "if os.environ.get('EVOLITH_QWEN4_HOOK_CONFIG'):\n"
        "    import importlib.abc, importlib.machinery\n"
        "    class _Finder(importlib.abc.MetaPathFinder):\n"
        "        _done = False\n"
        "        def find_spec(self, fullname, path, target=None):\n"
        "            if not self._done and fullname == 'sglang.srt.managers.scheduler':\n"
        "                self._done = True\n"
        f"                if {worker_dir!r} not in sys.path:\n"
        f"                    sys.path.insert(0, {worker_dir!r})\n"
        "                import qwen4_megakernel_worker as _w\n"
        "                _w.install_scheduler_hooks()\n"
        "            return None\n"
        "    sys.meta_path.insert(0, _Finder())\n"
    )
    with open(os.path.join(site_dir, "sitecustomize.py"), "w") as f:
        f.write(site_code)
    cur_pp = os.environ.get("PYTHONPATH", "")
    existing = [p for p in cur_pp.split(":") if p and p not in (site_dir, worker_dir)]
    os.environ["PYTHONPATH"] = ":".join([site_dir, worker_dir, *existing])
    os.environ["EVOLITH_QWEN4_HOOK_CONFIG"] = json.dumps(
        {"arm0_policy": arm0_policy, "arm1_policy": arm1_policy, "shm_path": shm_path}
    )


def kernel_successors(events: list[dict]) -> dict[int, str]:
    """Map trace indices to the next kernel on the same device and stream."""
    streams = defaultdict(list)
    for i, event in enumerate(events):
        if event.get("cat") != "kernel" or event.get("ts") is None:
            continue
        args = event.get("args") or {}
        stream = args.get("stream", event.get("tid"))
        if stream is not None:
            streams[(event.get("pid"), args.get("device"), stream)].append((event["ts"], i))
    successors = {}
    for timeline in streams.values():
        timeline.sort()
        for (_, i), (_, j) in zip(timeline, timeline[1:], strict=False):
            successors[i] = str(events[j].get("name", ""))
    return successors


def classify_kernel_family(
    name: str, dur_us: float = 0.0, moe_is_stock: bool = True, *, next_kernel: str = ""
) -> str:
    low = name.lower()
    if "sm120_gated_outproj" in low or "_layer_norm_fwd_1pass_kernel" in low or "_fused_sigmoid_mul_kernel" in low:
        return "attn_gated_outproj"
    if "sm120_qsa_index" in low:
        return "qsa_index_proj"
    if "at::native::argmaxops<" in low:
        return "greedy_argmax"
    if "gemvx::kernel" in low:
        # Concurrent QKV work can stretch a short index GEMV past the
        # output-projection duration threshold. Prefer its stream-local consumer.
        consumer = next_kernel.lower()
        if "qsa_index_q_prep_kernel" in consumer:
            return "qsa_index_proj"
        if "grouped_gemma_rmsnorm_kernel" in consumer:
            return "other_runtime_ops"
        if "softcap_inplace_logits_kernel" in consumer or dur_us > 250.0:
            return "lm_head_projection"
        if dur_us >= 13.0:
            return "attn_gated_outproj"
        return "moe_sublayer" if moe_is_stock else "other_runtime_ops"
    if any(
        k in low
        for k in (
            "sm120_qwen4_megamoe",
            "gemmuniversal",
            "finalizemoerouting",
            "fusedbuildexpertmaps",
            "expandinputrows",
            "doactivationkernel",
            "computestridestma",
            "_router_triton_kernel",
            "_fused_gate_sigmoid_mul_add",
            "act_and_mul_kernel",
            "dot_kernel",
        )
    ):
        return "moe_sublayer"
    if any(
        k in low
        for k in (
            "sm120_hc_combine_norm_mix",
            "sm120_hc_2bar",
            "_hc_mix_persistent_kernel",
            "hc_combine",
            "grouped_gemma_rmsnorm",
        )
    ):
        return "hyperconnection"
    if "cutlass_80_wmma" in low or "sm120_bf16_gemv_" in low:
        return "gdn_wide_inproj"
    if any(k in low for k in ("gated_delta", "conv1d", "qkvzba")):
        return "gdn_recurrence_conv"
    if any(k in low for k in ("qsa_", "kernel_mha", "rmsnorm_rope_gate", "fast_topk", "kv_prepare", "kernel_kernel")):
        return "qsa_sparse_attn_indexer"
    if "ple" in low:
        return "ple_ngram_lookup"
    return "other_runtime_ops"


def cmd_prepare() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable inside container.")
    cap = torch.cuda.get_device_capability(0)
    if cap[0] != 12:
        raise RuntimeError(f"Expected SM120 Blackwell GPU, got capability {cap}.")
    t0 = time.perf_counter()
    _ = get_sm120_ext()
    compile_s = time.perf_counter() - t0
    props = torch.cuda.get_device_properties(0)
    emit_json(
        {
            "gpu": props.name,
            "capability": list(cap),
            "multi_processor_count": props.multi_processor_count,
            "total_memory_mib": int(props.total_memory // (1024 * 1024)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "compile_seconds": round(compile_s, 3),
        }
    )


def cmd_observe(args: argparse.Namespace) -> None:
    import sglang as sgl

    policy = json.loads(args.policy_json)
    with IsolatedWorkerIPC("obs") as ipc:
        shm_path = ipc.shm_path
        prof_dir = ipc.prof_dir
        write_control_arm(shm_path, 0, reset_counters=True)
        os.environ["SGLANG_TORCH_PROFILER_DIR"] = prof_dir
        setup_sitecustomize_env(policy, policy, shm_path, site_dir=ipc.site_dir)
        model_view = prepare_ro_model_view(dst=ipc.model_view_dir)

        llm = sgl.Engine(
            model_path=model_view,
            quantization="modelopt_fp4",
            tp_size=1,
            mem_fraction_static=0.84,
            disable_radix_cache=True,
            disable_prefill_cuda_graph=True,
            cuda_graph_bs_decode=[1, 2],
            trust_remote_code=True,
            log_level="error",
        )
        try:
            for _ in range(3):
                llm.flush_cache()
                llm.generate(args.prompt, {"temperature": 0.0, "max_new_tokens": 8})

            llm.flush_cache()
            for old in glob.glob(f"{prof_dir}/*"):
                os.remove(old)
            llm.start_profile()
            t1 = time.perf_counter()
            llm.generate(args.prompt, {"temperature": 0.0, "max_new_tokens": 1})
            dt1 = time.perf_counter() - t1
            llm.stop_profile()
            time.sleep(1.5)
            traces_1 = sorted(
                glob.glob(f"{prof_dir}/*.trace.json.gz") + glob.glob(f"{prof_dir}/*.json")
            )
            data_1 = None
            if traces_1:
                op1 = gzip.open if traces_1[0].endswith(".gz") else open
                with op1(traces_1[0], "rt") as f1:
                    data_1 = json.load(f1)
                for old in glob.glob(f"{prof_dir}/*"):
                    os.remove(old)

            llm.flush_cache()
            write_control_arm(shm_path, 0, reset_counters=True)
            llm.start_profile()
            t_obs = time.perf_counter()
            out = llm.generate(
                args.prompt, {"temperature": 0.0, "max_new_tokens": args.observe_tokens}
            )
            dt_obs = time.perf_counter() - t_obs
            llm.stop_profile()
            time.sleep(2.0)
            counters = sync_and_read_counters(shm_path, llm, args.prompt)
        finally:
            llm.shutdown()

        traces = sorted(
            glob.glob(f"{prof_dir}/*.trace.json.gz") + glob.glob(f"{prof_dir}/*.json")
        )
        if not traces:
            raise RuntimeError("Profiler produced no trace JSON.")
        opener = gzip.open if traces[0].endswith(".gz") else open
        with opener(traces[0], "rt") as fn:
            data = json.load(fn)

    moe_is_stock = policy.get("moe_backend", "stock_cutlass") == "stock_cutlass"

    def _accumulate_trace(tr_obj: dict | None):
        f_us: dict[str, float] = defaultdict(float)
        f_calls: dict[str, int] = defaultdict(int)
        k_us: dict[str, float] = defaultdict(float)
        k_calls: dict[str, int] = defaultdict(int)
        if tr_obj is None:
            return f_us, f_calls, k_us, k_calls
        events = tr_obj.get("traceEvents", [])
        successors = kernel_successors(events)
        for i, ev in enumerate(events):
            if ev.get("cat") == "kernel":
                kname = str(ev.get("name", "unknown"))
                dur = float(ev.get("dur", 0.0))
                fam = classify_kernel_family(
                    kname, dur_us=dur, moe_is_stock=moe_is_stock, next_kernel=successors.get(i, "")
                )
                f_us[fam] += dur
                f_calls[fam] += 1
                k_us[kname] += dur
                k_calls[kname] += 1
        return f_us, f_calls, k_us, k_calls

    fam_us_1, fam_calls_1, top_k_1, count_1 = _accumulate_trace(data_1)
    fam_us_n, fam_calls_n, top_k_n, count_n = _accumulate_trace(data)

    fam_us: dict[str, float] = {}
    fam_calls: dict[str, int] = {}
    for fk, val_n in fam_us_n.items():
        diff_us = max(0.0, val_n - fam_us_1.get(fk, 0.0))
        if diff_us > 0.0:
            fam_us[fk] = diff_us
            fam_calls[fk] = max(0, fam_calls_n[fk] - fam_calls_1.get(fk, 0))
    top_kernels: dict[str, float] = {}
    for kn, val_n in top_k_n.items():
        diff_k = max(0.0, val_n - top_k_1.get(kn, 0.0))
        if diff_k > 0.0:
            top_kernels[kn] = diff_k

    if sum(fam_us.values()) <= 0.0:
        fam_us, fam_calls, top_kernels = fam_us_n, fam_calls_n, top_k_n

    total_us = sum(fam_us.values())
    if total_us <= 0:
        raise RuntimeError("Observed zero CUDA kernel duration.")

    supported_set = {
        "moe_sublayer",
        "hyperconnection",
        "gdn_wide_inproj",
        "attn_gated_outproj",
        "qsa_index_proj",
    }
    unsupported_reasons = {
        "lm_head_projection": "LM head inferred from softcap adjacency or GEMV duration, no model hook",
        "greedy_argmax": "ATen argmax reduction on the greedy decode path, no sampler hook",
        "gdn_recurrence_conv": "Triton GDN recurrence/Conv1D has no candidate megakernel family yet",
        "qsa_sparse_attn_indexer": "TileLang/FlashInfer QSA sparse attention & indexer outside current action space",
        "ple_ngram_lookup": "Layer-2 N-gram PLE lookup outside current action space",
        "other_runtime_ops": "Sampling, copies, and runtime bookkeeping outside L1 kernel space",
    }
    families = []
    for fname, us in sorted(fam_us.items(), key=lambda kv: -kv[1]):
        sup = fname in supported_set
        families.append(
            {
                "name": fname,
                "supported": sup,
                "calls": fam_calls[fname],
                "total_us": round(us, 3),
                "share": round(us / total_us, 6),
                "reason": None if sup else unsupported_reasons.get(fname, "Unsupported family"),
            }
        )

    decode_steps = max(1, args.observe_tokens - 1)
    tok_s = decode_steps / max(1e-6, dt_obs - dt1)
    emit_json(
        {
            "scope": "single-GPU TP=1 pure-decode differential CUDA kernel profile ((N-tok - 1-tok) CUDA graph)",
            "policy": policy,
            "dispatch_counters": counters,
            "observe_tokens": args.observe_tokens,
            "approx_decode_tok_s": round(tok_s, 2),
            "total_kernel_us": round(total_us, 3),
            "families": families,
            "kernel_deltas": [
                {"name": k, "total_us": round(v, 3), "calls": max(0, count_n[k] - count_1.get(k, 0))}
                for k, v in sorted(top_kernels.items(), key=lambda kv: -kv[1])
            ],
            "top_kernels": [
                {"name": k[:120], "total_us": round(v, 3), "share": round(v / total_us, 5)}
                for k, v in sorted(top_kernels.items(), key=lambda kv: -kv[1])[:15]
            ],
            "text_preview": out.get("text", "")[:160],
        }
    )


def cmd_micro(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from flashinfer import NVFP44Over6Config, SfLayout, nvfp4_quantize
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType
    from sglang.kernels.ops.elementwise.hc_combine import hc_combine
    from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
    from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
        grouped_gemma_rmsnorm,
    )

    inc = json.loads(args.incumbent_json)
    cand = json.loads(args.candidate_json)
    ext = get_sm120_ext()
    torch.manual_seed(args.seed)
    s = torch.cuda.Stream()
    dummy_cnt = torch.zeros((1,), device="cuda", dtype=torch.int32)

    if args.family == "hyperconnection":
        nlayers = 64  # 64 * 8.45 MB = 541 MB > L2 cache (DRAM-cold!)
        block_out = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 0.4
        residual = torch.randn((1, 8192), device="cuda", dtype=torch.bfloat16) * 0.4
        normed_res = grouped_gemma_rmsnorm(
            residual, torch.zeros(8192, device="cuda", dtype=torch.bfloat16), 2048, 1e-6
        )
        snap = (
            block_out.view(torch.uint8).cpu().numpy().tobytes(),
            residual.view(torch.uint8).cpu().numpy().tobytes(),
            normed_res.view(torch.uint8).cpu().numpy().tobytes(),
        )
        w_inj = [torch.randn((4, 8192), device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(nlayers)]
        w_nrm = [torch.randn((8192,), device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(nlayers)]
        w_dwn = [torch.randn((256, 8192), device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(nlayers)]
        w_up = [torch.randn((8192, 256), device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(nlayers)]

        comb_b = torch.empty_like(residual)
        norm_b = torch.empty_like(residual)
        mix_b = torch.empty_like(block_out)
        ws_gp = torch.empty((32,), device="cuda", dtype=torch.float32)
        ws_act = torch.empty((256,), device="cuda", dtype=torch.bfloat16)
        epochs = torch.zeros((256,), device="cuda", dtype=torch.int32)
        bars = torch.zeros((3,), device="cuda", dtype=torch.int32)
        epochs_2b = torch.zeros((256,), device="cuda", dtype=torch.int32)
        bars_2b = torch.zeros((2,), device="cuda", dtype=torch.int32)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            hbk = pol_dict.get("hc_backend", "stock_3kernel")
            if hbk in ("sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix"):
                ext.run_hc_2bar(
                    block_out, residual, normed_res,
                    w_inj[l_idx], w_nrm[l_idx], w_dwn[l_idx], w_up[l_idx],
                    comb_b, norm_b, mix_b, ws_act, epochs_2b, bars_2b, 1e-6, True, dummy_cnt,
                    hbk == "sm120_hc_2bar_shared_mix",
                )
                return mix_b
            if hbk == "sm120_hc_fused_persistent":
                ext.run_hc_fused(
                    block_out, residual, normed_res,
                    w_inj[l_idx], w_nrm[l_idx], w_dwn[l_idx], w_up[l_idx],
                    comb_b, norm_b, mix_b, ws_gp, ws_act, epochs, bars, 1e-6, True, dummy_cnt,
                )
                return mix_b
            c_t = hc_combine(block_out, residual, normed_res, w_inj[l_idx], 4, 2048)
            n_t = grouped_gemma_rmsnorm(c_t, w_nrm[l_idx], 2048, 1e-6)
            return fused_hc_mix(n_t, w_dwn[l_idx], w_up[l_idx], 4, 2048)

        # Independent FP64 reference check on layer 0
        bo64 = block_out.double().reshape(2048)
        r64 = residual.double().reshape(4, 2048)
        nr64 = normed_res.double().reshape(8192)
        gates64 = 2.0 / (1.0 + torch.exp(-(w_inj[0].double() @ nr64) / 4.0))
        comb64 = r64 + gates64[:, None] * bo64[None, :]
        var64 = (comb64 * comb64).mean(dim=-1, keepdim=True)
        nrm64 = (comb64 * torch.rsqrt(var64 + 1e-6)).reshape(8192) * (1.0 + w_nrm[0].double())
        h64 = (w_dwn[0].double() @ nrm64) / 4.0
        act64 = h64 * torch.sigmoid(h64)
        ug64 = torch.sigmoid(w_up[0].double() @ act64).reshape(4, 2048)
        ref64 = (ug64 * nrm64.reshape(4, 2048)).mean(dim=0)

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        immutable_ok = (
            block_out.view(torch.uint8).cpu().numpy().tobytes() == snap[0]
            and residual.view(torch.uint8).cpu().numpy().tobytes() == snap[1]
            and normed_res.view(torch.uint8).cpu().numpy().tobytes() == snap[2]
        )
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )

    elif args.family == "moe_sublayer":
        nlayers = 16  # 16 * 450 MB = 7.2 GB > L2 cache (matches 40-layer DRAM-cold decode!)
        E, H, inter_dim, TopK = 256, 2048, 512, 8
        xm = torch.randn((1, H), device="cuda", dtype=torch.bfloat16) * 0.5
        snap_x = xm.view(torch.uint8).cpu().numpy().tobytes()
        cfg46 = NVFP44Over6Config(e4m3_max=448, err_mode="MSE", err_use_fast_math=True)
        g1_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        g2_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)

        moe_layers = []
        w31_bf_0, w2_bf_0 = None, None
        for l_idx in range(nlayers):
            wr = torch.randn((E, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w_sh_gu = torch.randn((2 * inter_dim, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w_sh_d = torch.randn((H, inter_dim), device="cuda", dtype=torch.bfloat16) * 0.05
            w_sh_sc = torch.randn((1, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w31_bf = torch.randn((E, 2 * inter_dim, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w2_bf = torch.randn((E, H, inter_dim), device="cuda", dtype=torch.bfloat16) * 0.05
            if l_idx == 0:
                w31_bf_0, w2_bf_0 = w31_bf, w2_bf
            q1_l, s1_l, a1_l, q2_l, s2_l, a2_l = [], [], [], [], [], []
            for e in range(E):
                ws2_1 = w31_bf[e].abs().amax().float() / (448.0 * 6.0)
                fq1, fs1 = nvfp4_quantize(
                    w31_bf[e], 1.0 / ws2_1, sfLayout=SfLayout.layout_128x4, backend="cute-dsl", nvfp4_4over6=cfg46
                )
                q1_l.append(fq1.reshape(2 * inter_dim, H // 2))
                s1_l.append(fs1.view(torch.uint8))
                a1_l.append(ws2_1.item())
                ws2_2 = w2_bf[e].abs().amax().float() / (448.0 * 6.0)
                fq2, fs2 = nvfp4_quantize(
                    w2_bf[e], 1.0 / ws2_2, sfLayout=SfLayout.layout_128x4, backend="cute-dsl", nvfp4_4over6=cfg46
                )
                q2_l.append(fq2.reshape(H, inter_dim // 2))
                s2_l.append(fs2.view(torch.uint8))
                a2_l.append(ws2_2.item())
            moe_layers.append(
                (
                    wr, w_sh_gu, w_sh_d, w_sh_sc,
                    torch.stack(q1_l, 0), torch.stack(s1_l, 0), torch.tensor(a1_l, device="cuda", dtype=torch.float32),
                    torch.stack(q2_l, 0), torch.stack(s2_l, 0), torch.tensor(a2_l, device="cuda", dtype=torch.float32),
                )
            )

        cand_out = torch.empty_like(xm)
        ws_rl = torch.empty((256,), device="cuda", dtype=torch.float32)
        ws_shi = torch.empty((512,), device="cuda", dtype=torch.bfloat16)
        ws_shs = torch.empty((1,), device="cuda", dtype=torch.float32)
        ws_xq = torch.empty((256,), device="cuda", dtype=torch.int32)
        ws_xs = torch.empty((128,), device="cuda", dtype=torch.uint8)
        ws_z = torch.empty((512,), device="cuda", dtype=torch.int32)
        ws_zsf = torch.empty((256,), device="cuda", dtype=torch.uint8)
        epochs = torch.zeros((128,), device="cuda", dtype=torch.int32)
        bars = torch.zeros((2,), device="cuda", dtype=torch.int32)
        epochs_asym = torch.zeros((152,), device="cuda", dtype=torch.int32)
        bars_asym = torch.zeros((2,), device="cuda", dtype=torch.int32)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            wr, w_sh_gu, w_sh_d, w_sh_sc, w13_q, w13_s, a1_t, w2_q, w2_s, a2_t = moe_layers[l_idx]
            mbk = pol_dict.get("moe_backend", "stock_cutlass")
            if mbk in ("sm120_megamoe_asymmetric", "sm120_megamoe_packed"):
                ext.run_megamoe_asymmetric(
                    xm, wr, w_sh_gu, w_sh_d, w_sh_sc.squeeze(0),
                    w13_q.view(torch.uint8), w13_s.view(torch.uint8).reshape(-1), a1_t, g1_t.reshape(1),
                    w2_q.view(torch.uint8), w2_s.view(torch.uint8).reshape(-1), a2_t, g2_t.reshape(1),
                    cand_out, ws_rl, ws_shi, ws_shs, ws_xq, ws_xs, ws_z, ws_zsf, epochs_asym, bars_asym, dummy_cnt,
                    mbk == "sm120_megamoe_packed",
                )
                return cand_out
            if mbk == "sm120_megamoe_persistent":
                ext.run_megamoe(
                    xm, wr, w_sh_gu, w_sh_d, w_sh_sc.squeeze(0),
                    w13_q.view(torch.uint8), w13_s.view(torch.uint8).reshape(-1), a1_t, g1_t.reshape(1),
                    w2_q.view(torch.uint8), w2_s.view(torch.uint8).reshape(-1), a2_t, g2_t.reshape(1),
                    cand_out, ws_rl, ws_shi, ws_shs, ws_xq, ws_xs, ws_z, ws_zsf, epochs, bars, dummy_cnt,
                )
                return cand_out
            rl = F.linear(xm, wr)
            pr = torch.softmax(rl.float(), dim=-1)
            tw, ti = torch.topk(pr, TopK, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)
            ro = torch.empty_like(xm)
            cutlass_fused_moe(
                output=ro, input=xm, token_selected_experts=ti.to(torch.int32), token_final_scales=tw,
                fc1_expert_weights=w13_q.view(torch.long), fc2_expert_weights=w2_q.view(torch.long),
                output_dtype=torch.bfloat16,
                quant_scales=[g1_t, w13_s.view(torch.int32), a1_t, g2_t, w2_s.view(torch.int32), a2_t],
                activation_type=ActivationType.Swiglu,
            )
            gu = F.linear(xm, w_sh_gu)
            shi = (F.silu(gu[:, :inter_dim].float()) * gu[:, inter_dim:].float()).to(torch.bfloat16)
            sho = F.linear(shi, w_sh_d)
            shg = torch.sigmoid(F.linear(xm, w_sh_sc))
            return ro + (shg * sho).to(torch.bfloat16)

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        # FP64 unquantized reference vs NVFP4 stock & candidate
        wr0, w_sh_gu0, w_sh_d0, w_sh_sc0 = moe_layers[0][:4]
        x64 = xm.double().reshape(H)
        pr64 = torch.softmax(wr0.double() @ x64, dim=-1)
        tw64, ti64 = torch.topk(pr64, TopK)
        tw64 = tw64 / tw64.sum()
        ro64 = torch.zeros(H, device="cuda", dtype=torch.float64)
        assert w31_bf_0 is not None and w2_bf_0 is not None
        for slot in range(TopK):
            eid = int(ti64[slot].item())
            u64 = w31_bf_0[eid, :inter_dim].double() @ x64
            g64 = w31_bf_0[eid, inter_dim:].double() @ x64
            ro64 += tw64[slot] * (w2_bf_0[eid].double() @ (F.silu(g64) * u64))
        sh_g64 = w_sh_gu0[:inter_dim].double() @ x64
        sh_u64 = w_sh_gu0[inter_dim:].double() @ x64
        sh_o64 = w_sh_d0.double() @ (F.silu(sh_g64) * sh_u64)
        ref64 = ro64 + torch.sigmoid(w_sh_sc0.double().reshape(H) @ x64) * sh_o64

        immutable_ok = xm.view(torch.uint8).cpu().numpy().tobytes() == snap_x
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )

    elif args.family == "gdn_wide_inproj":
        # Checkpoint widths: GDN QKV + Z + B + A, QSA query + key + value.
        # Both 16-layer weight sets exceed L2 on the supported SM120 devices.
        nlayers = 16
        qsa_only = "sm120_gemv_cg_qsa" in (
            inc.get("wide_gemv_backend"), cand.get("wide_gemv_backend")
        )
        width = 8192 + 512 + 512 if qsa_only else 8192 + 4096 + 32 + 32
        modes = QSA_GEMV_MODES if qsa_only else GDN_GEMV_MODES
        xg = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 0.4
        snap_xg = xg.view(torch.uint8).cpu().numpy().tobytes()
        wg_list = [torch.randn((width, 2048), device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(nlayers)]

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            bk = pol_dict.get("wide_gemv_backend", "stock_cublas")
            if bk in modes:
                return ext.run_gemv_k2048(xg, wg_list[l_idx], modes[bk], dummy_cnt)
            return F.linear(xg, wg_list[l_idx])

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        ref64 = wg_list[0].double() @ xg.double().reshape(2048)
        immutable_ok = xg.view(torch.uint8).cpu().numpy().tobytes() == snap_xg
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )

    elif args.family == "attn_gated_outproj":
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        from sglang.srt.models.qwen3_5 import RMSNormGated

        nlayers = 40  # 30 GDN + 10 QSA = 671 MB > L2 cache (exact 40-layer hybrid decode mix!)
        x_heads = torch.randn((32, 128), device="cuda", dtype=torch.bfloat16) * 0.5
        z_heads = torch.randn((32, 128), device="cuda", dtype=torch.bfloat16) * 0.5
        x_qsa = x_heads.reshape(1, 4096).clone()
        z_qsa = z_heads.reshape(1, 4096).clone()
        snap_go = (
            x_heads.view(torch.uint8).cpu().numpy().tobytes(),
            z_heads.view(torch.uint8).cpu().numpy().tobytes(),
            x_qsa.view(torch.uint8).cpu().numpy().tobytes(),
            z_qsa.view(torch.uint8).cpu().numpy().tobytes(),
        )
        norm_mods = []
        for _ in range(nlayers):
            nm = RMSNormGated(
                128,
                eps=1e-6,
                group_size=None,
                norm_before_gate=True,
                dtype=torch.bfloat16,
                activation="sigmoid",
            ).cuda()
            nm.requires_grad_(False)
            nm.weight.copy_(torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0)
            norm_mods.append(nm)
        w_outs = [torch.randn((2048, 4096), device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(nlayers)]
        out_go = torch.empty((1, 2048), device="cuda", dtype=torch.bfloat16)
        qsa_work = torch.empty_like(x_qsa)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            obk = pol_dict.get("gated_outproj_backend", "stock_separate")
            is_qsa_layer = (l_idx % 4) == 3  # 3:1 GDN:QSA hybrid ratio in Qwen4-35B-A3B
            if obk in GATED_OUTPROJ_MODES:
                ext.run_gated_outproj(
                    x_qsa if is_qsa_layer else x_heads,
                    z_qsa if is_qsa_layer else z_heads,
                    norm_mods[l_idx].weight, w_outs[l_idx], out_go, 1e-6,
                    2 if is_qsa_layer else 0, dummy_cnt, GATED_OUTPROJ_MODES[obk],
                )
                return out_go
            if is_qsa_layer:
                qsa_work.copy_(x_qsa)
                y_q = fused_sigmoid_mul(qsa_work, z_qsa, inplace=True)
                return F.linear(y_q, w_outs[l_idx])
            return F.linear(norm_mods[l_idx](x_heads, z_heads).reshape(1, 4096), w_outs[l_idx])

        out_inc_gdn = run_arm(inc, 0).clone()
        out_cnd_gdn = run_arm(cand, 0).clone()
        out_inc_qsa = run_arm(inc, 3).clone()
        out_cnd_qsa = run_arm(cand, 3).clone()
        torch.cuda.synchronize()

        xh64 = x_heads.double()
        zh64 = z_heads.double()
        rstd64 = torch.rsqrt((xh64 * xh64).mean(dim=-1, keepdim=True) + 1e-6)
        y_gdn64 = (xh64 * rstd64 * norm_mods[0].weight.double()[None, :]) * torch.sigmoid(zh64)
        ref_gdn64 = w_outs[0].double() @ y_gdn64.reshape(4096)
        ref_qsa64 = w_outs[3].double() @ (x_qsa.double().reshape(4096) * torch.sigmoid(z_qsa.double().reshape(4096)))

        immutable_ok = (
            x_heads.view(torch.uint8).cpu().numpy().tobytes() == snap_go[0]
            and z_heads.view(torch.uint8).cpu().numpy().tobytes() == snap_go[1]
            and x_qsa.view(torch.uint8).cpu().numpy().tobytes() == snap_go[2]
            and z_qsa.view(torch.uint8).cpu().numpy().tobytes() == snap_go[3]
        )
        finite_ok = bool(torch.isfinite(out_cnd_gdn).all().item() and torch.isfinite(out_cnd_qsa).all().item())
        acc_gdn = compute_micro_accuracy_metrics(
            out_cnd_gdn.double().reshape(-1).cpu().numpy(),
            out_inc_gdn.double().reshape(-1).cpu().numpy(),
            ref_gdn64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )
        acc_qsa = compute_micro_accuracy_metrics(
            out_cnd_qsa.double().reshape(-1).cpu().numpy(),
            out_inc_qsa.double().reshape(-1).cpu().numpy(),
            ref_qsa64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )
        # Keep worst-case error / norm deviation across both GDN and QSA sub-contracts
        r_gdn = float(acc_gdn["norm_ratio_vs_fp64"])
        r_qsa = float(acc_qsa["norm_ratio_vs_fp64"])
        worst_norm_ratio = r_gdn if abs(r_gdn - 1.0) >= abs(r_qsa - 1.0) else r_qsa
        acc_metrics = {
            "correct": bool(acc_gdn["correct"]) and bool(acc_qsa["correct"]),
            "immutable_preserved": bool(immutable_ok),
            "finite": bool(acc_gdn["finite"]) and bool(acc_qsa["finite"]),
            "max_abs_vs_incumbent": max(float(acc_gdn["max_abs_vs_incumbent"]), float(acc_qsa["max_abs_vs_incumbent"])),
            "rel_l2_vs_incumbent": max(float(acc_gdn["rel_l2_vs_incumbent"]), float(acc_qsa["rel_l2_vs_incumbent"])),
            "cos_vs_incumbent": min(float(acc_gdn["cos_vs_incumbent"]), float(acc_qsa["cos_vs_incumbent"])),
            "max_abs_vs_fp64": max(float(acc_gdn["max_abs_vs_fp64"]), float(acc_qsa["max_abs_vs_fp64"])),
            "rel_l2_vs_fp64": max(float(acc_gdn["rel_l2_vs_fp64"]), float(acc_qsa["rel_l2_vs_fp64"])),
            "norm_ratio_vs_fp64": worst_norm_ratio,
            "cos_vs_fp64": min(float(acc_gdn["cos_vs_fp64"]), float(acc_qsa["cos_vs_fp64"])),
        }

    elif args.family == "qsa_index_proj":
        nlayers = 64  # 64 * 2.62 MB = 168 MB > L2 cache (DRAM-cold!)
        xi = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 0.4
        snap_xi = xi.view(torch.uint8).cpu().numpy().tobytes()
        wq_list = [torch.randn((640, 2048), device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(nlayers)]
        out_qi = torch.empty((1, 640), device="cuda", dtype=torch.bfloat16)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            if pol_dict.get("qsa_index_backend", "stock_cublas") == "sm120_qsa_index_gemv":
                ext.run_qsa_index_gemv(xi, wq_list[l_idx], out_qi, dummy_cnt)
                return out_qi
            return F.linear(xi, wq_list[l_idx])

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        ref64 = wq_list[0].double() @ xi.double().reshape(2048)
        immutable_ok = xi.view(torch.uint8).cpu().numpy().tobytes() == snap_xi
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )
    else:
        raise ValueError(f"Unsupported microbenchmark family: {args.family}")

    # Warm up both arms on stream `s` before CUDA Graph capture
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = run_arm(inc, 0)
            _ = run_arm(cand, 0)
    torch.cuda.current_stream().wait_stream(s)

    g_inc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_inc, stream=s):
        for l_idx in range(nlayers):
            _ = run_arm(inc, l_idx)

    g_cnd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cnd, stream=s):
        for l_idx in range(nlayers):
            _ = run_arm(cand, l_idx)

    for _ in range(5):
        g_inc.replay()
        g_cnd.replay()
    torch.cuda.synchronize()

    inc_samples: list[float] = []
    cnd_samples: list[float] = []
    for rnd in range(args.rounds):
        ev_a0, ev_a1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_b0, ev_b1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if rnd % 2 == 0:
            ev_a0.record()
            for _ in range(args.iterations):
                g_inc.replay()
            ev_a1.record()
            ev_b0.record()
            for _ in range(args.iterations):
                g_cnd.replay()
            ev_b1.record()
            torch.cuda.synchronize()
            inc_samples.append(ev_a0.elapsed_time(ev_a1) * 1000.0 / (args.iterations * nlayers))
            cnd_samples.append(ev_b0.elapsed_time(ev_b1) * 1000.0 / (args.iterations * nlayers))
        else:
            ev_b0.record()
            for _ in range(args.iterations):
                g_cnd.replay()
            ev_b1.record()
            ev_a0.record()
            for _ in range(args.iterations):
                g_inc.replay()
            ev_a1.record()
            torch.cuda.synchronize()
            cnd_samples.append(ev_b0.elapsed_time(ev_b1) * 1000.0 / (args.iterations * nlayers))
            inc_samples.append(ev_a0.elapsed_time(ev_a1) * 1000.0 / (args.iterations * nlayers))

    emit_json(
        {
            "family": args.family,
            "seed": args.seed,
            **acc_metrics,
            "incumbent_us": [round(v, 4) for v in inc_samples],
            "candidate_us": [round(v, 4) for v in cnd_samples],
        }
    )


def cmd_abba(args: argparse.Namespace) -> None:
    import statistics

    import sglang as sgl

    inc = json.loads(args.incumbent_json)
    cand = json.loads(args.candidate_json)
    with IsolatedWorkerIPC("abba") as ipc:
        shm_path = ipc.shm_path
        write_control_arm(shm_path, 0, reset_counters=True)
        setup_sitecustomize_env(inc, cand, shm_path, site_dir=ipc.site_dir)
        model_view = prepare_ro_model_view(dst=ipc.model_view_dir)

        llm = sgl.Engine(
            model_path=model_view,
            quantization="modelopt_fp4",
            tp_size=1,
            mem_fraction_static=0.84,
            disable_radix_cache=True,
            disable_prefill_cuda_graph=True,
            cuda_graph_bs_decode=[1],
            trust_remote_code=True,
            log_level="error",
        )
        tokenizer = llm.tokenizer_manager.tokenizer
        prompt_ids = tokenizer.encode(args.prompt)

        def run_one_arm(arm: int) -> dict:
            # 1. Switch arm & trigger untimed decode CUDA Graph recapture on frozen weights
            write_control_arm(shm_path, arm, reset_counters=True)
            llm.flush_cache()
            _ = llm.generate(input_ids=prompt_ids, sampling_params={"temperature": 0.0, "max_new_tokens": 4})

            # 2. Measure 1-token prefill latency
            llm.flush_cache()
            t0 = time.perf_counter()
            _ = llm.generate(input_ids=prompt_ids, sampling_params={"temperature": 0.0, "max_new_tokens": 1})
            t_prefill = time.perf_counter() - t0

            # 3. Measure full N-token deterministic greedy generation & record dispatch counts
            write_control_arm(shm_path, arm, reset_counters=True)
            llm.flush_cache()
            t1 = time.perf_counter()
            out = llm.generate(
                input_ids=prompt_ids,
                sampling_params={"temperature": 0.0, "max_new_tokens": args.decode_tokens},
            )
            t_full = time.perf_counter() - t1
            counters = sync_and_read_counters(shm_path, llm, prompt_ids)
            out_ids = out.get("output_ids")
            if not out_ids:
                out_ids = tokenizer.encode(out.get("text", ""), add_special_tokens=False)
            decode_s = max(1e-6, t_full - t_prefill)
            return {
                "prefill_s": round(t_prefill, 6),
                "total_s": round(t_full, 6),
                "decode_s": round(decode_s, 6),
                "decode_us": round(decode_s * 1e6, 2),
                "decode_tok_s": round((args.decode_tokens - 1) / decode_s, 2),
                "token_ids": list(out_ids),
                "text": out.get("text", ""),
                "counters": counters,
            }

        pairs_log: list[dict] = []
        inc_us: list[float] = []
        cnd_us: list[float] = []
        inc_tok_s: list[float] = []
        cnd_tok_s: list[float] = []
        last_cnd_counters: dict = {}

        try:
            for pair_idx in range(args.pairs):
                order = "AB" if pair_idx % 2 == 0 else "BA"
                if order == "AB":
                    res_inc = run_one_arm(0)
                    res_cnd = run_one_arm(1)
                else:
                    res_cnd = run_one_arm(1)
                    res_inc = run_one_arm(0)
                inc_us.append(res_inc["decode_us"])
                cnd_us.append(res_cnd["decode_us"])
                inc_tok_s.append(res_inc["decode_tok_s"])
                cnd_tok_s.append(res_cnd["decode_tok_s"])
                last_cnd_counters = res_cnd["counters"]
                pairs_log.append(
                    {
                        "pair": pair_idx,
                        "order": order,
                        "incumbent_decode_s": res_inc["decode_s"],
                        "candidate_decode_s": res_cnd["decode_s"],
                        "incumbent_tok_s": res_inc["decode_tok_s"],
                        "candidate_tok_s": res_cnd["decode_tok_s"],
                        "tokens_match": res_inc["token_ids"] == res_cnd["token_ids"],
                        "incumbent_token_ids": res_inc["token_ids"],
                        "candidate_token_ids": res_cnd["token_ids"],
                        "incumbent_counters": res_inc["counters"],
                        "candidate_counters": res_cnd["counters"],
                        "incumbent_text": res_inc["text"],
                        "candidate_text": res_cnd["text"],
                    }
                )
        finally:
            llm.shutdown()

    baseline_ids = pairs_log[0]["incumbent_token_ids"]
    all_identical = all(
        p["incumbent_token_ids"] == baseline_ids and p["candidate_token_ids"] == baseline_ids
        for p in pairs_log
    )
    emit_json(
        {
            "incumbent_policy": inc,
            "candidate_policy": cand,
            "decode_tokens": args.decode_tokens,
            "pairs_count": args.pairs,
            "tokens_identical": all_identical,
            "incumbent_decode_us": inc_us,
            "candidate_decode_us": cnd_us,
            "incumbent_median_tok_s": round(statistics.median(inc_tok_s), 2),
            "candidate_median_tok_s": round(statistics.median(cnd_tok_s), 2),
            "candidate_dispatch_counts": last_cnd_counters,
            "sample_text": pairs_log[0].get("candidate_text", "") if pairs_log else "",
            "pairs": pairs_log,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")

    p_obs = sub.add_parser("observe")
    p_obs.add_argument("--policy-json", required=True)
    p_obs.add_argument("--prompt", required=True)
    p_obs.add_argument("--observe-tokens", type=int, default=24)

    p_mic = sub.add_parser("micro")
    p_mic.add_argument("--family", required=True)
    p_mic.add_argument("--incumbent-json", required=True)
    p_mic.add_argument("--candidate-json", required=True)
    p_mic.add_argument("--rounds", type=int, default=19)
    p_mic.add_argument("--iterations", type=int, default=30)
    p_mic.add_argument("--seed", type=int, default=31)

    p_ab = sub.add_parser("abba")
    p_ab.add_argument("--incumbent-json", required=True)
    p_ab.add_argument("--candidate-json", required=True)
    p_ab.add_argument("--prompt", required=True)
    p_ab.add_argument("--decode-tokens", type=int, default=64)
    p_ab.add_argument("--pairs", type=int, default=5)

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare()
    elif args.cmd == "observe":
        cmd_observe(args)
    elif args.cmd == "micro":
        cmd_micro(args)
    elif args.cmd == "abba":
        cmd_abba(args)


if __name__ == "__main__":
    main()
