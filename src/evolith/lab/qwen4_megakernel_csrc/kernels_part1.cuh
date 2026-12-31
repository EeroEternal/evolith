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
