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
