// Fused SM87 (Jetson AGX Orin) BF16 / INT8-rowwise CUDA kernels for InternVLA-A1.5 FlashRT v2.
// Pure CUDA + pybind11 (raw device pointers, zero PyTorch C++ ABI dependency, 100% CUDA-Graph safe).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <cmath>

namespace py = pybind11;

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_max(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ int8_t quant_i8(float v, float inv_scale) {
    float q = rintf(v * inv_scale);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(q));
}

// ---------------------------------------------------------------------------
// 1. Vectorized (int4 = 8 bf16) split SiLU * Up from fused [M, 2 * inter]
// ---------------------------------------------------------------------------
__global__ void silu_mul_split_bf16_vec8_kernel(
    const int4* __restrict__ gu,
    int4* __restrict__ out,
    int M,
    int inter_v8)
{
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= inter_v8) return;
    const size_t base = (size_t)row * (2 * inter_v8) + col;
    const int4 g_pack = gu[base];
    const int4 u_pack = gu[base + inter_v8];
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g_pack);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u_pack);
    int4 o_pack;
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&o_pack);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = bf16_to_f32(gp[i]);
        const float u = bf16_to_f32(up[i]);
        op[i] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
    }
    out[(size_t)row * inter_v8 + col] = o_pack;
}

__global__ void silu_mul_split_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int M,
    int inter)
{
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || i >= inter) return;
    const size_t base = (size_t)row * (2 * inter) + i;
    const float g = bf16_to_f32(gu[base]);
    const float u = bf16_to_f32(gu[base + inter]);
    out[(size_t)row * inter + i] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

// ---------------------------------------------------------------------------
// 2. Vectorized split of [M, cdim + vdim] -> qkv [M, cdim], z [M, vdim]
// ---------------------------------------------------------------------------
__global__ void split_qkvz_bf16_vec8_kernel(
    const int4* __restrict__ src,
    int4* __restrict__ qkv_out,
    int4* __restrict__ z_out,
    int M,
    int cdim_v8,
    int vdim_v8,
    int stride_v8)
{
    const int row = blockIdx.y;
    if (row >= M) return;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int4* row_ptr = src + (size_t)row * stride_v8;
    if (col < cdim_v8) {
        qkv_out[(size_t)row * cdim_v8 + col] = row_ptr[col];
    } else if (col < cdim_v8 + vdim_v8) {
        z_out[(size_t)row * vdim_v8 + (col - cdim_v8)] = row_ptr[col];
    }
}

// ---------------------------------------------------------------------------
// 2b. Register-tiled Strided Depthwise Causal Conv1d (K=4) + SiLU
//     Reads directly from strided qkvz/qkvzba [S, src_stride] with optional
//     read-only state_in [3, cdim] and optional state_out [3, cdim].
//     Grid: ((cdim + 255)/256, tiles_s), Block: 256
// ---------------------------------------------------------------------------
constexpr int kConvTileS = 64;

__global__ void causal_conv1d_strided_k4_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,       // [S, src_stride]
    const __nv_bfloat16* __restrict__ weight,    // [cdim, 4]
    const __nv_bfloat16* __restrict__ state_in,  // [3, cdim] or nullptr (read-only!)
    __nv_bfloat16* __restrict__ out,             // [S, cdim]
    __nv_bfloat16* __restrict__ state_out,       // [3, cdim] or nullptr
    int S,
    int cdim,
    int src_stride)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cdim) return;
    const int t0 = blockIdx.y * kConvTileS;
    const int t1 = min(t0 + kConvTileS, S);
    if (t0 >= S) return;

    const __nv_bfloat16* w_ptr = weight + (size_t)c * 4;
    const float w0 = bf16_to_f32(w_ptr[0]);
    const float w1 = bf16_to_f32(w_ptr[1]);
    const float w2 = bf16_to_f32(w_ptr[2]);
    const float w3 = bf16_to_f32(w_ptr[3]);

    auto load_x = [&](int t) -> float {
        if (t >= 0) {
            return bf16_to_f32(src[(size_t)t * src_stride + c]);
        } else if (state_in != nullptr) {
            // t in {-3, -2, -1} -> state_in[3 + t, c]
            return bf16_to_f32(state_in[(size_t)(3 + t) * cdim + c]);
        }
        return 0.0f;
    };

    float xm3 = load_x(t0 - 3);
    float xm2 = load_x(t0 - 2);
    float xm1 = load_x(t0 - 1);

    for (int t = t0; t < t1; ++t) {
        const float x0 = bf16_to_f32(src[(size_t)t * src_stride + c]);
        const float acc = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0;
        const float silu = acc / (1.0f + __expf(-acc));
        out[(size_t)t * cdim + c] = f32_to_bf16(silu);
        xm3 = xm2;
        xm2 = xm1;
        xm1 = x0;
    }

    if (state_out != nullptr && t1 == S) {
        state_out[(size_t)0 * cdim + c] = f32_to_bf16(xm3);
        state_out[(size_t)1 * cdim + c] = f32_to_bf16(xm2);
        state_out[(size_t)2 * cdim + c] = f32_to_bf16(xm1);
    }
}

// ---------------------------------------------------------------------------
// 2c. Fused Per-Head RMSNorm * SiLU(z) reading z directly from strided qkvz(ba)
//     Grid: (H, S), Block: 128 (assumes D == 128)
// ---------------------------------------------------------------------------
__global__ void rms_norm_gated_silu_strided_z_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ gdn_o,  // [S, H, 128]
    const __nv_bfloat16* __restrict__ z_src,  // [S, z_stride]
    const __nv_bfloat16* __restrict__ norm_w, // [128]
    __nv_bfloat16* __restrict__ out,          // [S, H * 128]
    int S,
    int H,
    int z_stride,
    int z_col_offset,
    float eps)
{
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= H || s >= S || d >= 128) return;

    __shared__ float smem[8];
    const size_t idx = (size_t)(s * H + h) * 128 + d;
    const float xv = bf16_to_f32(gdn_o[idx]);
    const float ss = block_reduce_sum(xv * xv, smem);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const float zv = bf16_to_f32(z_src[(size_t)s * z_stride + z_col_offset + h * 128 + d]);
    const float sz = zv / (1.0f + __expf(-zv));
    out[idx] = f32_to_bf16(xv * inv_rms * bf16_to_f32(norm_w[d]) * sz);
}

// ---------------------------------------------------------------------------
// 3a. GDN Q/K L2Norm + V split directly from conv_out [S, 3*H*D]
// ---------------------------------------------------------------------------
__global__ void gdn_split_l2norm_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    __nv_bfloat16* __restrict__ q_l2,
    __nv_bfloat16* __restrict__ k_l2,
    __nv_bfloat16* __restrict__ v_out,
    int S,
    int H,
    float eps)
{
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= H || s >= S || d >= 128) return;

    __shared__ float smem[8];
    const int hd = H * 128;
    const int cdim = 3 * hd;
    const __nv_bfloat16* row = conv_out + (size_t)s * cdim;

    const int q_off = h * 128 + d;
    const int k_off = hd + h * 128 + d;
    const int v_off = 2 * hd + h * 128 + d;
    const int out_idx = (s * H + h) * 128 + d;

    const float qv = bf16_to_f32(row[q_off]);
    const float q_ss = block_reduce_sum(qv * qv, smem);
    q_l2[out_idx] = f32_to_bf16(qv * rsqrtf(q_ss + eps));

    const float kv = bf16_to_f32(row[k_off]);
    const float k_ss = block_reduce_sum(kv * kv, smem);
    k_l2[out_idx] = f32_to_bf16(kv * rsqrtf(k_ss + eps));

    v_out[out_idx] = row[v_off];
}

// ---------------------------------------------------------------------------
// 3b. Fused GDN gating + per-64-token chunk inclusive cumsum
// ---------------------------------------------------------------------------
__global__ void gdn_gating_cumsum64_bf16_kernel(
    const __nv_bfloat16* __restrict__ ba_in,
    const float* __restrict__ neg_A_exp,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ beta_out,
    __nv_bfloat16* __restrict__ g_cs_out,
    int S,
    int H,
    int ba_stride,
    int b_col_offset)
{
    const int h = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;
    const int s = chunk * 64 + tid;

    __shared__ float g_smem[64];
    float g_val = 0.0f;
    if (s < S) {
        const __nv_bfloat16* row = ba_in + (size_t)s * ba_stride + b_col_offset;
        const float b = bf16_to_f32(row[h]);
        const float a = bf16_to_f32(row[H + h]);
        const float beta = 1.0f / (1.0f + __expf(-b));
        beta_out[s * H + h] = f32_to_bf16(beta);
        const float x = a + dt_bias[h];
        const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
        g_val = neg_A_exp[h] * sp;
    }
    g_smem[tid] = g_val;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 64; step <<= 1) {
        float add = (tid >= step) ? g_smem[tid - step] : 0.0f;
        __syncthreads();
        g_smem[tid] += add;
        __syncthreads();
    }
    if (s < S) {
        g_cs_out[s * H + h] = f32_to_bf16(g_smem[tid]);
    }
}

// ---------------------------------------------------------------------------
// 3c. CROWN JEWEL v3 (256-thread Warp-Per-Row Zero-Barrier + Tensor-Core S_0):
//     Action Expert Single-Chunk (S <= 32, H=16, D=128) Read-Only-State GDN!
//     Grid: (H,), Block: 256 (8 warps; each warp handles 1 row s via 4 elems/lane ->
//     ZERO block barriers during L2Norm and RMSNorm!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_allreduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void gdn_ro_stage1_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ conv_out,  // [S, 3 * H * 128]
    const __nv_bfloat16* __restrict__ ba_in,     // [S, ba_stride]
    const float* __restrict__ neg_A_exp,         // [H]
    const float* __restrict__ dt_bias,           // [H]
    __nv_bfloat16* __restrict__ wq_cat,          // [H, 2 * S, 128]
    __nv_bfloat16* __restrict__ u_out,           // [H, S, 128]
    float* __restrict__ qk_tril_out,             // [H, 32, 32]
    float* __restrict__ exp_g_out,               // [H, 32]
    int S,
    int H,
    int ba_stride,
    int b_col_offset,
    float l2_eps)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255 (8 warps)
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;    // 0..31
    if (h >= H) return;

    __shared__ __nv_bfloat16 q_sm[32][128];
    __shared__ __nv_bfloat16 k_sm[32][128];
    __shared__ __nv_bfloat16 v_sm[32][128];
    __shared__ float A_sm[32][32];
    __shared__ float beta_sm[32];
    __shared__ float g_cs_sm[32];
    __shared__ float exp_g_sm[32];

    const int hd = H * 128;
    const int cdim = 3 * hd;
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

    // Step 1: 8 warps load & warp-allreduce L2Norm Q & K (ZERO __syncthreads inside loop!)
    for (int s = wid; s < S; s += 8) {
        const __nv_bfloat16* row = conv_out + (size_t)s * cdim;
        float q0 = bf16_to_f32(row[h * 128 + lane]);
        float q1 = bf16_to_f32(row[h * 128 + lane + 32]);
        float q2 = bf16_to_f32(row[h * 128 + lane + 64]);
        float q3 = bf16_to_f32(row[h * 128 + lane + 96]);
        float q_ss = warp_allreduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_ss + l2_eps) * q_scale;

        __nv_bfloat16* q_dst = wq_cat + (size_t)(h * (2 * S) + S + s) * 128;
        __nv_bfloat16 bq0 = f32_to_bf16(q0 * q_inv);
        __nv_bfloat16 bq1 = f32_to_bf16(q1 * q_inv);
        __nv_bfloat16 bq2 = f32_to_bf16(q2 * q_inv);
        __nv_bfloat16 bq3 = f32_to_bf16(q3 * q_inv);
        q_sm[s][lane] = bq0;      q_dst[lane] = bq0;
        q_sm[s][lane + 32] = bq1; q_dst[lane + 32] = bq1;
        q_sm[s][lane + 64] = bq2; q_dst[lane + 64] = bq2;
        q_sm[s][lane + 96] = bq3; q_dst[lane + 96] = bq3;

        float k0 = bf16_to_f32(row[hd + h * 128 + lane]);
        float k1 = bf16_to_f32(row[hd + h * 128 + lane + 32]);
        float k2 = bf16_to_f32(row[hd + h * 128 + lane + 64]);
        float k3 = bf16_to_f32(row[hd + h * 128 + lane + 96]);
        float k_ss = warp_allreduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        float k_inv = rsqrtf(k_ss + l2_eps);
        k_sm[s][lane] = f32_to_bf16(k0 * k_inv);
        k_sm[s][lane + 32] = f32_to_bf16(k1 * k_inv);
        k_sm[s][lane + 64] = f32_to_bf16(k2 * k_inv);
        k_sm[s][lane + 96] = f32_to_bf16(k3 * k_inv);

        v_sm[s][lane] = row[2 * hd + h * 128 + lane];
        v_sm[s][lane + 32] = row[2 * hd + h * 128 + lane + 32];
        v_sm[s][lane + 64] = row[2 * hd + h * 128 + lane + 64];
        v_sm[s][lane + 96] = row[2 * hd + h * 128 + lane + 96];
    }

    // Step 2: Warp 0 computes gating + inclusive cumsum in parallel with Step 1's tail
    if (wid == 0) {
        float g_val = 0.0f;
        float beta_val = 0.0f;
        if (lane < S) {
            const __nv_bfloat16* row = ba_in + (size_t)lane * ba_stride + b_col_offset;
            const float b = bf16_to_f32(row[h]);
            const float a = bf16_to_f32(row[H + h]);
            beta_val = 1.0f / (1.0f + __expf(-b));
            const float x = a + dt_bias[h];
            const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
            g_val = neg_A_exp[h] * sp;
        }
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float up = __shfl_up_sync(0xffffffff, g_val, offset);
            if (lane >= offset) g_val += up;
        }
        if (lane < S) {
            const float eg = __expf(g_val);
            beta_sm[lane] = beta_val;
            g_cs_sm[lane] = g_val;
            exp_g_sm[lane] = eg;
            exp_g_out[(size_t)h * 32 + lane] = eg;
        }
    }
    __syncthreads();

    // Step 3: 8 warps compute A[i][j] & QK[i][j] (2D balanced pair distribution, zero sqrtf!)
    float* qk_dst = qk_tril_out + (size_t)h * (32 * 32);
    // Distribute rows i in strided zigzag (wid and S-1-wid) so all 8 warps do equal work
    int pair_id = 0;
    for (int i = 0; i < S; ++i) {
        const float gi = g_cs_sm[i];
        const float bi = beta_sm[i];
        // Process j = 0..i; warp wid takes pairs with (pair_id + j) % 8 == wid
        int j_start = (wid - (pair_id & 7) + 8) & 7;
        for (int j = j_start; j <= i; j += 8) {
            float dot_kk = 0.0f;
            float dot_qk = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = lane + k * 32;
                const float kj = bf16_to_f32(k_sm[j][col]);
                dot_kk += bf16_to_f32(k_sm[i][col]) * kj;
                dot_qk += bf16_to_f32(q_sm[i][col]) * kj;
            }
            dot_kk = warp_reduce_sum(dot_kk);
            dot_qk = warp_reduce_sum(dot_qk);
            if (lane == 0) {
                const float decay = __expf(gi - g_cs_sm[j]);
                qk_dst[i * 32 + j] = dot_qk * decay;
                if (i > j) {
                    A_sm[i][j] = -bi * decay * dot_kk;
                }
            }
        }
        pair_id += (i + 1);
    }
    __syncthreads();

    // Step 4: Warp 0 does exact forward triangular solve T = (I - A)^{-1};
    //         Meanwhile warps 1..7 pre-scale k_sm & v_sm? Keep simple: solve then scale with 256 threads!
    if (wid == 0) {
        for (int i = 0; i < S; ++i) {
            if (lane == i) A_sm[i][lane] = 1.0f;
            else if (lane > i && lane < S) A_sm[i][lane] = 0.0f;
        }
        __syncwarp();
        for (int i = 1; i < S; ++i) {
            float acc = (lane < i) ? A_sm[i][lane] : 0.0f;
            if (lane < i) {
                for (int k = lane + 1; k < i; ++k) {
                    acc += A_sm[i][k] * A_sm[k][lane];
                }
            }
            __syncwarp();
            if (lane < i) A_sm[i][lane] = acc;
            __syncwarp();
        }
    }
    // In parallel (warps 1..7 don't touch A_sm, and warp 0 doesn't touch k_sm/v_sm!):
    //Wait: better synchronize cleanly after Step 4, scaling takes <1us with 256 threads.
    __syncthreads();

    // Pre-scale k_sm & v_sm with 256 threads (2 halves of 128 cols -> 2 rows per step)
    const int half_id = tid >> 7;   // 0 or 1
    const int col128 = tid & 127;   // 0..127
    for (int j = half_id; j < S; j += 2) {
        const float b = beta_sm[j];
        k_sm[j][col128] = f32_to_bf16(b * exp_g_sm[j] * bf16_to_f32(k_sm[j][col128]));
        v_sm[j][col128] = f32_to_bf16(b * bf16_to_f32(v_sm[j][col128]));
    }
    __syncthreads();

    // Step 5: Compute W and U with 256 threads (2 rows in parallel, 128 cols each)
    __nv_bfloat16* w_dst = wq_cat + (size_t)h * (2 * S) * 128;
    __nv_bfloat16* u_dst = u_out + (size_t)h * S * 128;
    for (int s = half_id; s < S; s += 2) {
        float wv = 0.0f;
        float uv = 0.0f;
        for (int j = 0; j <= s; ++j) {
            const float tij = A_sm[s][j];
            wv += tij * bf16_to_f32(k_sm[j][col128]);
            uv += tij * bf16_to_f32(v_sm[j][col128]);
        }
        w_dst[(size_t)s * 128 + col128] = f32_to_bf16(wv);
        u_dst[(size_t)s * 128 + col128] = f32_to_bf16(uv);
    }
}

__global__ void gdn_ro_stage2_gated_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ u_in,      // [H, S, 128]
    const __nv_bfloat16* __restrict__ wqs_in,    // [H, 2 * S, 128] = bmm(wq_cat, state_ro)
    const float* __restrict__ qk_tril_in,        // [H, 32, 32]
    const float* __restrict__ exp_g_in,          // [H, 32]
    const __nv_bfloat16* __restrict__ z_in,      // [S, z_stride]
    const __nv_bfloat16* __restrict__ norm_w,    // [128]
    __nv_bfloat16* __restrict__ out,             // [S, H * 128]
    int S,
    int H,
    int z_stride,
    int z_col_offset,
    float norm_eps)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255 (8 warps)
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;    // 0..31
    if (h >= H) return;

    __shared__ __nv_bfloat16 vnew_sm[32][128];
    __shared__ float qk_sm[32][32];
    __shared__ float exp_g_sm[32];

    const __nv_bfloat16* u_h = u_in + (size_t)h * S * 128;
    const __nv_bfloat16* ws_h = wqs_in + (size_t)h * (2 * S) * 128;
    const __nv_bfloat16* qs_h = ws_h + (size_t)S * 128;
    const float* qk_h = qk_tril_in + (size_t)h * (32 * 32);

    const int half_id = tid >> 7;
    const int col128 = tid & 127;
    for (int s = half_id; s < S; s += 2) {
        const float vn = bf16_to_f32(u_h[(size_t)s * 128 + col128]) - bf16_to_f32(ws_h[(size_t)s * 128 + col128]);
        vnew_sm[s][col128] = f32_to_bf16(vn);
    }
    for (int idx = tid; idx < 1024; idx += 256) {
        qk_sm[idx >> 5][idx & 31] = qk_h[idx];
    }
    if (tid < S) {
        exp_g_sm[tid] = exp_g_in[(size_t)h * 32 + tid];
    }
    __syncthreads();

    const int hd = H * 128;
    const float nw0 = bf16_to_f32(norm_w[lane]);
    const float nw1 = bf16_to_f32(norm_w[lane + 32]);
    const float nw2 = bf16_to_f32(norm_w[lane + 64]);
    const float nw3 = bf16_to_f32(norm_w[lane + 96]);

    // 8 warps each own a row s -> ZERO block barriers inside loop!
    for (int s = wid; s < S; s += 8) {
        const float eg = exp_g_sm[s];
        const __nv_bfloat16* qs_row = qs_h + (size_t)s * 128;
        float o0 = eg * bf16_to_f32(qs_row[lane]);
        float o1 = eg * bf16_to_f32(qs_row[lane + 32]);
        float o2 = eg * bf16_to_f32(qs_row[lane + 64]);
        float o3 = eg * bf16_to_f32(qs_row[lane + 96]);
        for (int j = 0; j <= s; ++j) {
            const float qkj = qk_sm[s][j];
            o0 += qkj * bf16_to_f32(vnew_sm[j][lane]);
            o1 += qkj * bf16_to_f32(vnew_sm[j][lane + 32]);
            o2 += qkj * bf16_to_f32(vnew_sm[j][lane + 64]);
            o3 += qkj * bf16_to_f32(vnew_sm[j][lane + 96]);
        }
        const float ss = warp_allreduce_sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + norm_eps);

        const __nv_bfloat16* z_row = z_in + (size_t)s * z_stride + z_col_offset + h * 128;
        __nv_bfloat16* o_dst = out + (size_t)s * hd + h * 128;
        const float z0 = bf16_to_f32(z_row[lane]);
        const float z1 = bf16_to_f32(z_row[lane + 32]);
        const float z2 = bf16_to_f32(z_row[lane + 64]);
        const float z3 = bf16_to_f32(z_row[lane + 96]);
        o_dst[lane]      = f32_to_bf16(o0 * inv_rms * nw0 * (z0 / (1.0f + __expf(-z0))));
        o_dst[lane + 32] = f32_to_bf16(o1 * inv_rms * nw1 * (z1 / (1.0f + __expf(-z1))));
        o_dst[lane + 64] = f32_to_bf16(o2 * inv_rms * nw2 * (z2 / (1.0f + __expf(-z2))));
        o_dst[lane + 96] = f32_to_bf16(o3 * inv_rms * nw3 * (z3 / (1.0f + __expf(-z3))));
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Full-Attention QKV split + Q/K RMSNorm + partial RoPE + KV scatter
// ---------------------------------------------------------------------------
__global__ void qkv_split_norm_rope_kvwrite_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm_w1,
    const __nv_bfloat16* __restrict__ k_norm_w1,
    const __nv_bfloat16* __restrict__ cos_tab,
    const __nv_bfloat16* __restrict__ sin_tab,
    const int64_t* __restrict__ dst_idx,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_k,
    __nv_bfloat16* __restrict__ kv_v,
    int M,
    int nh_q,
    int nh_kv,
    int hd,
    int rdim,
    float eps)
{
    const int head_slot = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (m >= M || d >= hd) return;

    const int qkv_stride = nh_q * 2 * hd + 2 * nh_kv * hd;
    const __nv_bfloat16* row = qkv_in + (size_t)m * qkv_stride;

    if (head_slot < nh_q) {
        __shared__ float smem[8];
        __shared__ float q_smem[256];
        const int h = head_slot;
        const float val = bf16_to_f32(row[h * 2 * hd + d]);
        const float ss = block_reduce_sum(val * val, smem);
        const float inv_rms = rsqrtf(ss / float(hd) + eps);
        const float normed = val * inv_rms * bf16_to_f32(q_norm_w1[d]);
        q_smem[d] = normed;
        __syncthreads();

        float out_v = normed;
        if (d < rdim) {
            const int half = rdim >> 1;
            const float c = bf16_to_f32(cos_tab[m * rdim + d]);
            const float s = bf16_to_f32(sin_tab[m * rdim + d]);
            const float rot = (d < half) ? -q_smem[d + half] : q_smem[d - half];
            out_v = normed * c + rot * s;
        }
        q_out[(size_t)(m * nh_q + h) * hd + d] = f32_to_bf16(out_v);
    } else if (head_slot < nh_q + nh_kv) {
        __shared__ float smem[8];
        __shared__ float k_smem[256];
        const int h = head_slot - nh_q;
        const int k_base = nh_q * 2 * hd + h * hd;
        const float val = bf16_to_f32(row[k_base + d]);
        const float ss = block_reduce_sum(val * val, smem);
        const float inv_rms = rsqrtf(ss / float(hd) + eps);
        const float normed = val * inv_rms * bf16_to_f32(k_norm_w1[d]);
        k_smem[d] = normed;
        __syncthreads();

        float out_v = normed;
        if (d < rdim) {
            const int half = rdim >> 1;
            const float c = bf16_to_f32(cos_tab[m * rdim + d]);
            const float s = bf16_to_f32(sin_tab[m * rdim + d]);
            const float rot = (d < half) ? -k_smem[d + half] : k_smem[d - half];
            out_v = normed * c + rot * s;
        }
        const int64_t dst_m = dst_idx ? dst_idx[m] : (int64_t)m;
        kv_k[(size_t)(dst_m * nh_kv + h) * hd + d] = f32_to_bf16(out_v);
    } else {
        const int h = head_slot - nh_q - nh_kv;
        const int v_base = nh_q * 2 * hd + nh_kv * hd + h * hd;
        const int64_t dst_m = dst_idx ? dst_idx[m] : (int64_t)m;
        kv_v[(size_t)(dst_m * nh_kv + h) * hd + d] = row[v_base + d];
    }
}

// ---------------------------------------------------------------------------
// 5. Vectorized 2D-grid attn_o * sigmoid(gate) directly from qkv_in
// ---------------------------------------------------------------------------
__global__ void attn_gate_sigmoid_from_qkv_bf16_2d_kernel(
    const __nv_bfloat16* __restrict__ attn_o,
    const __nv_bfloat16* __restrict__ qkv_in,
    __nv_bfloat16* __restrict__ out,
    int M,
    int nh_q,
    int hd,
    int qkv_stride)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= nh_q || m >= M || d >= hd) return;
    const size_t idx = (size_t)(m * nh_q + h) * hd + d;
    const float a = bf16_to_f32(attn_o[idx]);
    const float g = bf16_to_f32(qkv_in[(size_t)m * qkv_stride + h * 2 * hd + hd + d]);
    out[idx] = f32_to_bf16(a / (1.0f + __expf(-g)));
}

// ---------------------------------------------------------------------------
// 6a. Single-pass int4-vectorized Residual Add (+ optional x_bias) + LayerNorm
//     Optional dynamic per-row INT8 quantization (out_i8 + scale_out) for ViT INT8!
//     Fast specialization for dim == 1024 (128 threads x 8 bf16 = 1 int4/thread -> ZERO reload!)
// ---------------------------------------------------------------------------
template <bool QUANT_I8>
__global__ void residual_add_layernorm_d1024_vec8_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ x_bias,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int M,
    float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127 -> 8 elements each = 1024
    if (m >= M || tid >= 128) return;

    __shared__ float smem[8];
    const size_t off_v8 = (size_t)m * 128 + tid;
    int4 r_pack = reinterpret_cast<const int4*>(residual)[off_v8];
    const __nv_bfloat16* rp = reinterpret_cast<const __nv_bfloat16*>(&r_pack);

    float vals[8];
    float sum = 0.0f;
    float sq_sum = 0.0f;

    if (x != nullptr) {
        const int4 x_pack = reinterpret_cast<const int4*>(x)[off_v8];
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&x_pack);
        int4 xb_pack;
        const __nv_bfloat16* xbp = nullptr;
        if (x_bias != nullptr) {
            xb_pack = reinterpret_cast<const int4*>(x_bias)[tid];
            xbp = reinterpret_cast<const __nv_bfloat16*>(&xb_pack);
        }
        int4 new_r_pack;
        __nv_bfloat16* nrp = reinterpret_cast<__nv_bfloat16*>(&new_r_pack);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf16_to_f32(rp[i]) + bf16_to_f32(xp[i]);
            if (xbp != nullptr) v += bf16_to_f32(xbp[i]);
            vals[i] = v;
            nrp[i] = f32_to_bf16(v);
            sum += v;
            sq_sum += v * v;
        }
        reinterpret_cast<int4*>(residual)[off_v8] = new_r_pack;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = bf16_to_f32(rp[i]);
            vals[i] = v;
            sum += v;
            sq_sum += v * v;
        }
    }

    const float mean = block_reduce_sum(sum, smem) * (1.0f / 1024.0f);
    const float mean_sq = block_reduce_sum(sq_sum, smem) * (1.0f / 1024.0f);
    const float inv_std = rsqrtf(fmaxf(mean_sq - mean * mean, 0.0f) + eps);

    const int4 w_pack = reinterpret_cast<const int4*>(weight)[tid];
    const int4 b_pack = reinterpret_cast<const int4*>(bias)[tid];
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&w_pack);
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&b_pack);

    if constexpr (!QUANT_I8) {
        int4 o_pack;
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&o_pack);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n = (vals[i] - mean) * inv_std * bf16_to_f32(wp[i]) + bf16_to_f32(bp[i]);
            op[i] = f32_to_bf16(n);
        }
        reinterpret_cast<int4*>(out_bf16)[off_v8] = o_pack;
    } else {
        float nvals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n = (vals[i] - mean) * inv_std * bf16_to_f32(wp[i]) + bf16_to_f32(bp[i]);
            nvals[i] = n;
            amax = fmaxf(amax, fabsf(n));
        }
        const float row_amax = block_reduce_max(amax, smem);
        const float scale = fmaxf(row_amax, 1e-8f) * (1.0f / 127.0f);
        const float inv_scale = 1.0f / scale;
        if (tid == 0) out_scale[m] = scale;

        int2 q_pack;
        int8_t* qp = reinterpret_cast<int8_t*>(&q_pack);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qp[i] = quant_i8(nvals[i], inv_scale);
        }
        reinterpret_cast<int2*>(out_i8)[off_v8] = q_pack;
    }
}

__global__ void residual_add_layernorm_generic_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ x_bias,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int M,
    int dim,
    float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[8];
    __nv_bfloat16* r_row = residual + (size_t)m * dim;
    const __nv_bfloat16* x_row = x ? (x + (size_t)m * dim) : nullptr;
    __nv_bfloat16* o_row = out + (size_t)m * dim;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = bf16_to_f32(r_row[d]);
        if (x_row) {
            v += bf16_to_f32(x_row[d]);
            if (x_bias) v += bf16_to_f32(x_bias[d]);
            r_row[d] = f32_to_bf16(v);
        }
        sum += v;
        sq_sum += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(dim);
    const float mean_sq = block_reduce_sum(sq_sum, smem) / float(dim);
    const float inv_std = rsqrtf(fmaxf(mean_sq - mean * mean, 0.0f) + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = bf16_to_f32(r_row[d]);
        const float n = (v - mean) * inv_std * bf16_to_f32(weight[d]) + bf16_to_f32(bias[d]);
        o_row[d] = f32_to_bf16(n);
    }
}

// ---------------------------------------------------------------------------
// 6b. Fused ViT QKV (+ optional bias) + 2D RoPE -> [B, S, nh, 64] (BSHD for FA2!)
//     AND legacy [B, nh, S, 64] transpose variant for fallback
// ---------------------------------------------------------------------------
template <bool BSHD_OUT>
__global__ void vit_qkv_rope_d64_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [B * S, 3 * nh * 64]
    const __nv_bfloat16* __restrict__ qkv_bias,  // [3 * nh * 64] or nullptr
    const __nv_bfloat16* __restrict__ cos_tab,   // [B * S, 64]
    const __nv_bfloat16* __restrict__ sin_tab,   // [B * S, 64]
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int B,
    int S,
    int nh)
{
    const int h = blockIdx.x;
    const int bs = blockIdx.y;
    const int d = threadIdx.x;  // 0..63
    if (h >= nh || bs >= B * S || d >= 64) return;

    __shared__ float q_sm[64];
    __shared__ float k_sm[64];

    const size_t base = (size_t)bs * 3 * nh * 64;
    const int q_col = (0 * nh + h) * 64 + d;
    const int k_col = (1 * nh + h) * 64 + d;
    const int v_col = (2 * nh + h) * 64 + d;

    float qv = bf16_to_f32(qkv[base + q_col]);
    float kv = bf16_to_f32(qkv[base + k_col]);
    float vv = bf16_to_f32(qkv[base + v_col]);
    if (qkv_bias != nullptr) {
        qv += bf16_to_f32(qkv_bias[q_col]);
        kv += bf16_to_f32(qkv_bias[k_col]);
        vv += bf16_to_f32(qkv_bias[v_col]);
    }
    q_sm[d] = qv;
    k_sm[d] = kv;
    __syncthreads();

    const float c = bf16_to_f32(cos_tab[(size_t)bs * 64 + d]);
    const float sn = bf16_to_f32(sin_tab[(size_t)bs * 64 + d]);
    const float q_rot = (d < 32) ? -q_sm[d + 32] : q_sm[d - 32];
    const float k_rot = (d < 32) ? -k_sm[d + 32] : k_sm[d - 32];

    size_t dst;
    if constexpr (BSHD_OUT) {
        dst = ((size_t)bs * nh + h) * 64 + d;
    } else {
        const int b = bs / S;
        const int s = bs - b * S;
        dst = ((size_t)(b * nh + h) * S + s) * 64 + d;
    }
    q_out[dst] = f32_to_bf16(qv * c + q_rot * sn);
    k_out[dst] = f32_to_bf16(kv * c + k_rot * sn);
    v_out[dst] = f32_to_bf16(vv);
}

// ---------------------------------------------------------------------------
// 6c. Vectorized in-place GELU-tanh (+ optional bias) AND fused GELU -> INT8 rowwise
// ---------------------------------------------------------------------------
__device__ __forceinline__ float gelu_tanh_f32(float v) {
    const float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(inner));
}

__global__ void gelu_tanh_inplace_bf16_vec8_kernel(
    int4* __restrict__ x,
    const int4* __restrict__ bias,
    int M,
    int N_v8)
{
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N_v8) return;
    const size_t idx = (size_t)row * N_v8 + col;
    int4 pack = x[idx];
    __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&pack);
    int4 b_pack;
    const __nv_bfloat16* bp = nullptr;
    if (bias != nullptr) {
        b_pack = bias[col];
        bp = reinterpret_cast<const __nv_bfloat16*>(&b_pack);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = bf16_to_f32(p[i]);
        if (bp != nullptr) v += bf16_to_f32(bp[i]);
        p[i] = f32_to_bf16(gelu_tanh_f32(v));
    }
    x[idx] = pack;
}

__global__ void gelu_tanh_inplace_bf16_scalar_kernel(__nv_bfloat16* __restrict__ x, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] = f32_to_bf16(gelu_tanh_f32(bf16_to_f32(x[idx])));
}

// Fused (x + optional bias) -> GELU-tanh -> dynamic per-row INT8 quant
// Grid: (M,), Block: 256, N must be multiple of 8
__global__ void gelu_tanh_int8_rowwise_vec8_kernel(
    const int4* __restrict__ x,
    const int4* __restrict__ bias,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int M,
    int N_v8)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[8];
    const int4* x_row = x + (size_t)m * N_v8;
    int2* o_row = reinterpret_cast<int2*>(out_i8 + (size_t)m * (N_v8 * 8));

    // Pass 1: find row absmax after GELU
    float amax = 0.0f;
    for (int col = threadIdx.x; col < N_v8; col += blockDim.x) {
        const int4 xp = x_row[col];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&xp);
        int4 bp_pack;
        const __nv_bfloat16* bp = nullptr;
        if (bias != nullptr) {
            bp_pack = bias[col];
            bp = reinterpret_cast<const __nv_bfloat16*>(&bp_pack);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf16_to_f32(p[i]);
            if (bp != nullptr) v += bf16_to_f32(bp[i]);
            amax = fmaxf(amax, fabsf(gelu_tanh_f32(v)));
        }
    }
    const float row_amax = block_reduce_max(amax, smem);
    const float scale = fmaxf(row_amax, 1e-8f) * (1.0f / 127.0f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) out_scale[m] = scale;

    // Pass 2: quantize
    for (int col = threadIdx.x; col < N_v8; col += blockDim.x) {
        const int4 xp = x_row[col];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&xp);
        int4 bp_pack;
        const __nv_bfloat16* bp = nullptr;
        if (bias != nullptr) {
            bp_pack = bias[col];
            bp = reinterpret_cast<const __nv_bfloat16*>(&bp_pack);
        }
        int2 qp_pack;
        int8_t* qp = reinterpret_cast<int8_t*>(&qp_pack);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf16_to_f32(p[i]);
            if (bp != nullptr) v += bf16_to_f32(bp[i]);
            qp[i] = quant_i8(gelu_tanh_f32(v), inv_scale);
        }
        o_row[col] = qp_pack;
    }
}

// ---------------------------------------------------------------------------
// 7. GPU-Side Image Preprocessor: uint8 HWC -> resize_with_pad (bilinear,
//    align_corners=False) target_h x target_w (e.g. 256x256 for Qwen3.5 grid 16x16)
//    -> (x/255 - 0.5)/0.5 -> Qwen3.5 patchify [grid_h*grid_w, 1536] BF16
//    Grid: (grid_h * grid_w,), Block: 256 (1 block per 16x16 patch!)
// ---------------------------------------------------------------------------
__global__ void preprocess_rgb_letterbox_patchify_bf16_kernel(
    const uint8_t* __restrict__ src_hwc,  // [src_h, src_w, 3] uint8
    __nv_bfloat16* __restrict__ out_pv,   // [grid_h * grid_w, 1536] bf16
    int src_h,
    int src_w,
    int grid_h,
    int grid_w,
    int new_h,
    int new_w,
    int pad_top,
    int pad_left,
    bool is_bgr)
{
    const int patch_idx = blockIdx.x;
    const int pix = threadIdx.x;       // 0..255 (16x16)
    const int num_patches = grid_h * grid_w;
    if (patch_idx >= num_patches || pix >= 256) return;

    // Qwen3.5 merge order: [grid_h/2, grid_w/2, merge_h=2, merge_w=2]
    const int mw_blocks = grid_w >> 1;
    const int blk_idx = patch_idx >> 2;
    const int sub_idx = patch_idx & 3;
    const int bh = blk_idx / mw_blocks;
    const int bw = blk_idx - bh * mw_blocks;
    const int mh = sub_idx >> 1;
    const int mw = sub_idx & 1;

    const int py = pix >> 4;   // 0..15
    const int px = pix & 15;   // 0..15

    const int yt = (bh * 2 + mh) * 16 + py;
    const int xt = (bw * 2 + mw) * 16 + px;

    float c0 = -1.0f, c1 = -1.0f, c2 = -1.0f;
    const int ry = yt - pad_top;
    const int rx = xt - pad_left;

    if (ry >= 0 && ry < new_h && rx >= 0 && rx < new_w) {
        // Exact PyTorch F.interpolate(..., mode='bilinear', align_corners=False)
        float fy = (float(ry) + 0.5f) * (float(src_h) / float(new_h)) - 0.5f;
        float fx = (float(rx) + 0.5f) * (float(src_w) / float(new_w)) - 0.5f;
        fy = fminf(fmaxf(fy, 0.0f), float(src_h - 1));
        fx = fminf(fmaxf(fx, 0.0f), float(src_w - 1));

        const int y0 = static_cast<int>(floorf(fy));
        const int x0 = static_cast<int>(floorf(fx));
        const int y1 = min(y0 + 1, src_h - 1);
        const int x1 = min(x0 + 1, src_w - 1);
        const float wy = fy - float(y0);
        const float wx = fx - float(x0);

        const float w00 = (1.0f - wy) * (1.0f - wx);
        const float w01 = (1.0f - wy) * wx;
        const float w10 = wy * (1.0f - wx);
        const float w11 = wy * wx;

        const uint8_t* p00 = src_hwc + ((size_t)y0 * src_w + x0) * 3;
        const uint8_t* p01 = src_hwc + ((size_t)y0 * src_w + x1) * 3;
        const uint8_t* p10 = src_hwc + ((size_t)y1 * src_w + x0) * 3;
        const uint8_t* p11 = src_hwc + ((size_t)y1 * src_w + x1) * 3;

        float r = w00 * float(p00[0]) + w01 * float(p01[0]) + w10 * float(p10[0]) + w11 * float(p11[0]);
        float g = w00 * float(p00[1]) + w01 * float(p01[1]) + w10 * float(p10[1]) + w11 * float(p11[1]);
        float b = w00 * float(p00[2]) + w01 * float(p01[2]) + w10 * float(p10[2]) + w11 * float(p11[2]);

        if (is_bgr) {
            float tmp = r; r = b; b = tmp;
        }
        constexpr float kScale = 2.0f / 255.0f;
        c0 = fminf(fmaxf(r * kScale - 1.0f, -1.0f), 1.0f);
        c1 = fminf(fmaxf(g * kScale - 1.0f, -1.0f), 1.0f);
        c2 = fminf(fmaxf(b * kScale - 1.0f, -1.0f), 1.0f);
    }

    __nv_bfloat16* dst = out_pv + (size_t)patch_idx * 1536;
    const __nv_bfloat16 b0 = f32_to_bf16(c0);
    const __nv_bfloat16 b1 = f32_to_bf16(c1);
    const __nv_bfloat16 b2 = f32_to_bf16(c2);
    dst[0 * 512 + 0 * 256 + pix] = b0;
    dst[0 * 512 + 1 * 256 + pix] = b0;
    dst[1 * 512 + 0 * 256 + pix] = b1;
    dst[1 * 512 + 1 * 256 + pix] = b1;
    dst[2 * 512 + 0 * 256 + pix] = b2;
    dst[2 * 512 + 1 * 256 + pix] = b2;
}

}  // namespace

// ---- Python C-pointer entrypoints ----

static void silu_mul_split_bf16(uintptr_t gu, uintptr_t out, int M, int inter, uintptr_t stream) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if ((inter & 7) == 0) {
        int inter_v8 = inter >> 3;
        dim3 block(256);
        dim3 grid((inter_v8 + 255) / 256, M);
        silu_mul_split_bf16_vec8_kernel<<<grid, block, 0, s>>>(
            reinterpret_cast<const int4*>(gu),
            reinterpret_cast<int4*>(out),
            M, inter_v8);
    } else {
        dim3 block(256);
        dim3 grid((inter + 255) / 256, M);
        silu_mul_split_bf16_scalar_kernel<<<grid, block, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu),
            reinterpret_cast<__nv_bfloat16*>(out),
            M, inter);
    }
}

static void split_qkvz_bf16(uintptr_t src, uintptr_t qkv_out, uintptr_t z_out,
                            int M, int cdim, int vdim, int stride, uintptr_t stream) {
    int cdim_v8 = cdim >> 3;
    int vdim_v8 = vdim >> 3;
    int stride_v8 = stride >> 3;
    int total_v8 = cdim_v8 + vdim_v8;
    dim3 block(256);
    dim3 grid((total_v8 + 255) / 256, M);
    split_qkvz_bf16_vec8_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int4*>(src),
        reinterpret_cast<int4*>(qkv_out),
        reinterpret_cast<int4*>(z_out),
        M, cdim_v8, vdim_v8, stride_v8);
}

static void causal_conv1d_strided_bf16(
    uintptr_t src, uintptr_t weight, uintptr_t state_in, uintptr_t out, uintptr_t state_out,
    int S, int cdim, int src_stride, uintptr_t stream)
{
    int tiles_s = (S + kConvTileS - 1) / kConvTileS;
    dim3 block(256);
    dim3 grid((cdim + 255) / 256, tiles_s);
    causal_conv1d_strided_k4_silu_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<const __nv_bfloat16*>(state_in),
        reinterpret_cast<__nv_bfloat16*>(out),
        reinterpret_cast<__nv_bfloat16*>(state_out),
        S, cdim, src_stride);
}

static void rms_norm_gated_silu_strided_z_bf16(
    uintptr_t gdn_o, uintptr_t z_src, uintptr_t norm_w, uintptr_t out,
    int S, int H, int z_stride, int z_col_offset, float eps, uintptr_t stream)
{
    dim3 grid(H, S);
    rms_norm_gated_silu_strided_z_d128_bf16_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(gdn_o),
        reinterpret_cast<const __nv_bfloat16*>(z_src),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__nv_bfloat16*>(out),
        S, H, z_stride, z_col_offset, eps);
}

static void gdn_prep_wy_bf16(
    uintptr_t conv_out, uintptr_t ba_in, uintptr_t neg_A_exp, uintptr_t dt_bias,
    uintptr_t q_l2, uintptr_t k_l2, uintptr_t v_out, uintptr_t beta_out, uintptr_t g_cs_out,
    int S, int H, int D, int ba_stride, int b_col_offset, float eps, uintptr_t stream)
{
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid_a(H, S);
    gdn_split_l2norm_d128_bf16_kernel<<<grid_a, 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv_out),
        reinterpret_cast<__nv_bfloat16*>(q_l2),
        reinterpret_cast<__nv_bfloat16*>(k_l2),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        S, H, eps);
    int chunks = (S + 63) / 64;
    dim3 grid_b(H, chunks);
    gdn_gating_cumsum64_bf16_kernel<<<grid_b, 64, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(ba_in),
        reinterpret_cast<const float*>(neg_A_exp),
        reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<__nv_bfloat16*>(beta_out),
        reinterpret_cast<__nv_bfloat16*>(g_cs_out),
        S, H, ba_stride, b_col_offset);
}

static void gdn_ro_stage1_d128_bf16(
    uintptr_t conv_out, uintptr_t ba_in, uintptr_t neg_A_exp, uintptr_t dt_bias,
    uintptr_t wq_cat, uintptr_t u_out, uintptr_t qk_tril_out, uintptr_t exp_g_out,
    int S, int H, int ba_stride, int b_col_offset, float l2_eps, uintptr_t stream)
{
    gdn_ro_stage1_d128_bf16_kernel<<<H, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv_out),
        reinterpret_cast<const __nv_bfloat16*>(ba_in),
        reinterpret_cast<const float*>(neg_A_exp),
        reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<__nv_bfloat16*>(wq_cat),
        reinterpret_cast<__nv_bfloat16*>(u_out),
        reinterpret_cast<float*>(qk_tril_out),
        reinterpret_cast<float*>(exp_g_out),
        S, H, ba_stride, b_col_offset, l2_eps);
}

static void gdn_ro_stage2_gated_d128_bf16(
    uintptr_t u_in, uintptr_t wqs_in, uintptr_t qk_tril_in, uintptr_t exp_g_in,
    uintptr_t z_in, uintptr_t norm_w, uintptr_t out,
    int S, int H, int z_stride, int z_col_offset, float norm_eps, uintptr_t stream)
{
    gdn_ro_stage2_gated_d128_bf16_kernel<<<H, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(u_in),
        reinterpret_cast<const __nv_bfloat16*>(wqs_in),
        reinterpret_cast<const float*>(qk_tril_in),
        reinterpret_cast<const float*>(exp_g_in),
        reinterpret_cast<const __nv_bfloat16*>(z_in),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__nv_bfloat16*>(out),
        S, H, z_stride, z_col_offset, norm_eps);
}

static void qkv_split_norm_rope_kvwrite_bf16(
    uintptr_t qkv_in, uintptr_t q_norm_w1, uintptr_t k_norm_w1,
    uintptr_t cos_tab, uintptr_t sin_tab, uintptr_t dst_idx,
    uintptr_t q_out, uintptr_t kv_k, uintptr_t kv_v,
    int M, int nh_q, int nh_kv, int hd, int rdim, float eps, uintptr_t stream)
{
    dim3 grid(nh_q + 2 * nh_kv, M);
    qkv_split_norm_rope_kvwrite_bf16_kernel<<<grid, hd, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_in),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w1),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w1),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<const int64_t*>(dst_idx),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(kv_k),
        reinterpret_cast<__nv_bfloat16*>(kv_v),
        M, nh_q, nh_kv, hd, rdim, eps);
}

static void attn_gate_sigmoid_from_qkv_bf16(
    uintptr_t attn_o, uintptr_t qkv_in, uintptr_t out,
    int M, int nh_q, int hd, int qkv_stride, uintptr_t stream)
{
    dim3 grid(nh_q, M);
    attn_gate_sigmoid_from_qkv_bf16_2d_kernel<<<grid, hd, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn_o),
        reinterpret_cast<const __nv_bfloat16*>(qkv_in),
        reinterpret_cast<__nv_bfloat16*>(out),
        M, nh_q, hd, qkv_stride);
}

static void residual_add_layernorm_bf16(
    uintptr_t residual, uintptr_t x, uintptr_t weight, uintptr_t bias, uintptr_t out,
    int M, int dim, float eps, uintptr_t stream, uintptr_t x_bias = 0)
{
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (dim == 1024) {
        residual_add_layernorm_d1024_vec8_kernel<false><<<M, 128, 0, s>>>(
            reinterpret_cast<__nv_bfloat16*>(residual),
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(x_bias),
            reinterpret_cast<const __nv_bfloat16*>(weight),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(out),
            nullptr, nullptr, M, eps);
    } else {
        residual_add_layernorm_generic_kernel<<<M, 256, 0, s>>>(
            reinterpret_cast<__nv_bfloat16*>(residual),
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(x_bias),
            reinterpret_cast<const __nv_bfloat16*>(weight),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(out),
            M, dim, eps);
    }
}

static void residual_add_layernorm_int8_rowwise_bf16(
    uintptr_t residual, uintptr_t x, uintptr_t x_bias,
    uintptr_t weight, uintptr_t bias, uintptr_t out_i8, uintptr_t out_scale,
    int M, float eps, uintptr_t stream)
{
    residual_add_layernorm_d1024_vec8_kernel<true><<<M, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(residual),
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(x_bias),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<const __nv_bfloat16*>(bias),
        nullptr,
        reinterpret_cast<int8_t*>(out_i8),
        reinterpret_cast<float*>(out_scale),
        M, eps);
}

static void vit_qkv_rope_transpose_d64_bf16(
    uintptr_t qkv, uintptr_t cos_tab, uintptr_t sin_tab,
    uintptr_t q_out, uintptr_t k_out, uintptr_t v_out,
    int B, int S, int nh, uintptr_t stream, uintptr_t qkv_bias = 0)
{
    dim3 grid(nh, B * S);
    vit_qkv_rope_d64_bf16_kernel<false><<<grid, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const __nv_bfloat16*>(qkv_bias),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        B, S, nh);
}

static void vit_qkv_rope_bshd_d64_bf16(
    uintptr_t qkv, uintptr_t qkv_bias, uintptr_t cos_tab, uintptr_t sin_tab,
    uintptr_t q_out, uintptr_t k_out, uintptr_t v_out,
    int B, int S, int nh, uintptr_t stream)
{
    dim3 grid(nh, B * S);
    vit_qkv_rope_d64_bf16_kernel<true><<<grid, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const __nv_bfloat16*>(qkv_bias),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        B, S, nh);
}

static void gelu_tanh_inplace_bf16(uintptr_t x, int n, uintptr_t stream) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if ((n & 7) == 0) {
        int n_v8 = n >> 3;
        int blocks = (n_v8 + 255) / 256;
        gelu_tanh_inplace_bf16_vec8_kernel<<<dim3(blocks, 1), 256, 0, s>>>(
            reinterpret_cast<int4*>(x), nullptr, 1, n_v8);
    } else {
        int blocks = (n + 255) / 256;
        gelu_tanh_inplace_bf16_scalar_kernel<<<blocks, 256, 0, s>>>(
            reinterpret_cast<__nv_bfloat16*>(x), n);
    }
}

static void gelu_tanh_bias_inplace_bf16(uintptr_t x, uintptr_t bias, int M, int N, uintptr_t stream) {
    int n_v8 = N >> 3;
    dim3 grid((n_v8 + 255) / 256, M);
    gelu_tanh_inplace_bf16_vec8_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<int4*>(x),
        reinterpret_cast<const int4*>(bias),
        M, n_v8);
}

static void gelu_tanh_int8_rowwise_bf16(
    uintptr_t x, uintptr_t bias, uintptr_t out_i8, uintptr_t out_scale,
    int M, int N, uintptr_t stream)
{
    int n_v8 = N >> 3;
    gelu_tanh_int8_rowwise_vec8_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int4*>(x),
        reinterpret_cast<const int4*>(bias),
        reinterpret_cast<int8_t*>(out_i8),
        reinterpret_cast<float*>(out_scale),
        M, n_v8);
}

static void preprocess_rgb_letterbox_patchify_bf16(
    uintptr_t src_hwc, uintptr_t out_pv,
    int src_h, int src_w, int grid_h, int grid_w,
    int new_h, int new_w, int pad_top, int pad_left,
    bool is_bgr, uintptr_t stream)
{
    preprocess_rgb_letterbox_patchify_bf16_kernel<<<grid_h * grid_w, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t*>(src_hwc),
        reinterpret_cast<__nv_bfloat16*>(out_pv),
        src_h, src_w, grid_h, grid_w, new_h, new_w, pad_top, pad_left, is_bgr);
}

PYBIND11_MODULE(internvla_orin_ops, m) {
    m.doc() = "Fused SM87 (Jetson Orin) BF16/INT8-rowwise CUDA kernels for InternVLA-A1.5 FlashRT v2";
    m.def("silu_mul_split_bf16", &silu_mul_split_bf16);
    m.def("split_qkvz_bf16", &split_qkvz_bf16);
    m.def("causal_conv1d_strided_bf16", &causal_conv1d_strided_bf16);
    m.def("rms_norm_gated_silu_strided_z_bf16", &rms_norm_gated_silu_strided_z_bf16);
    m.def("gdn_prep_wy_bf16", &gdn_prep_wy_bf16);
    m.def("gdn_ro_stage1_d128_bf16", &gdn_ro_stage1_d128_bf16);
    m.def("gdn_ro_stage2_gated_d128_bf16", &gdn_ro_stage2_gated_d128_bf16);
    m.def("qkv_split_norm_rope_kvwrite_bf16", &qkv_split_norm_rope_kvwrite_bf16);
    m.def("attn_gate_sigmoid_from_qkv_bf16", &attn_gate_sigmoid_from_qkv_bf16);
    m.def("residual_add_layernorm_bf16", &residual_add_layernorm_bf16,
          py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("out"),
          py::arg("M"), py::arg("dim"), py::arg("eps"), py::arg("stream"), py::arg("x_bias") = 0);
    m.def("residual_add_layernorm_int8_rowwise_bf16", &residual_add_layernorm_int8_rowwise_bf16);
    m.def("vit_qkv_rope_transpose_d64_bf16", &vit_qkv_rope_transpose_d64_bf16,
          py::arg("qkv"), py::arg("cos_tab"), py::arg("sin_tab"),
          py::arg("q_out"), py::arg("k_out"), py::arg("v_out"),
          py::arg("B"), py::arg("S"), py::arg("nh"), py::arg("stream"), py::arg("qkv_bias") = 0);
    m.def("vit_qkv_rope_bshd_d64_bf16", &vit_qkv_rope_bshd_d64_bf16);
    m.def("gelu_tanh_inplace_bf16", &gelu_tanh_inplace_bf16);
    m.def("gelu_tanh_bias_inplace_bf16", &gelu_tanh_bias_inplace_bf16);
    m.def("gelu_tanh_int8_rowwise_bf16", &gelu_tanh_int8_rowwise_bf16);
    m.def("preprocess_rgb_letterbox_patchify_bf16", &preprocess_rgb_letterbox_patchify_bf16);
}
