// SparkTalk paired EXL3 prefill tile for Qwen3.8 Flash Next.
// Adapted from TensorFold db281878ddb836fd0df510d8771ecb7e0fe47d26,
// cuda/exl3/{experts_grouped.cuh,experts.cu}, Apache-2.0.
// EXL3 fragments after ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp).
#include <cstdint>
#include "experts_grouped.cuh"
#include <torch/csrc/utils/pybind.h>

namespace {
using namespace tf_exl3x;

// Four warps per K split, as in TensorFold. A work item holds 32 slots
// of one expert. Adjacent blocks project different output columns of
// those same slots, keeping their inputs hot in the Spark's cache.
constexpr int NT = 4, W = 4, M = 32;
constexpr int NK = 10;  // 2560 / (16*4*4) and 640 / (16*1*4)

// Decode a trellis fragment once, then apply it to two independent
// m16n8k16 tiles. A partial tile is zero-padded. Its warp shuffles and
// matrix instructions must still be reached by all 32 lanes.
template<int K2>
__device__ __forceinline__ void project(
    const uint32_t* __restrict__ t, int ntiles, int kt0, int nt0,
    const half* __restrict__ x, const int (&row)[4], int k, bool paired,
    float (&acc)[2][NT][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    const int lane = threadIdx.x & 31, p = 2 * (lane % 4);
    const LaneMap<K2> map(lane);
    const int step = ntiles * TW;
    const uint32_t* tp = t + (kt0 * ntiles + nt0) * TW + lane;
    const half* xp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        xp[j] = x + (row[j] < 0 ? 0 : row[j] * k) + kt0 * 16 + p;
    }

    uint32_t next[NT][LW];
#pragma unroll
    for (int i = 0; i < NT; ++i) load_words<K2>(next[i], tp + i * TW, lane);
#pragma unroll 2
    for (int it = 0; it < NK; ++it) {
        uint32_t w[NT][LW];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
#pragma unroll
            for (int l = 0; l < LW; ++l) w[i][l] = next[i][l];
            if (it + 1 < NK)
                load_words<K2>(next[i], tp + (it + 1) * step + i * TW, lane);
        }
        uint32_t a[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j / 2][j % 2] = load_pair(xp[j] + it * 16, row[j] >= 0);
            a[j / 2][j % 2 + 2] = load_pair(xp[j] + it * 16 + 8, row[j] >= 0);
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            uint32_t b0[2], b1[2];
            decode_tile<2, K2>(w[i], map, lane, b0, b1);
            mma16816(acc[0][i][0], a[0], b0);
            mma16816(acc[0][i][1], a[0], b1);
            if (paired) {
                mma16816(acc[1][i][0], a[1], b0);
                mma16816(acc[1][i][1], a[1], b1);
            }
        }
    }
}

// A compacted work item has all occupied slots before the -1 padding.
// Every warp observes the same lane-16 test, so a single-tile tail may
// skip its second tile without diverging around a block barrier.
__device__ __forceinline__ int member_rows(const int* members, int slots, int lane, int (&rows)[4]) {
    const int code = members[lane];
    const int row = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        rows[j] = __shfl_sync(0xffffffffu, row, lane / 4 + 8 * j);
    return row;
}

// Same 128-point Walsh-Hadamard butterfly order as TensorFold experts.cu.
__device__ __forceinline__ float4 hadamard(float4 v, int lane) {
    const float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    float t[4] = {a + c, b + d, a - c, b - d};
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float other = __shfl_xor_sync(0xffffffffu, t[j], mask);
            t[j] = (lane & mask) ? other - t[j] : t[j] + other;
        }
    }
    return make_float4(t[0], t[1], t[2], t[3]);
}

// Each warp computes 64 output columns. Two four-warp groups complete
// the 128-column block for the transform. Transpose the MMA fragments
// into shared memory in two batches, keeping only 16 rows live at once.
__global__ void __launch_bounds__(W * 32 * 2) fused_down_kernel(
        const half* __restrict__ x, const int64_t* __restrict__ tp, const int* __restrict__ bits,
        const int* __restrict__ ids, const int* __restrict__ count, const int* __restrict__ members,
        const half* __restrict__ svh, float* __restrict__ y, int slots) {
    const int u = blockIdx.y;
    if (u >= count[0]) return;
    const int e = ids[u], lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int kt0 = (warp % W) * NK, nt0 = blockIdx.x * 8 + (warp / W) * NT;
    const uint32_t* t = reinterpret_cast<const uint32_t*>(tp[e]);
    int rows[4];
    const int row = member_rows(members + u * M, slots, lane, rows);
    const bool paired = __shfl_sync(0xffffffffu, row, 16) >= 0;
    float acc[2][NT][2][4] = {};
    switch (bits[e]) {
#define PROJECT(Q) case Q: project<Q>(t, 160, kt0, nt0, x, rows, 640, paired, acc); break;
        PROJECT(5) PROJECT(6) PROJECT(7) PROJECT(8)
        PROJECT(9) PROJECT(10) PROJECT(11) PROJECT(12)
#undef PROJECT
        default: __trap();
    }

    constexpr float scale = 0.08838834764831845f;
    const int col = blockIdx.x * 128 + lane * 4;
    const uint2 sc = *reinterpret_cast<const uint2*>(svh + e * 2560 + col);
    const half2 s01 = *reinterpret_cast<const half2*>(&sc.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&sc.y);
    // XOR the same row mask into both the float2 store and float4
    // load indices. The layout permutes columns within each row only.
    __shared__ float4 red[W][16][32];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        if (m && !paired) break;
        if (m) __syncthreads();
        const int g = lane / 4;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float* v = acc[m][i][h];
                const int c = ((warp / W) * 32 + i * 8 + h * 4 + (lane % 4)) ^ ((g % 4) * 4);
                reinterpret_cast<float2*>(red[warp % W][g])[c] = make_float2(v[0], v[1]);
                reinterpret_cast<float2*>(red[warp % W][g + 8])[c] = make_float2(v[2], v[3]);
            }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int g0 = warp + r * 8;
            const int outrow = __shfl_sync(0xffffffffu, row, m * 16 + g0);
            if (outrow < 0) continue;
            const int c = lane ^ ((g0 % 4) * 2);
            float4 sum = red[0][g0][c];
#pragma unroll
            for (int w = 1; w < W; ++w) {
                const float4 v = red[w][g0][c];
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
            sum = make_float4(0.f + sum.x, 0.f + sum.y, 0.f + sum.z, 0.f + sum.w);
            float4 out = hadamard(sum, lane);
            out.x = out.x * scale * __half2float(__low2half(s01));
            out.y = out.y * scale * __half2float(__high2half(s01));
            out.z = out.z * scale * __half2float(__low2half(s23));
            out.w = out.w * scale * __half2float(__high2half(s23));
            *reinterpret_cast<float4*>(y + outrow * 2560 + col) = out;
        }
    }
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Eight warps project one full 128-wide Hadamard block.  For each of the
// gate and up matrices, warps 0..3 handle 64 columns, warps 4..7 the rest.
// Sum split partials in registers, but preserve all four K ranges and the
// warp-ordered additions in each split exactly.  No gate/up Z roundtrip.
__global__ void __launch_bounds__(W * 32 * 2) fused_gate_kernel(
        const half* __restrict__ x0, const half* __restrict__ x1,
        const int64_t* __restrict__ tp0, const int64_t* __restrict__ tp1,
        const int* __restrict__ b0, const int* __restrict__ b1,
        const int* __restrict__ ids, const int* __restrict__ count,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
        const half* __restrict__ suh_d, half* __restrict__ xd, int slots, float limit, int act_mode) {
    const int u = blockIdx.y;
    if (u >= count[0]) return;
    const int e = ids[u], lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int nt0 = blockIdx.x * 8 + (warp / W) * NT, col = blockIdx.x * 128 + lane * 4;
    int rows[4];
    const int row = member_rows(members + u * M, slots, lane, rows);
    const bool paired = __shfl_sync(0xffffffffu, row, 16) >= 0;
    constexpr float scale = 0.08838834764831845f;
    __shared__ float4 red[W][16][32];
    float4 gates[2][2] = {};
#pragma unroll 2
    for (int mat = 0; mat < 2; ++mat) {
        const half* x = mat ? x1 : x0;
        const uint32_t* t = reinterpret_cast<const uint32_t*>(mat ? tp1[e] : tp0[e]);
        const int k2 = mat ? b1[e] : b0[e];
        float4 total[2][2] = {};
#pragma unroll 1
        for (int split = 0; split < 4; ++split) {
            const int kt0 = (split * W + warp % W) * NK;
            float acc[2][NT][2][4] = {};
            switch (k2) {
#define PROJECT(Q) case Q: project<Q>(t, 40, kt0, nt0, x, rows, 2560, paired, acc); break;
                PROJECT(5) PROJECT(6) PROJECT(7) PROJECT(8)
                PROJECT(9) PROJECT(10) PROJECT(11) PROJECT(12)
#undef PROJECT
                default: __trap();
            }

#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (m && !paired) break;
                __syncthreads();
                const int g = lane / 4;
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float* v = acc[m][i][h];
                        const int c = ((warp / W) * 32 + i * 8 + h * 4 + (lane % 4)) ^ ((g % 4) * 4);
                        reinterpret_cast<float2*>(red[warp % W][g])[c] = make_float2(v[0], v[1]);
                        reinterpret_cast<float2*>(red[warp % W][g + 8])[c] = make_float2(v[2], v[3]);
                    }
                __syncthreads();
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int g0 = warp + r * 8, c = lane ^ ((g0 % 4) * 2);
                    float4 sum = red[0][g0][c];
#pragma unroll
                    for (int w = 1; w < W; ++w) {
                        const float4 v = red[w][g0][c];
                        sum.x += v.x;
                        sum.y += v.y;
                        sum.z += v.z;
                        sum.w += v.w;
                    }
                    total[m][r].x += sum.x;
                    total[m][r].y += sum.y;
                    total[m][r].z += sum.z;
                    total[m][r].w += sum.w;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int outrow = __shfl_sync(0xffffffffu, row, m * 16 + warp + r * 8);
                if (outrow < 0) continue;
                const float4 rotated = hadamard(total[m][r], lane);
                if (!mat) {
                    gates[m][r] = rotated;
                } else {
                    const float4 gate = gates[m][r];
                    const float gv[4] = {gate.x, gate.y, gate.z, gate.w};
                    const float uv[4] = {rotated.x, rotated.y, rotated.z, rotated.w};
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx = e * 640 + col + j;
                        float gg = gv[j] * scale * __half2float(svh_g[idx]);
                        float uu = uv[j] * scale * __half2float(svh_u[idx]);
                        if (act_mode == 0) {
                            gg = bf16_round(gg);
                            uu = bf16_round(uu);
                        }
                        gg = fminf(gg, limit);
                        uu = fminf(fmaxf(uu, -limit), limit);
                        const float sig = gg / (1.f + expf(-gg));
                        const float act = act_mode == 0 ? bf16_round(bf16_round(sig) * uu) : sig * uu;
                        v[j] = act * __half2float(suh_d[idx]);
                    }
                    const float4 out = hadamard(make_float4(v[0], v[1], v[2], v[3]), lane);
                    const half2 lo = __floats2half2_rn(out.x * scale, out.y * scale);
                    const half2 hi = __floats2half2_rn(out.z * scale, out.w * scale);
                    *reinterpret_cast<uint2*>(xd + outrow * 640 + col) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
                }
            }
    }
}

}  // namespace

void down(const at::Tensor& x, const at::Tensor& tp, const at::Tensor& bits, const at::Tensor& ids,
          const at::Tensor& count, const at::Tensor& members, const at::Tensor& svh, at::Tensor y,
          int64_t p, int64_t slots) {
    TORCH_CHECK(slots == 11 && p > 0 && p <= 2048 * slots && p % slots == 0,
                "invalid EXL3 window");
    const auto check = [&](const at::Tensor& a, at::ScalarType dt, int64_t size) {
        TORCH_CHECK(a.is_cuda() && a.device() == x.device() && a.is_contiguous() &&
                    a.scalar_type() == dt && a.numel() >= size, "invalid fused EXL3 buffer");
    };
    check(x, at::kHalf, p * 640);
    check(tp, at::kLong, 513);
    check(bits, at::kInt, tp.numel());
    check(ids, at::kInt, 1);
    check(count, at::kInt, 1);
    check(members, at::kInt, ids.numel() * M);
    check(svh, at::kHalf, tp.numel() * 2560);
    check(y, at::kFloat, p * 2560);
    TORCH_CHECK(ids.numel() <= 65535 && members.dim() == 2 && members.size(1) == M &&
                x.storage_offset() % 2 == 0 && y.storage_offset() % 4 == 0 && svh.storage_offset() % 4 == 0,
                "invalid fused EXL3 worklist or alignment");
    c10::cuda::CUDAGuard guard(x.device());
    dim3 grid(20, ids.numel());
    fused_down_kernel<<<grid, W * 32 * 2, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr()), tp.data_ptr<int64_t>(), bits.data_ptr<int>(),
        ids.data_ptr<int>(), count.data_ptr<int>(), members.data_ptr<int>(),
        reinterpret_cast<const half*>(svh.data_ptr()), y.data_ptr<float>(), slots);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gateup(const at::Tensor& x0, const at::Tensor& x1, const at::Tensor& tp0, const at::Tensor& tp1,
            const at::Tensor& b0, const at::Tensor& b1, const at::Tensor& ids, const at::Tensor& count,
            const at::Tensor& members, const at::Tensor& svh_g, const at::Tensor& svh_u,
            const at::Tensor& suh_d, at::Tensor xd, int64_t p, int64_t slots, double limit, int64_t act_mode) {
    constexpr int k = 2560;
    TORCH_CHECK(slots == 11 && p > 0 && p <= 2048 * slots && p % slots == 0,
                "invalid EXL3 window");
    const auto check = [&](const at::Tensor& a, at::ScalarType dt, int64_t size) {
        TORCH_CHECK(a.is_cuda() && a.device() == x0.device() && a.is_contiguous() &&
                    a.scalar_type() == dt && a.numel() >= size, "invalid paired EXL3 buffer");
    };
    check(x0, at::kHalf, p * k);
    check(x1, at::kHalf, p * k);
    check(tp0, at::kLong, 513);
    check(tp1, at::kLong, tp0.numel());
    check(b0, at::kInt, tp0.numel());
    check(b1, at::kInt, tp0.numel());
    check(ids, at::kInt, 1);
    check(count, at::kInt, 1);
    check(members, at::kInt, ids.numel() * M);
    check(svh_g, at::kHalf, tp0.numel() * 640);
    check(svh_u, at::kHalf, tp0.numel() * 640);
    check(suh_d, at::kHalf, tp0.numel() * 640);
    check(xd, at::kHalf, p * 640);
    TORCH_CHECK(ids.numel() <= 65535 && members.dim() == 2 && members.size(1) == M &&
                x0.storage_offset() % 2 == 0 && x1.storage_offset() % 2 == 0 && xd.storage_offset() % 4 == 0,
                "invalid fused EXL3 gate/up worklist or alignment");
    c10::cuda::CUDAGuard guard(x0.device());
    dim3 grid(5, ids.numel());
    fused_gate_kernel<<<grid, W * 32 * 2, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x0.data_ptr()), reinterpret_cast<const half*>(x1.data_ptr()),
        tp0.data_ptr<int64_t>(), tp1.data_ptr<int64_t>(), b0.data_ptr<int>(), b1.data_ptr<int>(),
        ids.data_ptr<int>(), count.data_ptr<int>(), members.data_ptr<int>(),
        reinterpret_cast<const half*>(svh_g.data_ptr()), reinterpret_cast<const half*>(svh_u.data_ptr()),
        reinterpret_cast<const half*>(suh_d.data_ptr()), reinterpret_cast<half*>(xd.data_ptr()),
        slots, (float)limit, (int)act_mode);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gateup", &gateup);
    m.def("down", &down);
}
