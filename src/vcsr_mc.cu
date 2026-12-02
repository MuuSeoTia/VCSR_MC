#include "hip/hip_runtime.h"
#include "cuda_check.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "vcsr_formats.hpp"

float half_scale(const CSR &csr) {
    constexpr float kHalfHeadroom = 60000.0f;
    constexpr float kHalfMinNormal = 6.103515625e-05f;
    float amax = 0.0f;
    for (float v : csr.val) amax = std::max(amax, std::fabs(v));
    if (amax > kHalfHeadroom) return amax / kHalfHeadroom;
    if (amax > 0.0f && amax < kHalfMinNormal) return amax / kHalfHeadroom;
    return 1.0f;
}

int choose_adaptive_segw(const CSR &csr, bool fp32, int O) {
    const double deg = csr.M > 0 ? double(csr.nnz) / double(csr.M) : 0.0;
    if (fp32) {
        if (csr.nnz < 100000) return 16;
        if (O >= 256 && deg >= 15.0) return 48;
        if (deg >= 25.0) return 48;
        if (deg >= 8.0) return 32;
        return 16;
    }
    if (csr.nnz < 30000) return 16;
    if (csr.nnz < 100000) return 32;
    if (O <= 32) return deg >= 20.0 ? 32 : 16;
    if (O <= 64) return deg >= 20.0 ? 64 : 32;
    if (deg < 8.0) return O >= 256 ? 48 : 32;
    if (deg < 20.0) return O >= 256 ? 64 : 96;
    return O >= 256 ? 96 : 128;
}

// Flat-array parallel CSR -> VCSR-MC format construction.
// CSR rows have sorted column indices, so entries within each segment are already
// contiguous and sorted by local column; no hash maps or per-row allocations are needed.
VCSRMC csr_to_vcsr_mc(const CSR &csr, bool fp32, int segw) {
    if (segw != 16 && segw != 32 && segw != 48 && segw != 64 && segw != 96 && segw != 128)
        throw std::runtime_error("vcsr_mc supports segw in {16, 32, 48, 64, 96, 128}");
    const int bundle = 16;

    VCSRMC V;
    V.M = csr.M; V.N = csr.N; V.segw = segw; V.bundle = bundle;
    V.fp32 = fp32;
    V.scale = fp32 ? 1.0f : half_scale(csr);
    const float inv_scale = 1.0f / V.scale;
    const int S = (csr.N + segw - 1) / segw;
    V.num_segments = S;

    struct SegRun { int row; int p_start; uint16_t len; };

    const int M = csr.M;
    std::vector<int> row_runs(M + 1, 0);
    long long nonempty_rows = 0;
#ifdef _OPENMP
    const bool use_omp = (csr.nnz >= 100000);
#endif
    #pragma omp parallel for schedule(static) reduction(+:nonempty_rows) if(use_omp)
    for (int r = 0; r < M; ++r) {
        const int pb = csr.row_ptr[r], pe = csr.row_ptr[r + 1];
        if (pb == pe) continue;
        ++nonempty_rows;
        int runs = 0, prev_sid = -1;
        for (int p = pb; p < pe; ++p) {
            const int sid = csr.col[p] / segw;
            if (sid != prev_sid) { ++runs; prev_sid = sid; }
        }
        row_runs[r + 1] = runs;
    }
    for (int r = 0; r < M; ++r) row_runs[r + 1] += row_runs[r];
    const long long row_seg_pairs = row_runs[M];

    std::vector<int> run_sid(row_seg_pairs);
    std::vector<SegRun> runs(row_seg_pairs);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int r = 0; r < M; ++r) {
        const int pb = csr.row_ptr[r], pe = csr.row_ptr[r + 1];
        int out = row_runs[r];
        int p = pb;
        while (p < pe) {
            const int sid = csr.col[p] / segw;
            const int ps = p;
            ++p;
            while (p < pe && csr.col[p] / segw == sid) ++p;
            run_sid[out] = sid;
            runs[out] = {r, ps, (uint16_t)(p - ps)};
            ++out;
        }
    }

    std::vector<int> seg_off(S + 1, 0);
    for (long long i = 0; i < row_seg_pairs; ++i) ++seg_off[run_sid[i] + 1];
    for (int s = 0; s < S; ++s) seg_off[s + 1] += seg_off[s];

    std::vector<int> seg_fill(seg_off.begin(), seg_off.begin() + S);
    std::vector<SegRun> seg_rows(row_seg_pairs);
    for (long long i = 0; i < row_seg_pairs; ++i)
        seg_rows[seg_fill[run_sid[i]]++] = runs[i];
    run_sid.clear(); run_sid.shrink_to_fit();
    runs.clear(); runs.shrink_to_fit();

    std::vector<int> seg_grp_off(S + 1, 0);
    #pragma omp parallel for schedule(dynamic, 64) if(use_omp)
    for (int sid = 0; sid < S; ++sid) {
        const int sb = seg_off[sid], se = seg_off[sid + 1];
        const int cnt = se - sb;
        if (cnt == 0) continue;
        std::sort(seg_rows.begin() + sb, seg_rows.begin() + se,
                  [](const SegRun &a, const SegRun &b) {
                      return a.len != b.len ? a.len > b.len : a.row < b.row;
                  });
        seg_grp_off[sid + 1] = (cnt + bundle - 1) / bundle;
    }
    for (int s = 0; s < S; ++s) seg_grp_off[s + 1] += seg_grp_off[s];
    const int G = seg_grp_off[S];

    std::vector<int> t_depth(G), t_seg(G), t_ptr(G + 1, 0);
    std::vector<long long> t_nnz(G);
    #pragma omp parallel for schedule(dynamic, 64) if(use_omp)
    for (int sid = 0; sid < S; ++sid) {
        const int sb = seg_off[sid], se = seg_off[sid + 1];
        const int gb = seg_grp_off[sid], ge = seg_grp_off[sid + 1];
        for (int gi = gb; gi < ge; ++gi) {
            const int start = sb + (gi - gb) * bundle;
            const int end = std::min(start + bundle, se);
            const int depth = seg_rows[start].len;
            long long nnz = 0;
            for (int k = start; k < end; ++k) nnz += seg_rows[k].len;
            t_depth[gi] = depth;
            t_seg[gi] = sid * segw;
            t_nnz[gi] = nnz;
            t_ptr[gi + 1] = depth * bundle;
        }
    }
    for (int g = 0; g < G; ++g) t_ptr[g + 1] += t_ptr[g];

    const int chunk = std::max(1, std::min(32, G / 4096));
    struct Item { int b, e; long long work; };
    std::vector<Item> items;
    items.reserve(G / std::max(1, chunk) + 1);
    for (int g = 0; g < G;) {
        int e = g;
        while (e < G && e - g < chunk && t_seg[e] == t_seg[g]) ++e;
        items.push_back({g, e, (long long)t_ptr[e] - t_ptr[g]});
        g = e;
    }
    std::stable_sort(items.begin(), items.end(),
                     [](const Item &a, const Item &b) { return a.work > b.work; });

    const int num_items = (int)items.size();
    V.item_gbeg.resize(num_items);
    V.item_gend.resize(num_items);
    std::vector<int> old_of_new(G);
    V.group_ptr.resize(G + 1);
    V.group_depth.resize(G);
    V.group_seg_base.resize(G);
    int ng = 0;
    long long total_slots = 0, total_nnz = 0;
    for (int idx = 0; idx < num_items; ++idx) {
        V.item_gbeg[idx] = ng;
        for (int g = items[idx].b; g < items[idx].e; ++g) {
            old_of_new[ng] = g;
            V.group_ptr[ng] = (int)total_slots;
            V.group_depth[ng] = t_depth[g];
            V.group_seg_base[ng] = t_seg[g];
            total_slots += (long long)t_depth[g] * bundle;
            total_nnz += t_nnz[g];
            ++ng;
        }
        V.item_gend[idx] = ng;
    }
    V.group_ptr[G] = (int)total_slots;

    V.group_rows.resize((size_t)G * bundle);
    V.lcol.resize((size_t)total_slots);
    if (fp32) V.val.resize((size_t)total_slots);
    else      V.val16.resize((size_t)total_slots);

    std::vector<int> grp_row_beg(G), grp_row_end(G);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int sid = 0; sid < S; ++sid) {
        const int sb = seg_off[sid], se = seg_off[sid + 1];
        const int gb = seg_grp_off[sid], ge = seg_grp_off[sid + 1];
        for (int gi = gb; gi < ge; ++gi) {
            const int start = sb + (gi - gb) * bundle;
            grp_row_beg[gi] = start;
            grp_row_end[gi] = std::min(start + bundle, se);
        }
    }

    #pragma omp parallel for schedule(dynamic, 64) if(use_omp)
    for (int new_g = 0; new_g < G; ++new_g) {
        const int old_g = old_of_new[new_g];
        const int rb = grp_row_beg[old_g], re = grp_row_end[old_g];
        const int depth = V.group_depth[new_g];
        const int seg_base = V.group_seg_base[new_g];
        const int slot_base = V.group_ptr[new_g];
        int* dst_rows = V.group_rows.data() + (size_t)new_g * bundle;
        for (int lane = 0; lane < bundle; ++lane)
            dst_rows[lane] = (rb + lane < re) ? seg_rows[rb + lane].row : -1;
        for (int d = 0; d < depth; ++d) {
            const int off = slot_base + d * bundle;
            for (int lane = 0; lane < bundle; ++lane) {
                const int idx = off + lane;
                if (rb + lane < re && d < (int)seg_rows[rb + lane].len) {
                    const int p = seg_rows[rb + lane].p_start + d;
                    V.lcol[idx] = (uint8_t)(csr.col[p] - seg_base);
                    if (fp32) V.val[idx] = csr.val[p];
                    else      V.val16[idx] = (_Float16)(csr.val[p] * inv_scale);
                } else {
                    V.lcol[idx] = VCSR_PAD;
                    if (fp32) V.val[idx] = 0.f;
                    else      V.val16[idx] = (_Float16)0.f;
                }
            }
        }
    }

    VCSRMCStats &st = V.stats;
    st.chunk = chunk;
    st.groups = G;
    st.items = num_items;
    st.padded_slots = total_slots;
    st.nnz_vcsr = total_nnz;
    st.useful_frac = G ? double(total_nnz) / (double(G) * bundle * segw) : 0.0;
    st.slot_fill = total_slots ? double(total_nnz) / double(total_slots) : 0.0;
    st.segs_per_row = nonempty_rows ? double(row_seg_pairs) / double(nonempty_rows) : 0.0;
    return V;
}

namespace vcsr_mc_dev {
static int *d_group_ptr = nullptr, *d_group_depth = nullptr, *d_group_seg_base = nullptr;
static int *d_group_rows = nullptr, *d_item_gbeg = nullptr, *d_item_gend = nullptr;
static uint8_t* d_lcol = nullptr;
static float* d_val = nullptr;
static _Float16* d_val16 = nullptr;
static bool uploaded = false;
}

typedef _Float16 amd_half4 __attribute__((ext_vector_type(4)));
typedef float    amd_float4 __attribute__((ext_vector_type(4)));

constexpr int AMD_WAVE = 64;
constexpr int A_BUFS = 3;

// FP16 kernel: v_mfma_f32_16x16x16f16, native FP16 A and B, FP32 accumulate and C.
// Bs and As share a unioned LDS buffer; Bs stages at most 32 rows at a time so
// S=16..128 and T_k=128/256/512 (via RT=1/2/4 tiles per wavefront) stay at 8 waves/SIMD.
template <int NSLAB, int SW, int RT>
__global__ __launch_bounds__(NSLAB * AMD_WAVE)
void vcsr_mc(
    int O, int N, int num_items, float scale,
    const int* __restrict__ item_gbeg,
    const int* __restrict__ item_gend,
    const int* __restrict__ group_ptr,
    const int* __restrict__ group_depth,
    const int* __restrict__ group_seg_base,
    const int* __restrict__ group_rows,
    const uint8_t* __restrict__ lcol,
    const _Float16* __restrict__ aval,
    const _Float16* __restrict__ B16, int ldb,
    float* __restrict__ C, int ldc)
{
    constexpr int SUB_TK = NSLAB * 16;
    constexpr int TK = SUB_TK * RT;
    constexpr int NTHREAD = NSLAB * AMD_WAVE;
    constexpr int B_LD = SUB_TK + 8;       // multiple of 8 halfs = 16 B aligned for uint4
    constexpr int A_LD = SW + 4;           // 16 * A_LD * 2 is a multiple of 128 B
    constexpr int BUF_U4 = (16 * A_LD) / 8;
    constexpr int KC = SW / 16;
    constexpr int B_ROWS = (SW <= 48) ? SW : 32;
    constexpr int B_PASSES = SW / B_ROWS;
    constexpr int KC_PER_PASS = B_ROWS / 16;

    union Smem {
        _Float16 Bs[B_ROWS * B_LD];
        _Float16 As[A_BUFS][16 * A_LD];
    };
    __shared__ alignas(16) Smem smem;

    const int item = blockIdx.x;
    if (item >= num_items) return;
    const int tid = threadIdx.x;
    const int wave = tid / AMD_WAVE, lane = tid % AMD_WAVE;
    const int n = lane & 15, q = lane >> 4;
    const int k0 = blockIdx.y * TK;
    const int gb = item_gbeg[item], ge = item_gend[item];
    const int seg_base = group_seg_base[gb];
    const int bc = wave * 16 + n;

    amd_half4 b[RT][KC];
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        const int k0_sub = k0 + rt * SUB_TK;
        const bool aligned = ((ldb & 7) == 0) && (k0_sub + SUB_TK <= O);
        #pragma unroll
        for (int bp = 0; bp < B_PASSES; ++bp) {
            const int row_off = bp * B_ROWS;
            constexpr int NCHUNK = B_ROWS * (SUB_TK / 8);
            if (aligned) {
                for (int e = tid; e < NCHUNK; e += NTHREAD) {
                    const int r = e / (SUB_TK / 8);
                    const int c = (e % (SUB_TK / 8)) * 8;
                    const int gr = seg_base + row_off + r;
                    uint4 v = z4;
                    if (gr < N)
                        v = *reinterpret_cast<const uint4*>(B16 + (size_t)gr * ldb + k0_sub + c);
                    *reinterpret_cast<uint4*>(&smem.Bs[r * B_LD + c]) = v;
                }
            } else {
                for (int e = tid; e < NCHUNK; e += NTHREAD) {
                    const int r = e / (SUB_TK / 8);
                    const int c = (e % (SUB_TK / 8)) * 8;
                    const int gr = seg_base + row_off + r, gc = k0_sub + c;
                    _Float16 tmp[8] = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0,
                                       (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                    if (gr < N) {
                        const _Float16* src = B16 + (size_t)gr * ldb + gc;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            if (gc + j < O) tmp[j] = src[j];
                    }
                    _Float16* dst = &smem.Bs[r * B_LD + c];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = tmp[j];
                }
            }
            __syncthreads();
            #pragma unroll
            for (int lc_p = 0; lc_p < KC_PER_PASS; ++lc_p) {
                const int r0 = 16 * lc_p + 4 * q;
                const int c = bp * KC_PER_PASS + lc_p;
                b[rt][c] = amd_half4{smem.Bs[(r0 + 0) * B_LD + bc], smem.Bs[(r0 + 1) * B_LD + bc],
                                     smem.Bs[(r0 + 2) * B_LD + bc], smem.Bs[(r0 + 3) * B_LD + bc]};
            }
            __syncthreads();
        }
    }

    const int nbufs = (ge - gb) < A_BUFS ? (ge - gb) : A_BUFS;
    uint4* as_u4 = reinterpret_cast<uint4*>(&smem.As[0][0]);
    for (int i = tid; i < nbufs * BUF_U4; i += NTHREAD) as_u4[i] = z4;
    __syncthreads();

    for (int g = gb; g < ge; ++g) {
        const int buf = (g - gb) % A_BUFS;
        const int base = group_ptr[g], depth = group_depth[g];

        for (int i = tid; i < depth * 16; i += NTHREAD) {
            const int lc = lcol[base + i];
            if (lc < SW) smem.As[buf][(i & 15) * A_LD + lc] = aval[base + i];
        }
        __syncthreads();

        // Clear the previous buffer in LDS only when a later group (g+2) will reuse it.
        if (g > gb && g + 2 < ge) {
            const int pbuf = (g - 1 - gb) % A_BUFS;
            uint4* p_u4 = reinterpret_cast<uint4*>(&smem.As[pbuf][0]);
            for (int i = tid; i < BUF_U4; i += NTHREAD) p_u4[i] = z4;
        }

        amd_half4 a[KC];
        #pragma unroll
        for (int c = 0; c < KC; ++c)
            a[c] = *reinterpret_cast<const amd_half4*>(&smem.As[buf][n * A_LD + 16 * c + 4 * q]);

        const int* rows = group_rows + (size_t)g * 16 + 4 * q;
        const int r0 = rows[0], r1 = rows[1], r2 = rows[2], r3 = rows[3];

        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            amd_float4 d = amd_float4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int c = 0; c < KC; ++c)
                d = __builtin_amdgcn_mfma_f32_16x16x16f16(a[c], b[rt][c], d, 0, 0, 0);
            const int col = k0 + rt * SUB_TK + bc;
            if (col < O) {
                if (r0 >= 0) __hip_atomic_fetch_add(&C[(size_t)r0 * ldc + col], d[0] * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (r1 >= 0) __hip_atomic_fetch_add(&C[(size_t)r1 * ldc + col], d[1] * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (r2 >= 0) __hip_atomic_fetch_add(&C[(size_t)r2 * ldc + col], d[2] * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (r3 >= 0) __hip_atomic_fetch_add(&C[(size_t)r3 * ldc + col], d[3] * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// FP32 kernel: v_mfma_f32_16x16x4f32, FP32 throughout (FP32 values, 1-byte column offsets).
// 16-row B staging in unioned LDS gives 8 waves/SIMD across S=16..64 and fits S=96/128.
template <int NSLAB, int SW, int RT>
__global__ __launch_bounds__(NSLAB * AMD_WAVE)
void vcsr_mc_fp32(
    int O, int N, int num_items,
    const int* __restrict__ item_gbeg,
    const int* __restrict__ item_gend,
    const int* __restrict__ group_ptr,
    const int* __restrict__ group_depth,
    const int* __restrict__ group_seg_base,
    const int* __restrict__ group_rows,
    const uint8_t* __restrict__ lcol,
    const float* __restrict__ aval,
    const float* __restrict__ B, int ldb,
    float* __restrict__ C, int ldc)
{
    constexpr int SUB_TK = NSLAB * 16;
    constexpr int TK = SUB_TK * RT;
    constexpr int NTHREAD = NSLAB * AMD_WAVE;
    constexpr int B_LD = SUB_TK + 8;       // multiple of 4 floats = 16 B aligned for float4
    constexpr int A_LD32 = SW + 2;         // 16 * A_LD32 * 4 is a multiple of 128 B
    constexpr int BUF_U4 = (16 * A_LD32) / 4;
    constexpr int KC = SW / 4;
    constexpr int B_ROWS = 16;
    constexpr int B_PASSES = SW / B_ROWS;
    constexpr int KC_PER_PASS = B_ROWS / 4;

    union Smem {
        float Bs[B_ROWS * B_LD];
        float As[A_BUFS][16 * A_LD32];
    };
    __shared__ alignas(16) Smem smem;

    const int item = blockIdx.x;
    if (item >= num_items) return;
    const int tid = threadIdx.x;
    const int wave = tid / AMD_WAVE, lane = tid % AMD_WAVE;
    const int n = lane & 15, q = lane >> 4;
    const int k0 = blockIdx.y * TK;
    const int gb = item_gbeg[item], ge = item_gend[item];
    const int seg_base = group_seg_base[gb];
    const int bc = wave * 16 + n;

    float b[RT][KC];
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        const int k0_sub = k0 + rt * SUB_TK;
        const bool aligned = ((ldb & 3) == 0) && (k0_sub + SUB_TK <= O);
        #pragma unroll
        for (int bp = 0; bp < B_PASSES; ++bp) {
            const int row_off = bp * B_ROWS;
            constexpr int NCHUNK = B_ROWS * (SUB_TK / 4);
            if (aligned) {
                for (int e = tid; e < NCHUNK; e += NTHREAD) {
                    const int r = e / (SUB_TK / 4);
                    const int c = (e % (SUB_TK / 4)) * 4;
                    const int gr = seg_base + row_off + r;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (gr < N)
                        v = *reinterpret_cast<const float4*>(B + (size_t)gr * ldb + k0_sub + c);
                    *reinterpret_cast<float4*>(&smem.Bs[r * B_LD + c]) = v;
                }
            } else {
                for (int e = tid; e < NCHUNK; e += NTHREAD) {
                    const int r = e / (SUB_TK / 4);
                    const int c = (e % (SUB_TK / 4)) * 4;
                    const int gr = seg_base + row_off + r, gc = k0_sub + c;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (gr < N) {
                        const float* src = B + (size_t)gr * ldb + gc;
                        if (gc     < O) v.x = src[0];
                        if (gc + 1 < O) v.y = src[1];
                        if (gc + 2 < O) v.z = src[2];
                        if (gc + 3 < O) v.w = src[3];
                    }
                    *reinterpret_cast<float4*>(&smem.Bs[r * B_LD + c]) = v;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int lc_p = 0; lc_p < KC_PER_PASS; ++lc_p) {
                const int c = bp * KC_PER_PASS + lc_p;
                b[rt][c] = smem.Bs[(4 * lc_p + q) * B_LD + bc];
            }
            __syncthreads();
        }
    }

    const int nbufs = (ge - gb) < A_BUFS ? (ge - gb) : A_BUFS;
    uint4* as_u4 = reinterpret_cast<uint4*>(&smem.As[0][0]);
    for (int i = tid; i < nbufs * BUF_U4; i += NTHREAD) as_u4[i] = z4;
    __syncthreads();

    for (int g = gb; g < ge; ++g) {
        const int buf = (g - gb) % A_BUFS;
        const int base = group_ptr[g], depth = group_depth[g];

        for (int i = tid; i < depth * 16; i += NTHREAD) {
            const int lc = lcol[base + i];
            if (lc < SW) smem.As[buf][(i & 15) * A_LD32 + lc] = aval[base + i];
        }
        __syncthreads();

        if (g > gb && g + 2 < ge) {
            const int pbuf = (g - 1 - gb) % A_BUFS;
            uint4* p_u4 = reinterpret_cast<uint4*>(&smem.As[pbuf][0]);
            for (int i = tid; i < BUF_U4; i += NTHREAD) p_u4[i] = z4;
        }

        float a[KC];
        #pragma unroll
        for (int c = 0; c < KC; ++c)
            a[c] = smem.As[buf][n * A_LD32 + 4 * c + q];

        const int* rows = group_rows + (size_t)g * 16 + 4 * q;
        const int r0 = rows[0], r1 = rows[1], r2 = rows[2], r3 = rows[3];

        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            amd_float4 d = amd_float4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int c = 0; c < KC; ++c)
                d = __builtin_amdgcn_mfma_f32_16x16x4f32(a[c], b[rt][c], d, 0, 0, 0);
            const int col = k0 + rt * SUB_TK + bc;
            if (col < O) {
                if (r0 >= 0) __hip_atomic_fetch_add(&C[(size_t)r0 * ldc + col], d[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (r1 >= 0) __hip_atomic_fetch_add(&C[(size_t)r1 * ldc + col], d[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (r2 >= 0) __hip_atomic_fetch_add(&C[(size_t)r2 * ldc + col], d[2], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (r3 >= 0) __hip_atomic_fetch_add(&C[(size_t)r3 * ldc + col], d[3], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

void upload_vcsr_mc_device(const VCSRMC &V) {
    using namespace vcsr_mc_dev;
    if (uploaded) return;
    auto up = [](auto** dst, const auto& s) {
        using T = typename std::decay_t<decltype(s)>::value_type;
        CUDA_CHECK(hipMalloc(dst, sizeof(T) * std::max<size_t>(s.size(), 1)));
        if (!s.empty()) CUDA_CHECK(hipMemcpy(*dst, s.data(), sizeof(T) * s.size(), hipMemcpyHostToDevice));
    };
    up(&d_group_ptr, V.group_ptr);
    up(&d_group_depth, V.group_depth);
    up(&d_group_seg_base, V.group_seg_base);
    up(&d_group_rows, V.group_rows);
    up(&d_lcol, V.lcol);
    if (V.fp32) up(&d_val, V.val);
    else        up(&d_val16, V.val16);
    up(&d_item_gbeg, V.item_gbeg);
    up(&d_item_gend, V.item_gend);
    uploaded = true;
}

void run_vcsr_mc_spmm_gpu(const VCSRMC &V, const void* dB, int O, int tileK,
                              float* dC, hipStream_t st, float &ms) {
    using namespace vcsr_mc_dev;
    if (tileK != 16 && tileK != 32 && tileK != 64 && tileK != 128 && tileK != 256 && tileK != 512)
        throw std::runtime_error("vcsr_mc supports tileK in {16, 32, 64, 128, 256, 512}");
    const int num_items = (int)V.item_gbeg.size();
    if (!uploaded) upload_vcsr_mc_device(V);

    hipEvent_t t0, t1;
    CUDA_CHECK(hipEventCreate(&t0)); CUDA_CHECK(hipEventCreate(&t1));
    auto launch_cfg = [&](auto slabs, auto segw, auto rt_c) {
        constexpr int NSLAB = decltype(slabs)::value;
        constexpr int SW = decltype(segw)::value;
        constexpr int RT = decltype(rt_c)::value;
        constexpr int TK = NSLAB * 16 * RT;
        const dim3 grid(num_items, (O + TK - 1) / TK);
        const dim3 block(NSLAB * AMD_WAVE);
        if (V.fp32)
            vcsr_mc_fp32<NSLAB, SW, RT><<<grid, block, 0, st>>>(O, V.N, num_items,
                d_item_gbeg, d_item_gend, d_group_ptr, d_group_depth, d_group_seg_base,
                d_group_rows, d_lcol, d_val, static_cast<const float*>(dB), O, dC, O);
        else
            vcsr_mc<NSLAB, SW, RT><<<grid, block, 0, st>>>(O, V.N, num_items, V.scale,
                d_item_gbeg, d_item_gend, d_group_ptr, d_group_depth, d_group_seg_base,
                d_group_rows, d_lcol, d_val16, static_cast<const _Float16*>(dB), O, dC, O);
    };
    auto launch_sw = [&](auto slabs, auto rt_c) {
        if      (V.segw == 16)  launch_cfg(slabs, std::integral_constant<int, 16>{},  rt_c);
        else if (V.segw == 32)  launch_cfg(slabs, std::integral_constant<int, 32>{},  rt_c);
        else if (V.segw == 48)  launch_cfg(slabs, std::integral_constant<int, 48>{},  rt_c);
        else if (V.segw == 64)  launch_cfg(slabs, std::integral_constant<int, 64>{},  rt_c);
        else if (V.segw == 96)  launch_cfg(slabs, std::integral_constant<int, 96>{},  rt_c);
        else if (V.segw == 128) launch_cfg(slabs, std::integral_constant<int, 128>{}, rt_c);
        else throw std::runtime_error("vcsr_mc supports segw in {16, 32, 48, 64, 96, 128}");
    };
    CUDA_CHECK(hipEventRecord(t0, st));
    CUDA_CHECK(hipMemsetAsync(dC, 0, sizeof(float) * size_t(V.M) * O, st));
    if (num_items > 0) {
        if      (tileK == 16)  launch_sw(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else if (tileK == 32)  launch_sw(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        else if (tileK == 64)  launch_sw(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        else if (tileK == 128) launch_sw(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        else if (tileK == 256) launch_sw(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
        else                   launch_sw(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
    }
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipEventRecord(t1, st));
    CUDA_CHECK(hipEventSynchronize(t1));
    CUDA_CHECK(hipEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(hipEventDestroy(t0)); CUDA_CHECK(hipEventDestroy(t1));
}

void destroy_vcsr_mc_device(hipStream_t) {
    using namespace vcsr_mc_dev;
    for (int** p : {&d_group_ptr, &d_group_depth, &d_group_seg_base, &d_group_rows,
                    &d_item_gbeg, &d_item_gend})
        if (*p) { CUDA_CHECK(hipFree(*p)); *p = nullptr; }
    if (d_lcol)    { CUDA_CHECK(hipFree(d_lcol));    d_lcol = nullptr; }
    if (d_val)     { CUDA_CHECK(hipFree(d_val));     d_val = nullptr; }
    if (d_val16)   { CUDA_CHECK(hipFree(d_val16));   d_val16 = nullptr; }
    uploaded = false;
}
