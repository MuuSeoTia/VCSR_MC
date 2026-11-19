#include "hip/hip_runtime.h"
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <vector>
#include "csr.hpp"


// Factor A is divided by before FP16 conversion (and C multiplied by after); vcsr_mc.cu.
float half_scale(const CSR &csr);

// Column offset stored for a padding slot. Real offsets are < segw <= 64, so the kernels
// skip any offset >= SW. Padding must not be written as offset 0 / value 0: it would race
// with a real entry at offset 0 of the same row in the same scatter pass.
constexpr uint8_t VCSR_PAD = 0xFF;

// Format statistics, computed by csr_to_vcsr_mc and written to the CSV (feeds dispatch).
struct VCSRMCStats {
    int groups{0};               // 16-row groups kept on the MFMA path
    int items{0};                // work items kept on the MFMA path
    int items_total{0};          // work items before hybrid routing
    int items_breakeven{0};      // work items (of items_total) holding more than S nonzeros
    int chunk{0};                // max groups per work item
    long long padded_slots{0};   // stored slots (16 x depth per group) on the MFMA path
    long long nnz_vcsr{0};       // nonzeros on the MFMA path
    long long nnz_rem{0};        // nonzeros routed to the CSR remainder kernel
    double useful_frac{0};       // nnz_vcsr / (groups * 16 * S): useful MFMA work
    double slot_fill{0};         // nnz_vcsr / padded_slots
    double segs_per_row{0};      // (row, segment) pairs / non-empty rows
};

struct VCSRMC {
    int M{0}, N{0}, segw{32}, bundle{16}, num_segments{0};
    std::vector<int> group_ptr, group_depth, group_seg_base, group_rows;
    std::vector<uint8_t> lcol;    // column offset within the segment, VCSR_PAD for padding
    std::vector<float> val;       // `vcsr_mc_fp32`: FP32 values
    std::vector<_Float16> val16;  // `vcsr_mc`: FP16 values, already divided by `scale`
    std::vector<int> item_gbeg, item_gend;   // groups [gbeg, gend) of one segment per item
    // Hybrid dispatch: nonzeros of work items below the threshold, as a CSR over all M
    // rows (unscaled FP32), computed by a row kernel that also writes every row of C.
    bool hybrid{false};
    double hybrid_threshold{0};
    std::vector<int> rem_row_ptr, rem_col;
    std::vector<float> rem_val;
    float scale{1.0f};
    bool fp32{false};   // `vcsr_mc_fp32`: FP32 operands and MFMA, no FP16 conversion, scale = 1
    VCSRMCStats stats;
};
// segw: 16, 32, 48 or 64. hybrid_threshold > 0 enables hybrid dispatch: a work item with
// fewer than hybrid_threshold * segw nonzeros goes to the CSR remainder (1.0 = the B-traffic
// break-even against row-split at FP32).
VCSRMC csr_to_vcsr_mc(const CSR &csr, bool fp32 = false, int segw = 32,
                      double hybrid_threshold = 0.0);
void upload_vcsr_mc_device(const VCSRMC &V);
// Times the whole operation, including the clear of C (or, in hybrid mode, the remainder
// kernel that writes every row of C) that the MFMA kernel's atomics require.
void run_vcsr_mc_spmm_gpu(const VCSRMC &V, const float* dB, int O, int tileK,
                              float* dC, hipStream_t st, float &ms);
void destroy_vcsr_mc_device(hipStream_t st);
