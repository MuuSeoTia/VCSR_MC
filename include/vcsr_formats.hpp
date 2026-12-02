#include "hip/hip_runtime.h"
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <vector>
#include "csr.hpp"


// Factor A is divided by before FP16 conversion (and C multiplied by after); vcsr_mc.cu.
float half_scale(const CSR &csr);

// Column offset stored for a padding slot. Real offsets are < segw <= 128, so the kernels
// skip any offset >= SW. Padding must not be written as offset 0 / value 0: it would race
// with a real entry at offset 0 of the same row in the same scatter pass.
constexpr uint8_t VCSR_PAD = 0xFF;

// Format statistics, computed by csr_to_vcsr_mc and written to the CSV.
struct VCSRMCStats {
    int groups{0};               // 16-row groups
    int items{0};                // work items
    int chunk{0};                // max groups per work item
    long long padded_slots{0};   // stored slots (16 x depth per group)
    long long nnz_vcsr{0};       // nonzeros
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
    float scale{1.0f};
    bool fp32{false};   // `vcsr_mc_fp32`: FP32 operands and MFMA, no FP16 conversion, scale = 1
    VCSRMCStats stats;
};
// Choose segment width S from matrix size, average degree, precision and O (--segw auto).
int choose_adaptive_segw(const CSR &csr, bool fp32, int O);
// segw: 16, 32, 48, 64, 96 or 128.
VCSRMC csr_to_vcsr_mc(const CSR &csr, bool fp32 = false, int segw = 32);
void upload_vcsr_mc_device(const VCSRMC &V);
// Times the whole operation, including the clear of C that the MFMA kernel's atomics require.
// dB points to _Float16[N*O] when V.fp32 is false, or float[N*O] when V.fp32 is true.
void run_vcsr_mc_spmm_gpu(const VCSRMC &V, const void* dB, int O, int tileK,
                              float* dC, hipStream_t st, float &ms);
void destroy_vcsr_mc_device(hipStream_t st);
