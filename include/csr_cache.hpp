#pragma once
// Binary cache of the CSR built from a Matrix Market file.
//
// Parsing a text .mtx and sorting it into CSR is single-threaded and dominates a corpus
// run (one process per matrix and kernel), while the GPU work is milliseconds. With a
// cache directory, the first process to read a matrix writes <dir>/<name>.csr and every
// later one loads it with three fread calls.
//
// The cache holds exactly what coo_to_csr returns (before any --reorder), and is keyed on
// the .mtx file's size and modification time: if the .mtx changes, the entry is rebuilt.
// Entries are written to a temporary file and renamed, so processes running at the same
// time never see a partial file.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include "csr.hpp"

namespace csr_cache_detail {
constexpr char MAGIC[8] = {'V', 'C', 'S', 'R', 'C', 'S', 'R', '1'};

struct Header {
    char magic[8];
    uint64_t mtx_size;
    int64_t mtx_mtime_ns;
    int32_t M, N, nnz, pad;
};

inline bool source_stamp(const std::string& mtx, uint64_t& size, int64_t& mtime_ns) {
    struct stat st{};
    if (stat(mtx.c_str(), &st) != 0) return false;
    size = uint64_t(st.st_size);
    mtime_ns = int64_t(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
    return true;
}

inline std::string entry_path(const std::string& dir, const std::string& mtx) {
    std::string base = mtx.substr(mtx.find_last_of('/') + 1);
    if (base.size() > 4 && base.compare(base.size() - 4, 4, ".mtx") == 0) base.resize(base.size() - 4);
    return dir + "/" + base + ".csr";
}

inline bool try_load(const std::string& path, uint64_t size, int64_t mtime_ns, CSR& csr) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    Header h{};
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, MAGIC, 8) == 0 &&
              h.mtx_size == size && h.mtx_mtime_ns == mtime_ns && h.M >= 0 && h.N >= 0 && h.nnz >= 0;
    if (ok) {
        csr.M = h.M; csr.N = h.N; csr.nnz = h.nnz;
        csr.row_ptr.resize(size_t(h.M) + 1); csr.col.resize(h.nnz); csr.val.resize(h.nnz);
        ok = std::fread(csr.row_ptr.data(), sizeof(int), csr.row_ptr.size(), f) == csr.row_ptr.size() &&
             std::fread(csr.col.data(), sizeof(int), csr.col.size(), f) == csr.col.size() &&
             std::fread(csr.val.data(), sizeof(float), csr.val.size(), f) == csr.val.size() &&
             csr.row_ptr[0] == 0 && csr.row_ptr[h.M] == h.nnz;
    }
    std::fclose(f);
    return ok;
}

inline void store(const std::string& dir, const std::string& path, uint64_t size, int64_t mtime_ns,
                  const CSR& csr) {
    if (mkdir(dir.c_str(), 0775) != 0 && errno != EEXIST) return;   // caching is best effort
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    Header h{};
    std::memcpy(h.magic, MAGIC, 8);
    h.mtx_size = size; h.mtx_mtime_ns = mtime_ns; h.M = csr.M; h.N = csr.N; h.nnz = csr.nnz;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 &&
              std::fwrite(csr.row_ptr.data(), sizeof(int), csr.row_ptr.size(), f) == csr.row_ptr.size() &&
              std::fwrite(csr.col.data(), sizeof(int), csr.col.size(), f) == csr.col.size() &&
              std::fwrite(csr.val.data(), sizeof(float), csr.val.size(), f) == csr.val.size();
    ok = (std::fclose(f) == 0) && ok;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) std::remove(tmp.c_str());
}
}  // namespace csr_cache_detail

// Read `mtx` as CSR, through the cache in `cache_dir` when it is non-empty.
// `hit` reports whether the cache was used.
inline CSR load_csr(const std::string& mtx, const std::string& cache_dir, bool* hit = nullptr) {
    using namespace csr_cache_detail;
    if (hit) *hit = false;
    uint64_t size = 0; int64_t mtime_ns = 0;
    if (cache_dir.empty() || !source_stamp(mtx, size, mtime_ns))
        return coo_to_csr(read_matrix_market_coo(mtx));
    const std::string path = entry_path(cache_dir, mtx);
    CSR csr;
    if (try_load(path, size, mtime_ns, csr)) {
        if (hit) *hit = true;
        return csr;
    }
    csr = coo_to_csr(read_matrix_market_coo(mtx));
    store(cache_dir, path, size, mtime_ns, csr);
    return csr;
}
