#include "normals.hpp"

#ifdef HAS_RKNN_API
namespace npu_detail {

constexpr int32_t kNpuBatch = 16;
constexpr int32_t kPatchPts = 256;
constexpr int32_t kKnnK = 16;
constexpr int32_t kUpRatio = 4;
constexpr int32_t kMaxOwnedPerPatch = 216;

struct RknnRuntimeApi {
    void* handle = nullptr;
    int (*p_init)(rknn_context*, void*, uint32_t, uint32_t, rknn_init_extend*) = nullptr;
    int (*p_destroy)(rknn_context) = nullptr;
    int (*p_query)(rknn_context, rknn_query_cmd, void*, uint32_t) = nullptr;
    int (*p_inputs_set)(rknn_context, uint32_t, rknn_input[]) = nullptr;
    int (*p_set_core_mask)(rknn_context, rknn_core_mask) = nullptr;
    int (*p_run)(rknn_context, rknn_run_extend*) = nullptr;
    int (*p_outputs_get)(rknn_context, uint32_t, rknn_output[], rknn_output_extend*) = nullptr;
    int (*p_outputs_release)(rknn_context, uint32_t, rknn_output[]) = nullptr;
    bool loaded = false;
    bool failed = false;
};

struct RknnCachedContext {
    std::mutex mu;
    RknnRuntimeApi api;
    std::string model_path;
    rknn_context ctx = 0;
    bool ready = false;
    rknn_tensor_format in0_fmt = RKNN_TENSOR_NHWC;
    rknn_tensor_format in1_fmt = RKNN_TENSOR_NHWC;
    rknn_tensor_format out0_fmt = RKNN_TENSOR_NCHW;
};

inline RknnCachedContext& get_rknn_cache() {
    static RknnCachedContext cache;
    return cache;
}

inline bool ensure_api_loaded_locked(RknnRuntimeApi& api) {
    if (api.loaded) return true;
    if (api.failed) return false;
    const char* lib_candidates[] = {"/usr/lib/librknnrt.so", "librknnrt.so"};
    for (const char* path : lib_candidates) {
        api.handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (api.handle) break;
    }
    if (!api.handle) {
        api.failed = true;
        return false;
    }
    auto sym = [&](const char* name) -> void* { return dlsym(api.handle, name); };
    api.p_init = reinterpret_cast<decltype(api.p_init)>(sym("rknn_init"));
    api.p_destroy = reinterpret_cast<decltype(api.p_destroy)>(sym("rknn_destroy"));
    api.p_query = reinterpret_cast<decltype(api.p_query)>(sym("rknn_query"));
    api.p_inputs_set = reinterpret_cast<decltype(api.p_inputs_set)>(sym("rknn_inputs_set"));
    api.p_set_core_mask = reinterpret_cast<decltype(api.p_set_core_mask)>(sym("rknn_set_core_mask"));
    api.p_run = reinterpret_cast<decltype(api.p_run)>(sym("rknn_run"));
    api.p_outputs_get = reinterpret_cast<decltype(api.p_outputs_get)>(sym("rknn_outputs_get"));
    api.p_outputs_release = reinterpret_cast<decltype(api.p_outputs_release)>(sym("rknn_outputs_release"));
    if (!api.p_init || !api.p_destroy || !api.p_query || !api.p_inputs_set ||
        !api.p_run || !api.p_outputs_get || !api.p_outputs_release) {
        dlclose(api.handle);
        api.handle = nullptr;
        api.failed = true;
        return false;
    }
    api.loaded = true;
    return true;
}

inline bool ensure_model_loaded_locked(RknnCachedContext& cache, const char* model_path) {
    if (!model_path || !*model_path) return false;
    if (!ensure_api_loaded_locked(cache.api)) return false;
    if (cache.ready && cache.model_path == model_path) {
        return true;
    }
    if (cache.ready && cache.ctx) {
        cache.api.p_destroy(cache.ctx);
        cache.ctx = 0;
        cache.ready = false;
        cache.model_path.clear();
    }

    FILE* fp = std::fopen(model_path, "rb");
    if (!fp) return false;
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    long fsz = std::ftell(fp);
    if (fsz <= 0 || std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return false;
    }
    std::vector<uint8_t> model_buf(static_cast<size_t>(fsz));
    if (std::fread(model_buf.data(), 1, static_cast<size_t>(fsz), fp) != static_cast<size_t>(fsz)) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);

    rknn_context ctx = 0;
    if (cache.api.p_init(&ctx, model_buf.data(), static_cast<uint32_t>(model_buf.size()), 0, nullptr) != 0) {
        return false;
    }
    if (cache.api.p_set_core_mask) {
        cache.api.p_set_core_mask(ctx, RKNN_NPU_CORE_0_1_2);
    }

    rknn_input_output_num io_num{};
    if (cache.api.p_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != 0 ||
        io_num.n_input < 2 || io_num.n_output < 1) {
        cache.api.p_destroy(ctx);
        return false;
    }

    rknn_tensor_attr in0{}, in1{}, out0{};
    in0.index = 0;
    in1.index = 1;
    out0.index = 0;
    if (cache.api.p_query(ctx, RKNN_QUERY_INPUT_ATTR, &in0, sizeof(in0)) != 0 ||
        cache.api.p_query(ctx, RKNN_QUERY_INPUT_ATTR, &in1, sizeof(in1)) != 0 ||
        cache.api.p_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out0, sizeof(out0)) != 0) {
        cache.api.p_destroy(ctx);
        return false;
    }

    const uint32_t exp_in0 = static_cast<uint32_t>(kNpuBatch * kPatchPts * kKnnK * 6);
    const uint32_t exp_in1 = static_cast<uint32_t>(kNpuBatch * kPatchPts * 3);
    const uint32_t exp_out0 = static_cast<uint32_t>(kNpuBatch * kPatchPts * kUpRatio * 3);
    if (in0.n_elems != exp_in0 || in1.n_elems != exp_in1 || out0.n_elems != exp_out0) {
        cache.api.p_destroy(ctx);
        return false;
    }

    cache.ctx = ctx;
    cache.in0_fmt = in0.fmt;
    cache.in1_fmt = in1.fmt;
    cache.out0_fmt = out0.fmt;
    cache.model_path = model_path;
    cache.ready = true;
    return true;
}

inline uint64_t split_bits_20(uint32_t v) {
    uint64_t x = v & 0xFFFFFu;
    x = (x | (x << 32)) & 0x001F00000000FFFFULL;
    x = (x | (x << 16)) & 0x001F0000FF0000FFULL;
    x = (x | (x << 8))  & 0x100F00F00F00F00FULL;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

inline uint64_t morton3d_20bit(float x, float y, float z, float bx, float by, float bz, float inv_ex, float inv_ey, float inv_ez) {
    const float fx = std::max(0.0f, std::min(1.0f, (x - bx) * inv_ex));
    const float fy = std::max(0.0f, std::min(1.0f, (y - by) * inv_ey));
    const float fz = std::max(0.0f, std::min(1.0f, (z - bz) * inv_ez));
    const uint32_t ix = static_cast<uint32_t>(fx * 1048575.0f);
    const uint32_t iy = static_cast<uint32_t>(fy * 1048575.0f);
    const uint32_t iz = static_cast<uint32_t>(fz * 1048575.0f);
    return split_bits_20(ix) | (split_bits_20(iy) << 1) | (split_bits_20(iz) << 2);
}

struct VoronoiPatch {
    std::vector<int32_t> owned_indices;
    float cx = 0.0f;
    float cy = 0.0f;
    float cz = 0.0f;
};

}  // namespace npu_detail
#endif

extern "C" {

int32_t stereo_pc_npu_available(const char* model_path) {
#ifdef HAS_RKNN_API
    if (!model_path || !*model_path) return 0;
    auto& cache = npu_detail::get_rknn_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    return npu_detail::ensure_model_loaded_locked(cache, model_path) ? 1 : 0;
#else
    (void)model_path;
    return 0;
#endif
}

int32_t stereo_pc_upsample_npu(
    const float* xyz,
    const float* intensity,
    int32_t n,
    const char* model_path,
    float normal_radius_m,
    int32_t max_out_points,
    int32_t compute_normals,
    int32_t num_threads,
    SurfacePointsResultC* out_res
) {
#ifdef HAS_RKNN_API
    if (!xyz || !out_res || !model_path || !*model_path || n <= 0) {
        return -1;
    }
    std::memset(out_res, 0, sizeof(SurfacePointsResultC));

    // Collect valid finite points so indexing is always clean
    std::vector<int32_t> valid_orig;
    valid_orig.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        const float x = xyz[i * 3 + 0];
        const float y = xyz[i * 3 + 1];
        const float z = xyz[i * 3 + 2];
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            valid_orig.push_back(i);
        }
    }
    const int32_t nv = static_cast<int32_t>(valid_orig.size());
    if (nv <= 0) {
        return -1;
    }

    std::vector<float> work_xyz(static_cast<size_t>(nv) * 3);
    std::vector<float> work_inten(static_cast<size_t>(nv), 128.0f);
    float bmin[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float bmax[3] = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
    for (int32_t vi = 0; vi < nv; ++vi) {
        const int32_t oi = valid_orig[vi];
        const float x = xyz[oi * 3 + 0];
        const float y = xyz[oi * 3 + 1];
        const float z = xyz[oi * 3 + 2];
        work_xyz[vi * 3 + 0] = x;
        work_xyz[vi * 3 + 1] = y;
        work_xyz[vi * 3 + 2] = z;
        if (intensity) {
            const float iv = intensity[oi];
            work_inten[vi] = std::isfinite(iv) ? iv : 128.0f;
        }
        bmin[0] = std::min(bmin[0], x); bmin[1] = std::min(bmin[1], y); bmin[2] = std::min(bmin[2], z);
        bmax[0] = std::max(bmax[0], x); bmax[1] = std::max(bmax[1], y); bmax[2] = std::max(bmax[2], z);
    }

    const float ex = std::max(1e-5f, bmax[0] - bmin[0]);
    const float ey = std::max(1e-5f, bmax[1] - bmin[1]);
    const float ez = std::max(1e-5f, bmax[2] - bmin[2]);
    const float inv_ex = 1.0f / ex;
    const float inv_ey = 1.0f / ey;
    const float inv_ez = 1.0f / ez;
    const float diag = std::sqrt(ex * ex + ey * ey + ez * ez);

    // Build Morton Z-order permutation for fast spatially compact Voronoi seeding
    struct MortonItem {
        uint64_t key;
        int32_t idx;
    };
    std::vector<MortonItem> morton(static_cast<size_t>(nv));
    for (int32_t vi = 0; vi < nv; ++vi) {
        morton[vi].key = npu_detail::morton3d_20bit(
            work_xyz[vi * 3 + 0], work_xyz[vi * 3 + 1], work_xyz[vi * 3 + 2],
            bmin[0], bmin[1], bmin[2], inv_ex, inv_ey, inv_ez
        );
        morton[vi].idx = vi;
    }
    std::sort(morton.begin(), morton.end(), [](const MortonItem& a, const MortonItem& b) {
        return a.key < b.key;
    });

    const int32_t nw = std::max(1, std::min(nv, num_threads > 0 ? num_threads : 8));
    std::vector<npu_detail::VoronoiPatch> patches;

    if (nv <= npu_detail::kMaxOwnedPerPatch) {
        npu_detail::VoronoiPatch vp;
        vp.owned_indices.resize(static_cast<size_t>(nv));
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (int32_t vi = 0; vi < nv; ++vi) {
            const int32_t pidx = morton[vi].idx;
            vp.owned_indices[vi] = pidx;
            sx += work_xyz[pidx * 3 + 0];
            sy += work_xyz[pidx * 3 + 1];
            sz += work_xyz[pidx * 3 + 2];
        }
        vp.cx = static_cast<float>(sx / nv);
        vp.cy = static_cast<float>(sy / nv);
        vp.cz = static_cast<float>(sz / nv);
        patches.push_back(std::move(vp));
    } else {
        // Initial Voronoi seed centers sampled uniformly along Z-order curve
        const int32_t init_stride = npu_detail::kMaxOwnedPerPatch;
        const int32_t m_seeds = std::max(1, (nv + init_stride - 1) / init_stride);
        std::vector<float> seed_xyz(static_cast<size_t>(m_seeds) * 3);
        for (int32_t s = 0; s < m_seeds; ++s) {
            const int32_t mp = std::min(nv - 1, s * init_stride + init_stride / 2);
            const int32_t si = morton[mp].idx;
            seed_xyz[s * 3 + 0] = work_xyz[si * 3 + 0];
            seed_xyz[s * 3 + 1] = work_xyz[si * 3 + 1];
            seed_xyz[s * 3 + 2] = work_xyz[si * 3 + 2];
        }

        // SpatialGrid over seeds for fast nearest-seed Voronoi lookup
        const float seed_cell = std::max(1e-4f, diag / std::max(4.0f, std::sqrt(static_cast<float>(m_seeds)) * 0.7f));
        SpatialGrid seed_grid;
        seed_grid.build(seed_xyz.data(), m_seeds, seed_cell);

        std::vector<int32_t> best_seed(static_cast<size_t>(nv), 0);
        {
            std::atomic<int32_t> next_i{0};
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nw));
            for (int32_t tid = 0; tid < nw; ++tid) {
                pool.emplace_back([&]() {
                    for (;;) {
                        const int32_t s_lo = next_i.fetch_add(1024, std::memory_order_relaxed);
                        if (s_lo >= nv) break;
                        const int32_t s_hi = std::min(nv, s_lo + 1024);
                        for (int32_t vi = s_lo; vi < s_hi; ++vi) {
                            const float px = work_xyz[vi * 3 + 0];
                            const float py = work_xyz[vi * 3 + 1];
                            const float pz = work_xyz[vi * 3 + 2];
                            const int32_t gx = static_cast<int32_t>(std::floor(px * seed_grid.inv_cell));
                            const int32_t gy = static_cast<int32_t>(std::floor(py * seed_grid.inv_cell));
                            const int32_t gz = static_cast<int32_t>(std::floor(pz * seed_grid.inv_cell));
                            float best_d2 = std::numeric_limits<float>::max();
                            int32_t best_s = -1;
                            for (int32_t ring = 1; ring <= 2; ++ring) {
                                for (int32_t dx = -ring; dx <= ring; ++dx) {
                                    for (int32_t dy = -ring; dy <= ring; ++dy) {
                                        for (int32_t dz = -ring; dz <= ring; ++dz) {
                                            if (ring > 1 && std::abs(dx) < ring && std::abs(dy) < ring && std::abs(dz) < ring) continue;
                                            const auto [ps, pe] = seed_grid.find(gx + dx, gy + dy, gz + dz);
                                            for (int32_t p = ps; p < pe; ++p) {
                                                const int32_t s = seed_grid.order[p];
                                                const float ex_ = px - seed_xyz[s * 3 + 0];
                                                const float ey_ = py - seed_xyz[s * 3 + 1];
                                                const float ez_ = pz - seed_xyz[s * 3 + 2];
                                                const float d2 = ex_ * ex_ + ey_ * ey_ + ez_ * ez_;
                                                if (d2 < best_d2) {
                                                    best_d2 = d2;
                                                    best_s = s;
                                                }
                                            }
                                        }
                                    }
                                }
                                if (best_s >= 0 && best_d2 <= static_cast<float>(ring * ring) * seed_cell * seed_cell) {
                                    break;
                                }
                            }
                            if (best_s < 0) {
                                for (int32_t s = 0; s < m_seeds; ++s) {
                                    const float ex_ = px - seed_xyz[s * 3 + 0];
                                    const float ey_ = py - seed_xyz[s * 3 + 1];
                                    const float ez_ = pz - seed_xyz[s * 3 + 2];
                                    const float d2 = ex_ * ex_ + ey_ * ey_ + ez_ * ez_;
                                    if (d2 < best_d2) {
                                        best_d2 = d2;
                                        best_s = s;
                                    }
                                }
                            }
                            best_seed[vi] = best_s >= 0 ? best_s : 0;
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }

        // Bucket by Voronoi owner in Morton order so large cells split cleanly into spatially coherent slices
        std::vector<std::vector<int32_t>> buckets(static_cast<size_t>(m_seeds));
        for (int32_t mi = 0; mi < nv; ++mi) {
            const int32_t vi = morton[mi].idx;
            buckets[best_seed[vi]].push_back(vi);
        }
        patches.reserve(static_cast<size_t>(m_seeds) + 64);
        for (int32_t s = 0; s < m_seeds; ++s) {
            const auto& b = buckets[s];
            if (b.empty()) continue;
            const int32_t bsz = static_cast<int32_t>(b.size());
            const int32_t nsub = (bsz + npu_detail::kMaxOwnedPerPatch - 1) / npu_detail::kMaxOwnedPerPatch;
            const int32_t step = (bsz + nsub - 1) / nsub;
            for (int32_t off = 0; off < bsz; off += step) {
                const int32_t hi = std::min(bsz, off + step);
                npu_detail::VoronoiPatch vp;
                vp.owned_indices.assign(b.begin() + off, b.begin() + hi);
                double sx = 0.0, sy = 0.0, sz = 0.0;
                for (int32_t idx : vp.owned_indices) {
                    sx += work_xyz[idx * 3 + 0];
                    sy += work_xyz[idx * 3 + 1];
                    sz += work_xyz[idx * 3 + 2];
                }
                const double inv_cnt = 1.0 / static_cast<double>(vp.owned_indices.size());
                vp.cx = static_cast<float>(sx * inv_cnt);
                vp.cy = static_cast<float>(sy * inv_cnt);
                vp.cz = static_cast<float>(sz * inv_cnt);
                patches.push_back(std::move(vp));
            }
        }
    }

    const int32_t num_patches = static_cast<int32_t>(patches.size());
    if (num_patches <= 0) return -1;

    // SpatialGrid over all valid points to fill context up to 256 points per patch
    const float ctx_cell = std::max(1e-4f, diag / std::max(6.0f, std::sqrt(static_cast<float>(nv) / 64.0f)));
    SpatialGrid pts_grid;
    pts_grid.build(work_xyz.data(), nv, ctx_cell);

    std::vector<int32_t> patch_slot_idx(static_cast<size_t>(num_patches) * npu_detail::kPatchPts, 0);
    std::vector<float> patch_centroid(static_cast<size_t>(num_patches) * 3, 0.0f);
    std::vector<float> patch_radius(static_cast<size_t>(num_patches), 1.0f);

    const int32_t num_batches = (num_patches + npu_detail::kNpuBatch - 1) / npu_detail::kNpuBatch;
    const int32_t total_padded_patches = num_batches * npu_detail::kNpuBatch;

    // Query model layout first so CPU threads pack directly into native NCHW/NHWC input buffers
    auto& cache = npu_detail::get_rknn_cache();
    std::lock_guard<std::mutex> npu_lk(cache.mu);
    if (!npu_detail::ensure_model_loaded_locked(cache, model_path)) {
        return -2;
    }
    const rknn_tensor_format in0_fmt = cache.in0_fmt;
    const rknn_tensor_format in1_fmt = cache.in1_fmt;
    const rknn_tensor_format out0_fmt = cache.out0_fmt;

    constexpr size_t kIn0PerPatch = static_cast<size_t>(npu_detail::kPatchPts * npu_detail::kKnnK * 6);
    constexpr size_t kIn1PerPatch = static_cast<size_t>(npu_detail::kPatchPts * 3);
    std::vector<float> all_in0(static_cast<size_t>(total_padded_patches) * kIn0PerPatch, 0.0f);
    std::vector<float> all_in1(static_cast<size_t>(total_padded_patches) * kIn1PerPatch, 0.0f);

    // Parallel CPU patch gathering, normalization, internal kNN(16), and tensor packing
    {
        std::atomic<int32_t> next_p{0};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&]() {
                std::vector<uint8_t> in_owned_mark(static_cast<size_t>(nv), 0);
                std::vector<int32_t> touched_marks;
                touched_marks.reserve(npu_detail::kMaxOwnedPerPatch);
                struct CandDist {
                    float d2;
                    int32_t idx;
                };
                std::vector<CandDist> cands;
                cands.reserve(2048);
                float local_xyz[npu_detail::kPatchPts * 3];
                float norm_xyz[npu_detail::kPatchPts * 3];
                float d2_row[npu_detail::kPatchPts];
                int32_t nbr_idx[npu_detail::kKnnK];
                float nbr_d2[npu_detail::kKnnK];

                for (;;) {
                    const int32_t p = next_p.fetch_add(1, std::memory_order_relaxed);
                    if (p >= num_patches) break;
                    const auto& vp = patches[p];
                    const int32_t k_own = std::min(npu_detail::kPatchPts, static_cast<int32_t>(vp.owned_indices.size()));

                    int32_t* slots = patch_slot_idx.data() + static_cast<size_t>(p) * npu_detail::kPatchPts;
                    touched_marks.clear();
                    for (int32_t j = 0; j < k_own; ++j) {
                        const int32_t vi = vp.owned_indices[j];
                        slots[j] = vi;
                        in_owned_mark[vi] = 1;
                        touched_marks.push_back(vi);
                    }

                    int32_t filled = k_own;
                    if (filled < npu_detail::kPatchPts) {
                        cands.clear();
                        const int32_t gx = static_cast<int32_t>(std::floor(vp.cx * pts_grid.inv_cell));
                        const int32_t gy = static_cast<int32_t>(std::floor(vp.cy * pts_grid.inv_cell));
                        const int32_t gz = static_cast<int32_t>(std::floor(vp.cz * pts_grid.inv_cell));
                        const int32_t need_ctx = npu_detail::kPatchPts - filled;
                        for (int32_t ring = 1; ring <= 4; ++ring) {
                            cands.clear();
                            for (int32_t dx = -ring; dx <= ring; ++dx) {
                                for (int32_t dy = -ring; dy <= ring; ++dy) {
                                    for (int32_t dz = -ring; dz <= ring; ++dz) {
                                        const auto [ps, pe] = pts_grid.find(gx + dx, gy + dy, gz + dz);
                                        for (int32_t sp = ps; sp < pe; ++sp) {
                                            const int32_t vi = pts_grid.order[sp];
                                            if (in_owned_mark[vi]) continue;
                                            const float ex_ = work_xyz[vi * 3 + 0] - vp.cx;
                                            const float ey_ = work_xyz[vi * 3 + 1] - vp.cy;
                                            const float ez_ = work_xyz[vi * 3 + 2] - vp.cz;
                                            cands.push_back({ex_ * ex_ + ey_ * ey_ + ez_ * ez_, vi});
                                        }
                                    }
                                }
                            }
                            if (static_cast<int32_t>(cands.size()) >= need_ctx) break;
                        }
                        if (static_cast<int32_t>(cands.size()) < need_ctx && nv > k_own) {
                            cands.clear();
                            for (int32_t vi = 0; vi < nv; ++vi) {
                                if (in_owned_mark[vi]) continue;
                                const float ex_ = work_xyz[vi * 3 + 0] - vp.cx;
                                const float ey_ = work_xyz[vi * 3 + 1] - vp.cy;
                                const float ez_ = work_xyz[vi * 3 + 2] - vp.cz;
                                cands.push_back({ex_ * ex_ + ey_ * ey_ + ez_ * ez_, vi});
                            }
                        }
                        const int32_t take = std::min(need_ctx, static_cast<int32_t>(cands.size()));
                        if (take > 0) {
                            if (static_cast<int32_t>(cands.size()) > take) {
                                std::nth_element(
                                    cands.begin(), cands.begin() + take, cands.end(),
                                    [](const CandDist& a, const CandDist& b) { return a.d2 < b.d2; }
                                );
                            }
                            for (int32_t c = 0; c < take; ++c) {
                                slots[filled++] = cands[c].idx;
                            }
                        }
                        int32_t rep = 0;
                        while (filled < npu_detail::kPatchPts) {
                            slots[filled++] = slots[rep % std::max(1, k_own)];
                            ++rep;
                        }
                    }

                    for (int32_t vi : touched_marks) in_owned_mark[vi] = 0;

                    double mx = 0.0, my = 0.0, mz = 0.0;
                    for (int32_t j = 0; j < npu_detail::kPatchPts; ++j) {
                        const int32_t vi = slots[j];
                        const float x = work_xyz[vi * 3 + 0];
                        const float y = work_xyz[vi * 3 + 1];
                        const float z = work_xyz[vi * 3 + 2];
                        local_xyz[j * 3 + 0] = x;
                        local_xyz[j * 3 + 1] = y;
                        local_xyz[j * 3 + 2] = z;
                        mx += x; my += y; mz += z;
                    }
                    const float c_x = static_cast<float>(mx / npu_detail::kPatchPts);
                    const float c_y = static_cast<float>(my / npu_detail::kPatchPts);
                    const float c_z = static_cast<float>(mz / npu_detail::kPatchPts);

                    float max_d2 = 0.0f;
                    for (int32_t j = 0; j < npu_detail::kPatchPts; ++j) {
                        const float dx = local_xyz[j * 3 + 0] - c_x;
                        const float dy = local_xyz[j * 3 + 1] - c_y;
                        const float dz = local_xyz[j * 3 + 2] - c_z;
                        norm_xyz[j * 3 + 0] = dx;
                        norm_xyz[j * 3 + 1] = dy;
                        norm_xyz[j * 3 + 2] = dz;
                        max_d2 = std::max(max_d2, dx * dx + dy * dy + dz * dz);
                    }
                    const float rad = std::max(1e-4f, std::sqrt(max_d2));
                    const float inv_rad = 1.0f / rad;
                    patch_centroid[p * 3 + 0] = c_x;
                    patch_centroid[p * 3 + 1] = c_y;
                    patch_centroid[p * 3 + 2] = c_z;
                    patch_radius[p] = rad;
                    for (int32_t j = 0; j < npu_detail::kPatchPts; ++j) {
                        norm_xyz[j * 3 + 0] *= inv_rad;
                        norm_xyz[j * 3 + 1] *= inv_rad;
                        norm_xyz[j * 3 + 2] *= inv_rad;
                    }

                    const int32_t batch_id = p / npu_detail::kNpuBatch;
                    const int32_t b_slot = p % npu_detail::kNpuBatch;
                    float* dst_in0_b = all_in0.data() + static_cast<size_t>(batch_id * npu_detail::kNpuBatch + b_slot) * kIn0PerPatch;
                    float* dst_in1_b = all_in1.data() + static_cast<size_t>(batch_id * npu_detail::kNpuBatch + b_slot) * kIn1PerPatch;

                    if (in1_fmt == RKNN_TENSOR_NHWC) {
                        std::memcpy(dst_in1_b, norm_xyz, kIn1PerPatch * sizeof(float));
                    } else {
                        for (int32_t j = 0; j < npu_detail::kPatchPts; ++j) {
                            dst_in1_b[0 * npu_detail::kPatchPts + j] = norm_xyz[j * 3 + 0];
                            dst_in1_b[1 * npu_detail::kPatchPts + j] = norm_xyz[j * 3 + 1];
                            dst_in1_b[2 * npu_detail::kPatchPts + j] = norm_xyz[j * 3 + 2];
                        }
                    }

                    // Internal 256-point kNN (K=16) + pack edge_in [p_i, p_j - p_i]
                    for (int32_t j = 0; j < npu_detail::kPatchPts; ++j) {
                        const float px = norm_xyz[j * 3 + 0];
                        const float py = norm_xyz[j * 3 + 1];
                        const float pz = norm_xyz[j * 3 + 2];
                        for (int32_t m = 0; m < npu_detail::kPatchPts; ++m) {
                            const float dx = norm_xyz[m * 3 + 0] - px;
                            const float dy = norm_xyz[m * 3 + 1] - py;
                            const float dz = norm_xyz[m * 3 + 2] - pz;
                            d2_row[m] = dx * dx + dy * dy + dz * dz;
                        }
                        for (int32_t k = 0; k < npu_detail::kKnnK; ++k) {
                            nbr_d2[k] = std::numeric_limits<float>::max();
                            nbr_idx[k] = j;
                        }
                        for (int32_t m = 0; m < npu_detail::kPatchPts; ++m) {
                            const float d2 = d2_row[m];
                            if (d2 >= nbr_d2[npu_detail::kKnnK - 1]) continue;
                            int32_t pos = npu_detail::kKnnK - 1;
                            while (pos > 0 && d2 < nbr_d2[pos - 1]) {
                                nbr_d2[pos] = nbr_d2[pos - 1];
                                nbr_idx[pos] = nbr_idx[pos - 1];
                                --pos;
                            }
                            nbr_d2[pos] = d2;
                            nbr_idx[pos] = m;
                        }
                        for (int32_t k = 0; k < npu_detail::kKnnK; ++k) {
                            const int32_t m = nbr_idx[k];
                            const float f0 = px;
                            const float f1 = py;
                            const float f2 = pz;
                            const float f3 = norm_xyz[m * 3 + 0] - px;
                            const float f4 = norm_xyz[m * 3 + 1] - py;
                            const float f5 = norm_xyz[m * 3 + 2] - pz;
                            if (in0_fmt == RKNN_TENSOR_NHWC) {
                                float* e = dst_in0_b + (static_cast<size_t>(j) * npu_detail::kKnnK + k) * 6;
                                e[0] = f0; e[1] = f1; e[2] = f2;
                                e[3] = f3; e[4] = f4; e[5] = f5;
                            } else {
                                const size_t hw = static_cast<size_t>(npu_detail::kPatchPts) * npu_detail::kKnnK;
                                const size_t off = static_cast<size_t>(j) * npu_detail::kKnnK + k;
                                dst_in0_b[0 * hw + off] = f0;
                                dst_in0_b[1 * hw + off] = f1;
                                dst_in0_b[2 * hw + off] = f2;
                                dst_in0_b[3 * hw + off] = f3;
                                dst_in0_b[4 * hw + off] = f4;
                                dst_in0_b[5 * hw + off] = f5;
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    for (int32_t p = num_patches; p < total_padded_patches; ++p) {
        std::memcpy(
            all_in0.data() + static_cast<size_t>(p) * kIn0PerPatch,
            all_in0.data(),
            kIn0PerPatch * sizeof(float)
        );
        std::memcpy(
            all_in1.data() + static_cast<size_t>(p) * kIn1PerPatch,
            all_in1.data(),
            kIn1PerPatch * sizeof(float)
        );
    }

    const int64_t raw_total = static_cast<int64_t>(nv) * npu_detail::kUpRatio;
    int32_t keep_mod = 1;
    if (max_out_points > 0 && raw_total > static_cast<int64_t>(max_out_points)) {
        keep_mod = static_cast<int32_t>((raw_total + max_out_points - 1) / max_out_points);
    }
    const size_t est_cap = (keep_mod == 1) ? static_cast<size_t>(raw_total) : static_cast<size_t>((raw_total + keep_mod - 1) / keep_mod + 16);
    std::vector<float> out_xyz_vec;
    std::vector<float> out_int_vec;
    out_xyz_vec.reserve(est_cap * 3);
    out_int_vec.reserve(est_cap);

    int64_t global_child_idx = 0;
    constexpr int32_t kOutPtsPerPatch = npu_detail::kPatchPts * npu_detail::kUpRatio;
    for (int32_t b = 0; b < num_batches; ++b) {
        rknn_input inputs[2]{};
        inputs[0].index = 0;
        inputs[0].buf = all_in0.data() + static_cast<size_t>(b * npu_detail::kNpuBatch) * kIn0PerPatch;
        inputs[0].size = static_cast<uint32_t>(static_cast<size_t>(npu_detail::kNpuBatch) * kIn0PerPatch * sizeof(float));
        inputs[0].pass_through = 0;
        inputs[0].type = RKNN_TENSOR_FLOAT32;
        inputs[0].fmt = in0_fmt;

        inputs[1].index = 1;
        inputs[1].buf = all_in1.data() + static_cast<size_t>(b * npu_detail::kNpuBatch) * kIn1PerPatch;
        inputs[1].size = static_cast<uint32_t>(static_cast<size_t>(npu_detail::kNpuBatch) * kIn1PerPatch * sizeof(float));
        inputs[1].pass_through = 0;
        inputs[1].type = RKNN_TENSOR_FLOAT32;
        inputs[1].fmt = in1_fmt;

        if (cache.api.p_inputs_set(cache.ctx, 2, inputs) != 0) {
            return -3;
        }
        if (cache.api.p_run(cache.ctx, nullptr) != 0) {
            return -4;
        }
        rknn_output outputs[1]{};
        outputs[0].want_float = 1;
        outputs[0].is_prealloc = 0;
        outputs[0].index = 0;
        if (cache.api.p_outputs_get(cache.ctx, 1, outputs, nullptr) != 0 || !outputs[0].buf) {
            return -5;
        }
        const float* out_f = static_cast<const float*>(outputs[0].buf);
        const int32_t p_lo = b * npu_detail::kNpuBatch;
        const int32_t p_hi = std::min(num_patches, p_lo + npu_detail::kNpuBatch);

        for (int32_t p = p_lo; p < p_hi; ++p) {
            const int32_t slot = p - p_lo;
            const auto& vp = patches[p];
            const int32_t k_own = static_cast<int32_t>(vp.owned_indices.size());
            const float rad = patch_radius[p];
            for (int32_t j = 0; j < k_own; ++j) {
                const int32_t oi = vp.owned_indices[j];
                const float bx = work_xyz[oi * 3 + 0];
                const float by = work_xyz[oi * 3 + 1];
                const float bz = work_xyz[oi * 3 + 2];
                const float iv = work_inten[oi];
                for (int32_t c = 0; c < npu_detail::kUpRatio; ++c) {
                    const int64_t gidx = global_child_idx++;
                    if (keep_mod > 1 && (gidx % keep_mod) != 0) continue;
                    const int32_t child_slot = j * npu_detail::kUpRatio + c;
                    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
                    if (out0_fmt == RKNN_TENSOR_NHWC) {
                        const size_t base = (static_cast<size_t>(slot) * kOutPtsPerPatch + child_slot) * 3;
                        dx = out_f[base + 0];
                        dy = out_f[base + 1];
                        dz = out_f[base + 2];
                    } else {
                        const size_t plane = static_cast<size_t>(kOutPtsPerPatch);
                        const size_t b_off = static_cast<size_t>(slot) * 3 * plane;
                        dx = out_f[b_off + 0 * plane + child_slot];
                        dy = out_f[b_off + 1 * plane + child_slot];
                        dz = out_f[b_off + 2 * plane + child_slot];
                    }
                    const float max_d = 0.35f;
                    dx = std::max(-max_d, std::min(max_d, dx));
                    dy = std::max(-max_d, std::min(max_d, dy));
                    dz = std::max(-max_d, std::min(max_d, dz));
                    out_xyz_vec.push_back(bx + dx * rad);
                    out_xyz_vec.push_back(by + dy * rad);
                    out_xyz_vec.push_back(bz + dz * rad);
                    out_int_vec.push_back(iv);
                }
            }
        }
        cache.api.p_outputs_release(cache.ctx, 1, outputs);
    }

    const int32_t out_n = static_cast<int32_t>(out_int_vec.size());
    if (out_n <= 0) return -6;

    out_res->xyz = static_cast<float*>(std::malloc(static_cast<size_t>(out_n) * 3 * sizeof(float)));
    out_res->intensity = static_cast<float*>(std::malloc(static_cast<size_t>(out_n) * sizeof(float)));
    if (!out_res->xyz || !out_res->intensity) {
        std::free(out_res->xyz);
        std::free(out_res->intensity);
        out_res->xyz = nullptr;
        out_res->intensity = nullptr;
        return -7;
    }
    std::memcpy(out_res->xyz, out_xyz_vec.data(), static_cast<size_t>(out_n) * 3 * sizeof(float));
    std::memcpy(out_res->intensity, out_int_vec.data(), static_cast<size_t>(out_n) * sizeof(float));
    out_res->count = out_n;

    if (compute_normals != 0 && normal_radius_m > 0.0f) {
        out_res->normals = static_cast<float*>(std::malloc(static_cast<size_t>(out_n) * 3 * sizeof(float)));
        if (!out_res->normals) {
            stereo_pc_free_points(out_res);
            return -7;
        }
        SpatialGrid out_grid;
        out_grid.build(out_res->xyz, out_n, normal_radius_m);
        std::vector<float> planarity;
        compute_pca_normals_pass(out_res->xyz, out_n, out_grid, normal_radius_m, nw, out_res->normals, planarity);
        orient_normals_bfs(out_res->xyz, out_n, out_grid, normal_radius_m, planarity, out_res->normals);
    } else {
        out_res->normals = nullptr;
    }
    return 0;
#else
    (void)xyz; (void)intensity; (void)n; (void)model_path;
    (void)normal_radius_m; (void)max_out_points; (void)compute_normals;
    (void)num_threads; (void)out_res;
    return -1;
#endif
}

}  // extern "C"
