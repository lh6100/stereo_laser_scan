#include "geometry.hpp"
extern "C" {
int32_t stereo_pc_filter_ror(
    const float* xyz,
    int32_t n,
    float radius_m,
    int32_t min_neighbors,
    int32_t num_threads,
    uint8_t* keep_mask
) {
    if (!xyz || !keep_mask || n <= 0 || radius_m <= 0.0f) {
        return -1;
    }
    if (min_neighbors <= 0) {
        std::memset(keep_mask, 1, static_cast<size_t>(n));
        return 0;
    }
    SpatialGrid grid;
    grid.build(xyz, n, radius_m);
    const float r2 = radius_m * radius_m;
    const int32_t nw = std::max(1, std::min(n, num_threads > 0 ? num_threads : 8));
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&]() {
            for (;;) {
                const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                const float x = xyz[i * 3 + 0];
                const float y = xyz[i * 3 + 1];
                const float z = xyz[i * 3 + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    keep_mask[i] = 0;
                    continue;
                }
                const int32_t cx = static_cast<int32_t>(std::floor(x * grid.inv_cell));
                const int32_t cy = static_cast<int32_t>(std::floor(y * grid.inv_cell));
                const int32_t cz = static_cast<int32_t>(std::floor(z * grid.inv_cell));
                int32_t cnt = 0;
                for (int32_t dx = -1; dx <= 1 && cnt < min_neighbors; ++dx) {
                    for (int32_t dy = -1; dy <= 1 && cnt < min_neighbors; ++dy) {
                        for (int32_t dz = -1; dz <= 1 && cnt < min_neighbors; ++dz) {
                            const auto [s, e] = grid.find(cx + dx, cy + dy, cz + dz);
                            for (int32_t p = s; p < e; ++p) {
                                const int32_t j = grid.order[p];
                                if (j == i) continue;
                                const float ex = xyz[j * 3 + 0] - x;
                                const float ey = xyz[j * 3 + 1] - y;
                                const float ez = xyz[j * 3 + 2] - z;
                                if (ex * ex + ey * ey + ez * ez <= r2) {
                                    ++cnt;
                                    if (cnt >= min_neighbors) break;
                                }
                            }
                        }
                    }
                }
                keep_mask[i] = (cnt >= min_neighbors) ? 1 : 0;
            }
        });
    }
    for (auto& th : pool) th.join();
    return 0;
}

int32_t stereo_pc_filter_sor(
    const float* xyz,
    int32_t n,
    int32_t k_neighbors,
    float std_ratio,
    int32_t num_threads,
    uint8_t* keep_mask
) {
    if (!xyz || !keep_mask || n <= 0 || k_neighbors <= 0) {
        return -1;
    }
    const int32_t k = std::min(k_neighbors, std::max(1, n - 1));
    float minx = xyz[0], maxx = xyz[0];
    float miny = xyz[1], maxy = xyz[1];
    float minz = xyz[2], maxz = xyz[2];
    for (int32_t i = 1; i < n; ++i) {
        const float x = xyz[i * 3 + 0], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        minx = std::min(minx, x); maxx = std::max(maxx, x);
        miny = std::min(miny, y); maxy = std::max(maxy, y);
        minz = std::min(minz, z); maxz = std::max(maxz, z);
    }
    const double vol = std::max(1e-6, static_cast<double>(maxx - minx) * static_cast<double>(maxy - miny) * static_cast<double>(maxz - minz));
    const float cell = static_cast<float>(std::max(0.005, std::cbrt(vol * static_cast<double>(k) / static_cast<double>(std::max(1, n))) * 1.6));

    SpatialGrid grid;
    grid.build(xyz, n, cell);
    std::vector<float> mean_dists(static_cast<size_t>(n), -1.0f);

    const int32_t nw = std::max(1, std::min(n, num_threads > 0 ? num_threads : 8));
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&]() {
            std::vector<float> knn;
            knn.reserve(static_cast<size_t>(k));
            for (;;) {
                const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                const float x = xyz[i * 3 + 0];
                const float y = xyz[i * 3 + 1];
                const float z = xyz[i * 3 + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

                const int32_t cx = static_cast<int32_t>(std::floor(x * grid.inv_cell));
                const int32_t cy = static_cast<int32_t>(std::floor(y * grid.inv_cell));
                const int32_t cz = static_cast<int32_t>(std::floor(z * grid.inv_cell));
                knn.clear();
                float worst_d2 = std::numeric_limits<float>::infinity();

                for (int32_t shell = 0; shell <= 4; ++shell) {
                    if (shell >= 2 && static_cast<int32_t>(knn.size()) == k) {
                        const float min_shell_d = static_cast<float>(shell - 1) * cell;
                        if (worst_d2 <= min_shell_d * min_shell_d) {
                            break;
                        }
                    }
                    for (int32_t dx = -shell; dx <= shell; ++dx) {
                        for (int32_t dy = -shell; dy <= shell; ++dy) {
                            for (int32_t dz = -shell; dz <= shell; ++dz) {
                                if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != shell) {
                                    continue;
                                }
                                const auto [s, e] = grid.find(cx + dx, cy + dy, cz + dz);
                                for (int32_t p = s; p < e; ++p) {
                                    const int32_t j = grid.order[p];
                                    if (j == i) continue;
                                    const float ex = xyz[j * 3 + 0] - x;
                                    const float ey = xyz[j * 3 + 1] - y;
                                    const float ez = xyz[j * 3 + 2] - z;
                                    const float d2 = ex * ex + ey * ey + ez * ez;
                                    if (static_cast<int32_t>(knn.size()) < k) {
                                        knn.push_back(d2);
                                        if (static_cast<int32_t>(knn.size()) == k) {
                                            std::make_heap(knn.begin(), knn.end());
                                            worst_d2 = knn.front();
                                        }
                                    } else if (d2 < worst_d2) {
                                        std::pop_heap(knn.begin(), knn.end());
                                        knn.back() = d2;
                                        std::push_heap(knn.begin(), knn.end());
                                        worst_d2 = knn.front();
                                    }
                                }
                            }
                        }
                    }
                }
                if (!knn.empty()) {
                    double acc = 0.0;
                    for (float d2 : knn) acc += std::sqrt(static_cast<double>(d2));
                    mean_dists[i] = static_cast<float>(acc / static_cast<double>(knn.size()));
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    double sum = 0.0;
    int32_t valid_cnt = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (mean_dists[i] >= 0.0f) {
            sum += static_cast<double>(mean_dists[i]);
            ++valid_cnt;
        }
    }
    if (valid_cnt == 0) {
        std::memset(keep_mask, 0, static_cast<size_t>(n));
        return 0;
    }
    const double mean = sum / static_cast<double>(valid_cnt);
    double var_acc = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (mean_dists[i] >= 0.0f) {
            const double diff = static_cast<double>(mean_dists[i]) - mean;
            var_acc += diff * diff;
        }
    }
    const double std_v = std::sqrt(var_acc / static_cast<double>(valid_cnt));
    const double thresh = mean + static_cast<double>(std_ratio) * std_v;
    for (int32_t i = 0; i < n; ++i) {
        keep_mask[i] = (mean_dists[i] >= 0.0f && static_cast<double>(mean_dists[i]) <= thresh) ? 1 : 0;
    }
    return 0;
}

int32_t stereo_pc_smooth_bilateral(
    const float* xyz,
    int32_t n,
    float radius_m,
    float sigma_spatial_m,
    float sigma_z_m,
    int32_t num_threads,
    float* out_xyz
) {
    if (!xyz || !out_xyz || n <= 0 || radius_m <= 0.0f) {
        return -1;
    }
    SpatialGrid grid;
    grid.build(xyz, n, radius_m);
    const float r2 = radius_m * radius_m;
    const float inv_2ss2 = 0.5f / std::max(1e-10f, sigma_spatial_m * sigma_spatial_m);
    const float inv_2sz2 = 0.5f / std::max(1e-10f, sigma_z_m * sigma_z_m);
    const int32_t nw = std::max(1, std::min(n, num_threads > 0 ? num_threads : 8));
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&]() {
            for (;;) {
                const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                const float x = xyz[i * 3 + 0];
                const float y = xyz[i * 3 + 1];
                const float z = xyz[i * 3 + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    out_xyz[i * 3 + 0] = x;
                    out_xyz[i * 3 + 1] = y;
                    out_xyz[i * 3 + 2] = z;
                    continue;
                }
                const int32_t cx = static_cast<int32_t>(std::floor(x * grid.inv_cell));
                const int32_t cy = static_cast<int32_t>(std::floor(y * grid.inv_cell));
                const int32_t cz = static_cast<int32_t>(std::floor(z * grid.inv_cell));
                double wx = 0.0, wy = 0.0, wz = 0.0, wsum = 0.0;
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            const auto [s, e] = grid.find(cx + dx, cy + dy, cz + dz);
                            for (int32_t p = s; p < e; ++p) {
                                const int32_t j = grid.order[p];
                                const float px = xyz[j * 3 + 0];
                                const float py = xyz[j * 3 + 1];
                                const float pz = xyz[j * 3 + 2];
                                const float ex = px - x;
                                const float ey = py - y;
                                const float ez = pz - z;
                                const float d2 = ex * ex + ey * ey + ez * ez;
                                if (d2 > r2) continue;
                                const double w = std::exp(-static_cast<double>(d2 * inv_2ss2 + ez * ez * inv_2sz2));
                                wx += w * px;
                                wy += w * py;
                                wz += w * pz;
                                wsum += w;
                            }
                        }
                    }
                }
                if (wsum > 1e-9) {
                    out_xyz[i * 3 + 0] = static_cast<float>(wx / wsum);
                    out_xyz[i * 3 + 1] = static_cast<float>(wy / wsum);
                    out_xyz[i * 3 + 2] = static_cast<float>(wz / wsum);
                } else {
                    out_xyz[i * 3 + 0] = x;
                    out_xyz[i * 3 + 1] = y;
                    out_xyz[i * 3 + 2] = z;
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    return 0;
}

}  // extern "C"
