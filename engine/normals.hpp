#pragma once
#include "geometry.hpp"
namespace {

inline void jacobi_smallest_eigvec3(const double sym[6], float out_n[3]) {
    // sym = [a00, a01, a02, a11, a12, a22]
    double A[3][3] = {
        {sym[0], sym[1], sym[2]},
        {sym[1], sym[3], sym[4]},
        {sym[2], sym[4], sym[5]},
    };
    double V[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    for (int sweep = 0; sweep < 15; ++sweep) {
        int p = 0, q = 1;
        double mx = std::fabs(A[0][1]);
        if (std::fabs(A[0][2]) > mx) { p = 0; q = 2; mx = std::fabs(A[0][2]); }
        if (std::fabs(A[1][2]) > mx) { p = 1; q = 2; mx = std::fabs(A[1][2]); }
        if (mx < 1e-15) break;
        const double app = A[p][p];
        const double aqq = A[q][q];
        const double apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const int r = 3 - p - q;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
        const double arp = A[r][p];
        const double arq = A[r][q];
        A[r][p] = A[p][r] = c * arp - s * arq;
        A[r][q] = A[q][r] = s * arp + c * arq;
        for (int i = 0; i < 3; ++i) {
            const double vip = V[i][p];
            const double viq = V[i][q];
            V[i][p] = c * vip - s * viq;
            V[i][q] = s * vip + c * viq;
        }
    }
    int best = 0;
    if (A[1][1] < A[best][best]) best = 1;
    if (A[2][2] < A[best][best]) best = 2;
    double nx = V[0][best], ny = V[1][best], nz = V[2][best];
    const double inv = 1.0 / std::max(1e-12, std::sqrt(nx * nx + ny * ny + nz * nz));
    out_n[0] = static_cast<float>(nx * inv);
    out_n[1] = static_cast<float>(ny * inv);
    out_n[2] = static_cast<float>(nz * inv);
}

inline void compute_pca_normals_pass(
    const float* xyz,
    int32_t n,
    const SpatialGrid& grid,
    float radius_m,
    int32_t num_threads,
    float* out_normals,
    std::vector<float>& planarity_out
) {
    const float r2 = radius_m * radius_m;
    const float inv_2h2 = 0.5f / std::max(1e-10f, (0.5f * radius_m) * (0.5f * radius_m));
    planarity_out.assign(static_cast<size_t>(n), 0.0f);
    const int32_t nw = std::max(1, std::min(n, num_threads > 0 ? num_threads : 8));
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&]() {
            std::vector<int32_t> nbs;
            nbs.reserve(64);
            for (;;) {
                const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                const float x = xyz[i * 3 + 0];
                const float y = xyz[i * 3 + 1];
                const float z = xyz[i * 3 + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    out_normals[i * 3 + 0] = 0.0f;
                    out_normals[i * 3 + 1] = 0.0f;
                    out_normals[i * 3 + 2] = -1.0f;
                    continue;
                }
                const int32_t cx = static_cast<int32_t>(std::floor(x * grid.inv_cell));
                const int32_t cy = static_cast<int32_t>(std::floor(y * grid.inv_cell));
                const int32_t cz = static_cast<int32_t>(std::floor(z * grid.inv_cell));
                nbs.clear();
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            const auto [s, e] = grid.find(cx + dx, cy + dy, cz + dz);
                            for (int32_t p = s; p < e; ++p) {
                                const int32_t j = grid.order[p];
                                const float ex = xyz[j * 3 + 0] - x;
                                const float ey = xyz[j * 3 + 1] - y;
                                const float ez = xyz[j * 3 + 2] - z;
                                if (ex * ex + ey * ey + ez * ez <= r2) {
                                    nbs.push_back(j);
                                }
                            }
                        }
                    }
                }
                if (nbs.size() < 4) {
                    // Fallback: expand by 1 shell for sparse edges
                    nbs.clear();
                    const float r2_big = r2 * 4.0f;
                    for (int32_t dx = -2; dx <= 2; ++dx) {
                        for (int32_t dy = -2; dy <= 2; ++dy) {
                            for (int32_t dz = -2; dz <= 2; ++dz) {
                                const auto [s, e] = grid.find(cx + dx, cy + dy, cz + dz);
                                for (int32_t p = s; p < e; ++p) {
                                    const int32_t j = grid.order[p];
                                    const float ex = xyz[j * 3 + 0] - x;
                                    const float ey = xyz[j * 3 + 1] - y;
                                    const float ez = xyz[j * 3 + 2] - z;
                                    if (ex * ex + ey * ey + ez * ez <= r2_big) {
                                        nbs.push_back(j);
                                    }
                                }
                            }
                        }
                    }
                }
                if (nbs.size() < 3) {
                    const float normp = std::sqrt(x * x + y * y + z * z);
                    if (normp > 1e-4f) {
                        out_normals[i * 3 + 0] = -x / normp;
                        out_normals[i * 3 + 1] = -y / normp;
                        out_normals[i * 3 + 2] = -z / normp;
                    } else {
                        out_normals[i * 3 + 0] = 0.0f;
                        out_normals[i * 3 + 1] = 0.0f;
                        out_normals[i * 3 + 2] = -1.0f;
                    }
                    continue;
                }
                double wsum = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
                for (int32_t j : nbs) {
                    const float px = xyz[j * 3 + 0], py = xyz[j * 3 + 1], pz = xyz[j * 3 + 2];
                    const float ex = px - x, ey = py - y, ez = pz - z;
                    const double w = std::exp(-static_cast<double>((ex * ex + ey * ey + ez * ez) * inv_2h2));
                    wsum += w;
                    mx += w * px;
                    my += w * py;
                    mz += w * pz;
                }
                mx /= wsum; my /= wsum; mz /= wsum;
                double cov[6] = {0, 0, 0, 0, 0, 0};
                for (int32_t j : nbs) {
                    const float px = xyz[j * 3 + 0], py = xyz[j * 3 + 1], pz = xyz[j * 3 + 2];
                    const float ex = px - x, ey = py - y, ez = pz - z;
                    const double w = std::exp(-static_cast<double>((ex * ex + ey * ey + ez * ez) * inv_2h2));
                    const double dx = px - mx, dy = py - my, dz = pz - mz;
                    cov[0] += w * dx * dx;
                    cov[1] += w * dx * dy;
                    cov[2] += w * dx * dz;
                    cov[3] += w * dy * dy;
                    cov[4] += w * dy * dz;
                    cov[5] += w * dz * dz;
                }
                for (double& c : cov) c /= wsum;
                float nvec[3];
                jacobi_smallest_eigvec3(cov, nvec);
                out_normals[i * 3 + 0] = nvec[0];
                out_normals[i * 3 + 1] = nvec[1];
                out_normals[i * 3 + 2] = nvec[2];
                planarity_out[i] = static_cast<float>(std::min<size_t>(32, nbs.size()));
            }
        });
    }
    for (auto& th : pool) th.join();
}

inline void orient_normals_bfs(
    const float* xyz,
    int32_t n,
    const SpatialGrid& grid,
    float radius_m,
    const std::vector<float>& planarity,
    float* normals
) {
    if (n <= 0) return;
    double cx_mean = 0.0, cy_mean = 0.0, cz_mean = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        cx_mean += xyz[i * 3 + 0];
        cy_mean += xyz[i * 3 + 1];
        cz_mean += xyz[i * 3 + 2];
    }
    cx_mean /= n; cy_mean /= n; cz_mean /= n;
    // Reference viewpoint: origin (0,0,0) if scene sits clearly in front, else slightly offset
    const float cam_len = static_cast<float>(std::sqrt(cx_mean * cx_mean + cy_mean * cy_mean + cz_mean * cz_mean));
    const float r2 = (radius_m * 1.35f) * (radius_m * 1.35f);

    std::vector<uint8_t> visited(static_cast<size_t>(n), 0);
    std::vector<int32_t> order_idx(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) order_idx[i] = i;
    // Start each component at highest-planarity point closest to camera origin (or smallest Z)
    std::sort(order_idx.begin(), order_idx.end(), [&](int32_t a, int32_t b) {
        const float pa = planarity[a], pb = planarity[b];
        if (std::fabs(pa - pb) > 4.0f) return pa > pb;
        const float da = xyz[a * 3] * xyz[a * 3] + xyz[a * 3 + 1] * xyz[a * 3 + 1] + xyz[a * 3 + 2] * xyz[a * 3 + 2];
        const float db = xyz[b * 3] * xyz[b * 3] + xyz[b * 3 + 1] * xyz[b * 3 + 1] + xyz[b * 3 + 2] * xyz[b * 3 + 2];
        return da < db;
    });

    std::vector<int32_t> queue;
    queue.reserve(static_cast<size_t>(n));
    for (int32_t seed : order_idx) {
        if (visited[seed]) continue;
        visited[seed] = 1;
        // Orient seed normal toward camera origin (or -Z / +Y if perpendicular to camera ray)
        float sx = normals[seed * 3 + 0], sy = normals[seed * 3 + 1], sz = normals[seed * 3 + 2];
        const float px = xyz[seed * 3 + 0], py = xyz[seed * 3 + 1], pz = xyz[seed * 3 + 2];
        float to_cam_x = -px, to_cam_y = -py, to_cam_z = -pz;
        const float to_len = std::sqrt(to_cam_x * to_cam_x + to_cam_y * to_cam_y + to_cam_z * to_cam_z);
        float dcam = (to_len > 1e-4f) ? ((sx * to_cam_x + sy * to_cam_y + sz * to_cam_z) / to_len) : -sz;
        if (std::fabs(dcam) < 0.08f && cam_len > 1e-4f) {
            // Grazing/rotated plane (e.g. align_y_up): prefer +Y then -Z
            dcam = (std::fabs(sy) > std::fabs(sz)) ? sy : -sz;
        }
        if (dcam < 0.0f) {
            normals[seed * 3 + 0] = -sx;
            normals[seed * 3 + 1] = -sy;
            normals[seed * 3 + 2] = -sz;
        }

        queue.clear();
        queue.push_back(seed);
        size_t head = 0;
        while (head < queue.size()) {
            const int32_t u = queue[head++];
            const float ux = xyz[u * 3 + 0], uy = xyz[u * 3 + 1], uz = xyz[u * 3 + 2];
            const float unx = normals[u * 3 + 0], uny = normals[u * 3 + 1], unz = normals[u * 3 + 2];
            const int32_t cx = static_cast<int32_t>(std::floor(ux * grid.inv_cell));
            const int32_t cy = static_cast<int32_t>(std::floor(uy * grid.inv_cell));
            const int32_t cz = static_cast<int32_t>(std::floor(uz * grid.inv_cell));
            for (int32_t dx = -1; dx <= 1; ++dx) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dz = -1; dz <= 1; ++dz) {
                        const auto [s, e] = grid.find(cx + dx, cy + dy, cz + dz);
                        for (int32_t p = s; p < e; ++p) {
                            const int32_t v = grid.order[p];
                            if (visited[v]) continue;
                            const float ex = xyz[v * 3 + 0] - ux;
                            const float ey = xyz[v * 3 + 1] - uy;
                            const float ez = xyz[v * 3 + 2] - uz;
                            if (ex * ex + ey * ey + ez * ez > r2) continue;
                            visited[v] = 1;
                            const float dt = unx * normals[v * 3 + 0] + uny * normals[v * 3 + 1] + unz * normals[v * 3 + 2];
                            if (dt < 0.0f) {
                                normals[v * 3 + 0] = -normals[v * 3 + 0];
                                normals[v * 3 + 1] = -normals[v * 3 + 1];
                                normals[v * 3 + 2] = -normals[v * 3 + 2];
                            }
                            queue.push_back(v);
                        }
                    }
                }
            }
        }
    }
}

}
