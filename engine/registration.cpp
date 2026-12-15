#include "normals.hpp"
namespace reg_detail {

inline void set_identity4x4(float T[16]) {
    std::memset(T, 0, 16 * sizeof(float));
    T[0] = T[5] = T[10] = T[15] = 1.0f;
}

inline void mul4x4(const float A[16], const float B[16], float out[16]) {
    float tmp[16]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) {
                s += static_cast<double>(A[r * 4 + k]) * static_cast<double>(B[k * 4 + c]);
            }
            tmp[r * 4 + c] = static_cast<float>(s);
        }
    }
    std::memcpy(out, tmp, sizeof(tmp));
}

inline void transform_pt(const float T[16], float x, float y, float z, float& ox, float& oy, float& oz) {
    ox = T[0] * x + T[1] * y + T[2] * z + T[3];
    oy = T[4] * x + T[5] * y + T[6] * z + T[7];
    oz = T[8] * x + T[9] * y + T[10] * z + T[11];
}

inline void transform_vec(const float T[16], float nx, float ny, float nz, float& onx, float& ony, float& onz) {
    onx = T[0] * nx + T[1] * ny + T[2] * nz;
    ony = T[4] * nx + T[5] * ny + T[6] * nz;
    onz = T[8] * nx + T[9] * ny + T[10] * nz;
}

inline void jacobi_largest_eigvec4(const double N_in[4][4], double q[4]) {
    double A[4][4];
    double V[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            A[i][j] = N_in[i][j];
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sweep = 0; sweep < 25; ++sweep) {
        int p = 0, q_idx = 1;
        double mx = std::fabs(A[0][1]);
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                const double av = std::fabs(A[i][j]);
                if (av > mx) {
                    mx = av;
                    p = i;
                    q_idx = j;
                }
            }
        }
        if (mx < 1e-15) break;
        const double app = A[p][p];
        const double aqq = A[q_idx][q_idx];
        const double apq = A[p][q_idx];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        A[p][p] = app - t * apq;
        A[q_idx][q_idx] = aqq + t * apq;
        A[p][q_idx] = A[q_idx][p] = 0.0;
        for (int r = 0; r < 4; ++r) {
            if (r == p || r == q_idx) continue;
            const double arp = A[r][p];
            const double arq = A[r][q_idx];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q_idx] = A[q_idx][r] = s * arp + c * arq;
        }
        for (int i = 0; i < 4; ++i) {
            const double vip = V[i][p];
            const double viq = V[i][q_idx];
            V[i][p] = c * vip - s * viq;
            V[i][q_idx] = s * vip + c * viq;
        }
    }
    int best = 0;
    for (int k = 1; k < 4; ++k) {
        if (A[k][k] > A[best][best]) best = k;
    }
    double norm2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        q[i] = V[i][best];
        norm2 += q[i] * q[i];
    }
    const double inv = 1.0 / std::max(1e-12, std::sqrt(norm2));
    for (int i = 0; i < 4; ++i) q[i] *= inv;
}

inline bool fit_rigid_horn(const float* src_xyz, const float* dst_xyz, int32_t m, float out_T[16]) {
    if (m < 3) return false;
    double msx = 0.0, msy = 0.0, msz = 0.0;
    double mdx = 0.0, mdy = 0.0, mdz = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        msx += src_xyz[i * 3 + 0];
        msy += src_xyz[i * 3 + 1];
        msz += src_xyz[i * 3 + 2];
        mdx += dst_xyz[i * 3 + 0];
        mdy += dst_xyz[i * 3 + 1];
        mdz += dst_xyz[i * 3 + 2];
    }
    const double inv_m = 1.0 / static_cast<double>(m);
    msx *= inv_m; msy *= inv_m; msz *= inv_m;
    mdx *= inv_m; mdy *= inv_m; mdz *= inv_m;

    // C[a][b] = sum_k (dst_k[a] - md[a]) * (src_k[b] - ms[b])
    double C[3][3]{};
    for (int32_t i = 0; i < m; ++i) {
        const double sx = src_xyz[i * 3 + 0] - msx;
        const double sy = src_xyz[i * 3 + 1] - msy;
        const double sz = src_xyz[i * 3 + 2] - msz;
        const double dx = dst_xyz[i * 3 + 0] - mdx;
        const double dy = dst_xyz[i * 3 + 1] - mdy;
        const double dz = dst_xyz[i * 3 + 2] - mdz;
        C[0][0] += dx * sx; C[0][1] += dx * sy; C[0][2] += dx * sz;
        C[1][0] += dy * sx; C[1][1] += dy * sy; C[1][2] += dy * sz;
        C[2][0] += dz * sx; C[2][1] += dz * sy; C[2][2] += dz * sz;
    }

    const double N[4][4] = {
        { C[0][0] + C[1][1] + C[2][2], C[2][1] - C[1][2],            C[0][2] - C[2][0],            C[1][0] - C[0][1] },
        { C[2][1] - C[1][2],           C[0][0] - C[1][1] - C[2][2],  C[0][1] + C[1][0],            C[0][2] + C[2][0] },
        { C[0][2] - C[2][0],           C[0][1] + C[1][0],           -C[0][0] + C[1][1] - C[2][2],  C[1][2] + C[2][1] },
        { C[1][0] - C[0][1],           C[0][2] + C[2][0],            C[1][2] + C[2][1],           -C[0][0] - C[1][1] + C[2][2] },
    };

    double q[4]{};
    jacobi_largest_eigvec4(N, q);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double R[3][3] = {
        { 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y) },
        { 2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x) },
        { 2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y) },
    };

    for (int r = 0; r < 3; ++r) {
        out_T[r * 4 + 0] = static_cast<float>(R[r][0]);
        out_T[r * 4 + 1] = static_cast<float>(R[r][1]);
        out_T[r * 4 + 2] = static_cast<float>(R[r][2]);
    }
    out_T[3]  = static_cast<float>(mdx - (R[0][0] * msx + R[0][1] * msy + R[0][2] * msz));
    out_T[7]  = static_cast<float>(mdy - (R[1][0] * msx + R[1][1] * msy + R[1][2] * msz));
    out_T[11] = static_cast<float>(mdz - (R[2][0] * msx + R[2][1] * msy + R[2][2] * msz));
    out_T[12] = out_T[13] = out_T[14] = 0.0f;
    out_T[15] = 1.0f;
    return std::isfinite(out_T[3]) && std::isfinite(out_T[7]) && std::isfinite(out_T[11]);
}

inline void build_rodrigues_delta(double rx, double ry, double rz, double tx, double ty, double tz, float dT[16]) {
    const double th = std::sqrt(rx * rx + ry * ry + rz * rz);
    set_identity4x4(dT);
    if (th > 1e-12) {
        const double kx = rx / th, ky = ry / th, kz = rz / th;
        const double s = std::sin(th);
        const double c = std::cos(th);
        const double v = 1.0 - c;
        dT[0]  = static_cast<float>(c + kx * kx * v);
        dT[1]  = static_cast<float>(kx * ky * v - kz * s);
        dT[2]  = static_cast<float>(kx * kz * v + ky * s);
        dT[4]  = static_cast<float>(ky * kx * v + kz * s);
        dT[5]  = static_cast<float>(c + ky * ky * v);
        dT[6]  = static_cast<float>(ky * kz * v - kx * s);
        dT[8]  = static_cast<float>(kz * kx * v - ky * s);
        dT[9]  = static_cast<float>(kz * ky * v + kx * s);
        dT[10] = static_cast<float>(c + kz * kz * v);
    }
    dT[3]  = static_cast<float>(tx);
    dT[7]  = static_cast<float>(ty);
    dT[11] = static_cast<float>(tz);
}

inline bool solve_linear_6x6(double A[6][6], double b[6], double x[6]) {
    double M[6][7];
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) M[r][c] = A[r][c];
        M[r][6] = b[r];
    }
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double mx = std::fabs(M[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            if (std::fabs(M[r][col]) > mx) {
                mx = std::fabs(M[r][col]);
                piv = r;
            }
        }
        if (mx < 1e-14) return false;
        if (piv != col) {
            for (int c = col; c < 7; ++c) std::swap(M[piv][c], M[col][c]);
        }
        const double inv_p = 1.0 / M[col][col];
        for (int c = col; c < 7; ++c) M[col][c] *= inv_p;
        for (int r = 0; r < 6; ++r) {
            if (r == col) continue;
            const double f = M[r][col];
            if (std::fabs(f) < 1e-18) continue;
            for (int c = col; c < 7; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int r = 0; r < 6; ++r) {
        x[r] = M[r][6];
        if (!std::isfinite(x[r])) return false;
    }
    return true;
}

inline void voxel_downsample(
    const float* xyz,
    const float* intensity,
    int32_t n,
    float voxel_m,
    int32_t max_points,
    std::vector<float>& out_xyz,
    std::vector<float>& out_int
) {
    out_xyz.clear();
    out_int.clear();
    if (!xyz || n <= 0) return;

    float bmin[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    std::vector<int32_t> valid;
    valid.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        const float x = xyz[i * 3 + 0];
        const float y = xyz[i * 3 + 1];
        const float z = xyz[i * 3 + 2];
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            valid.push_back(i);
            bmin[0] = std::min(bmin[0], x);
            bmin[1] = std::min(bmin[1], y);
            bmin[2] = std::min(bmin[2], z);
        }
    }
    const int32_t nv = static_cast<int32_t>(valid.size());
    if (nv == 0) return;

    if (voxel_m <= 0.0f) {
        const int32_t stride = (max_points > 0 && nv > max_points) ? ((nv + max_points - 1) / max_points) : 1;
        out_xyz.reserve(static_cast<size_t>(nv / stride + 1) * 3);
        out_int.reserve(static_cast<size_t>(nv / stride + 1));
        for (int32_t k = 0; k < nv; k += stride) {
            const int32_t i = valid[k];
            out_xyz.push_back(xyz[i * 3 + 0]);
            out_xyz.push_back(xyz[i * 3 + 1]);
            out_xyz.push_back(xyz[i * 3 + 2]);
            out_int.push_back(intensity ? intensity[i] : 128.0f);
        }
        return;
    }

    const float inv_v = 1.0f / std::max(1e-5f, voxel_m);
    struct VItem {
        uint64_t key;
        int32_t idx;
    };
    std::vector<VItem> items(static_cast<size_t>(nv));
    for (int32_t k = 0; k < nv; ++k) {
        const int32_t i = valid[k];
        const int32_t ix = static_cast<int32_t>(std::floor((xyz[i * 3 + 0] - bmin[0]) * inv_v));
        const int32_t iy = static_cast<int32_t>(std::floor((xyz[i * 3 + 1] - bmin[1]) * inv_v));
        const int32_t iz = static_cast<int32_t>(std::floor((xyz[i * 3 + 2] - bmin[2]) * inv_v));
        items[k] = {pack_cell_key(ix, iy, iz), i};
    }
    std::sort(items.begin(), items.end(), [](const VItem& a, const VItem& b) { return a.key < b.key; });

    std::vector<float> tmp_xyz;
    std::vector<float> tmp_int;
    tmp_xyz.reserve(static_cast<size_t>(nv));
    tmp_int.reserve(static_cast<size_t>(nv / 3 + 64));

    int32_t run_s = 0;
    for (int32_t k = 1; k <= nv; ++k) {
        if (k == nv || items[k].key != items[run_s].key) {
            const int32_t cnt = k - run_s;
            double sx = 0.0, sy = 0.0, sz = 0.0, si = 0.0;
            for (int32_t j = run_s; j < k; ++j) {
                const int32_t idx = items[j].idx;
                sx += xyz[idx * 3 + 0];
                sy += xyz[idx * 3 + 1];
                sz += xyz[idx * 3 + 2];
                si += intensity ? intensity[idx] : 128.0f;
            }
            const double inv_c = 1.0 / static_cast<double>(cnt);
            tmp_xyz.push_back(static_cast<float>(sx * inv_c));
            tmp_xyz.push_back(static_cast<float>(sy * inv_c));
            tmp_xyz.push_back(static_cast<float>(sz * inv_c));
            tmp_int.push_back(static_cast<float>(si * inv_c));
            run_s = k;
        }
    }

    const int32_t nu = static_cast<int32_t>(tmp_int.size());
    if (max_points > 0 && nu > max_points) {
        out_xyz.reserve(static_cast<size_t>(max_points) * 3);
        out_int.reserve(static_cast<size_t>(max_points));
        for (int32_t m = 0; m < max_points; ++m) {
            const int32_t src_i = static_cast<int32_t>((static_cast<int64_t>(m) * nu) / max_points);
            out_xyz.push_back(tmp_xyz[src_i * 3 + 0]);
            out_xyz.push_back(tmp_xyz[src_i * 3 + 1]);
            out_xyz.push_back(tmp_xyz[src_i * 3 + 2]);
            out_int.push_back(tmp_int[src_i]);
        }
    } else {
        out_xyz.swap(tmp_xyz);
        out_int.swap(tmp_int);
    }
}

inline void estimate_oriented_normals_fast(
    const float* xyz,
    int32_t n,
    float normal_radius_m,
    int32_t nw,
    std::vector<float>& out_normals
) {
    out_normals.resize(static_cast<size_t>(n) * 3);
    if (n <= 0) return;
    SpatialGrid grid;
    grid.build(xyz, n, normal_radius_m);
    std::vector<float> planarity;
    compute_pca_normals_pass(xyz, n, grid, normal_radius_m, nw, out_normals.data(), planarity);
    orient_normals_bfs(xyz, n, grid, normal_radius_m, planarity, out_normals.data());
}

inline void compute_fpfh_33(
    const float* xyz,
    const float* normals,
    int32_t n,
    float fpfh_radius_m,
    int32_t nw,
    std::vector<float>& out_fpfh,
    std::vector<float>& out_saliency
) {
    out_fpfh.assign(static_cast<size_t>(n) * 33, 0.0f);
    out_saliency.assign(static_cast<size_t>(n), 0.0f);
    if (n < 4) return;

    SpatialGrid grid;
    grid.build(xyz, n, fpfh_radius_m);
    const float r2 = fpfh_radius_m * fpfh_radius_m;

    struct NbrItem {
        int32_t idx;
        float inv_d;
        float d2;
    };
    std::vector<std::vector<NbrItem>> nbrs(static_cast<size_t>(n));
    std::vector<float> spfh(static_cast<size_t>(n) * 33, 0.0f);

    // Pass 1: SPFH histograms + cache neighbor list for fast weighted FPFH aggregation
    {
        std::atomic<int32_t> next_i{0};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&]() {
                std::vector<NbrItem> cands;
                cands.reserve(256);
                for (;;) {
                    const int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) break;
                    const float px = xyz[i * 3 + 0], py = xyz[i * 3 + 1], pz = xyz[i * 3 + 2];
                    const float n1x = normals[i * 3 + 0], n1y = normals[i * 3 + 1], n1z = normals[i * 3 + 2];
                    const int32_t gx = static_cast<int32_t>(std::floor(px * grid.inv_cell));
                    const int32_t gy = static_cast<int32_t>(std::floor(py * grid.inv_cell));
                    const int32_t gz = static_cast<int32_t>(std::floor(pz * grid.inv_cell));
                    cands.clear();
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        for (int32_t dy = -1; dy <= 1; ++dy) {
                            for (int32_t dz = -1; dz <= 1; ++dz) {
                                const auto [ps, pe] = grid.find(gx + dx, gy + dy, gz + dz);
                                for (int32_t p = ps; p < pe; ++p) {
                                    const int32_t j = grid.order[p];
                                    if (j == i) continue;
                                    const float ex = xyz[j * 3 + 0] - px;
                                    const float ey = xyz[j * 3 + 1] - py;
                                    const float ez = xyz[j * 3 + 2] - pz;
                                    const float d2 = ex * ex + ey * ey + ez * ez;
                                    if (d2 > r2 || d2 < 1e-10f) continue;
                                    cands.push_back({j, 1.0f / std::sqrt(d2), d2});
                                }
                            }
                        }
                    }
                    if (cands.size() > 64) {
                        std::nth_element(cands.begin(), cands.begin() + 64, cands.end(),
                            [](const NbrItem& a, const NbrItem& b) { return a.d2 < b.d2; });
                        cands.resize(64);
                    }
                    nbrs[i] = cands;

                    float* hist = spfh.data() + static_cast<size_t>(i) * 33;
                    int32_t valid_pairs = 0;
                    float nvar_sum = 0.0f;
                    for (const auto& nb : cands) {
                        const int32_t j = nb.idx;
                        const float dirx = (xyz[j * 3 + 0] - px) * nb.inv_d;
                        const float diry = (xyz[j * 3 + 1] - py) * nb.inv_d;
                        const float dirz = (xyz[j * 3 + 2] - pz) * nb.inv_d;
                        const float n2x = normals[j * 3 + 0], n2y = normals[j * 3 + 1], n2z = normals[j * 3 + 2];
                        const float ndot = n1x * n2x + n1y * n2y + n1z * n2z;
                        nvar_sum += 1.0f - std::max(0.0f, std::min(1.0f, ndot));

                        const float dp1 = n1x * dirx + n1y * diry + n1z * dirz;
                        const float dp2 = n2x * (-dirx) + n2y * (-diry) + n2z * (-dirz);
                        float ux, uy, uz, ox, oy, oz, dvx, dvy, dvz, phi;
                        if (std::fabs(dp2) < std::fabs(dp1)) {
                            ux = n2x; uy = n2y; uz = n2z;
                            ox = n1x; oy = n1y; oz = n1z;
                            dvx = -dirx; dvy = -diry; dvz = -dirz;
                            phi = dp2;
                        } else {
                            ux = n1x; uy = n1y; uz = n1z;
                            ox = n2x; oy = n2y; oz = n2z;
                            dvx = dirx; dvy = diry; dvz = dirz;
                            phi = dp1;
                        }

                        float vx = uy * dvz - uz * dvy;
                        float vy = uz * dvx - ux * dvz;
                        float vz = ux * dvy - uy * dvx;
                        const float vn2 = vx * vx + vy * vy + vz * vz;
                        if (vn2 < 1e-8f) continue;
                        const float inv_vn = 1.0f / std::sqrt(vn2);
                        vx *= inv_vn; vy *= inv_vn; vz *= inv_vn;

                        const float wx = uy * vz - uz * vy;
                        const float wy = uz * vx - ux * vz;
                        const float wz = ux * vy - uy * vx;

                        const float alpha = vx * ox + vy * oy + vz * oz;
                        const float theta = std::atan2(wx * ox + wy * oy + wz * oz, ux * ox + uy * oy + uz * oz);

                        const int b0 = std::max(0, std::min(10, static_cast<int>((alpha + 1.0f) * 5.5f)));
                        const int b1 = std::max(0, std::min(10, static_cast<int>((phi + 1.0f) * 5.5f)));
                        const int b2 = std::max(0, std::min(10, static_cast<int>((theta + 3.14159265f) * (11.0f / 6.2831853f))));
                        hist[0 + b0] += 1.0f;
                        hist[11 + b1] += 1.0f;
                        hist[22 + b2] += 1.0f;
                        ++valid_pairs;
                    }
                    if (valid_pairs > 0) {
                        const float inv_p = 1.0f / static_cast<float>(valid_pairs);
                        for (int b = 0; b < 33; ++b) hist[b] *= inv_p;
                        out_saliency[i] = nvar_sum * inv_p;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Pass 2: FPFH = SPFH(i) + 1/wsum * sum_j (1/d_ij) * SPFH(j), L2-normalized
    {
        std::atomic<int32_t> next_i{0};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&]() {
                for (;;) {
                    const int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) break;
                    const float* s_self = spfh.data() + static_cast<size_t>(i) * 33;
                    float* dst = out_fpfh.data() + static_cast<size_t>(i) * 33;
                    std::memcpy(dst, s_self, 33 * sizeof(float));

                    const auto& nlist = nbrs[i];
                    if (!nlist.empty()) {
                        float acc[33]{};
                        float wsum = 0.0f;
                        for (const auto& nb : nlist) {
                            const float w = nb.inv_d;
                            const float* sj = spfh.data() + static_cast<size_t>(nb.idx) * 33;
                            for (int b = 0; b < 33; ++b) acc[b] += w * sj[b];
                            wsum += w;
                        }
                        if (wsum > 1e-8f) {
                            const float inv_w = 1.0f / wsum;
                            for (int b = 0; b < 33; ++b) dst[b] += acc[b] * inv_w;
                        }
                    }
                    // Normalize each 11-bin sub-histogram first, then unit L2 norm across all 33 dims
                    for (int blk = 0; blk < 3; ++blk) {
                        float bs = 0.0f;
                        for (int b = 0; b < 11; ++b) bs += dst[blk * 11 + b];
                        if (bs > 1e-8f) {
                            const float inv_bs = 1.0f / bs;
                            for (int b = 0; b < 11; ++b) dst[blk * 11 + b] *= inv_bs;
                        }
                    }
                    float n2 = 0.0f;
                    for (int b = 0; b < 33; ++b) n2 += dst[b] * dst[b];
                    if (n2 > 1e-10f) {
                        const float inv_n = 1.0f / std::sqrt(n2);
                        for (int b = 0; b < 33; ++b) dst[b] *= inv_n;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }
}

struct CorrPair {
    int32_t s_idx;
    int32_t t_idx;
    float score;
};

inline void match_fpfh_correspondences(
    const float* src_fpfh,
    const float* src_sal,
    int32_t ns,
    const float* dst_fpfh,
    const float* dst_sal,
    int32_t nd,
    int32_t nw,
    std::vector<CorrPair>& out_corrs
) {
    out_corrs.clear();
    if (ns < 4 || nd < 4) return;

    std::vector<int32_t> best_t(static_cast<size_t>(ns), 0);
    std::vector<float> best_t_sim(static_cast<size_t>(ns), -1.0f);
    std::vector<int32_t> best_s(static_cast<size_t>(nd), 0);

    // Forward matching src -> dst
    {
        std::atomic<int32_t> next_i{0};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&]() {
                for (;;) {
                    const int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= ns) break;
                    const float* fi = src_fpfh + static_cast<size_t>(i) * 33;
                    float mx = -2.0f;
                    int32_t mj = 0;
                    for (int32_t j = 0; j < nd; ++j) {
                        const float* fj = dst_fpfh + static_cast<size_t>(j) * 33;
                        float dot = 0.0f;
                        for (int b = 0; b < 33; ++b) dot += fi[b] * fj[b];
                        if (dot > mx) {
                            mx = dot;
                            mj = j;
                        }
                    }
                    best_t[i] = mj;
                    best_t_sim[i] = mx;
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Reverse matching dst -> src for mutual consistency filtering
    {
        std::atomic<int32_t> next_j{0};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&]() {
                for (;;) {
                    const int32_t j = next_j.fetch_add(1, std::memory_order_relaxed);
                    if (j >= nd) break;
                    const float* fj = dst_fpfh + static_cast<size_t>(j) * 33;
                    float mx = -2.0f;
                    int32_t mi = 0;
                    for (int32_t i = 0; i < ns; ++i) {
                        const float* fi = src_fpfh + static_cast<size_t>(i) * 33;
                        float dot = 0.0f;
                        for (int b = 0; b < 33; ++b) dot += fi[b] * fj[b];
                        if (dot > mx) {
                            mx = dot;
                            mi = i;
                        }
                    }
                    best_s[j] = mi;
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    std::vector<CorrPair> salient_mutual;
    std::vector<CorrPair> flat_mutual;
    std::vector<CorrPair> salient_one_way;
    salient_mutual.reserve(static_cast<size_t>(ns));
    flat_mutual.reserve(static_cast<size_t>(ns));
    salient_one_way.reserve(static_cast<size_t>(ns));
    for (int32_t i = 0; i < ns; ++i) {
        const int32_t j = best_t[i];
        const float sim = best_t_sim[i];
        const float ss = src_sal ? src_sal[i] : 0.05f;
        const float ds = dst_sal ? dst_sal[j] : 0.05f;
        const float sal_pair = std::sqrt(std::max(0.0f, ss) * std::max(0.0f, ds));
        const float weighted_rank = sim * (0.25f + std::min(0.75f, sal_pair * 8.0f));
        const bool is_salient = (ss >= 0.012f && ds >= 0.012f);
        if (best_s[j] == i) {
            if (is_salient || sal_pair >= 0.010f) {
                salient_mutual.push_back({i, j, weighted_rank});
            } else {
                flat_mutual.push_back({i, j, sim});
            }
        } else if (sim >= 0.72f) {
            salient_one_way.push_back({i, j, weighted_rank});
        }
    }
    auto by_score = [](const CorrPair& a, const CorrPair& b) { return a.score > b.score; };
    std::sort(salient_mutual.begin(), salient_mutual.end(), by_score);
    out_corrs = salient_mutual;
    if (out_corrs.size() < 450 && !salient_one_way.empty()) {
        std::sort(salient_one_way.begin(), salient_one_way.end(), by_score);
        const size_t need = std::min<size_t>(800 - out_corrs.size(), salient_one_way.size());
        out_corrs.insert(out_corrs.end(), salient_one_way.begin(), salient_one_way.begin() + need);
    }
    if (out_corrs.size() < 200 && !flat_mutual.empty()) {
        std::sort(flat_mutual.begin(), flat_mutual.end(), by_score);
        const size_t need = std::min<size_t>(400 - out_corrs.size(), flat_mutual.size());
        out_corrs.insert(out_corrs.end(), flat_mutual.begin(), flat_mutual.begin() + need);
    }
    if (out_corrs.size() > 1000) {
        out_corrs.resize(1000);
    }
}

struct OverlapEval {
    double score = -1.0;
    int32_t inliers = 0;
    float rmse_m = 0.0f;
};

inline OverlapEval evaluate_overlap_dense(
    const float* src_xyz,
    const float* src_nrm,
    int32_t ns,
    const float* dst_xyz,
    const float* dst_nrm,
    const SpatialGrid& dst_grid,
    const float T[16],
    float thresh_m,
    float min_norm_cos,
    int32_t nw
) {
    OverlapEval res{};
    if (ns <= 0) return res;
    const float r2 = thresh_m * thresh_m;
    const float inv_2r2 = 0.5f / std::max(1e-10f, r2);
    const int32_t stride = (ns > 4096) ? ((ns + 4095) / 4096) : 1;

    std::atomic<int32_t> next_i{0};
    struct ThreadAcc {
        double score = 0.0;
        double d2_sum = 0.0;
        int32_t cnt = 0;
    };
    std::vector<ThreadAcc> accs(static_cast<size_t>(nw));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&, tid]() {
            double local_score = 0.0;
            double local_d2 = 0.0;
            int32_t local_cnt = 0;
            for (;;) {
                const int32_t idx = next_i.fetch_add(stride, std::memory_order_relaxed);
                if (idx >= ns) break;
                float px, py, pz, nxs, nys, nzs;
                transform_pt(T, src_xyz[idx * 3 + 0], src_xyz[idx * 3 + 1], src_xyz[idx * 3 + 2], px, py, pz);
                transform_vec(T, src_nrm[idx * 3 + 0], src_nrm[idx * 3 + 1], src_nrm[idx * 3 + 2], nxs, nys, nzs);

                const int32_t gx = static_cast<int32_t>(std::floor(px * dst_grid.inv_cell));
                const int32_t gy = static_cast<int32_t>(std::floor(py * dst_grid.inv_cell));
                const int32_t gz = static_cast<int32_t>(std::floor(pz * dst_grid.inv_cell));
                float best_d2 = r2;
                int32_t best_j = -1;
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            const auto [ps, pe] = dst_grid.find(gx + dx, gy + dy, gz + dz);
                            for (int32_t p = ps; p < pe; ++p) {
                                const int32_t j = dst_grid.order[p];
                                const float ex = dst_xyz[j * 3 + 0] - px;
                                const float ey = dst_xyz[j * 3 + 1] - py;
                                const float ez = dst_xyz[j * 3 + 2] - pz;
                                const float d2 = ex * ex + ey * ey + ez * ez;
                                if (d2 >= best_d2) continue;
                                const float dt_n =
                                    nxs * dst_nrm[j * 3 + 0] +
                                    nys * dst_nrm[j * 3 + 1] +
                                    nzs * dst_nrm[j * 3 + 2];
                                if (dt_n < min_norm_cos) continue;
                                best_d2 = d2;
                                best_j = j;
                            }
                        }
                    }
                }
                if (best_j >= 0) {
                    ++local_cnt;
                    local_d2 += best_d2;
                    local_score += 1.0 - static_cast<double>(best_d2 * inv_2r2);
                }
            }
            accs[tid] = {local_score, local_d2, local_cnt};
        });
    }
    for (auto& th : pool) th.join();

    int32_t total_cnt = 0;
    double total_score = 0.0, total_d2 = 0.0;
    for (const auto& a : accs) {
        total_cnt += a.cnt;
        total_score += a.score;
        total_d2 += a.d2_sum;
    }
    res.inliers = total_cnt * stride;
    res.score = total_score * stride;
    res.rmse_m = (total_cnt > 0) ? static_cast<float>(std::sqrt(total_d2 / total_cnt)) : thresh_m;
    return res;
}

inline void run_multiscale_point_to_plane_icp(
    const float* src_xyz,
    const float* src_nrm,
    int32_t ns,
    const float* dst_xyz,
    const float* dst_nrm,
    int32_t nd,
    float max_corr_dist_m,
    float icp_voxel_m,
    bool has_init_guess,
    int32_t nw,
    float io_T[16],
    float& out_fitness,
    float& out_rmse_m,
    int32_t& out_inlier_count
);

inline void ransac_global_register(
    const float* src_xyz,
    const float* src_nrm,
    int32_t ns,
    const float* dst_xyz,
    const float* dst_nrm,
    int32_t nd,
    const std::vector<CorrPair>& corrs,
    float voxel_f,
    const float* init_opt,
    int32_t nw,
    float best_T[16],
    int32_t& out_ransac_inliers
) {
    set_identity4x4(best_T);
    out_ransac_inliers = 0;
    const float eval_thresh = std::max(0.008f, voxel_f * 2.2f);
    const float tight_thresh = std::max(0.005f, voxel_f * 0.95f);
    SpatialGrid dst_grid;
    dst_grid.build(dst_xyz, nd, eval_thresh);

    struct HypCand {
        float T[16];
        double score = -1.0;
        int32_t fast_inliers = 0;
    };
    std::vector<HypCand> candidates;
    HypCand id_cand{};
    set_identity4x4(id_cand.T);
    candidates.push_back(id_cand);
    if (init_opt) {
        HypCand ic{};
        std::memcpy(ic.T, init_opt, 16 * sizeof(float));
        candidates.push_back(ic);
    }

    const int32_t nc = static_cast<int32_t>(corrs.size());
    if (nc >= 6) {
        const float min_edge = voxel_f * 2.2f;
        const float ransac_d2 = eval_thresh * eval_thresh;
        const float tight_d2 = tight_thresh * tight_thresh;
        const int32_t iters_per_thread = 4800;
        const int32_t fast_step = std::max(1, nc / 260);

        std::vector<std::vector<HypCand>> thread_tops(static_cast<size_t>(nw));
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw));

        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&, tid]() {
                uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(tid + 1) * 0xBF58476D1CE4E5B9ULL);
                auto next_u32 = [&]() -> uint32_t {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
                };

                std::vector<HypCand> local_top;
                float p3[9], q3[9], T_hyp[16];
                for (int32_t it = 0; it < iters_per_thread; ++it) {
                    const int32_t i0 = static_cast<int32_t>(next_u32() % static_cast<uint32_t>(nc));
                    const int32_t i1 = static_cast<int32_t>(next_u32() % static_cast<uint32_t>(nc));
                    const int32_t i2 = static_cast<int32_t>(next_u32() % static_cast<uint32_t>(nc));
                    if (i0 == i1 || i1 == i2 || i0 == i2) continue;

                    const CorrPair& c0 = corrs[i0];
                    const CorrPair& c1 = corrs[i1];
                    const CorrPair& c2 = corrs[i2];
                    if (c0.t_idx == c1.t_idx || c1.t_idx == c2.t_idx || c0.t_idx == c2.t_idx) continue;

                    const float* ps0 = src_xyz + static_cast<size_t>(c0.s_idx) * 3;
                    const float* ps1 = src_xyz + static_cast<size_t>(c1.s_idx) * 3;
                    const float* ps2 = src_xyz + static_cast<size_t>(c2.s_idx) * 3;
                    const float* qt0 = dst_xyz + static_cast<size_t>(c0.t_idx) * 3;
                    const float* qt1 = dst_xyz + static_cast<size_t>(c1.t_idx) * 3;
                    const float* qt2 = dst_xyz + static_cast<size_t>(c2.t_idx) * 3;

                    auto dist3 = [](const float* a, const float* b) -> float {
                        const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
                        return std::sqrt(dx * dx + dy * dy + dz * dz);
                    };
                    const float ds01 = dist3(ps0, ps1), ds12 = dist3(ps1, ps2), ds20 = dist3(ps2, ps0);
                    const float dt01 = dist3(qt0, qt1), dt12 = dist3(qt1, qt2), dt20 = dist3(qt2, qt0);
                    if (ds01 < min_edge || ds12 < min_edge || ds20 < min_edge) continue;
                    if (std::fabs(ds01 - dt01) > 0.14f * std::max(ds01, dt01)) continue;
                    if (std::fabs(ds12 - dt12) > 0.14f * std::max(ds12, dt12)) continue;
                    if (std::fabs(ds20 - dt20) > 0.14f * std::max(ds20, dt20)) continue;

                    const float* ns0 = src_nrm + static_cast<size_t>(c0.s_idx) * 3;
                    const float* ns1 = src_nrm + static_cast<size_t>(c1.s_idx) * 3;
                    const float* ns2 = src_nrm + static_cast<size_t>(c2.s_idx) * 3;
                    const float* nt0 = dst_nrm + static_cast<size_t>(c0.t_idx) * 3;
                    const float* nt1 = dst_nrm + static_cast<size_t>(c1.t_idx) * 3;
                    const float* nt2 = dst_nrm + static_cast<size_t>(c2.t_idx) * 3;
                    auto dot3 = [](const float* a, const float* b) -> float {
                        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    };
                    if (std::fabs(dot3(ns0, ns1) - dot3(nt0, nt1)) > 0.30f) continue;
                    if (std::fabs(dot3(ns1, ns2) - dot3(nt1, nt2)) > 0.30f) continue;
                    if (std::fabs(dot3(ns2, ns0) - dot3(nt2, nt0)) > 0.30f) continue;

                    const float s_ab[3] = {ps1[0] - ps0[0], ps1[1] - ps0[1], ps1[2] - ps0[2]};
                    const float s_ac[3] = {ps2[0] - ps0[0], ps2[1] - ps0[1], ps2[2] - ps0[2]};
                    const float t_ab[3] = {qt1[0] - qt0[0], qt1[1] - qt0[1], qt1[2] - qt0[2]};
                    const float t_ac[3] = {qt2[0] - qt0[0], qt2[1] - qt0[1], qt2[2] - qt0[2]};
                    const float cs[3] = {
                        s_ab[1] * s_ac[2] - s_ab[2] * s_ac[1],
                        s_ab[2] * s_ac[0] - s_ab[0] * s_ac[2],
                        s_ab[0] * s_ac[1] - s_ab[1] * s_ac[0],
                    };
                    const float ct[3] = {
                        t_ab[1] * t_ac[2] - t_ab[2] * t_ac[1],
                        t_ab[2] * t_ac[0] - t_ab[0] * t_ac[2],
                        t_ab[0] * t_ac[1] - t_ab[1] * t_ac[0],
                    };
                    const float cs_l = std::sqrt(cs[0] * cs[0] + cs[1] * cs[1] + cs[2] * cs[2]);
                    const float ct_l = std::sqrt(ct[0] * ct[0] + ct[1] * ct[1] + ct[2] * ct[2]);
                    if (cs_l < min_edge * min_edge * 0.25f || ct_l < min_edge * min_edge * 0.25f) continue;
                    const float chi_s = (cs[0] * ns0[0] + cs[1] * ns0[1] + cs[2] * ns0[2]) / cs_l;
                    const float chi_t = (ct[0] * nt0[0] + ct[1] * nt0[1] + ct[2] * nt0[2]) / ct_l;
                    if (std::fabs(chi_s) > 0.2f && std::fabs(chi_t) > 0.2f && (chi_s * chi_t < 0.0f)) continue;

                    std::memcpy(p3 + 0, ps0, 3 * sizeof(float));
                    std::memcpy(p3 + 3, ps1, 3 * sizeof(float));
                    std::memcpy(p3 + 6, ps2, 3 * sizeof(float));
                    std::memcpy(q3 + 0, qt0, 3 * sizeof(float));
                    std::memcpy(q3 + 3, qt1, 3 * sizeof(float));
                    std::memcpy(q3 + 6, qt2, 3 * sizeof(float));
                    if (!fit_rigid_horn(p3, q3, 3, T_hyp)) continue;

                    bool ok3 = true;
                    const float* s_pts[3] = {ps0, ps1, ps2};
                    const float* t_pts[3] = {qt0, qt1, qt2};
                    const float* s_nms[3] = {ns0, ns1, ns2};
                    const float* t_nms[3] = {nt0, nt1, nt2};
                    for (int k = 0; k < 3; ++k) {
                        float x, y, z, nx, ny, nz;
                        transform_pt(T_hyp, s_pts[k][0], s_pts[k][1], s_pts[k][2], x, y, z);
                        transform_vec(T_hyp, s_nms[k][0], s_nms[k][1], s_nms[k][2], nx, ny, nz);
                        const float d2 = (x - t_pts[k][0]) * (x - t_pts[k][0]) +
                                         (y - t_pts[k][1]) * (y - t_pts[k][1]) +
                                         (z - t_pts[k][2]) * (z - t_pts[k][2]);
                        const float dn = nx * t_nms[k][0] + ny * t_nms[k][1] + nz * t_nms[k][2];
                        if (d2 > ransac_d2 || dn < 0.65f) {
                            ok3 = false;
                            break;
                        }
                    }
                    if (!ok3) continue;

                    int32_t fast_in = 0;
                    for (int32_t k = 0; k < nc; k += fast_step) {
                        const auto& cp = corrs[k];
                        float x, y, z, nx, ny, nz;
                        const float* sp = src_xyz + static_cast<size_t>(cp.s_idx) * 3;
                        const float* tp = dst_xyz + static_cast<size_t>(cp.t_idx) * 3;
                        const float* sn = src_nrm + static_cast<size_t>(cp.s_idx) * 3;
                        const float* tn = dst_nrm + static_cast<size_t>(cp.t_idx) * 3;
                        transform_pt(T_hyp, sp[0], sp[1], sp[2], x, y, z);
                        const float d2 = (x - tp[0]) * (x - tp[0]) + (y - tp[1]) * (y - tp[1]) + (z - tp[2]) * (z - tp[2]);
                        if (d2 > ransac_d2) continue;
                        transform_vec(T_hyp, sn[0], sn[1], sn[2], nx, ny, nz);
                        if (nx * tn[0] + ny * tn[1] + nz * tn[2] < 0.60f) continue;
                        fast_in += (d2 <= tight_d2) ? 3 : 1;
                    }
                    if (local_top.size() < 10 || fast_in > local_top.back().fast_inliers) {
                        HypCand hc;
                        std::memcpy(hc.T, T_hyp, sizeof(T_hyp));
                        hc.fast_inliers = fast_in;
                        local_top.push_back(hc);
                        std::sort(local_top.begin(), local_top.end(),
                            [](const HypCand& a, const HypCand& b) { return a.fast_inliers > b.fast_inliers; });
                        if (local_top.size() > 10) local_top.pop_back();
                    }
                }
                thread_tops[tid] = std::move(local_top);
            });
        }
        for (auto& th : pool) th.join();

        for (auto& vt : thread_tops) {
            for (const auto& hc : vt) {
                std::vector<float> in_p, in_q;
                in_p.reserve(static_cast<size_t>(nc) * 3);
                in_q.reserve(static_cast<size_t>(nc) * 3);
                for (const auto& cp : corrs) {
                    const float* sp = src_xyz + static_cast<size_t>(cp.s_idx) * 3;
                    const float* tp = dst_xyz + static_cast<size_t>(cp.t_idx) * 3;
                    const float* sn = src_nrm + static_cast<size_t>(cp.s_idx) * 3;
                    const float* tn = dst_nrm + static_cast<size_t>(cp.t_idx) * 3;
                    float x, y, z, nx, ny, nz;
                    transform_pt(hc.T, sp[0], sp[1], sp[2], x, y, z);
                    const float d2 = (x - tp[0]) * (x - tp[0]) + (y - tp[1]) * (y - tp[1]) + (z - tp[2]) * (z - tp[2]);
                    if (d2 > ransac_d2) continue;
                    transform_vec(hc.T, sn[0], sn[1], sn[2], nx, ny, nz);
                    if (nx * tn[0] + ny * tn[1] + nz * tn[2] < 0.60f) continue;
                    in_p.insert(in_p.end(), sp, sp + 3);
                    in_q.insert(in_q.end(), tp, tp + 3);
                }
                HypCand refined = hc;
                if (in_p.size() >= 9) {
                    fit_rigid_horn(in_p.data(), in_q.data(), static_cast<int32_t>(in_p.size() / 3), refined.T);
                }
                candidates.push_back(refined);
            }
        }
    }

    // Score all candidates coarsely on dense cloud, keep top diverse poses, then polish with fast ICP
    for (auto& cand : candidates) {
        OverlapEval ev = evaluate_overlap_dense(
            src_xyz, src_nrm, ns, dst_xyz, dst_nrm, dst_grid, cand.T, eval_thresh, 0.60f, nw
        );
        cand.score = ev.score;
        cand.fast_inliers = ev.inliers;
    }
    std::sort(candidates.begin(), candidates.end(), [](const HypCand& a, const HypCand& b) {
        return a.score > b.score;
    });

    std::vector<HypCand> diverse;
    diverse.reserve(10);
    // Always preserve Identity among diverse finalists for small-angle sequences
    diverse.push_back(id_cand);
    for (const auto& c : candidates) {
        if (diverse.size() >= 8) break;
        bool near_dup = false;
        for (const auto& k : diverse) {
            const double tr_r =
                c.T[0]*k.T[0] + c.T[4]*k.T[4] + c.T[8]*k.T[8] +
                c.T[1]*k.T[1] + c.T[5]*k.T[5] + c.T[9]*k.T[9] +
                c.T[2]*k.T[2] + c.T[6]*k.T[6] + c.T[10]*k.T[10];
            const float td =
                std::fabs(c.T[3] - k.T[3]) + std::fabs(c.T[7] - k.T[7]) + std::fabs(c.T[11] - k.T[11]);
            if (tr_r > 2.94 && td < voxel_f * 2.5f) {  // ~11 deg and within 2.5 voxels
                near_dup = true;
                break;
            }
        }
        if (!near_dup) diverse.push_back(c);
    }

    // Polish each diverse hypothesis with fast coarse Point-to-Plane ICP and score tightly
    double best_final_score = -1.0;
    for (auto& d : diverse) {
        float fit_d = 0.0f, rmse_d = eval_thresh;
        int32_t inl_d = 0;
        run_multiscale_point_to_plane_icp(
            src_xyz, src_nrm, ns,
            dst_xyz, dst_nrm, nd,
            eval_thresh, voxel_f, true, nw, d.T,
            fit_d, rmse_d, inl_d
        );
        const double prec_score = static_cast<double>(fit_d) / std::max(0.0010, static_cast<double>(rmse_d) + 0.0008);
        if (prec_score > best_final_score) {
            best_final_score = prec_score;
            std::memcpy(best_T, d.T, 16 * sizeof(float));
            out_ransac_inliers = inl_d;
        }
    }
}

inline void run_multiscale_point_to_plane_icp(
    const float* src_xyz,
    const float* src_nrm,
    int32_t ns,
    const float* dst_xyz,
    const float* dst_nrm,
    int32_t nd,
    float max_corr_dist_m,
    float icp_voxel_m,
    bool has_init_guess,
    int32_t nw,
    float io_T[16],
    float& out_fitness,
    float& out_rmse_m,
    int32_t& out_inlier_count
) {
    out_fitness = 0.0f;
    out_rmse_m = max_corr_dist_m;
    out_inlier_count = 0;
    if (ns < 10 || nd < 10) return;

    const float base_r = std::max(icp_voxel_m * 2.2f, max_corr_dist_m);
    const float stages[3] = {
        base_r * (has_init_guess ? 1.15f : 1.50f),
        std::max(icp_voxel_m * 1.8f, base_r * 0.75f),
        std::max(icp_voxel_m * 1.4f, base_r * 0.35f),
    };

    for (int st = 0; st < 3; ++st) {
        const float r_curr = stages[st];
        const float r2 = r_curr * r_curr;
        const float k_huber = std::max(1e-4f, r_curr * 0.45f);
        SpatialGrid grid;
        grid.build(dst_xyz, nd, r_curr);

        for (int it = 0; it < 18; ++it) {
            struct ThreadIcp {
                double A[6][6]{};
                double b[6]{};
                int32_t cnt = 0;
            };
            std::vector<ThreadIcp> accs(static_cast<size_t>(nw));
            std::atomic<int32_t> next_i{0};
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nw));

            for (int32_t tid = 0; tid < nw; ++tid) {
                pool.emplace_back([&, tid]() {
                    ThreadIcp loc{};
                    for (;;) {
                        const int32_t lo = next_i.fetch_add(256, std::memory_order_relaxed);
                        if (lo >= ns) break;
                        const int32_t hi = std::min(ns, lo + 256);
                        for (int32_t i = lo; i < hi; ++i) {
                            float px, py, pz, snx, sny, snz;
                            transform_pt(io_T, src_xyz[i * 3 + 0], src_xyz[i * 3 + 1], src_xyz[i * 3 + 2], px, py, pz);
                            transform_vec(io_T, src_nrm[i * 3 + 0], src_nrm[i * 3 + 1], src_nrm[i * 3 + 2], snx, sny, snz);

                            const int32_t gx = static_cast<int32_t>(std::floor(px * grid.inv_cell));
                            const int32_t gy = static_cast<int32_t>(std::floor(py * grid.inv_cell));
                            const int32_t gz = static_cast<int32_t>(std::floor(pz * grid.inv_cell));
                            float best_d2 = r2;
                            int32_t best_j = -1;
                            for (int32_t dx = -1; dx <= 1; ++dx) {
                                for (int32_t dy = -1; dy <= 1; ++dy) {
                                    for (int32_t dz = -1; dz <= 1; ++dz) {
                                        const auto [ps, pe] = grid.find(gx + dx, gy + dy, gz + dz);
                                        for (int32_t p = ps; p < pe; ++p) {
                                            const int32_t j = grid.order[p];
                                            const float ex = dst_xyz[j * 3 + 0] - px;
                                            const float ey = dst_xyz[j * 3 + 1] - py;
                                            const float ez = dst_xyz[j * 3 + 2] - pz;
                                            const float d2 = ex * ex + ey * ey + ez * ez;
                                            if (d2 >= best_d2) continue;
                                            const float dt_n =
                                                snx * dst_nrm[j * 3 + 0] +
                                                sny * dst_nrm[j * 3 + 1] +
                                                snz * dst_nrm[j * 3 + 2];
                                            if (dt_n < 0.60f) continue;
                                            best_d2 = d2;
                                            best_j = j;
                                        }
                                    }
                                }
                            }
                            if (best_j < 0) continue;

                            const float qx = dst_xyz[best_j * 3 + 0];
                            const float qy = dst_xyz[best_j * 3 + 1];
                            const float qz = dst_xyz[best_j * 3 + 2];
                            const double tnx = dst_nrm[best_j * 3 + 0];
                            const double tny = dst_nrm[best_j * 3 + 1];
                            const double tnz = dst_nrm[best_j * 3 + 2];

                            const double rx_m = px - qx;
                            const double ry_m = py - qy;
                            const double rz_m = pz - qz;
                            const double signed_r = rx_m * tnx + ry_m * tny + rz_m * tnz;
                            const double w = static_cast<double>(k_huber) / (static_cast<double>(k_huber) + std::fabs(signed_r));

                            const double J[6] = {
                                static_cast<double>(py) * tnz - static_cast<double>(pz) * tny,
                                static_cast<double>(pz) * tnx - static_cast<double>(px) * tnz,
                                static_cast<double>(px) * tny - static_cast<double>(py) * tnx,
                                tnx,
                                tny,
                                tnz,
                            };
                            const double rhs = -signed_r;
                            for (int r = 0; r < 6; ++r) {
                                loc.b[r] += w * J[r] * rhs;
                                for (int c = r; c < 6; ++c) {
                                    loc.A[r][c] += w * J[r] * J[c];
                                }
                            }
                            ++loc.cnt;
                        }
                    }
                    accs[tid] = loc;
                });
            }
            for (auto& th : pool) th.join();

            double A[6][6]{};
            double b[6]{};
            int32_t total_cnt = 0;
            for (const auto& loc : accs) {
                total_cnt += loc.cnt;
                for (int r = 0; r < 6; ++r) {
                    b[r] += loc.b[r];
                    for (int c = r; c < 6; ++c) {
                        A[r][c] += loc.A[r][c];
                    }
                }
            }
            if (total_cnt < 10) break;
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < r; ++c) A[r][c] = A[c][r];
            }
            double tr = 0.0;
            for (int r = 0; r < 6; ++r) tr += A[r][r];
            const double damp = std::max(1e-6, 1e-4 * (tr / 6.0));
            for (int r = 0; r < 6; ++r) A[r][r] += damp;

            double delta[6]{};
            if (!solve_linear_6x6(A, b, delta)) break;

            // Clamp per-step jump to keep IRLS iterations stable
            const double rnorm = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
            const double tnorm = std::sqrt(delta[3] * delta[3] + delta[4] * delta[4] + delta[5] * delta[5]);
            if (rnorm > 0.35 || tnorm > r_curr * 1.5) {
                const double scale = std::min(
                    (rnorm > 0.35) ? (0.35 / rnorm) : 1.0,
                    (tnorm > r_curr * 1.5) ? (r_curr * 1.5 / tnorm) : 1.0
                );
                for (int k = 0; k < 6; ++k) delta[k] *= scale;
            }

            float dT[16], next_T[16];
            build_rodrigues_delta(delta[0], delta[1], delta[2], delta[3], delta[4], delta[5], dT);
            mul4x4(dT, io_T, next_T);
            std::memcpy(io_T, next_T, sizeof(next_T));

            if (rnorm < 1.5e-4 && tnorm < 4e-5) break;
        }
    }

    const float final_thresh = std::max(icp_voxel_m * 2.0f, stages[2]);
    SpatialGrid eval_grid;
    eval_grid.build(dst_xyz, nd, final_thresh);
    OverlapEval ev = evaluate_overlap_dense(
        src_xyz, src_nrm, ns, dst_xyz, dst_nrm, eval_grid, io_T, final_thresh, 0.55f, nw
    );
    out_inlier_count = ev.inliers;
    out_fitness = static_cast<float>(ev.inliers) / static_cast<float>(ns);
    out_rmse_m = ev.rmse_m;
}

}  // namespace reg_detail

extern "C" {

int32_t stereo_pc_register_pair(
    const float* src_xyz,
    int32_t src_n,
    const float* dst_xyz,
    int32_t dst_n,
    float feature_voxel_m,
    float icp_voxel_m,
    float max_corr_dist_m,
    const float* init_t4x4,
    int32_t num_threads,
    RegPairwiseResultC* out_res
) {
    if (!src_xyz || !dst_xyz || !out_res || src_n < 10 || dst_n < 10) {
        return -1;
    }
    std::memset(out_res, 0, sizeof(RegPairwiseResultC));
    reg_detail::set_identity4x4(out_res->transform);
    const int32_t nw = std::max(1, std::min(16, num_threads > 0 ? num_threads : 8));

    // Estimate per-cloud bounding diagonal independently (never combine unaligned offsets!)
    auto cloud_diag = [&](const float* p, int32_t n) -> float {
        float mn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
        float mx[3] = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
        const int32_t step = std::max(1, n / 2048);
        for (int32_t i = 0; i < n; i += step) {
            const float x = p[i * 3 + 0], y = p[i * 3 + 1], z = p[i * 3 + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            mn[0] = std::min(mn[0], x); mn[1] = std::min(mn[1], y); mn[2] = std::min(mn[2], z);
            mx[0] = std::max(mx[0], x); mx[1] = std::max(mx[1], y); mx[2] = std::max(mx[2], z);
        }
        const float ex = std::max(1e-4f, mx[0] - mn[0]);
        const float ey = std::max(1e-4f, mx[1] - mn[1]);
        const float ez = std::max(1e-4f, mx[2] - mn[2]);
        return std::sqrt(ex * ex + ey * ey + ez * ez);
    };
    const float diag = std::min(cloud_diag(src_xyz, src_n), cloud_diag(dst_xyz, dst_n));

    float vf = (feature_voxel_m > 0.0f) ? feature_voxel_m : std::max(0.005f, std::min(0.032f, diag / 55.0f));
    float vi = (icp_voxel_m > 0.0f) ? icp_voxel_m : std::max(0.002f, std::min(0.012f, vf * 0.40f));
    float mc = (max_corr_dist_m > 0.0f) ? max_corr_dist_m : std::max(0.012f, vf * 2.0f);

    float cur_T[16];
    reg_detail::set_identity4x4(cur_T);
    int32_t ransac_inliers = 0;

    if (init_t4x4) {
        std::memcpy(cur_T, init_t4x4, 16 * sizeof(float));
    } else {
        // Coarse feature downsampling -> FPFH(33D) -> Saliency-filtered RANSAC global alignment
        std::vector<float> src_f, src_fi, dst_f, dst_fi;
        reg_detail::voxel_downsample(src_xyz, nullptr, src_n, vf, 3200, src_f, src_fi);
        reg_detail::voxel_downsample(dst_xyz, nullptr, dst_n, vf, 3200, dst_f, dst_fi);
        const int32_t nsf = static_cast<int32_t>(src_fi.size());
        const int32_t ndf = static_cast<int32_t>(dst_fi.size());
        if (nsf >= 12 && ndf >= 12) {
            const float n_rad_f = std::max(vf * 2.5f, diag / 40.0f);
            const float fpfh_rad = std::max(vf * 4.2f, n_rad_f * 1.5f);
            std::vector<float> src_fn, dst_fn, src_desc, dst_desc, src_sal, dst_sal;
            reg_detail::estimate_oriented_normals_fast(src_f.data(), nsf, n_rad_f, nw, src_fn);
            reg_detail::estimate_oriented_normals_fast(dst_f.data(), ndf, n_rad_f, nw, dst_fn);
            reg_detail::compute_fpfh_33(src_f.data(), src_fn.data(), nsf, fpfh_rad, nw, src_desc, src_sal);
            reg_detail::compute_fpfh_33(dst_f.data(), dst_fn.data(), ndf, fpfh_rad, nw, dst_desc, dst_sal);

            std::vector<reg_detail::CorrPair> corrs;
            reg_detail::match_fpfh_correspondences(
                src_desc.data(), src_sal.data(), nsf,
                dst_desc.data(), dst_sal.data(), ndf,
                nw, corrs
            );
            reg_detail::ransac_global_register(
                src_f.data(), src_fn.data(), nsf,
                dst_f.data(), dst_fn.data(), ndf,
                corrs, vf, nullptr, nw, cur_T, ransac_inliers
            );
        }
    }

    // Fine downsampling + Multi-scale Point-to-Plane ICP refinement
    std::vector<float> src_icp, src_ii, dst_icp, dst_ii;
    reg_detail::voxel_downsample(src_xyz, nullptr, src_n, vi, 24000, src_icp, src_ii);
    reg_detail::voxel_downsample(dst_xyz, nullptr, dst_n, vi, 28000, dst_icp, dst_ii);
    const int32_t nsi = static_cast<int32_t>(src_ii.size());
    const int32_t ndi = static_cast<int32_t>(dst_ii.size());
    if (nsi < 10 || ndi < 10) return -2;

    const float n_rad_i = std::max(vi * 3.0f, std::min(0.035f, diag / 45.0f));
    std::vector<float> src_in, dst_in;
    reg_detail::estimate_oriented_normals_fast(src_icp.data(), nsi, n_rad_i, nw, src_in);
    reg_detail::estimate_oriented_normals_fast(dst_icp.data(), ndi, n_rad_i, nw, dst_in);

    float fitness = 0.0f, rmse = mc;
    int32_t inlier_cnt = 0;
    reg_detail::run_multiscale_point_to_plane_icp(
        src_icp.data(), src_in.data(), nsi,
        dst_icp.data(), dst_in.data(), ndi,
        mc, vi, (init_t4x4 != nullptr), nw, cur_T,
        fitness, rmse, inlier_cnt
    );

    std::memcpy(out_res->transform, cur_T, sizeof(cur_T));
    out_res->fitness = fitness;
    out_res->inlier_rmse_m = rmse;
    out_res->inlier_count = inlier_cnt;
    out_res->ransac_inliers = ransac_inliers;
    return 0;
}

int32_t stereo_pc_fuse_clouds(
    const float* const* xyz_list,
    const float* const* int_list,
    const int32_t* counts,
    const float* transforms_16,
    int32_t num_clouds,
    float fusion_voxel_m,
    int32_t num_threads,
    SurfacePointsResultC* out_res
) {
    (void)num_threads;
    if (!xyz_list || !counts || !out_res || num_clouds <= 0) {
        return -1;
    }
    std::memset(out_res, 0, sizeof(SurfacePointsResultC));

    size_t total_est = 0;
    for (int32_t c = 0; c < num_clouds; ++c) {
        if (counts[c] > 0) total_est += static_cast<size_t>(counts[c]);
    }
    if (total_est == 0) return -1;

    std::vector<float> merged_xyz;
    std::vector<float> merged_int;
    merged_xyz.reserve(total_est * 3);
    merged_int.reserve(total_est);

    for (int32_t c = 0; c < num_clouds; ++c) {
        const float* px = xyz_list[c];
        const int32_t n = counts[c];
        if (!px || n <= 0) continue;
        const float* pi = int_list ? int_list[c] : nullptr;
        float T[16];
        if (transforms_16) {
            std::memcpy(T, transforms_16 + static_cast<size_t>(c) * 16, 16 * sizeof(float));
        } else {
            reg_detail::set_identity4x4(T);
        }
        for (int32_t i = 0; i < n; ++i) {
            const float x = px[i * 3 + 0], y = px[i * 3 + 1], z = px[i * 3 + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            float ox, oy, oz;
            reg_detail::transform_pt(T, x, y, z, ox, oy, oz);
            if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz)) continue;
            merged_xyz.push_back(ox);
            merged_xyz.push_back(oy);
            merged_xyz.push_back(oz);
            merged_int.push_back((pi && std::isfinite(pi[i])) ? pi[i] : 128.0f);
        }
    }

    const int32_t nv = static_cast<int32_t>(merged_int.size());
    if (nv <= 0) return -1;

    std::vector<float> final_xyz;
    std::vector<float> final_int;
    if (fusion_voxel_m > 0.0f) {
        reg_detail::voxel_downsample(
            merged_xyz.data(), merged_int.data(), nv, fusion_voxel_m, 0, final_xyz, final_int
        );
    } else {
        final_xyz.swap(merged_xyz);
        final_int.swap(merged_int);
    }

    const int32_t out_n = static_cast<int32_t>(final_int.size());
    if (out_n <= 0) return -2;

    out_res->xyz = static_cast<float*>(std::malloc(static_cast<size_t>(out_n) * 3 * sizeof(float)));
    out_res->intensity = static_cast<float*>(std::malloc(static_cast<size_t>(out_n) * sizeof(float)));
    out_res->normals = nullptr;
    if (!out_res->xyz || !out_res->intensity) {
        std::free(out_res->xyz);
        std::free(out_res->intensity);
        out_res->xyz = nullptr;
        out_res->intensity = nullptr;
        return -3;
    }
    std::memcpy(out_res->xyz, final_xyz.data(), static_cast<size_t>(out_n) * 3 * sizeof(float));
    std::memcpy(out_res->intensity, final_int.data(), static_cast<size_t>(out_n) * sizeof(float));
    out_res->count = out_n;
    return 0;
}

}  // extern "C"
