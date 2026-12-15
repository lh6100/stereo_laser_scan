#pragma once
#include "abi.hpp"
// Zero-GIL multi-core C++17 stereo laser stripe reconstruction engine for NanoPi-R6C.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__linux__) && defined(__has_include)
#if __has_include(<rknn_api.h>)
#define HAS_RKNN_API 1
#include <dlfcn.h>
#include <rknn_api.h>
#endif
#endif

extern "C" {

struct SurfacePointsResultC {
    float* xyz;        // length = 3 * count
    float* normals;    // length = 3 * count
    float* intensity;  // length = count
    int32_t count;
};

struct SurfaceMeshResultC {
    float* vertices;   // length = 3 * vertex_count
    float* normals;    // length = 3 * vertex_count
    float* intensity;  // length = vertex_count
    int32_t* indices;  // length = 3 * tri_count
    int32_t vertex_count;
    int32_t tri_count;
};

struct RegPairwiseResultC {
    float transform[16];     // row-major 4x4 rigid transform mapping src -> dst
    float fitness;           // fraction of source ICP points matched within inlier distance
    float inlier_rmse_m;     // RMS Euclidean error of matched inliers (m)
    int32_t inlier_count;    // matched ICP inlier count
    int32_t ransac_inliers;  // global coarse RANSAC inlier count
};

}  // extern "C"

extern "C" void stereo_pc_free_points(SurfacePointsResultC*);
namespace {

inline int64_t clamp_cell_coord(int64_t v) {
    return std::max<int64_t>(-1048576, std::min<int64_t>(1048575, v));
}

inline uint64_t pack_cell_key(int32_t ix, int32_t iy, int32_t iz) {
    const uint64_t ux = static_cast<uint64_t>(clamp_cell_coord(ix) + 1048576) & 0x1FFFFFu;
    const uint64_t uy = static_cast<uint64_t>(clamp_cell_coord(iy) + 1048576) & 0x1FFFFFu;
    const uint64_t uz = static_cast<uint64_t>(clamp_cell_coord(iz) + 1048576) & 0x1FFFFFu;
    return (ux << 42) | (uy << 21) | uz;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct SpatialGrid {
    float inv_cell = 1.0f;
    std::vector<int32_t> order;
    struct Bucket {
        uint64_t key = UINT64_MAX;
        int32_t start = 0;
        int32_t end = 0;
    };
    std::vector<Bucket> table;
    size_t mask = 0;

    void build(const float* xyz, int32_t n, float cell_size) {
        const float cs = std::max(1e-5f, cell_size);
        inv_cell = 1.0f / cs;
        struct Item {
            uint64_t key;
            int32_t idx;
        };
        std::vector<Item> items(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            const float x = xyz[i * 3 + 0];
            const float y = xyz[i * 3 + 1];
            const float z = xyz[i * 3 + 2];
            const int32_t ix = static_cast<int32_t>(std::floor(x * inv_cell));
            const int32_t iy = static_cast<int32_t>(std::floor(y * inv_cell));
            const int32_t iz = static_cast<int32_t>(std::floor(z * inv_cell));
            items[i] = Item{pack_cell_key(ix, iy, iz), i};
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return a.key < b.key;
        });

        order.resize(static_cast<size_t>(n));
        size_t n_runs = 0;
        for (int32_t i = 0; i < n; ++i) {
            order[i] = items[i].idx;
            if (i == 0 || items[i].key != items[i - 1].key) {
                ++n_runs;
            }
        }

        size_t tsize = 16;
        while (tsize < n_runs * 2 + 8) {
            tsize <<= 1;
        }
        table.assign(tsize, Bucket{});
        mask = tsize - 1;

        int32_t run_start = 0;
        for (int32_t i = 1; i <= n; ++i) {
            if (i == n || items[i].key != items[run_start].key) {
                const uint64_t k = items[run_start].key;
                size_t slot = static_cast<size_t>(splitmix64(k)) & mask;
                while (table[slot].key != UINT64_MAX) {
                    slot = (slot + 1) & mask;
                }
                table[slot] = Bucket{k, run_start, i};
                run_start = i;
            }
        }
    }

    inline std::pair<int32_t, int32_t> find(int32_t ix, int32_t iy, int32_t iz) const {
        const uint64_t k = pack_cell_key(ix, iy, iz);
        size_t slot = static_cast<size_t>(splitmix64(k)) & mask;
        for (;;) {
            const Bucket& b = table[slot];
            if (b.key == k) {
                return {b.start, b.end};
            }
            if (b.key == UINT64_MAX) {
                return {0, 0};
            }
            slot = (slot + 1) & mask;
        }
    }
};

}  // namespace
