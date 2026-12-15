#include "normals.hpp"
namespace {
inline uint64_t pack_edge_key(int32_t cx, int32_t cy, int32_t cz, int32_t axis) {
    const auto clamp20 = [](int64_t v) -> uint64_t {
        const int64_t c = std::max<int64_t>(-524288, std::min<int64_t>(524287, v));
        return static_cast<uint64_t>(c + 524288) & 0xFFFFFu;
    };
    const uint64_t ux = clamp20(cx);
    const uint64_t uy = clamp20(cy);
    const uint64_t uz = clamp20(cz);
    return (ux << 42) | (uy << 22) | (uz << 2) | static_cast<uint64_t>(axis & 3);
}

static const uint16_t MC_EDGE_TABLE[256] = {
    0x000, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c, 0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x099, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c, 0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x033, 0x13a, 0x636, 0x73f, 0x435, 0x53c, 0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0x0aa, 0x7a6, 0x6af, 0x5a5, 0x4ac, 0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x066, 0x16f, 0x265, 0x36c, 0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0x0ff, 0x3f5, 0x2fc, 0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x055, 0x15c, 0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0x0cc, 0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc, 0x0cc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c, 0x15c, 0x055, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc, 0x2fc, 0x3f5, 0x0ff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c, 0x36c, 0x265, 0x16f, 0x066, 0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac, 0x4ac, 0x5a5, 0x6af, 0x7a6, 0x0aa, 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c, 0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x033, 0x339, 0x230,
    0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c, 0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x099, 0x190,
    0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c, 0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x000
};
static const int8_t MC_TRI_TABLE[256][16] = {
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 8, 1, 8, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 2, 1,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 0, 9, 2, 9,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9,10, 2, 9, 2, 3, 9, 3, 8,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2,11, 0,11, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11, 1, 0, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 8, 9, 1, 8, 1, 2, 8, 2,11,-1,-1,-1,-1,-1,-1,-1},
    { 3, 1,10, 3,10,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11, 8, 0,11, 0, 1,11, 1,10,-1,-1,-1,-1,-1,-1,-1},
    {10,11, 3,10, 3, 0,10, 0, 9,-1,-1,-1,-1,-1,-1,-1},
    { 8, 9,10, 8,10,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 7, 4, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 7, 0, 7, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 9, 7, 4, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 7, 4, 3, 4, 9, 3, 9, 1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1,10, 7, 4, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 7, 0, 7, 4, 2, 1,10,-1,-1,-1,-1,-1,-1,-1},
    { 2, 0, 9, 2, 9,10, 7, 4, 8,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3, 7, 2, 7, 4, 2, 4, 9, 2, 9,10,-1,-1,-1,-1},
    { 3, 2,11, 7, 4, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2,11, 0,11, 7, 0, 7, 4,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11, 1, 0, 9, 7, 4, 8,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,11, 1,11, 7, 1, 7, 4, 1, 4, 9,-1,-1,-1,-1},
    { 3, 1,10, 3,10,11, 7, 4, 8,-1,-1,-1,-1,-1,-1,-1},
    { 1,10,11, 1,11, 7, 1, 7, 4, 1, 4, 0,-1,-1,-1,-1},
    {10,11, 3,10, 3, 0,10, 0, 9, 7, 4, 8,-1,-1,-1,-1},
    {10,11, 7,10, 7, 4,10, 4, 9,-1,-1,-1,-1,-1,-1,-1},
    { 4, 5, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 4, 5, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 4, 1, 4, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 8, 1, 8, 4, 1, 4, 5,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1,10, 4, 5, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 2, 1,10, 4, 5, 9,-1,-1,-1,-1,-1,-1,-1},
    { 0, 4, 5, 0, 5,10, 0,10, 2,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3, 8, 2, 8, 4, 2, 4, 5, 2, 5,10,-1,-1,-1,-1},
    { 3, 2,11, 4, 5, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2,11, 0,11, 8, 4, 5, 9,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11, 1, 0, 4, 1, 4, 5,-1,-1,-1,-1,-1,-1,-1},
    { 2,11, 8, 2, 8, 4, 2, 4, 5, 2, 5, 1,-1,-1,-1,-1},
    { 3, 1,10, 3,10,11, 4, 5, 9,-1,-1,-1,-1,-1,-1,-1},
    {11, 8, 0,11, 0, 1,11, 1,10, 4, 5, 9,-1,-1,-1,-1},
    { 3, 0, 4, 3, 4, 5, 3, 5,10, 3,10,11,-1,-1,-1,-1},
    {11, 8, 4,11, 4, 5,11, 5,10,-1,-1,-1,-1,-1,-1,-1},
    { 7, 5, 9, 7, 9, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 7, 5, 9, 7, 9, 0, 7, 0, 3,-1,-1,-1,-1,-1,-1,-1},
    { 5, 1, 0, 5, 0, 8, 5, 8, 7,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 7, 1, 7, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1,10, 7, 5, 9, 7, 9, 8,-1,-1,-1,-1,-1,-1,-1},
    { 7, 5, 9, 7, 9, 0, 7, 0, 3, 2, 1,10,-1,-1,-1,-1},
    { 8, 7, 5, 8, 5,10, 8,10, 2, 8, 2, 0,-1,-1,-1,-1},
    { 7, 5,10, 7,10, 2, 7, 2, 3,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11, 7, 5, 9, 7, 9, 8,-1,-1,-1,-1,-1,-1,-1},
    {11, 7, 5,11, 5, 9,11, 9, 0,11, 0, 2,-1,-1,-1,-1},
    { 3, 2,11, 5, 1, 0, 5, 0, 8, 5, 8, 7,-1,-1,-1,-1},
    { 5, 1, 2, 5, 2,11, 5,11, 7,-1,-1,-1,-1,-1,-1,-1},
    { 3, 1,10, 3,10,11, 7, 5, 9, 7, 9, 8,-1,-1,-1,-1},
    {11, 7, 5,11, 5, 9,11, 9, 0,11, 0, 1,11, 1,10,-1},
    { 5,10,11, 5,11, 3, 5, 3, 0, 5, 0, 8, 5, 8, 7,-1},
    { 7, 5,10, 7,10,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 5, 6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 5, 6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 9, 5, 6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 8, 1, 8, 9, 5, 6,10,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1, 5, 2, 5, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 2, 1, 5, 2, 5, 6,-1,-1,-1,-1,-1,-1,-1},
    { 2, 0, 9, 2, 9, 5, 2, 5, 6,-1,-1,-1,-1,-1,-1,-1},
    { 3, 8, 9, 3, 9, 5, 3, 5, 6, 3, 6, 2,-1,-1,-1,-1},
    { 3, 2,11, 5, 6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2,11, 0,11, 8, 5, 6,10,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11, 1, 0, 9, 5, 6,10,-1,-1,-1,-1,-1,-1,-1},
    { 8, 9, 1, 8, 1, 2, 8, 2,11, 5, 6,10,-1,-1,-1,-1},
    { 1, 5, 6, 1, 6,11, 1,11, 3,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 5, 0, 5, 6, 0, 6,11, 0,11, 8,-1,-1,-1,-1},
    { 3, 0, 9, 3, 9, 5, 3, 5, 6, 3, 6,11,-1,-1,-1,-1},
    { 8, 9, 5, 8, 5, 6, 8, 6,11,-1,-1,-1,-1,-1,-1,-1},
    { 7, 4, 8, 5, 6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 7, 0, 7, 4, 5, 6,10,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 9, 7, 4, 8, 5, 6,10,-1,-1,-1,-1,-1,-1,-1},
    { 3, 7, 4, 3, 4, 9, 3, 9, 1, 5, 6,10,-1,-1,-1,-1},
    { 2, 1, 5, 2, 5, 6, 7, 4, 8,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 7, 0, 7, 4, 2, 1, 5, 2, 5, 6,-1,-1,-1,-1},
    { 2, 0, 9, 2, 9, 5, 2, 5, 6, 7, 4, 8,-1,-1,-1,-1},
    { 2, 3, 7, 2, 7, 4, 2, 4, 9, 2, 9, 5, 2, 5, 6,-1},
    { 3, 2,11, 7, 4, 8, 5, 6,10,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2,11, 0,11, 7, 0, 7, 4, 5, 6,10,-1,-1,-1,-1},
    { 3, 2,11, 1, 0, 9, 7, 4, 8, 5, 6,10,-1,-1,-1,-1},
    { 1, 2,11, 1,11, 7, 1, 7, 4, 1, 4, 9, 5, 6,10,-1},
    { 1, 5, 6, 1, 6,11, 1,11, 3, 7, 4, 8,-1,-1,-1,-1},
    { 0, 1, 5, 0, 5, 6, 0, 6,11, 0,11, 7, 0, 7, 4,-1},
    { 3, 0, 9, 3, 9, 5, 3, 5, 6, 3, 6,11, 7, 4, 8,-1},
    { 7, 4, 9, 7, 9, 5, 7, 5, 6, 7, 6,11,-1,-1,-1,-1},
    { 4, 6,10, 4,10, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 4, 6,10, 4,10, 9,-1,-1,-1,-1,-1,-1,-1},
    { 4, 6,10, 4,10, 1, 4, 1, 0,-1,-1,-1,-1,-1,-1,-1},
    { 8, 4, 6, 8, 6,10, 8,10, 1, 8, 1, 3,-1,-1,-1,-1},
    { 6, 2, 1, 6, 1, 9, 6, 9, 4,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 6, 2, 1, 6, 1, 9, 6, 9, 4,-1,-1,-1,-1},
    { 2, 0, 4, 2, 4, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 6, 2, 3, 6, 3, 8, 6, 8, 4,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11, 4, 6,10, 4,10, 9,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2,11, 0,11, 8, 4, 6,10, 4,10, 9,-1,-1,-1,-1},
    { 3, 2,11, 4, 6,10, 4,10, 1, 4, 1, 0,-1,-1,-1,-1},
    { 8, 4, 6, 8, 6,10, 8,10, 1, 8, 1, 2, 8, 2,11,-1},
    { 9, 4, 6, 9, 6,11, 9,11, 3, 9, 3, 1,-1,-1,-1,-1},
    { 6,11, 8, 6, 8, 0, 6, 0, 1, 6, 1, 9, 6, 9, 4,-1},
    { 4, 6,11, 4,11, 3, 4, 3, 0,-1,-1,-1,-1,-1,-1,-1},
    { 4, 6,11, 4,11, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 8, 7, 9, 7, 6, 9, 6,10,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 7, 0, 7, 6, 0, 6,10, 0,10, 9,-1,-1,-1,-1},
    { 1, 0, 8, 1, 8, 7, 1, 7, 6, 1, 6,10,-1,-1,-1,-1},
    { 3, 7, 6, 3, 6,10, 3,10, 1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 9, 8, 1, 8, 7, 1, 7, 6, 1, 6, 2,-1,-1,-1,-1},
    { 7, 6, 2, 7, 2, 1, 7, 1, 9, 7, 9, 0, 7, 0, 3,-1},
    { 2, 0, 8, 2, 8, 7, 2, 7, 6,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3, 7, 2, 7, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11, 9, 8, 7, 9, 7, 6, 9, 6,10,-1,-1,-1,-1},
    { 0, 2,11, 0,11, 7, 0, 7, 6, 0, 6,10, 0,10, 9,-1},
    { 3, 2,11, 1, 0, 8, 1, 8, 7, 1, 7, 6, 1, 6,10,-1},
    { 1, 2,11, 1,11, 7, 1, 7, 6, 1, 6,10,-1,-1,-1,-1},
    { 1, 9, 8, 1, 8, 7, 1, 7, 6, 1, 6,11, 1,11, 3,-1},
    { 0, 1, 9, 7, 6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 8, 3, 8, 7, 3, 7, 6, 3, 6,11,-1,-1,-1,-1},
    { 7, 6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 6, 7,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 6, 7,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 9, 6, 7,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 8, 1, 8, 9, 6, 7,11,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1,10, 6, 7,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 2, 1,10, 6, 7,11,-1,-1,-1,-1,-1,-1,-1},
    { 2, 0, 9, 2, 9,10, 6, 7,11,-1,-1,-1,-1,-1,-1,-1},
    { 9,10, 2, 9, 2, 3, 9, 3, 8, 6, 7,11,-1,-1,-1,-1},
    { 3, 2, 6, 3, 6, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 6, 7, 2, 7, 8, 2, 8, 0,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2, 6, 3, 6, 7, 1, 0, 9,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2, 6, 1, 6, 7, 1, 7, 8, 1, 8, 9,-1,-1,-1,-1},
    { 3, 1,10, 3,10, 6, 3, 6, 7,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1,10, 0,10, 6, 0, 6, 7, 0, 7, 8,-1,-1,-1,-1},
    { 0, 9,10, 0,10, 6, 0, 6, 7, 0, 7, 3,-1,-1,-1,-1},
    { 9,10, 6, 9, 6, 7, 9, 7, 8,-1,-1,-1,-1,-1,-1,-1},
    { 6, 4, 8, 6, 8,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 0, 3, 4, 3,11, 4,11, 6,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 9, 6, 4, 8, 6, 8,11,-1,-1,-1,-1,-1,-1,-1},
    {11, 6, 4,11, 4, 9,11, 9, 1,11, 1, 3,-1,-1,-1,-1},
    { 2, 1,10, 6, 4, 8, 6, 8,11,-1,-1,-1,-1,-1,-1,-1},
    { 4, 0, 3, 4, 3,11, 4,11, 6, 2, 1,10,-1,-1,-1,-1},
    { 2, 0, 9, 2, 9,10, 6, 4, 8, 6, 8,11,-1,-1,-1,-1},
    { 4, 9,10, 4,10, 2, 4, 2, 3, 4, 3,11, 4,11, 6,-1},
    { 6, 4, 8, 6, 8, 3, 6, 3, 2,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2, 6, 0, 6, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 6, 4, 8, 6, 8, 3, 6, 3, 2, 1, 0, 9,-1,-1,-1,-1},
    { 6, 4, 9, 6, 9, 1, 6, 1, 2,-1,-1,-1,-1,-1,-1,-1},
    {10, 6, 4,10, 4, 8,10, 8, 3,10, 3, 1,-1,-1,-1,-1},
    { 4, 0, 1, 4, 1,10, 4,10, 6,-1,-1,-1,-1,-1,-1,-1},
    {10, 6, 4,10, 4, 8,10, 8, 3,10, 3, 0,10, 0, 9,-1},
    { 6, 4, 9, 6, 9,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 5, 9, 6, 7,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 4, 5, 9, 6, 7,11,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 4, 1, 4, 5, 6, 7,11,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 8, 1, 8, 4, 1, 4, 5, 6, 7,11,-1,-1,-1,-1},
    { 2, 1,10, 4, 5, 9, 6, 7,11,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 2, 1,10, 4, 5, 9, 6, 7,11,-1,-1,-1,-1},
    { 0, 4, 5, 0, 5,10, 0,10, 2, 6, 7,11,-1,-1,-1,-1},
    { 2, 3, 8, 2, 8, 4, 2, 4, 5, 2, 5,10, 6, 7,11,-1},
    { 3, 2, 6, 3, 6, 7, 4, 5, 9,-1,-1,-1,-1,-1,-1,-1},
    { 2, 6, 7, 2, 7, 8, 2, 8, 0, 4, 5, 9,-1,-1,-1,-1},
    { 3, 2, 6, 3, 6, 7, 1, 0, 4, 1, 4, 5,-1,-1,-1,-1},
    { 1, 2, 6, 1, 6, 7, 1, 7, 8, 1, 8, 4, 1, 4, 5,-1},
    { 3, 1,10, 3,10, 6, 3, 6, 7, 4, 5, 9,-1,-1,-1,-1},
    { 0, 1,10, 0,10, 6, 0, 6, 7, 0, 7, 8, 4, 5, 9,-1},
    { 3, 0, 4, 3, 4, 5, 3, 5,10, 3,10, 6, 3, 6, 7,-1},
    { 4, 5,10, 4,10, 6, 4, 6, 7, 4, 7, 8,-1,-1,-1,-1},
    { 8,11, 6, 8, 6, 5, 8, 5, 9,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3,11, 0,11, 6, 0, 6, 5, 0, 5, 9,-1,-1,-1,-1},
    { 0, 8,11, 0,11, 6, 0, 6, 5, 0, 5, 1,-1,-1,-1,-1},
    { 1, 3,11, 1,11, 6, 1, 6, 5,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1,10, 8,11, 6, 8, 6, 5, 8, 5, 9,-1,-1,-1,-1},
    { 0, 3,11, 0,11, 6, 0, 6, 5, 0, 5, 9, 2, 1,10,-1},
    { 0, 8,11, 0,11, 6, 0, 6, 5, 0, 5,10, 0,10, 2,-1},
    { 2, 3,11, 2,11, 6, 2, 6, 5, 2, 5,10,-1,-1,-1,-1},
    { 3, 2, 6, 3, 6, 5, 3, 5, 9, 3, 9, 8,-1,-1,-1,-1},
    { 2, 6, 5, 2, 5, 9, 2, 9, 0,-1,-1,-1,-1,-1,-1,-1},
    { 6, 5, 1, 6, 1, 0, 6, 0, 8, 6, 8, 3, 6, 3, 2,-1},
    { 1, 2, 6, 1, 6, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 1,10, 3,10, 6, 3, 6, 5, 3, 5, 9, 3, 9, 8,-1},
    { 0, 1,10, 0,10, 6, 0, 6, 5, 0, 5, 9,-1,-1,-1,-1},
    { 3, 0, 8, 6, 5,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 6, 5,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 5, 7,11, 5,11,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 5, 7,11, 5,11,10,-1,-1,-1,-1,-1,-1,-1},
    { 1, 0, 9, 5, 7,11, 5,11,10,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 8, 1, 8, 9, 5, 7,11, 5,11,10,-1,-1,-1,-1},
    { 5, 7,11, 5,11, 2, 5, 2, 1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8, 5, 7,11, 5,11, 2, 5, 2, 1,-1,-1,-1,-1},
    { 9, 5, 7, 9, 7,11, 9,11, 2, 9, 2, 0,-1,-1,-1,-1},
    { 9, 5, 7, 9, 7,11, 9,11, 2, 9, 2, 3, 9, 3, 8,-1},
    { 7, 3, 2, 7, 2,10, 7,10, 5,-1,-1,-1,-1,-1,-1,-1},
    {10, 5, 7,10, 7, 8,10, 8, 0,10, 0, 2,-1,-1,-1,-1},
    { 7, 3, 2, 7, 2,10, 7,10, 5, 1, 0, 9,-1,-1,-1,-1},
    { 7, 8, 9, 7, 9, 1, 7, 1, 2, 7, 2,10, 7,10, 5,-1},
    { 3, 1, 5, 3, 5, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 5, 7, 8, 5, 8, 0, 5, 0, 1,-1,-1,-1,-1,-1,-1,-1},
    { 7, 3, 0, 7, 0, 9, 7, 9, 5,-1,-1,-1,-1,-1,-1,-1},
    { 5, 7, 8, 5, 8, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,10, 5,11, 5, 4,11, 4, 8,-1,-1,-1,-1,-1,-1,-1},
    { 3,11,10, 3,10, 5, 3, 5, 4, 3, 4, 0,-1,-1,-1,-1},
    { 1, 0, 9,11,10, 5,11, 5, 4,11, 4, 8,-1,-1,-1,-1},
    { 3,11,10, 3,10, 5, 3, 5, 4, 3, 4, 9, 3, 9, 1,-1},
    { 2, 1, 5, 2, 5, 4, 2, 4, 8, 2, 8,11,-1,-1,-1,-1},
    { 5, 4, 0, 5, 0, 3, 5, 3,11, 5,11, 2, 5, 2, 1,-1},
    { 2, 0, 9, 2, 9, 5, 2, 5, 4, 2, 4, 8, 2, 8,11,-1},
    { 2, 3,11, 5, 4, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,10, 3,10, 5, 3, 5, 4, 3, 4, 8,-1,-1,-1,-1},
    { 0, 2,10, 0,10, 5, 0, 5, 4,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,10, 3,10, 5, 3, 5, 4, 3, 4, 8, 1, 0, 9,-1},
    { 1, 2,10, 1,10, 5, 1, 5, 4, 1, 4, 9,-1,-1,-1,-1},
    { 1, 5, 4, 1, 4, 8, 1, 8, 3,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 5, 0, 5, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 9, 3, 9, 5, 3, 5, 4, 3, 4, 8,-1,-1,-1,-1},
    { 5, 4, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10, 9, 4,10, 4, 7,10, 7,11,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8,10, 9, 4,10, 4, 7,10, 7,11,-1,-1,-1,-1},
    { 1, 0, 4, 1, 4, 7, 1, 7,11, 1,11,10,-1,-1,-1,-1},
    { 1, 3, 8, 1, 8, 4, 1, 4, 7, 1, 7,11, 1,11,10,-1},
    { 2, 1, 9, 2, 9, 4, 2, 4, 7, 2, 7,11,-1,-1,-1,-1},
    { 0, 3, 8, 2, 1, 9, 2, 9, 4, 2, 4, 7, 2, 7,11,-1},
    { 0, 4, 7, 0, 7,11, 0,11, 2,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3, 8, 2, 8, 4, 2, 4, 7, 2, 7,11,-1,-1,-1,-1},
    { 2,10, 9, 2, 9, 4, 2, 4, 7, 2, 7, 3,-1,-1,-1,-1},
    { 2,10, 9, 2, 9, 4, 2, 4, 7, 2, 7, 8, 2, 8, 0,-1},
    { 4, 7, 3, 4, 3, 2, 4, 2,10, 4,10, 1, 4, 1, 0,-1},
    { 1, 2,10, 4, 7, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 1, 9, 3, 9, 4, 3, 4, 7,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 9, 0, 9, 4, 0, 4, 7, 0, 7, 8,-1,-1,-1,-1},
    { 3, 0, 4, 3, 4, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 7, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 8,11, 9,11,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10, 9, 0,10, 0, 3,10, 3,11,-1,-1,-1,-1,-1,-1,-1},
    {11,10, 1,11, 1, 0,11, 0, 8,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3,11, 1,11,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 8,11, 2, 8, 2, 1, 8, 1, 9,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3,11, 0,11, 2, 0, 2, 1, 0, 1, 9,-1,-1,-1,-1},
    { 2, 0, 8, 2, 8,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 8, 3, 9, 3, 2, 9, 2,10,-1,-1,-1,-1,-1,-1,-1},
    { 0, 2,10, 0,10, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,10, 3,10, 1, 3, 1, 0, 3, 0, 8,-1,-1,-1,-1},
    { 1, 2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 1, 9, 3, 9, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1}
};

}  // namespace

extern "C" {

int32_t stereo_pc_estimate_normals(
    const float* xyz,
    int32_t n,
    float radius_m,
    int32_t smooth_iters,
    int32_t num_threads,
    float* out_xyz,
    float* out_normals
) {
    if (!xyz || !out_normals || n <= 0 || radius_m <= 0.0f) {
        return -1;
    }
    const int32_t nw = std::max(1, std::min(n, num_threads > 0 ? num_threads : 8));
    std::vector<float> work_xyz(xyz, xyz + static_cast<size_t>(n) * 3);
    SpatialGrid grid;
    grid.build(work_xyz.data(), n, radius_m);

    std::vector<float> planarity;
    compute_pca_normals_pass(work_xyz.data(), n, grid, radius_m, nw, out_normals, planarity);
    orient_normals_bfs(work_xyz.data(), n, grid, radius_m, planarity, out_normals);

    if (smooth_iters > 0) {
        const float r2 = radius_m * radius_m;
        const float sigma_s = radius_m * 0.5f;
        const float sigma_r = radius_m * 0.25f;
        const float inv_2ss2 = 0.5f / std::max(1e-10f, sigma_s * sigma_s);
        const float inv_2sr2 = 0.5f / std::max(1e-10f, sigma_r * sigma_r);
        const float max_shift = radius_m * 0.40f;
        std::vector<float> next_xyz(static_cast<size_t>(n) * 3);

        for (int32_t it = 0; it < smooth_iters; ++it) {
            std::atomic<int32_t> next_idx{0};
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nw));
            for (int32_t tid = 0; tid < nw; ++tid) {
                pool.emplace_back([&]() {
                    for (;;) {
                        const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n) break;
                        const float x = work_xyz[i * 3 + 0], y = work_xyz[i * 3 + 1], z = work_xyz[i * 3 + 2];
                        const float nx = out_normals[i * 3 + 0], ny = out_normals[i * 3 + 1], nz = out_normals[i * 3 + 2];
                        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                            next_xyz[i * 3 + 0] = x; next_xyz[i * 3 + 1] = y; next_xyz[i * 3 + 2] = z;
                            continue;
                        }
                        const int32_t cx = static_cast<int32_t>(std::floor(x * grid.inv_cell));
                        const int32_t cy = static_cast<int32_t>(std::floor(y * grid.inv_cell));
                        const int32_t cz = static_cast<int32_t>(std::floor(z * grid.inv_cell));
                        double h_acc = 0.0, w_acc = 0.0;
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            for (int32_t dy = -1; dy <= 1; ++dy) {
                                for (int32_t dz = -1; dz <= 1; ++dz) {
                                    const auto [s, e] = grid.find(cx + dx, cy + dy, cz + dz);
                                    for (int32_t p = s; p < e; ++p) {
                                        const int32_t j = grid.order[p];
                                        const float ex = work_xyz[j * 3 + 0] - x;
                                        const float ey = work_xyz[j * 3 + 1] - y;
                                        const float ez = work_xyz[j * 3 + 2] - z;
                                        const float d2 = ex * ex + ey * ey + ez * ez;
                                        if (d2 > r2) continue;
                                        const float hj = nx * ex + ny * ey + nz * ez;
                                        const double w = std::exp(-static_cast<double>(d2 * inv_2ss2 + hj * hj * inv_2sr2));
                                        h_acc += w * hj;
                                        w_acc += w;
                                    }
                                }
                            }
                        }
                        float shift = (w_acc > 1e-9) ? static_cast<float>(h_acc / w_acc) : 0.0f;
                        shift = std::max(-max_shift, std::min(max_shift, shift));
                        next_xyz[i * 3 + 0] = x + nx * shift;
                        next_xyz[i * 3 + 1] = y + ny * shift;
                        next_xyz[i * 3 + 2] = z + nz * shift;
                    }
                });
            }
            for (auto& th : pool) th.join();
            work_xyz.swap(next_xyz);
            grid.build(work_xyz.data(), n, radius_m);
        }

        // Refresh normals on denoised points preserving previous orientation
        std::vector<float> old_normals(out_normals, out_normals + static_cast<size_t>(n) * 3);
        compute_pca_normals_pass(work_xyz.data(), n, grid, radius_m, nw, out_normals, planarity);
        for (int32_t i = 0; i < n; ++i) {
            const float dt =
                out_normals[i * 3 + 0] * old_normals[i * 3 + 0] +
                out_normals[i * 3 + 1] * old_normals[i * 3 + 1] +
                out_normals[i * 3 + 2] * old_normals[i * 3 + 2];
            if (dt < 0.0f) {
                out_normals[i * 3 + 0] = -out_normals[i * 3 + 0];
                out_normals[i * 3 + 1] = -out_normals[i * 3 + 1];
                out_normals[i * 3 + 2] = -out_normals[i * 3 + 2];
            }
        }
    }
    if (out_xyz) {
        std::memcpy(out_xyz, work_xyz.data(), static_cast<size_t>(n) * 3 * sizeof(float));
    }
    return 0;
}

int32_t stereo_pc_upsample_rimls(
    const float* xyz,
    const float* normals,
    const float* intensity,
    int32_t n,
    float target_spacing_m,
    float support_radius_m,
    float edge_sigma_m,
    int32_t max_out_points,
    int32_t num_threads,
    SurfacePointsResultC* out_res
) {
    if (!xyz || !normals || !out_res || n <= 0 || target_spacing_m <= 0.0f || support_radius_m <= 0.0f) {
        return -1;
    }
    std::memset(out_res, 0, sizeof(SurfacePointsResultC));
    const int32_t nw = std::max(1, std::min(n, num_threads > 0 ? num_threads : 8));

    SpatialGrid supp_grid;
    supp_grid.build(xyz, n, support_radius_m);

    // Occupied voxel grid at target_spacing_m to skip regions that are already dense
    SpatialGrid occ_grid;
    occ_grid.build(xyz, n, target_spacing_m);
    const float inv_sp = occ_grid.inv_cell;
    auto is_occ = [&](float px, float py, float pz) -> bool {
        const int32_t vx = static_cast<int32_t>(std::floor(px * inv_sp));
        const int32_t vy = static_cast<int32_t>(std::floor(py * inv_sp));
        const int32_t vz = static_cast<int32_t>(std::floor(pz * inv_sp));
        const auto [s, e] = occ_grid.find(vx, vy, vz);
        return s < e;
    };

    const float min_chord = target_spacing_m * 1.35f;
    const float min_chord2 = min_chord * min_chord;
    const float max_chord2 = support_radius_m * support_radius_m;

    struct SeedCand {
        uint64_t vkey;
        float x, y, z;
        float nx, ny, nz;
        float inten;
    };

    std::vector<std::vector<SeedCand>> thread_seeds(static_cast<size_t>(nw));
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&, tid]() {
            struct CandNb {
                float d2;
                int32_t j;
                float vx, vy, vz;
            };
            std::vector<CandNb> cands;
            cands.reserve(64);
            std::vector<float> dir_x, dir_y, dir_z;
            dir_x.reserve(8); dir_y.reserve(8); dir_z.reserve(8);
            auto& out_vec = thread_seeds[tid];

            for (;;) {
                const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                const float xi = xyz[i * 3 + 0], yi = xyz[i * 3 + 1], zi = xyz[i * 3 + 2];
                const float nxi = normals[i * 3 + 0], nyi = normals[i * 3 + 1], nzi = normals[i * 3 + 2];
                if (!std::isfinite(xi) || !std::isfinite(yi) || !std::isfinite(zi)) continue;
                const float ii = intensity ? intensity[i] : 128.0f;

                const int32_t cx = static_cast<int32_t>(std::floor(xi * supp_grid.inv_cell));
                const int32_t cy = static_cast<int32_t>(std::floor(yi * supp_grid.inv_cell));
                const int32_t cz = static_cast<int32_t>(std::floor(zi * supp_grid.inv_cell));
                cands.clear();
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            const auto [s, e] = supp_grid.find(cx + dx, cy + dy, cz + dz);
                            for (int32_t p = s; p < e; ++p) {
                                const int32_t j = supp_grid.order[p];
                                if (j <= i) continue;  // Process each pair once
                                const float ex = xyz[j * 3 + 0] - xi;
                                const float ey = xyz[j * 3 + 1] - yi;
                                const float ez = xyz[j * 3 + 2] - zi;
                                const float d2 = ex * ex + ey * ey + ez * ez;
                                if (d2 < min_chord2 || d2 > max_chord2) continue;
                                const float dt_n = nxi * normals[j * 3 + 0] + nyi * normals[j * 3 + 1] + nzi * normals[j * 3 + 2];
                                if (dt_n < 0.60f) continue;
                                const float d = std::sqrt(d2);
                                const float h_i = std::fabs(ex * nxi + ey * nyi + ez * nzi);
                                const float h_j = std::fabs(ex * normals[j * 3 + 0] + ey * normals[j * 3 + 1] + ez * normals[j * 3 + 2]);
                                if (h_i > 0.35f * d || h_j > 0.35f * d) continue;
                                cands.push_back(CandNb{d2, j, ex / d, ey / d, ez / d});
                            }
                        }
                    }
                }
                if (cands.empty()) continue;
                std::sort(cands.begin(), cands.end(), [](const CandNb& a, const CandNb& b) {
                    return a.d2 < b.d2;
                });
                dir_x.clear(); dir_y.clear(); dir_z.clear();
                for (const CandNb& c : cands) {
                    bool covered = false;
                    for (size_t k = 0; k < dir_x.size(); ++k) {
                        if (c.vx * dir_x[k] + c.vy * dir_y[k] + c.vz * dir_z[k] > 0.72f) {
                            covered = true;
                            break;
                        }
                    }
                    if (covered) continue;
                    dir_x.push_back(c.vx); dir_y.push_back(c.vy); dir_z.push_back(c.vz);
                    const float d = std::sqrt(c.d2);
                    const int32_t steps = std::min(12, std::max(2, static_cast<int32_t>(std::floor(d / target_spacing_m))));
                    const int32_t j = c.j;
                    const float xj = xyz[j * 3 + 0], yj = xyz[j * 3 + 1], zj = xyz[j * 3 + 2];
                    const float nxj = normals[j * 3 + 0], nyj = normals[j * 3 + 1], nzj = normals[j * 3 + 2];
                    const float ij = intensity ? intensity[j] : 128.0f;
                    for (int32_t s = 1; s < steps; ++s) {
                        const float t = static_cast<float>(s) / static_cast<float>(steps);
                        const float qx = xi + (xj - xi) * t;
                        const float qy = yi + (yj - yi) * t;
                        const float qz = zi + (zj - zi) * t;
                        if (is_occ(qx, qy, qz)) continue;
                        float qnx = nxi + (nxj - nxi) * t;
                        float qny = nyi + (nyj - nyi) * t;
                        float qnz = nzi + (nzj - nzi) * t;
                        const float nlen = std::max(1e-6f, std::sqrt(qnx * qnx + qny * qny + qnz * qnz));
                        qnx /= nlen; qny /= nlen; qnz /= nlen;
                        const uint64_t vk = pack_cell_key(
                            static_cast<int32_t>(std::floor(qx * inv_sp)),
                            static_cast<int32_t>(std::floor(qy * inv_sp)),
                            static_cast<int32_t>(std::floor(qz * inv_sp))
                        );
                        out_vec.push_back(SeedCand{vk, qx, qy, qz, qnx, qny, qnz, ii + (ij - ii) * t});
                    }
                    if (dir_x.size() >= 6) break;
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    size_t total_raw_seeds = 0;
    for (const auto& v : thread_seeds) total_raw_seeds += v.size();
    std::vector<SeedCand> seeds;
    seeds.reserve(total_raw_seeds);
    for (auto& v : thread_seeds) {
        seeds.insert(seeds.end(), v.begin(), v.end());
        std::vector<SeedCand>().swap(v);
    }
    std::sort(seeds.begin(), seeds.end(), [](const SeedCand& a, const SeedCand& b) {
        return a.vkey < b.vkey;
    });

    // Deduplicate candidate seeds per empty target voxel BEFORE expensive RIMLS projection
    std::vector<SeedCand> uniq_seeds;
    uniq_seeds.reserve(seeds.size() / 2 + 16);
    for (size_t i = 0; i < seeds.size(); ++i) {
        if (i == 0 || seeds[i].vkey != seeds[i - 1].vkey) {
            uniq_seeds.push_back(seeds[i]);
        }
    }
    std::vector<SeedCand>().swap(seeds);

    const int32_t max_new = (max_out_points > n) ? (max_out_points - n) : (n * 4);
    if (static_cast<int32_t>(uniq_seeds.size()) > max_new && max_new > 0) {
        // Uniformly stride if seed count exceeds cap
        std::vector<SeedCand> trimmed;
        trimmed.reserve(static_cast<size_t>(max_new));
        const double step = static_cast<double>(uniq_seeds.size()) / static_cast<double>(max_new);
        for (int32_t k = 0; k < max_new; ++k) {
            trimmed.push_back(uniq_seeds[static_cast<size_t>(k * step)]);
        }
        uniq_seeds.swap(trimmed);
    }

    // Parallel RIMLS Surface Projection onto smooth Hermite surface with edge-stopping weights
    const int32_t ns = static_cast<int32_t>(uniq_seeds.size());
    std::vector<uint8_t> keep_seed(static_cast<size_t>(ns), 0);
    if (ns > 0) {
        const float sr2 = support_radius_m * support_radius_m;
        const float hs = 0.45f * support_radius_m;
        const float inv_2hs2 = 0.5f / std::max(1e-10f, hs * hs);
        const float inv_2er2 = 0.5f / std::max(1e-10f, edge_sigma_m * edge_sigma_m);
        const float max_disp = 0.55f * support_radius_m;

        next_idx.store(0);
        pool.clear();
        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&]() {
                for (;;) {
                    const int32_t si = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (si >= ns) break;
                    SeedCand s = uniq_seeds[si];
                    const float x0 = s.x, y0 = s.y, z0 = s.z;
                    float x = x0, y = y0, z = z0;
                    float nx = s.nx, ny = s.ny, nz = s.nz;
                    bool ok = true;
                    float final_inten = s.inten;

                    for (int iter = 0; iter < 3; ++iter) {
                        const int32_t cx = static_cast<int32_t>(std::floor(x * supp_grid.inv_cell));
                        const int32_t cy = static_cast<int32_t>(std::floor(y * supp_grid.inv_cell));
                        const int32_t cz = static_cast<int32_t>(std::floor(z * supp_grid.inv_cell));
                        double wsum = 0.0, fsum = 0.0, nx_sum = 0.0, ny_sum = 0.0, nz_sum = 0.0, i_sum = 0.0;
                        int32_t cnt = 0;
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            for (int32_t dy = -1; dy <= 1; ++dy) {
                                for (int32_t dz = -1; dz <= 1; ++dz) {
                                    const auto [ps, pe] = supp_grid.find(cx + dx, cy + dy, cz + dz);
                                    for (int32_t p = ps; p < pe; ++p) {
                                        const int32_t j = supp_grid.order[p];
                                        const float ex = x - xyz[j * 3 + 0];
                                        const float ey = y - xyz[j * 3 + 1];
                                        const float ez = z - xyz[j * 3 + 2];
                                        const float d2 = ex * ex + ey * ey + ez * ez;
                                        if (d2 > sr2) continue;
                                        const float jnx = normals[j * 3 + 0];
                                        const float jny = normals[j * 3 + 1];
                                        const float jnz = normals[j * 3 + 2];
                                        const float dt_n = nx * jnx + ny * jny + nz * jnz;
                                        if (dt_n < 0.35f) continue;
                                        const float signed_h = ex * jnx + ey * jny + ez * jnz;
                                        const double ws = std::exp(-static_cast<double>(d2 * inv_2hs2));
                                        const double wr = std::exp(-static_cast<double>(signed_h * signed_h * inv_2er2));
                                        const double wn = std::exp(-static_cast<double>(1.0f - dt_n) / 0.18);
                                        const double w = ws * wr * wn;
                                        wsum += w;
                                        fsum += w * signed_h;
                                        nx_sum += w * jnx;
                                        ny_sum += w * jny;
                                        nz_sum += w * jnz;
                                        i_sum += w * (intensity ? intensity[j] : 128.0f);
                                        ++cnt;
                                    }
                                }
                            }
                        }
                        if (cnt < 3 || wsum < 1e-6) {
                            ok = false;
                            break;
                        }
                        const double inv_n = 1.0 / std::max(1e-9, std::sqrt(nx_sum * nx_sum + ny_sum * ny_sum + nz_sum * nz_sum));
                        nx = static_cast<float>(nx_sum * inv_n);
                        ny = static_cast<float>(ny_sum * inv_n);
                        nz = static_cast<float>(nz_sum * inv_n);
                        const float step_h = static_cast<float>(fsum / wsum);
                        x -= nx * step_h;
                        y -= ny * step_h;
                        z -= nz * step_h;
                        final_inten = static_cast<float>(i_sum / wsum);
                        const float drift2 = (x - x0) * (x - x0) + (y - y0) * (y - y0) + (z - z0) * (z - z0);
                        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || drift2 > max_disp * max_disp) {
                            ok = false;
                            break;
                        }
                        if (std::fabs(step_h) < 1e-5f) break;
                    }
                    if (ok && !is_occ(x, y, z)) {
                        uniq_seeds[si].x = x; uniq_seeds[si].y = y; uniq_seeds[si].z = z;
                        uniq_seeds[si].nx = nx; uniq_seeds[si].ny = ny; uniq_seeds[si].nz = nz;
                        uniq_seeds[si].inten = final_inten;
                        keep_seed[si] = 1;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    int32_t valid_new = 0;
    for (int32_t i = 0; i < ns; ++i) {
        if (keep_seed[i]) ++valid_new;
    }
    const int32_t total = n + valid_new;
    out_res->xyz = static_cast<float*>(std::malloc(static_cast<size_t>(total) * 3 * sizeof(float)));
    out_res->normals = static_cast<float*>(std::malloc(static_cast<size_t>(total) * 3 * sizeof(float)));
    out_res->intensity = static_cast<float*>(std::malloc(static_cast<size_t>(total) * sizeof(float)));
    out_res->count = total;

    std::memcpy(out_res->xyz, xyz, static_cast<size_t>(n) * 3 * sizeof(float));
    std::memcpy(out_res->normals, normals, static_cast<size_t>(n) * 3 * sizeof(float));
    if (intensity) {
        std::memcpy(out_res->intensity, intensity, static_cast<size_t>(n) * sizeof(float));
    } else {
        for (int32_t i = 0; i < n; ++i) out_res->intensity[i] = 128.0f;
    }
    int32_t widx = n;
    for (int32_t i = 0; i < ns; ++i) {
        if (!keep_seed[i]) continue;
        const SeedCand& s = uniq_seeds[i];
        out_res->xyz[widx * 3 + 0] = s.x;
        out_res->xyz[widx * 3 + 1] = s.y;
        out_res->xyz[widx * 3 + 2] = s.z;
        out_res->normals[widx * 3 + 0] = s.nx;
        out_res->normals[widx * 3 + 1] = s.ny;
        out_res->normals[widx * 3 + 2] = s.nz;
        out_res->intensity[widx] = s.inten;
        ++widx;
    }
    return 0;
}

void stereo_pc_free_points(SurfacePointsResultC* res) {
    if (!res) return;
    std::free(res->xyz);
    std::free(res->normals);
    std::free(res->intensity);
    res->xyz = nullptr;
    res->normals = nullptr;
    res->intensity = nullptr;
    res->count = 0;
}

int32_t stereo_pc_reconstruct_mesh(
    const float* xyz,
    const float* normals,
    const float* intensity,
    int32_t n,
    float voxel_size_m,
    float support_radius_m,
    int32_t taubin_iters,
    int32_t min_island_tris,
    int32_t num_threads,
    SurfaceMeshResultC* out_mesh
) {
    if (!xyz || !normals || !out_mesh || n <= 0 || voxel_size_m <= 0.0f) {
        return -1;
    }
    std::memset(out_mesh, 0, sizeof(SurfaceMeshResultC));
    const int32_t nw = std::max(1, std::min(n, num_threads > 0 ? num_threads : 8));
    const float vox = voxel_size_m;
    const float inv_v = 1.0f / vox;
    const float supp_r = std::max(vox * 2.2f, support_radius_m);

    SpatialGrid grid;
    grid.build(xyz, n, supp_r);

    // Step 1: Collect unique occupied point cubes first, then expand 1-ring (3x3x3) active surface cubes
    struct CubeCoord {
        uint64_t key;
        int32_t ix, iy, iz;
    };
    std::vector<CubeCoord> seed_cubes;
    seed_cubes.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        const float px = xyz[i * 3 + 0], py = xyz[i * 3 + 1], pz = xyz[i * 3 + 2];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
        const int32_t bx = static_cast<int32_t>(std::floor(px * inv_v));
        const int32_t by = static_cast<int32_t>(std::floor(py * inv_v));
        const int32_t bz = static_cast<int32_t>(std::floor(pz * inv_v));
        seed_cubes.push_back(CubeCoord{pack_cell_key(bx, by, bz), bx, by, bz});
    }
    std::sort(seed_cubes.begin(), seed_cubes.end(), [](const CubeCoord& a, const CubeCoord& b) {
        return a.key < b.key;
    });
    seed_cubes.erase(
        std::unique(seed_cubes.begin(), seed_cubes.end(), [](const CubeCoord& a, const CubeCoord& b) {
            return a.key == b.key;
        }),
        seed_cubes.end()
    );

    std::vector<CubeCoord> cubes_raw;
    cubes_raw.reserve(seed_cubes.size() * 27);
    for (const CubeCoord& sc : seed_cubes) {
        for (int32_t dx = -1; dx <= 1; ++dx) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dz = -1; dz <= 1; ++dz) {
                    const int32_t ix = sc.ix + dx, iy = sc.iy + dy, iz = sc.iz + dz;
                    cubes_raw.push_back(CubeCoord{pack_cell_key(ix, iy, iz), ix, iy, iz});
                }
            }
        }
    }
    std::vector<CubeCoord>().swap(seed_cubes);
    std::sort(cubes_raw.begin(), cubes_raw.end(), [](const CubeCoord& a, const CubeCoord& b) {
        return a.key < b.key;
    });
    std::vector<CubeCoord> cubes;
    cubes.reserve(cubes_raw.size() / 4 + 16);
    for (size_t i = 0; i < cubes_raw.size(); ++i) {
        if (i == 0 || cubes_raw[i].key != cubes_raw[i - 1].key) {
            cubes.push_back(cubes_raw[i]);
        }
    }
    std::vector<CubeCoord>().swap(cubes_raw);
    const int32_t n_cubes = static_cast<int32_t>(cubes.size());
    if (n_cubes == 0) return 0;

    // Step 2: Collect unique corners referenced by active cubes
    struct CornerCoord {
        uint64_t key;
        int32_t cx, cy, cz;
    };
    std::vector<CornerCoord> corners_raw;
    corners_raw.reserve(static_cast<size_t>(n_cubes) * 8);
    static const int32_t C_OFF[8][3] = {
        {0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}
    };
    for (int32_t ci = 0; ci < n_cubes; ++ci) {
        const CubeCoord& cc = cubes[ci];
        for (int k = 0; k < 8; ++k) {
            const int32_t cx = cc.ix + C_OFF[k][0];
            const int32_t cy = cc.iy + C_OFF[k][1];
            const int32_t cz = cc.iz + C_OFF[k][2];
            corners_raw.push_back(CornerCoord{pack_cell_key(cx, cy, cz), cx, cy, cz});
        }
    }
    std::sort(corners_raw.begin(), corners_raw.end(), [](const CornerCoord& a, const CornerCoord& b) {
        return a.key < b.key;
    });
    std::vector<CornerCoord> corners;
    corners.reserve(corners_raw.size() / 4 + 16);
    for (size_t i = 0; i < corners_raw.size(); ++i) {
        if (i == 0 || corners_raw[i].key != corners_raw[i - 1].key) {
            corners.push_back(corners_raw[i]);
        }
    }
    std::vector<CornerCoord>().swap(corners_raw);
    const int32_t n_corners = static_cast<int32_t>(corners.size());

    // Open-address lookup from corner packed key -> corner index
    size_t c_tsize = 16;
    while (c_tsize < static_cast<size_t>(n_corners) * 2 + 8) c_tsize <<= 1;
    struct KeyIdxBucket {
        uint64_t key = UINT64_MAX;
        int32_t idx = -1;
    };
    std::vector<KeyIdxBucket> c_table(c_tsize);
    const size_t c_mask = c_tsize - 1;
    for (int32_t i = 0; i < n_corners; ++i) {
        size_t slot = static_cast<size_t>(splitmix64(corners[i].key)) & c_mask;
        while (c_table[slot].key != UINT64_MAX) slot = (slot + 1) & c_mask;
        c_table[slot] = KeyIdxBucket{corners[i].key, i};
    }
    auto find_corner = [&](int32_t cx, int32_t cy, int32_t cz) -> int32_t {
        const uint64_t k = pack_cell_key(cx, cy, cz);
        size_t slot = static_cast<size_t>(splitmix64(k)) & c_mask;
        for (;;) {
            if (c_table[slot].key == k) return c_table[slot].idx;
            if (c_table[slot].key == UINT64_MAX) return -1;
            slot = (slot + 1) & c_mask;
        }
    };

    // Step 3: Evaluate IMLS SDF, interpolated intensity, and validity at every unique corner in parallel
    std::vector<float> corner_sdf(static_cast<size_t>(n_corners), 0.0f);
    std::vector<float> corner_inten(static_cast<size_t>(n_corners), 128.0f);
    std::vector<uint8_t> corner_valid(static_cast<size_t>(n_corners), 0);

    {
        const float sr2 = supp_r * supp_r;
        const float h = 0.55f * supp_r;
        const float inv_2h2 = 0.5f / std::max(1e-10f, h * h);
        const float valid_dist2 = (1.78f * vox) * (1.78f * vox);
        const float max_tan_ext2 = std::max(1.25f * vox, 0.58f * supp_r);
        const float max_tan_ext2_sq = max_tan_ext2 * max_tan_ext2;

        std::atomic<int32_t> next_c{0};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 0; tid < nw; ++tid) {
            pool.emplace_back([&]() {
                for (;;) {
                    const int32_t ci = next_c.fetch_add(1, std::memory_order_relaxed);
                    if (ci >= n_corners) break;
                    const float px = static_cast<float>(corners[ci].cx) * vox;
                    const float py = static_cast<float>(corners[ci].cy) * vox;
                    const float pz = static_cast<float>(corners[ci].cz) * vox;

                    const int32_t gx = static_cast<int32_t>(std::floor(px * grid.inv_cell));
                    const int32_t gy = static_cast<int32_t>(std::floor(py * grid.inv_cell));
                    const int32_t gz = static_cast<int32_t>(std::floor(pz * grid.inv_cell));

                    float dmin2 = std::numeric_limits<float>::infinity();
                    double wsum = 0.0, fsum = 0.0, isum = 0.0;
                    double avgx = 0.0, avgy = 0.0, avgz = 0.0;
                    double nmx = 0.0, nmy = 0.0, nmz = 0.0;
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        for (int32_t dy = -1; dy <= 1; ++dy) {
                            for (int32_t dz = -1; dz <= 1; ++dz) {
                                const auto [s, e] = grid.find(gx + dx, gy + dy, gz + dz);
                                for (int32_t p = s; p < e; ++p) {
                                    const int32_t j = grid.order[p];
                                    const float qx = xyz[j * 3 + 0], qy = xyz[j * 3 + 1], qz = xyz[j * 3 + 2];
                                    const float ex = px - qx, ey = py - qy, ez = pz - qz;
                                    const float d2 = ex * ex + ey * ey + ez * ez;
                                    if (d2 > sr2) continue;
                                    if (d2 < dmin2) dmin2 = d2;
                                    const float nx = normals[j * 3 + 0], ny = normals[j * 3 + 1], nz = normals[j * 3 + 2];
                                    const double w = std::exp(-static_cast<double>(d2 * inv_2h2));
                                    wsum += w;
                                    fsum += w * (ex * nx + ey * ny + ez * nz);
                                    isum += w * (intensity ? intensity[j] : 128.0f);
                                    avgx += w * qx; avgy += w * qy; avgz += w * qz;
                                    nmx += w * nx; nmy += w * ny; nmz += w * nz;
                                }
                            }
                        }
                    }
                    if (wsum <= 1e-8 || dmin2 > valid_dist2) continue;
                    // Trim lateral border flare outside open sheet boundaries via tangent extension check
                    const float nlen = static_cast<float>(std::sqrt(nmx * nmx + nmy * nmy + nmz * nmz));
                    if (nlen < 1e-6f) continue;
                    const float unx = static_cast<float>(nmx / nlen);
                    const float uny = static_cast<float>(nmy / nlen);
                    const float unz = static_cast<float>(nmz / nlen);
                    const float dx_c = px - static_cast<float>(avgx / wsum);
                    const float dy_c = py - static_cast<float>(avgy / wsum);
                    const float dz_c = pz - static_cast<float>(avgz / wsum);
                    const float perp = dx_c * unx + dy_c * uny + dz_c * unz;
                    const float tan2 = (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c) - perp * perp;
                    if (tan2 > max_tan_ext2_sq) continue;

                    corner_sdf[ci] = static_cast<float>(fsum / wsum);
                    corner_inten[ci] = static_cast<float>(isum / wsum);
                    corner_valid[ci] = 1;
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Step 4: Marching Cubes edge intersection + shared edge vertex extraction
    static const int32_t MC_EDGE_VERTS[12][2] = {
        {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
    };
    struct EdgeEmit {
        uint64_t ekey;
        int32_t ca, cb;
        float t;
    };
    std::vector<EdgeEmit> edge_raw;
    edge_raw.reserve(static_cast<size_t>(n_cubes) * 2);

    struct TriEdgeRefs {
        uint64_t e0, e1, e2;
    };
    std::vector<TriEdgeRefs> tri_refs;
    tri_refs.reserve(static_cast<size_t>(n_cubes) * 2);

    for (int32_t qi = 0; qi < n_cubes; ++qi) {
        const CubeCoord& cc = cubes[qi];
        int32_t cids[8];
        float vals[8];
        bool all_ok = true;
        uint32_t mask = 0;
        for (int k = 0; k < 8; ++k) {
            const int32_t cid = find_corner(cc.ix + C_OFF[k][0], cc.iy + C_OFF[k][1], cc.iz + C_OFF[k][2]);
            if (cid < 0 || !corner_valid[cid]) {
                all_ok = false;
                break;
            }
            cids[k] = cid;
            vals[k] = corner_sdf[cid];
            if (vals[k] < 0.0f) mask |= (1u << k);
        }
        if (!all_ok) continue;
        const uint16_t em = MC_EDGE_TABLE[mask];
        if (em == 0) continue;

        uint64_t edge_keys[12];
        for (int ei = 0; ei < 12; ++ei) {
            if ((em & (1u << ei)) == 0) continue;
            const int a = MC_EDGE_VERTS[ei][0], b = MC_EDGE_VERTS[ei][1];
            const int32_t ca = cids[a], cb = cids[b];
            const CornerCoord& pa = corners[ca];
            const CornerCoord& pb = corners[cb];
            int32_t axis = 0, ex = pa.cx, ey = pa.cy, ez = pa.cz;
            if (pa.cx != pb.cx) {
                axis = 0; ex = std::min(pa.cx, pb.cx);
            } else if (pa.cy != pb.cy) {
                axis = 1; ey = std::min(pa.cy, pb.cy);
            } else {
                axis = 2; ez = std::min(pa.cz, pb.cz);
            }
            const uint64_t ek = pack_edge_key(ex, ey, ez, axis);
            edge_keys[ei] = ek;
            const float va = vals[a], vb = vals[b];
            const float denom = vb - va;
            float t = (std::fabs(denom) > 1e-10f) ? (-va / denom) : 0.5f;
            t = std::max(0.0f, std::min(1.0f, t));
            edge_raw.push_back(EdgeEmit{ek, ca, cb, t});
        }

        const int8_t* row = MC_TRI_TABLE[mask];
        for (int ti = 0; ti < 15 && row[ti] >= 0; ti += 3) {
            tri_refs.push_back(TriEdgeRefs{edge_keys[row[ti]], edge_keys[row[ti + 1]], edge_keys[row[ti + 2]]});
        }
    }

    if (tri_refs.empty()) return 0;

    std::sort(edge_raw.begin(), edge_raw.end(), [](const EdgeEmit& a, const EdgeEmit& b) {
        return a.ekey < b.ekey;
    });
    std::vector<float> v_xyz;
    std::vector<float> v_inten;
    v_xyz.reserve((edge_raw.size() / 4 + 16) * 3);
    v_inten.reserve(edge_raw.size() / 4 + 16);

    std::vector<uint64_t> uniq_ekeys;
    uniq_ekeys.reserve(edge_raw.size() / 4 + 16);
    for (size_t i = 0; i < edge_raw.size(); ++i) {
        if (i == 0 || edge_raw[i].ekey != edge_raw[i - 1].ekey) {
            const EdgeEmit& ee = edge_raw[i];
            const CornerCoord& pa = corners[ee.ca];
            const CornerCoord& pb = corners[ee.cb];
            const float ax = static_cast<float>(pa.cx) * vox, ay = static_cast<float>(pa.cy) * vox, az = static_cast<float>(pa.cz) * vox;
            const float bx = static_cast<float>(pb.cx) * vox, by = static_cast<float>(pb.cy) * vox, bz = static_cast<float>(pb.cz) * vox;
            v_xyz.push_back(ax + (bx - ax) * ee.t);
            v_xyz.push_back(ay + (by - ay) * ee.t);
            v_xyz.push_back(az + (bz - az) * ee.t);
            const float ia = corner_inten[ee.ca], ib = corner_inten[ee.cb];
            v_inten.push_back(ia + (ib - ia) * ee.t);
            uniq_ekeys.push_back(ee.ekey);
        }
    }
    std::vector<EdgeEmit>().swap(edge_raw);

    const int32_t n_verts = static_cast<int32_t>(uniq_ekeys.size());
    size_t e_tsize = 16;
    while (e_tsize < static_cast<size_t>(n_verts) * 2 + 8) e_tsize <<= 1;
    std::vector<KeyIdxBucket> e_table(e_tsize);
    const size_t e_mask = e_tsize - 1;
    for (int32_t i = 0; i < n_verts; ++i) {
        size_t slot = static_cast<size_t>(splitmix64(uniq_ekeys[i])) & e_mask;
        while (e_table[slot].key != UINT64_MAX) slot = (slot + 1) & e_mask;
        e_table[slot] = KeyIdxBucket{uniq_ekeys[i], i};
    }
    auto find_edge_vid = [&](uint64_t ek) -> int32_t {
        size_t slot = static_cast<size_t>(splitmix64(ek)) & e_mask;
        for (;;) {
            if (e_table[slot].key == ek) return e_table[slot].idx;
            if (e_table[slot].key == UINT64_MAX) return -1;
            slot = (slot + 1) & e_mask;
        }
    };

    std::vector<int32_t> tri_idx;
    tri_idx.reserve(tri_refs.size() * 3);
    for (const TriEdgeRefs& tr : tri_refs) {
        const int32_t i0 = find_edge_vid(tr.e0);
        const int32_t i1 = find_edge_vid(tr.e1);
        const int32_t i2 = find_edge_vid(tr.e2);
        if (i0 >= 0 && i1 >= 0 && i2 >= 0 && i0 != i1 && i1 != i2 && i0 != i2) {
            tri_idx.push_back(i0);
            tri_idx.push_back(i1);
            tri_idx.push_back(i2);
        }
    }
    std::vector<TriEdgeRefs>().swap(tri_refs);
    std::vector<KeyIdxBucket>().swap(e_table);
    std::vector<uint64_t>().swap(uniq_ekeys);

    // Step 5: Filter tiny disconnected triangle islands (< min_island_tris)
    int32_t n_tris = static_cast<int32_t>(tri_idx.size() / 3);
    if (min_island_tris > 1 && n_tris > 0) {
        std::vector<std::vector<int32_t>> v_tris(static_cast<size_t>(n_verts));
        for (int32_t t = 0; t < n_tris; ++t) {
            v_tris[tri_idx[t * 3 + 0]].push_back(t);
            v_tris[tri_idx[t * 3 + 1]].push_back(t);
            v_tris[tri_idx[t * 3 + 2]].push_back(t);
        }
        std::vector<int32_t> comp_id(static_cast<size_t>(n_tris), -1);
        std::vector<int32_t> comp_sizes;
        std::vector<int32_t> q;
        for (int32_t t = 0; t < n_tris; ++t) {
            if (comp_id[t] >= 0) continue;
            const int32_t cid = static_cast<int32_t>(comp_sizes.size());
            comp_id[t] = cid;
            q.clear();
            q.push_back(t);
            size_t head = 0;
            while (head < q.size()) {
                const int32_t cur = q[head++];
                for (int k = 0; k < 3; ++k) {
                    for (int32_t nb : v_tris[tri_idx[cur * 3 + k]]) {
                        if (comp_id[nb] < 0) {
                            comp_id[nb] = cid;
                            q.push_back(nb);
                        }
                    }
                }
            }
            comp_sizes.push_back(static_cast<int32_t>(q.size()));
        }
        std::vector<int32_t> kept_tris;
        kept_tris.reserve(tri_idx.size());
        for (int32_t t = 0; t < n_tris; ++t) {
            if (comp_sizes[comp_id[t]] >= min_island_tris) {
                kept_tris.push_back(tri_idx[t * 3 + 0]);
                kept_tris.push_back(tri_idx[t * 3 + 1]);
                kept_tris.push_back(tri_idx[t * 3 + 2]);
            }
        }
        tri_idx.swap(kept_tris);
        n_tris = static_cast<int32_t>(tri_idx.size() / 3);
    }
    if (n_tris == 0) return 0;

    // Compact vertex list to drop unreferenced vertices after island pruning
    std::vector<int32_t> remap(static_cast<size_t>(n_verts), -1);
    std::vector<float> compact_xyz;
    std::vector<float> compact_int;
    compact_xyz.reserve(static_cast<size_t>(n_verts) * 3);
    compact_int.reserve(static_cast<size_t>(n_verts));
    for (int32_t& vid : tri_idx) {
        if (remap[vid] < 0) {
            const int32_t nid = static_cast<int32_t>(compact_int.size());
            remap[vid] = nid;
            compact_xyz.push_back(v_xyz[vid * 3 + 0]);
            compact_xyz.push_back(v_xyz[vid * 3 + 1]);
            compact_xyz.push_back(v_xyz[vid * 3 + 2]);
            compact_int.push_back(v_inten[vid]);
        }
        vid = remap[vid];
    }
    v_xyz.swap(compact_xyz);
    v_inten.swap(compact_int);
    const int32_t final_nv = static_cast<int32_t>(v_inten.size());

    // Step 6: Taubin (lambda/mu) mesh smoothing with boundary preservation
    if (taubin_iters > 0 && final_nv > 0) {
        // Identify boundary vertices via half-edges (u, v) without twin (v, u)
        std::vector<uint64_t> half_edges;
        half_edges.reserve(static_cast<size_t>(n_tris) * 3);
        std::vector<std::vector<int32_t>> adj(static_cast<size_t>(final_nv));
        for (int32_t t = 0; t < n_tris; ++t) {
            const int32_t a = tri_idx[t * 3 + 0], b = tri_idx[t * 3 + 1], c = tri_idx[t * 3 + 2];
            const int32_t pairs[3][2] = {{a, b}, {b, c}, {c, a}};
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = static_cast<uint32_t>(pairs[e][0]);
                const uint32_t v = static_cast<uint32_t>(pairs[e][1]);
                half_edges.push_back((static_cast<uint64_t>(u) << 32) | v);
                adj[u].push_back(static_cast<int32_t>(v));
                adj[v].push_back(static_cast<int32_t>(u));
            }
        }
        std::sort(half_edges.begin(), half_edges.end());
        std::vector<uint8_t> is_boundary(static_cast<size_t>(final_nv), 0);
        for (uint64_t he : half_edges) {
            const uint32_t u = static_cast<uint32_t>(he >> 32);
            const uint32_t v = static_cast<uint32_t>(he & 0xFFFFFFFFu);
            const uint64_t twin = (static_cast<uint64_t>(v) << 32) | u;
            if (!std::binary_search(half_edges.begin(), half_edges.end(), twin)) {
                is_boundary[u] = 1;
                is_boundary[v] = 1;
            }
        }
        for (auto& nb : adj) {
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        }

        std::vector<float> tmp_xyz(v_xyz.size());
        const float factors[2] = {0.50f, -0.53f};
        for (int32_t it = 0; it < taubin_iters; ++it) {
            for (int pass = 0; pass < 2; ++pass) {
                const float fac = factors[pass];
                for (int32_t i = 0; i < final_nv; ++i) {
                    const float x = v_xyz[i * 3 + 0], y = v_xyz[i * 3 + 1], z = v_xyz[i * 3 + 2];
                    if (is_boundary[i] || adj[i].empty()) {
                        tmp_xyz[i * 3 + 0] = x; tmp_xyz[i * 3 + 1] = y; tmp_xyz[i * 3 + 2] = z;
                        continue;
                    }
                    double sx = 0.0, sy = 0.0, sz = 0.0;
                    for (int32_t j : adj[i]) {
                        sx += v_xyz[j * 3 + 0] - x;
                        sy += v_xyz[j * 3 + 1] - y;
                        sz += v_xyz[j * 3 + 2] - z;
                    }
                    const float inv_deg = fac / static_cast<float>(adj[i].size());
                    tmp_xyz[i * 3 + 0] = x + static_cast<float>(sx) * inv_deg;
                    tmp_xyz[i * 3 + 1] = y + static_cast<float>(sy) * inv_deg;
                    tmp_xyz[i * 3 + 2] = z + static_cast<float>(sz) * inv_deg;
                }
                v_xyz.swap(tmp_xyz);
            }
        }
    }

    // Step 7: Compute smooth area-weighted vertex normals
    std::vector<float> v_norm(static_cast<size_t>(final_nv) * 3, 0.0f);
    for (int32_t t = 0; t < n_tris; ++t) {
        const int32_t i0 = tri_idx[t * 3 + 0], i1 = tri_idx[t * 3 + 1], i2 = tri_idx[t * 3 + 2];
        const float ax = v_xyz[i1 * 3 + 0] - v_xyz[i0 * 3 + 0];
        const float ay = v_xyz[i1 * 3 + 1] - v_xyz[i0 * 3 + 1];
        const float az = v_xyz[i1 * 3 + 2] - v_xyz[i0 * 3 + 2];
        const float bx = v_xyz[i2 * 3 + 0] - v_xyz[i0 * 3 + 0];
        const float by = v_xyz[i2 * 3 + 1] - v_xyz[i0 * 3 + 1];
        const float bz = v_xyz[i2 * 3 + 2] - v_xyz[i0 * 3 + 2];
        const float cx = ay * bz - az * by;
        const float cy = az * bx - ax * bz;
        const float cz = ax * by - ay * bx;
        for (int32_t k : {i0, i1, i2}) {
            v_norm[k * 3 + 0] += cx;
            v_norm[k * 3 + 1] += cy;
            v_norm[k * 3 + 2] += cz;
        }
    }
    for (int32_t i = 0; i < final_nv; ++i) {
        const float nx = v_norm[i * 3 + 0], ny = v_norm[i * 3 + 1], nz = v_norm[i * 3 + 2];
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-12f) {
            v_norm[i * 3 + 0] = nx / len;
            v_norm[i * 3 + 1] = ny / len;
            v_norm[i * 3 + 2] = nz / len;
        } else {
            v_norm[i * 3 + 2] = -1.0f;
        }
    }

    out_mesh->vertices = static_cast<float*>(std::malloc(v_xyz.size() * sizeof(float)));
    out_mesh->normals = static_cast<float*>(std::malloc(v_norm.size() * sizeof(float)));
    out_mesh->intensity = static_cast<float*>(std::malloc(v_inten.size() * sizeof(float)));
    out_mesh->indices = static_cast<int32_t*>(std::malloc(tri_idx.size() * sizeof(int32_t)));
    out_mesh->vertex_count = final_nv;
    out_mesh->tri_count = n_tris;

    std::memcpy(out_mesh->vertices, v_xyz.data(), v_xyz.size() * sizeof(float));
    std::memcpy(out_mesh->normals, v_norm.data(), v_norm.size() * sizeof(float));
    std::memcpy(out_mesh->intensity, v_inten.data(), v_inten.size() * sizeof(float));
    std::memcpy(out_mesh->indices, tri_idx.data(), tri_idx.size() * sizeof(int32_t));
    return 0;
}

void stereo_pc_free_mesh(SurfaceMeshResultC* mesh) {
    if (!mesh) return;
    std::free(mesh->vertices);
    std::free(mesh->normals);
    std::free(mesh->intensity);
    std::free(mesh->indices);
    mesh->vertices = nullptr;
    mesh->normals = nullptr;
    mesh->intensity = nullptr;
    mesh->indices = nullptr;
    mesh->vertex_count = 0;
    mesh->tri_count = 0;
}

}  // extern "C"
