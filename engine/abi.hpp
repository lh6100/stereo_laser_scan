#pragma once
#include <cstdint>
#include <vector>
struct StripeFeature {
    float x, peak, sigma, snr_db, rmse;
    uint16_t y, peak_x;
    float saturation, asymmetry, threshold, quality;
    uint16_t radius, method; // actual method after any fallback
};
struct StereoFeature {
    uint16_t left, right;
    float disparity, score, confidence;
};
static_assert(sizeof(StripeFeature)==44 && sizeof(StereoFeature)==16);
struct FrameFeatures {
    std::vector<StripeFeature> left,right;
    std::vector<StereoFeature> matches;
};
extern "C" {
struct GigeFrameMeta {
    std::uint64_t block_id;
    std::uint64_t timestamp_ns;
    double received_monotonic;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t received_packets;
    std::uint32_t expected_packets;
    std::uint32_t complete;
    std::uint32_t offset_y;
};

struct ReconConfigC {
    float min_intensity;
    float min_contrast;
    int32_t centroid_radius;
    int32_t max_candidates_per_row;
    float intensity_ratio_min;
    float disp_min;
    float disp_max;
    float jump_tol;
    float max_slope;
    int32_t min_segment_points;
    float z_min_m;
    float z_max_m;
    float k1d[5];
    int32_t subpixel_method,quality_matching;
};

struct ReconResultC {
    float* xyz;        // length = 3 * count
    float* intensity;  // length = count
    int32_t count;
};

struct ReconBatchItemC {
    const uint8_t* raw_l;
    const uint8_t* raw_r;
    int32_t raw_lw;
    int32_t raw_lh;
    int32_t raw_l_stride;
    int32_t raw_rw;
    int32_t raw_rh;
    int32_t raw_r_stride;
};

int32_t stereo_recon_pair(
    void* ws_handle,
    const ReconBatchItemC* item,
    const int16_t* map_l1,
    const uint16_t* map_l2,
    const int16_t* map_r1,
    const uint16_t* map_r2,
    const uint8_t* valid_l,
    const uint8_t* valid_r,
    int32_t rect_w,
    int32_t rect_h,
    const double* q_mat16,
    const ReconConfigC* cfg,
    ReconResultC* out,
    int32_t pin_big_cores
);
void* stereo_recon_ws_create(int32_t,int32_t);
void stereo_recon_ws_destroy(void*);
void stereo_recon_free_results(ReconResultC*,int32_t);
// Caller owns output (rect_h XYZI points) and optional left peak cache.
// Each cached row contains a count followed by up to three (x,intensity) pairs.
int32_t stereo_recon_into(void*,const ReconBatchItemC*,const int16_t*,const uint16_t*,
    const int16_t*,const uint16_t*,const uint8_t*,const uint8_t*,int,int,
    const double*,const ReconConfigC*,float*,float*,int);
int32_t stereo_recon_into_features(void*,const ReconBatchItemC*,const int16_t*,const uint16_t*,
    const int16_t*,const uint16_t*,const uint8_t*,const uint8_t*,int,int,
    const double*,const ReconConfigC*,float*,float*,int,FrameFeatures*,
    const uint8_t* sensor_l=nullptr,const uint8_t* sensor_r=nullptr);
int gige_rx_pop(void*,GigeFrameMeta*,uint8_t*,int,int);
uint64_t gige_rx_leaders(void*);
void gige_rx_get_stats(void*,uint64_t*,uint64_t*,uint64_t*);
}
