#include "engine/abi.hpp"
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
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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

namespace {

struct PeakCand {
    float x;
    float intensity;
    float quality=1.f;
    float sigma=0.f;
};

inline float pair_quality(const PeakCand& a,const PeakCand& b){
    float width=(std::min(a.sigma,b.sigma)+.5f)/(std::max(a.sigma,b.sigma)+.5f);
    return std::sqrt(a.quality*b.quality*width);
}

struct RowPairCand {
    float xl;
    float disp;
    float avg_i;
    float score;
    int left, right;
};

struct MatchedRow {
    int32_t y;
    float xl;
    float disp;
    float avg_i;
    int row;
};

struct ReconWorkspace {
    int32_t w = 0;
    int32_t h = 0;
    std::vector<uint8_t> rect_l;
    std::vector<uint8_t> rect_r;
    std::vector<uint8_t> row_max_l;
    std::vector<uint8_t> row_max_r;
    std::vector<float> blur;
    std::vector<float> stride_buf;

    // Reusable per-image peak buffers (flattened by row)
    std::vector<PeakCand> peaks_l;
    std::vector<int32_t> off_l;
    std::vector<int32_t> cnt_l;

    std::vector<PeakCand> peaks_r;
    std::vector<int32_t> off_r;
    std::vector<int32_t> cnt_r;

    // Reusable matching / DP / segment buffers
    std::vector<RowPairCand> pair_cands;
    std::vector<int32_t> row_y;
    std::vector<int32_t> row_off;
    std::vector<int32_t> row_cnt;
    std::vector<float> row_best;
    std::vector<float> dp_prev;
    std::vector<float> dp_cur;
    std::vector<int32_t> backptr_flat;
    std::vector<int32_t> backptr_row_off;
    std::vector<int32_t> chosen_idx;
    std::vector<MatchedRow> matched;
    std::vector<MatchedRow> kept;
    std::vector<MatchedRow> seg;

    void ensure_dims(int32_t rw, int32_t rh) {
        if (w == rw && h == rh) {
            return;
        }
        w = rw;
        h = rh;
        const size_t npix = static_cast<size_t>(rw) * static_cast<size_t>(rh);
        rect_l.resize(npix);
        rect_r.resize(npix);
        row_max_l.resize(static_cast<size_t>(rh));
        row_max_r.resize(static_cast<size_t>(rh));
        blur.resize(static_cast<size_t>(rw));
        stride_buf.resize(static_cast<size_t>((rw + 7) / 8 + 2));

        off_l.resize(static_cast<size_t>(rh));
        cnt_l.resize(static_cast<size_t>(rh));
        off_r.resize(static_cast<size_t>(rh));
        cnt_r.resize(static_cast<size_t>(rh));
        row_y.reserve(static_cast<size_t>(rh));
        row_off.reserve(static_cast<size_t>(rh));
        row_cnt.reserve(static_cast<size_t>(rh));
        row_best.reserve(static_cast<size_t>(rh));
        matched.reserve(static_cast<size_t>(rh));
        kept.reserve(static_cast<size_t>(rh));
        seg.reserve(static_cast<size_t>(rh));
    }
};

inline uint8_t sample_const0(const uint8_t* src, int32_t w, int32_t h, int32_t stride, int32_t x, int32_t y) {
    if (static_cast<uint32_t>(x) >= static_cast<uint32_t>(w) ||
        static_cast<uint32_t>(y) >= static_cast<uint32_t>(h)) {
        return 0;
    }
    return src[static_cast<size_t>(y) * static_cast<size_t>(stride) + static_cast<size_t>(x)];
}

// Fixed-point CV_16SC2 bilinear remap matching OpenCV INTER_LINEAR + BORDER_CONSTANT(0), tracking per-row max in L1.
void remap_sc2_with_rowmax(
    const uint8_t* __restrict__ src,
    int32_t src_w,
    int32_t src_h,
    int32_t src_stride,
    const int16_t* __restrict__ map1,
    const uint16_t* __restrict__ map2,
    int32_t dst_w,
    int32_t dst_h,
    uint8_t* __restrict__ dst,
    uint8_t* __restrict__ row_max_out
) {
    const int32_t inner_w = src_w - 1;
    const int32_t inner_h = src_h - 1;
    for (int32_t y = 0; y < dst_h; ++y) {
        const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(dst_w);
        const int16_t* m1 = map1 + row_off * 2;
        const uint16_t* m2 = map2 + row_off;
        uint8_t* out = dst + row_off;
        uint8_t rmax = 0;

        for (int32_t x = 0; x < dst_w; ++x) {
            const int32_t x0 = static_cast<int32_t>(m1[x * 2]);
            const int32_t y0 = static_cast<int32_t>(m1[x * 2 + 1]);
            const uint16_t tab = m2[x];
            const int32_t fx = static_cast<int32_t>(tab & 31u);
            const int32_t fy = static_cast<int32_t>((tab >> 5) & 31u);
            const int32_t wx0 = 32 - fx;
            const int32_t wy0 = 32 - fy;

            int32_t val = 0;
            if (static_cast<uint32_t>(x0) < static_cast<uint32_t>(inner_w) &&
                static_cast<uint32_t>(y0) < static_cast<uint32_t>(inner_h)) {
                const uint8_t* p0 = src + static_cast<size_t>(y0) * static_cast<size_t>(src_stride) + static_cast<size_t>(x0);
                const uint8_t* p1 = p0 + src_stride;
                const int32_t top = static_cast<int32_t>(p0[0]) * wx0 + static_cast<int32_t>(p0[1]) * fx;
                const int32_t bot = static_cast<int32_t>(p1[0]) * wx0 + static_cast<int32_t>(p1[1]) * fx;
                val = (top * wy0 + bot * fy + 512) >> 10;
            } else if (x0 >= -1 && x0 <= inner_w && y0 >= -1 && y0 <= inner_h) {
                const int32_t p00 = sample_const0(src, src_w, src_h, src_stride, x0, y0);
                const int32_t p01 = sample_const0(src, src_w, src_h, src_stride, x0 + 1, y0);
                const int32_t p10 = sample_const0(src, src_w, src_h, src_stride, x0, y0 + 1);
                const int32_t p11 = sample_const0(src, src_w, src_h, src_stride, x0 + 1, y0 + 1);
                const int32_t top = p00 * wx0 + p01 * fx;
                const int32_t bot = p10 * wx0 + p11 * fx;
                val = (top * wy0 + bot * fy + 512) >> 10;
            }
            const uint8_t uval = static_cast<uint8_t>(val < 0 ? 0 : (val > 255 ? 255 : val));
            out[x] = uval;
            if (uval > rmax) {
                rmax = uval;
            }
        }
        row_max_out[y] = rmax;
    }
}

inline int32_t reflect101(int32_t i, int32_t n) {
    if (n <= 1) {
        return 0;
    }
    while (i < 0 || i >= n) {
        if (i < 0) {
            i = -i;
        }
        if (i >= n) {
            i = 2 * n - 2 - i;
        }
    }
    return i;
}

#include "engine/subpixel.hpp"
StripeFeature describe_peak(const float* line,const uint8_t* raw,const uint8_t* mask,
        int width,int y,int xp,int lo,int hi,float x,float peak,float bg,
        float threshold,int radius,int method,float sat){
    float mass=0,moment=0,balance=0;
    for(int i=lo;i<hi;i++)if(mask[i]){
        float w=std::max(0.f,line[i]-bg);
        mass+=w;moment+=w*(i-x)*(i-x);
        balance+=w*std::clamp(2.f*(i-x),-1.f,1.f);
    }
    float variance=moment/std::max(mass,1e-6f);
    float inv=-.5f/std::max(variance,.01f),err=0;
    int valid=0;
    for(int i=lo;i<hi;i++)if(mask[i]){
        float e=line[i]-bg-(peak-bg)*std::exp(inv*(i-x)*(i-x));
        err+=e*e;++valid;
    }
    float sum=0,sq=0;
    int n=0;
    for(int i=std::max(0,lo-8);i<std::min(width,hi+8);i++){
        if(!mask[i] || (i>=lo && i<hi))continue;
        float v=raw[i];sum+=v;sq+=v*v;++n;
    }
    // A 1 DN noise floor keeps near-black sidebands finite. NaN means insufficient data.
    float snr=std::numeric_limits<float>::quiet_NaN();
    if(n>=4)snr=20.f*std::log10(std::max(.001f,peak-bg)/
        std::sqrt(std::max(1.f,(sq-sum*sum/n)/(n-1))));
    float asym=std::clamp(balance/std::max(mass,1e-6f),-1.f,1.f);
    float rmse=std::sqrt(err/std::max(valid,1));
    float strength=std::isfinite(snr)?std::clamp((snr-3.f)/27.f,0.f,1.f):.25f;
    float quality=(.2f+.8f*strength)*(1-.85f*sat)*(1-.8f*std::abs(asym))/
        (1+3*rmse/std::max(1.f,peak-bg));
    return {x,peak,std::sqrt(variance),snr,rmse,uint16_t(y),uint16_t(xp),
            sat,asym,threshold,quality,uint16_t(radius),uint16_t(method)};
}

void extract_peaks_from_rect(
    const uint8_t* __restrict__ rect,
    const uint8_t* __restrict__ row_max,
    const uint8_t* __restrict__ valid_mask,
    int32_t w,
    int32_t h,
    const ReconConfigC& cfg,
    ReconWorkspace& ws,
    std::vector<PeakCand>& out_peaks,
    std::vector<int32_t>& out_off,
    std::vector<int32_t>& out_cnt,
    std::vector<StripeFeature>* features=nullptr, SensorWindow sensor={}
) {
    out_peaks.clear();
    const float k0 = cfg.k1d[0], k1 = cfg.k1d[1], k2 = cfg.k1d[2], k3 = cfg.k1d[3], k4 = cfg.k1d[4];
    const int32_t radius = std::max(1, cfg.centroid_radius);
    const int32_t max_cands = std::max(1, cfg.max_candidates_per_row);
    const int32_t stride_len = (w + 7) / 8;
    const int32_t k_idx = std::max(0, static_cast<int32_t>(0.25 * static_cast<double>(std::max(0, stride_len - 1))));

    float* __restrict__ blur = ws.blur.data();
    float* __restrict__ sbuf = ws.stride_buf.data();

    for (int32_t y = 0; y < h; ++y) {
        out_off[y] = static_cast<int32_t>(out_peaks.size());
        out_cnt[y] = 0;
        if (static_cast<float>(row_max[y]) < cfg.min_intensity) {
            continue;
        }

        const uint8_t* __restrict__ rptr = rect + static_cast<size_t>(y) * static_cast<size_t>(w);
        const uint8_t* __restrict__ mptr = valid_mask + static_cast<size_t>(y) * static_cast<size_t>(w);

        float rmax_f = 0.0f;
        const int32_t edge_l = std::min(2, w);
        for (int32_t x = 0; x < edge_l; ++x) {
            if (!mptr[x]) {
                blur[x] = 0.0f;
            } else {
                const float v = k0 * rptr[reflect101(x - 2, w)]
                              + k1 * rptr[reflect101(x - 1, w)]
                              + k2 * rptr[x]
                              + k3 * rptr[reflect101(x + 1, w)]
                              + k4 * rptr[reflect101(x + 2, w)];
                blur[x] = v;
                if (v > rmax_f) rmax_f = v;
            }
        }
        const int32_t mid_end = std::max(edge_l, w - 2);
        for (int32_t x = 2; x < mid_end; ++x) {
            const float v = mptr[x]
                ? (k0 * rptr[x - 2] + k1 * rptr[x - 1] + k2 * rptr[x] + k3 * rptr[x + 1] + k4 * rptr[x + 2])
                : 0.0f;
            blur[x] = v;
            if (v > rmax_f) rmax_f = v;
        }
        for (int32_t x = mid_end; x < w; ++x) {
            if (!mptr[x]) {
                blur[x] = 0.0f;
            } else {
                const float v = k0 * rptr[reflect101(x - 2, w)]
                              + k1 * rptr[reflect101(x - 1, w)]
                              + k2 * rptr[x]
                              + k3 * rptr[reflect101(x + 1, w)]
                              + k4 * rptr[reflect101(x + 2, w)];
                blur[x] = v;
                if (v > rmax_f) rmax_f = v;
            }
        }

        if (rmax_f < cfg.min_intensity) {
            continue;
        }

        int32_t sn = 0;
        for (int32_t x = 0; x < w; x += 8) {
            sbuf[sn++] = blur[x];
        }
        std::nth_element(sbuf, sbuf + k_idx, sbuf + sn);
        const float bg = sbuf[k_idx];
        if ((rmax_f - bg) < cfg.min_contrast) {
            continue;
        }

        const float thresh = std::max(cfg.min_intensity, bg + cfg.min_contrast);
        int32_t added = 0;
        for (int32_t cand = 0; cand < max_cands; ++cand) {
            int32_t xp = 0;
            float pk = blur[0];
            int32_t begin = 1;
#if defined(__aarch64__)
            // Reduce first, then find the first equal maximum. Preserve scalar tie order.
            if(w>=16){
                float32x4_t m=vdupq_n_f32(pk);
                int32_t x=0;
                for(;x+4<=w;x+=4)m=vmaxq_f32(m,vld1q_f32(blur+x));
                pk=vmaxvq_f32(m);
                for(;x<w;++x)pk=std::max(pk,blur[x]);
                if(pk<thresh)break;
                const auto p=vdupq_n_f32(pk);
                while(xp+4<=w && !vmaxvq_u32(vceqq_f32(vld1q_f32(blur+xp),p)))xp+=4;
                while(xp<w-1 && blur[xp]!=pk)++xp;
                begin=w;
            }
#endif
            for (int32_t x = begin; x < w; ++x) {
                if (blur[x] > pk) {
                    pk = blur[x];
                    xp = x;
                }
            }
            if (pk < thresh) {
                break;
            }

            Window win{bg,std::max(bg,.25f*pk),radius};
            if(cfg.subpixel_method)win=adaptive_window(blur,mptr,w,xp,radius,bg);
            const int32_t win_lo = std::max(0, xp - win.radius);
            const int32_t win_hi = std::min(w, xp + win.radius + 1);
            const bool c_valid = (mptr[xp] != 0) && ((win_hi - win_lo) >= 3);
            if (c_valid) {
                const float floor_v = win.floor;
                float wsum = 0.0f;
                float xwsum = 0.0f;
                for (int32_t c = win_lo; c < win_hi; ++c) {
                    const float d = blur[c] - floor_v;
                    if (d > 0.0f) {
                        const float wt = d * d;
                        wsum += wt;
                        xwsum += static_cast<float>(c) * wt;
                    }
                }
                if (wsum > 1e-6f) {
                    float x=xwsum/wsum;
                    int method=cfg.subpixel_method?1:0;
                    int count=0,clipped=0;
                    if(features||cfg.quality_matching||cfg.subpixel_method==3){
                        for(int k=win_lo;k<win_hi;k++)if(mptr[k]){
                            int dn=sensor.sample(y*w+k);
                            count+=dn>=0;clipped+=dn==255;
                        }
                    }
                    if(cfg.subpixel_method==2 && normal_center(rect,valid_mask,w,h,y,xp,win,x))method=2;
                    if(cfg.subpixel_method==3 && !clipped && gaussian_center(blur,mptr,xp,win_lo,win_hi,win,x))method=3;
                    PeakCand candidate{x,pk};
                    if(features||cfg.quality_matching){
                        auto profile=describe_peak(blur,rptr,mptr,w,y,xp,win_lo,win_hi,x,pk,win.bg,
                            floor_v,win.radius,method,float(clipped)/std::max(1,count));
                        candidate.quality=profile.quality;
                        candidate.sigma=profile.sigma;
                        if(features)features->push_back(profile);
                    }
                    out_peaks.push_back(candidate);
                    ++added;
                }
            }

            const int32_t sup_lo = std::max(0, xp - 2 * radius);
            const int32_t sup_hi = std::min(w - 1, xp + 2 * radius);
            for (int32_t c = sup_lo; c <= sup_hi; ++c) {
                blur[c] = 0.0f;
            }
        }
        out_cnt[y] = added;
    }
}

void reconstruct_pair_internal(
    const ReconBatchItemC& item,
    const int16_t* map_l1,
    const uint16_t* map_l2,
    const int16_t* map_r1,
    const uint16_t* map_r2,
    const uint8_t* valid_l,
    const uint8_t* valid_r,
    int32_t rect_w,
    int32_t rect_h,
    const double* q_mat16,
    const ReconConfigC& cfg,
    ReconWorkspace& ws,
    std::vector<float>& out_xyz,
    std::vector<float>& out_int,
    float* cache=nullptr, int cache_mode=0, FrameFeatures* features=nullptr,
    const uint8_t* sensor_l=nullptr,const uint8_t* sensor_r=nullptr
) {
    out_xyz.clear();
    out_int.clear();
    if (!item.raw_l || !item.raw_r || rect_w <= 0 || rect_h <= 0) {
        return;
    }

    ws.ensure_dims(rect_w, rect_h);
    if(cache_mode==2){
        ws.peaks_l.clear();
        for(int y=0;y<rect_h;++y){
            const float* row=cache+7*y;
            ws.off_l[y]=int(ws.peaks_l.size());
            ws.cnt_l[y]=int(row[0]);
            for(int k=0;k<ws.cnt_l[y];++k)ws.peaks_l.push_back({row[1+2*k],row[2+2*k]});
        }
    }else{
        remap_sc2_with_rowmax(
            item.raw_l, item.raw_lw, item.raw_lh, item.raw_l_stride,
            map_l1, map_l2, rect_w, rect_h, ws.rect_l.data(), ws.row_max_l.data()
        );
        extract_peaks_from_rect(
            ws.rect_l.data(), ws.row_max_l.data(), valid_l, rect_w, rect_h,
            cfg, ws, ws.peaks_l, ws.off_l, ws.cnt_l,features?&features->left:nullptr,
            {sensor_l?sensor_l:item.raw_l,map_l1,map_l2,item.raw_lw,item.raw_lh,item.raw_l_stride}
        );
        if(cache_mode==1){
            for(int y=0;y<rect_h;++y){
                float* row=cache+7*y;
                row[0]=float(ws.cnt_l[y]);
                for(int k=0;k<ws.cnt_l[y];++k){
                    const auto& peak=ws.peaks_l[ws.off_l[y]+k];
                    row[1+2*k]=peak.x;row[2+2*k]=peak.intensity;
                }
            }
        }
    }
    remap_sc2_with_rowmax(
        item.raw_r, item.raw_rw, item.raw_rh, item.raw_r_stride,
        map_r1, map_r2, rect_w, rect_h, ws.rect_r.data(), ws.row_max_r.data()
    );

    extract_peaks_from_rect(
        ws.rect_r.data(), ws.row_max_r.data(), valid_r, rect_w, rect_h,
        cfg, ws, ws.peaks_r, ws.off_r, ws.cnt_r,features?&features->right:nullptr,
        {sensor_r?sensor_r:item.raw_r,map_r1,map_r2,item.raw_rw,item.raw_rh,item.raw_r_stride}
    );

    ws.pair_cands.clear();
    ws.row_y.clear();
    ws.row_off.clear();
    ws.row_cnt.clear();
    ws.row_best.clear();

    const float disp_min = cfg.disp_min;
    const float disp_max = cfg.disp_max;
    const float ratio_min = cfg.intensity_ratio_min;

    for (int32_t y = 0; y < rect_h; ++y) {
        const int32_t cl = ws.cnt_l[y];
        const int32_t cr = ws.cnt_r[y];
        if (cl <= 0 || cr <= 0) {
            continue;
        }
        const int32_t ol = ws.off_l[y];
        const int32_t or_ = ws.off_r[y];
        const int32_t row_start = static_cast<int32_t>(ws.pair_cands.size());
        float best_row_sc = 0.0f;

        for (int32_t il_idx = 0; il_idx < cl; ++il_idx) {
            const PeakCand& pl = ws.peaks_l[ol + il_idx];
            for (int32_t ir_idx = 0; ir_idx < cr; ++ir_idx) {
                const PeakCand& pr = ws.peaks_r[or_ + ir_idx];
                const float disp = pl.x - pr.x;
                if (disp < disp_min || disp > disp_max) {
                    continue;
                }
                const float mn = std::min(pl.intensity, pr.intensity);
                const float mx = std::max(pl.intensity, pr.intensity);
                if (mx <= 0.0f) {
                    continue;
                }
                const float ratio = mn / mx;
                if (ratio < ratio_min) {
                    continue;
                }
                float sc = mn * ratio;
                if(cfg.quality_matching)sc*=.2f+.8f*pair_quality(pl,pr);
                if (sc > best_row_sc) {
                    best_row_sc = sc;
                }
                ws.pair_cands.push_back(RowPairCand{pl.x, disp, 0.5f * (pl.intensity + pr.intensity), sc,
                                                 ol+il_idx,or_+ir_idx});
            }
        }
        const int32_t row_len = static_cast<int32_t>(ws.pair_cands.size()) - row_start;
        if (row_len > 0) {
            ws.row_y.push_back(y);
            ws.row_off.push_back(row_start);
            ws.row_cnt.push_back(row_len);
            ws.row_best.push_back(best_row_sc);
        }
    }

    const int32_t n_rows = static_cast<int32_t>(ws.row_y.size());
    if (n_rows == 0) {
        return;
    }

    float med_sc = 20.0f;
    {
        std::vector<float> tmp = ws.row_best;
        const size_t mid = tmp.size() / 2;
        std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
        float m = tmp[mid];
        if ((tmp.size() % 2) == 0 && mid > 0) {
            const float lo = *std::max_element(tmp.begin(), tmp.begin() + mid);
            m = 0.5f * (m + lo);
        }
        med_sc = std::max(20.0f, m);
    }

    const float jump_tol = cfg.jump_tol;
    const float jump_denom = std::max(1.0f, jump_tol);
    ws.backptr_flat.clear();
    ws.backptr_row_off.resize(static_cast<size_t>(n_rows));

    int32_t prev_y = ws.row_y[0];
    int32_t prev_off = ws.row_off[0];
    int32_t prev_cnt = ws.row_cnt[0];
    ws.dp_prev.resize(static_cast<size_t>(prev_cnt));
    ws.backptr_row_off[0] = 0;
    for (int32_t i = 0; i < prev_cnt; ++i) {
        ws.dp_prev[i] = ws.pair_cands[prev_off + i].score / med_sc;
        ws.backptr_flat.push_back(-1);
    }

    for (int32_t r = 1; r < n_rows; ++r) {
        const int32_t cy = ws.row_y[r];
        const int32_t dy = cy - prev_y;
        const int32_t coff = ws.row_off[r];
        const int32_t ccnt = ws.row_cnt[r];
        ws.dp_cur.resize(static_cast<size_t>(ccnt));
        ws.backptr_row_off[r] = static_cast<int32_t>(ws.backptr_flat.size());

        if (dy <= 6 && jump_tol > 0.0f) {
            for (int32_t ic = 0; ic < ccnt; ++ic) {
                const RowPairCand& cc = ws.pair_cands[coff + ic];
                const float base = cc.score / med_sc;
                float best_val = -1e9f;
                int32_t best_idx = 0;
                for (int32_t ip = 0; ip < prev_cnt; ++ip) {
                    const float dd = std::fabs(cc.disp - ws.pair_cands[prev_off + ip].disp);
                    const float trans = (dd <= jump_tol) ? (1.2f * (1.0f - 0.5f * dd / jump_denom)) : -2.2f;
                    const float val = ws.dp_prev[ip] + trans + base;
                    if (val > best_val) {
                        best_val = val;
                        best_idx = ip;
                    }
                }
                ws.dp_cur[ic] = best_val;
                ws.backptr_flat.push_back(best_idx);
            }
        } else {
            int32_t best_idx = 0;
            float best_prev = ws.dp_prev[0];
            for (int32_t ip = 1; ip < prev_cnt; ++ip) {
                if (ws.dp_prev[ip] > best_prev) {
                    best_prev = ws.dp_prev[ip];
                    best_idx = ip;
                }
            }
            for (int32_t ic = 0; ic < ccnt; ++ic) {
                ws.dp_cur[ic] = best_prev + ws.pair_cands[coff + ic].score / med_sc;
                ws.backptr_flat.push_back(best_idx);
            }
        }
        prev_y = cy;
        prev_off = coff;
        prev_cnt = ccnt;
        ws.dp_prev.swap(ws.dp_cur);
    }

    ws.chosen_idx.resize(static_cast<size_t>(n_rows));
    {
        int32_t best_last = 0;
        float best_val = ws.dp_prev[0];
        for (int32_t i = 1; i < prev_cnt; ++i) {
            if (ws.dp_prev[i] > best_val) {
                best_val = ws.dp_prev[i];
                best_last = i;
            }
        }
        ws.chosen_idx[n_rows - 1] = best_last;
        for (int32_t i = n_rows - 1; i > 0; --i) {
            const int32_t bp_off = ws.backptr_row_off[i];
            ws.chosen_idx[i - 1] = ws.backptr_flat[bp_off + ws.chosen_idx[i]];
        }
    }

    ws.matched.clear();
    for (int32_t i = 0; i < n_rows; ++i) {
        const RowPairCand& c = ws.pair_cands[ws.row_off[i] + ws.chosen_idx[i]];
        ws.matched.push_back(MatchedRow{ws.row_y[i], c.xl, c.disp, c.avg_i,i});
    }

    const int32_t min_seg = std::max(1, cfg.min_segment_points);
    const float max_slope = cfg.max_slope;
    const std::vector<MatchedRow>* final_rows = &ws.matched;

    if (static_cast<int32_t>(ws.matched.size()) >= min_seg && max_slope > 0.0f) {
        ws.kept.clear();
        ws.seg.clear();
        ws.seg.push_back(ws.matched[0]);
        for (size_t i = 1; i < ws.matched.size(); ++i) {
            const MatchedRow& prev = ws.seg.back();
            const MatchedRow& cur = ws.matched[i];
            const int32_t dy_r = cur.y - prev.y;
            if (dy_r <= 3 && std::fabs(cur.disp - prev.disp) <= max_slope * static_cast<float>(std::max(1, dy_r))) {
                ws.seg.push_back(cur);
            } else {
                if (static_cast<int32_t>(ws.seg.size()) >= min_seg) {
                    ws.kept.insert(ws.kept.end(), ws.seg.begin(), ws.seg.end());
                }
                ws.seg.clear();
                ws.seg.push_back(cur);
            }
        }
        if (static_cast<int32_t>(ws.seg.size()) >= min_seg) {
            ws.kept.insert(ws.kept.end(), ws.seg.begin(), ws.seg.end());
        }
        final_rows = &ws.kept;
    } else if (static_cast<int32_t>(ws.matched.size()) < min_seg) {
        return;
    }

    if (final_rows->empty()) {
        return;
    }

    out_xyz.reserve(final_rows->size() * 3);
    out_int.reserve(final_rows->size());
    for (const MatchedRow& m : *final_rows) {
        const double u = static_cast<double>(m.xl);
        const double v = static_cast<double>(m.y);
        const double d = static_cast<double>(m.disp);
        const double pw = q_mat16[12] * u + q_mat16[13] * v + q_mat16[14] * d + q_mat16[15];
        if (pw == 0.0 || !std::isfinite(pw)) {
            continue;
        }
        const double inv_w = 1.0 / pw;
        const float x = static_cast<float>((q_mat16[0] * u + q_mat16[1] * v + q_mat16[2] * d + q_mat16[3]) * inv_w);
        const float y = static_cast<float>((q_mat16[4] * u + q_mat16[5] * v + q_mat16[6] * d + q_mat16[7]) * inv_w);
        const float z = static_cast<float>((q_mat16[8] * u + q_mat16[9] * v + q_mat16[10] * d + q_mat16[11]) * inv_w);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            continue;
        }
        if (z < cfg.z_min_m || z > cfg.z_max_m) {
            continue;
        }
        out_xyz.push_back(x);
        out_xyz.push_back(y);
        out_xyz.push_back(z);
        out_int.push_back(m.avg_i);
        if(features){
            int start=ws.row_off[m.row];
            const auto& c=ws.pair_cands[start+ws.chosen_idx[m.row]];
            float runner=0;
            for(int i=0;i<ws.row_cnt[m.row];i++)if(i!=ws.chosen_idx[m.row])
                runner=std::max(runner,ws.pair_cands[start+i].score);
            float unique=c.score/std::max(c.score+runner,1e-6f);
            float continuity=0;
            int neighbors=0;
            for(int k:{m.row-1,m.row+1}){
                if(k<0||k>=n_rows||std::abs(ws.row_y[k]-m.y)!=1)continue;
                float other=ws.pair_cands[ws.row_off[k]+ws.chosen_idx[k]].disp;
                continuity+=1.f/(1.f+std::abs(other-m.disp)/std::max(1.f,cfg.max_slope));
                ++neighbors;
            }
            const auto& pl=ws.peaks_l[c.left];
            const auto& pr=ws.peaks_r[c.right];
            float ratio=std::min(pl.intensity,pr.intensity)/std::max(pl.intensity,pr.intensity);
            float confidence=unique*pair_quality(pl,pr)*std::sqrt(ratio)*
                (.5f+.5f*(neighbors?continuity/neighbors:.5f));
            features->matches.push_back({uint16_t(c.left),uint16_t(c.right),m.disp,c.score,
                                          std::clamp(confidence,0.f,1.f)});
        }
    }
}

void pin_big_cores_if_available() {
#if defined(__linux__)
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu >= 8) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c = 4; c < 8; ++c) {
            CPU_SET(c, &set);
        }
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
    }
#endif
}

}  // namespace

extern "C" {
int stereo_profile_abi(){return sizeof(ReconConfigC)*1000+sizeof(StripeFeature);}

void* stereo_recon_ws_create(int32_t rect_w, int32_t rect_h) {
    auto* ws = new ReconWorkspace();
    if (rect_w > 0 && rect_h > 0) {
        ws->ensure_dims(rect_w, rect_h);
    }
    return ws;
}

void stereo_recon_ws_destroy(void* handle) {
    delete static_cast<ReconWorkspace*>(handle);
}

int32_t stereo_recon_dy_features(
    const ReconBatchItemC* items,
    int32_t n_items,
    const int16_t* map_l1,
    const uint16_t* map_l2,
    const int16_t* map_r1,
    const uint16_t* map_r2,
    const uint8_t* valid_l,
    const uint8_t* valid_r,
    int32_t rect_w,
    int32_t rect_h,
    const ReconConfigC* cfg,
    int32_t num_threads,
    float* xl_out,
    float* xr_out
) {
    if (!items || n_items <= 0 || !map_l1 || !map_l2 || !map_r1 || !map_r2 ||
        !valid_l || !valid_r || !cfg || !xl_out || !xr_out || rect_w <= 0 || rect_h <= 0) {
        return -1;
    }
    const int32_t nw = std::max(1, std::min(n_items, num_threads > 0 ? num_threads : 4));
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));
    const float nan_v = std::numeric_limits<float>::quiet_NaN();

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&]() {
            ReconWorkspace ws;
            ws.ensure_dims(rect_w, rect_h);
            for (;;) {
                const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_items) {
                    break;
                }
                const ReconBatchItemC& it = items[i];
                float* xl = xl_out + static_cast<size_t>(i) * static_cast<size_t>(rect_h);
                float* xr = xr_out + static_cast<size_t>(i) * static_cast<size_t>(rect_h);
                std::fill(xl, xl + rect_h, nan_v);
                std::fill(xr, xr + rect_h, nan_v);
                if (!it.raw_l || !it.raw_r) {
                    continue;
                }
                remap_sc2_with_rowmax(
                    it.raw_l, it.raw_lw, it.raw_lh, it.raw_l_stride,
                    map_l1, map_l2, rect_w, rect_h, ws.rect_l.data(), ws.row_max_l.data()
                );
                remap_sc2_with_rowmax(
                    it.raw_r, it.raw_rw, it.raw_rh, it.raw_r_stride,
                    map_r1, map_r2, rect_w, rect_h, ws.rect_r.data(), ws.row_max_r.data()
                );
                extract_peaks_from_rect(
                    ws.rect_l.data(), ws.row_max_l.data(), valid_l, rect_w, rect_h,
                    *cfg, ws, ws.peaks_l, ws.off_l, ws.cnt_l
                );
                extract_peaks_from_rect(
                    ws.rect_r.data(), ws.row_max_r.data(), valid_r, rect_w, rect_h,
                    *cfg, ws, ws.peaks_r, ws.off_r, ws.cnt_r
                );
                int32_t cnt_l_rows = 0, cnt_r_rows = 0;
                for (int32_t y = 0; y < rect_h; ++y) {
                    if (ws.cnt_l[y] > 0) ++cnt_l_rows;
                    if (ws.cnt_r[y] > 0) ++cnt_r_rows;
                }
                if (cnt_l_rows < 20 || cnt_r_rows < 20) {
                    continue;
                }
                for (int32_t y = 0; y < rect_h; ++y) {
                    if (ws.cnt_l[y] > 0) xl[y] = ws.peaks_l[ws.off_l[y]].x;
                    if (ws.cnt_r[y] > 0) xr[y] = ws.peaks_r[ws.off_r[y]].x;
                }
            }
        });
    }
    for (auto& th : pool) {
        th.join();
    }
    return 0;
}

int32_t stereo_recon_into(void* ptr,const ReconBatchItemC* item,const int16_t* l1,const uint16_t* l2,
    const int16_t* r1,const uint16_t* r2,const uint8_t* vl,const uint8_t* vr,int w,int h,
    const double* q,const ReconConfigC* cfg,float* output,float* cache,int mode){
    return stereo_recon_into_features(ptr,item,l1,l2,r1,r2,vl,vr,w,h,q,cfg,output,cache,mode,nullptr);
}

int32_t stereo_recon_into_features(void* ptr,const ReconBatchItemC* item,const int16_t* l1,const uint16_t* l2,
    const int16_t* r1,const uint16_t* r2,const uint8_t* vl,const uint8_t* vr,int w,int h,
    const double* q,const ReconConfigC* cfg,float* output,float* cache,int mode,FrameFeatures* features,
    const uint8_t* sensor_l,const uint8_t* sensor_r){
    if(!ptr || !item || !cfg || !output || mode<0 || mode>2 ||
       cfg->subpixel_method<0 || cfg->subpixel_method>3 ||
       (mode && (!cache || cfg->quality_matching || cfg->max_candidates_per_row>3)))return -1;
    if(features){
        if(mode || w>65535 || h>65535 || cfg->max_candidates_per_row<1 ||
           int64_t(h)*cfg->max_candidates_per_row>65535)return -1;
        features->left.clear();features->right.clear();features->matches.clear();
    }
    if(mode==2){
        for(int y=0;y<h;++y){
            const float n=cache[7*y];
            if(!(n>=0 && n<=3) || n!=float(int(n)))return -1;
        }
    }
    thread_local std::vector<float> xyz,intensity;
    reconstruct_pair_internal(*item,l1,l2,r1,r2,vl,vr,w,h,q,*cfg,
        *static_cast<ReconWorkspace*>(ptr),xyz,intensity,cache,mode,features,sensor_l,sensor_r);
    if(intensity.size()>size_t(h) || xyz.size()!=3*intensity.size())return -1;
    for(size_t i=0;i<intensity.size();++i){
        std::copy_n(xyz.data()+i*3,3,output+4*i);
        output[4*i+3]=intensity[i];
    }
    return int(intensity.size());
}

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
) {
    if (!item || !map_l1 || !map_l2 || !map_r1 || !map_r2 || !valid_l || !valid_r || !q_mat16 || !cfg || !out) {
        return -1;
    }
    if (pin_big_cores) {
        pin_big_cores_if_available();
    }
    ReconWorkspace local_ws;
    ReconWorkspace* ws = ws_handle ? static_cast<ReconWorkspace*>(ws_handle) : &local_ws;

    thread_local std::vector<float> tmp_xyz;
    thread_local std::vector<float> tmp_int;
    reconstruct_pair_internal(
        *item, map_l1, map_l2, map_r1, map_r2, valid_l, valid_r,
        rect_w, rect_h, q_mat16, *cfg, *ws, tmp_xyz, tmp_int
    );

    const int32_t cnt = static_cast<int32_t>(tmp_int.size());
    out->count = cnt;
    out->xyz = nullptr;
    out->intensity = nullptr;
    if (cnt > 0) {
        out->xyz = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(cnt) * 3u));
        out->intensity = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(cnt)));
        if (!out->xyz || !out->intensity) {
            std::free(out->xyz);
            std::free(out->intensity);
            out->xyz = nullptr;
            out->intensity = nullptr;
            out->count = 0;
            return -2;
        }
        std::memcpy(out->xyz, tmp_xyz.data(), sizeof(float) * static_cast<size_t>(cnt) * 3u);
        std::memcpy(out->intensity, tmp_int.data(), sizeof(float) * static_cast<size_t>(cnt));
    }
    return 0;
}

int32_t stereo_recon_batch(
    const ReconBatchItemC* items,
    int32_t n_items,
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
    int32_t num_threads,
    ReconResultC* results
) {
    if (!items || n_items <= 0 || !results || !map_l1 || !map_l2 || !map_r1 || !map_r2 || !valid_l || !valid_r || !q_mat16 || !cfg) {
        return -1;
    }
    const int32_t nw = std::max(1, std::min(n_items, num_threads > 0 ? num_threads : 8));
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));

    for (int32_t tid = 0; tid < nw; ++tid) {
        pool.emplace_back([&]() {
            if (nw <= 4) {
                pin_big_cores_if_available();
            }
            ReconWorkspace ws;
            ws.ensure_dims(rect_w, rect_h);
            std::vector<float> tmp_xyz;
            std::vector<float> tmp_int;
            for (;;) {
                const int32_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_items) {
                    break;
                }
                reconstruct_pair_internal(
                    items[i], map_l1, map_l2, map_r1, map_r2, valid_l, valid_r,
                    rect_w, rect_h, q_mat16, *cfg, ws, tmp_xyz, tmp_int
                );
                const int32_t cnt = static_cast<int32_t>(tmp_int.size());
                results[i].count = cnt;
                results[i].xyz = nullptr;
                results[i].intensity = nullptr;
                if (cnt > 0) {
                    results[i].xyz = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(cnt) * 3u));
                    results[i].intensity = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(cnt)));
                    if (results[i].xyz && results[i].intensity) {
                        std::memcpy(results[i].xyz, tmp_xyz.data(), sizeof(float) * static_cast<size_t>(cnt) * 3u);
                        std::memcpy(results[i].intensity, tmp_int.data(), sizeof(float) * static_cast<size_t>(cnt));
                    } else {
                        std::free(results[i].xyz);
                        std::free(results[i].intensity);
                        results[i].xyz = nullptr;
                        results[i].intensity = nullptr;
                        results[i].count = 0;
                    }
                }
            }
        });
    }
    for (auto& th : pool) {
        th.join();
    }
    return 0;
}

void stereo_recon_free_results(ReconResultC* results, int32_t count) {
    if (!results) {
        return;
    }
    for (int32_t i = 0; i < count; ++i) {
        std::free(results[i].xyz);
        std::free(results[i].intensity);
        results[i].xyz = nullptr;
        results[i].intensity = nullptr;
        results[i].count = 0;
    }
}

} // extern C
