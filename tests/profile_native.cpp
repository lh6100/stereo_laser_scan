// Synthetic Mono8 frames only. Compile against the same shared library as V2.
#include "../engine/abi.hpp"
#include <cassert>
#include <cmath>
#include <algorithm>
#include <cstdio>
int main(){
    constexpr int w=104,h=48;
    std::vector<uint8_t> a(w*h),b(w*h),mask(w*h,1),sensor(w*h);
    std::vector<int16_t> map(2*w*h);
    std::vector<uint16_t> frac(w*h);
    std::vector<float> out(h*4);
    double Q[]={1,0,0,0,0,1,0,0,0,0,0,2,0,0,0,1};
    auto* ws=stereo_recon_ws_create(w,h);
    assert(ws);
    ReconConfigC cfg{18,12,6,3,.35,6,15,8,5,4,.5,8,{.0625,.25,.375,.25,.0625},0,0};
    ReconBatchItemC pair{a.data(),b.data(),w,h,w,w,h,w};
    FrameFeatures f;
    auto draw=[&](float sigma,float slope,float skew){
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int i=y*w+x;map[2*i]=x;map[2*i+1]=y;
            auto intensity=[&](float d){
                float s=sigma*(d>0?skew:1);
                return uint8_t(std::round(8+170*std::exp(-.5*d*d/(s*s))));
            };
            float dx=x-48.28f-slope*y;
            a[i]=intensity(dx);b[i]=intensity(dx+10);
        }
        sensor=a;
    };
    auto run=[&](int method,bool quality){
        cfg.subpixel_method=method;cfg.quality_matching=quality;
        int n=stereo_recon_into_features(ws,&pair,map.data(),frac.data(),map.data(),frac.data(),
            mask.data(),mask.data(),w,h,Q,&cfg,out.data(),nullptr,0,&f,sensor.data(),b.data());
        assert(n==h&&int(f.matches.size())==n);
        for(const auto& m:f.matches){
            assert(m.confidence>=0&&m.confidence<=1);
            assert(std::abs(m.disparity-10)<.25f);
        }
    };
    draw(1.6f,.38f,1);
    for(int method=0;method<4;method++){
        run(method,false);
        int actual=0;
        for(const auto& peak:f.left){
            if(peak.y<6||peak.y>=h-6)continue;
            assert(std::abs(peak.x-48.28f-.38f*peak.y)<.17f);
            actual+=peak.method==method;
        }
        assert(actual>=h-14);
        if(method==2)assert(f.left[0].method==1);
    }
    draw(1.25f,0,1);run(1,false);
    auto narrow=f.left[h/2];
    draw(2.6f,0,1);run(1,false);
    assert(f.left[h/2].radius>narrow.radius);
    assert(f.left[h/2].threshold!=narrow.threshold);
    draw(1.6f,0,1);
    run(3,true);
    auto clean=f.matches[h/2].confidence;
    assert(f.left[h/2].method==3);
    // Dark-subtracted stripe is identical, but original Mono8 hit 255.
    for(int y=0;y<h;y++)sensor[y*w+48]=255;
    run(3,true);
    auto clipped=f.left[h/2];
    assert(clipped.method==1 && clipped.saturation>0 && f.right[h/2].saturation==0);
    assert(std::abs(clipped.saturation-1.f/(2*clipped.radius+1))<1e-5);
    assert(f.matches[h/2].confidence<clean);
    draw(1.6f,0,2.2f);run(1,false);
    assert(f.left[h/2].asymmetry>narrow.asymmetry+.02f);
    stereo_recon_ws_destroy(ws);
    std::puts("Profiles OK");
}
