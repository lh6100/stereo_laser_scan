#pragma once
#include <cmath>
#include <algorithm>
#include <cstdint>
namespace v2 {
// Integrated cubic smoothstep speed, zero endpoint acceleration.
// The useful window lies strictly inside the commanded travel.
struct Profile {
    double start, end, v, ramp, total;
    Profile(double a, double b, double speed, double rise=0.35)
        : start(a),end(b),v(speed),ramp(std::min(rise,(b-a)/(2*speed))),
          total((b-a)/speed+ramp) {}
    double offset(double s) const {return v*ramp*s*s*s*(1-0.5*s);}
    void sample(double t,double& x,double& speed,bool& cruise) const {
        t=std::clamp(t,0.0,total);
        cruise=t>=ramp && t<total-ramp;
        if(cruise){x=start+v*(t-0.5*ramp);speed=v;return;}
        bool up=t<ramp;
        double s=(up?t:total-t)/ramp;
        speed=v*s*s*(3-2*s);
        x=up?start+offset(s):end-offset(s);
    }
};
// Absolute count and fractional carry in units of 1e-9 MIT codes.
// Use transmitted ticks so a late wake never causes a burst of steps.
struct CountRamp {
    static constexpr std::int64_t scale = 1000000000;
    std::int64_t increment, phase = 0;
    int code = -1;
    CountRamp(double speed, double period, double pmax)
        : increment(std::llround(speed*period*65535/(2*pmax)*scale)) {}
    int tick(int initial) {
        if (code < 0) { code = initial; return code; }
        phase += increment;
        if (phase >= scale) { phase -= scale; ++code; }
        return code;
    }
};
struct Grid {
    double origin=0,step=0,limit=0;
    int next=0,skipped=0;
    double target()const{return origin+next*step;}
    int count()const{return int(std::floor((limit-origin)/step+1e-9))+1;}
    // Use an absolute grid. Never burst multiple triggers on the same sample.
    bool cross(double angle, bool ready, double& goal){
        if(!ready || next>=count() || angle+1e-12<target())return false;
        int reached=std::min(count()-1,int(std::floor((angle-origin+1e-12)/step)));
        skipped+=std::max(0,reached-next);
        next=std::max(next,reached);
        goal=target();++next;
        return true;
    }
};
struct Hooks {
    void* ctx;
    int (*tick)(void*,double,double,double,double,double,bool,bool);
    void (*off)(void*);
};
}
