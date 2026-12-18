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
        : start(a),end(b),v(b<a ? -speed : speed),ramp(std::min(rise,std::abs(b-a)/(2*speed))),
          total(std::abs(b-a)/speed+ramp) {}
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
    int tick(int initial,int direction=1) {
        if (code < 0) { code = initial; return code; }
        phase += increment;
        if (phase >= scale) { phase -= scale; code+=direction; }
        return code;
    }
};
// Keep the absolute timeline. A delayed GPIO write only shifts subsequent
// edges until the minimum inter-trigger gap can be met on schedule again.
struct EdgeWindow {
    static constexpr std::int64_t early_ns=200000, late_ns=500000;
    // Budget for waking CPU6 from idle and dispatching the FIFO thread.
    // This is a wake-up time only. The permitted GPIO window is unchanged.
    static constexpr std::int64_t wake_lead_ns=1000000;
    std::int64_t due, latest;
    EdgeWindow(std::int64_t target, std::int64_t period, std::int64_t previous)
        : due(previous ? std::max(target,previous+period-early_ns) : target),
          latest(target+late_ns) {}
    std::int64_t wake_at() const { return due-wake_lead_ns; }
    bool valid(std::int64_t when) const { return when>=due && when<=latest; }
};
struct Grid {
    double origin=0,step=0,limit=0;
    int next=0,skipped=0;
    int sign()const{return step<0?-1:1;}
    double target()const{return origin+next*step;}
    int count()const{return int(std::floor((limit-origin)/step+1e-9))+1;}
    // Use an absolute grid. Never burst multiple triggers on the same sample.
    bool cross(double angle, bool ready, double& goal){
        if(!ready || next>=count() || sign()*(angle-target()) < -1e-12)return false;
        int reached=std::min(count()-1,int(std::floor((angle-origin+sign()*1e-12)/step)));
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
