#include "motion.hpp"
#include <cassert>
#include <cstdio>
int main(){
    const double a=-33*M_PI/180, b=-27*M_PI/180, v=.025;
    v2::Profile path(a,b,v);
    v2::Grid grid{a+.5*v*path.ramp,.06*M_PI/180,b-.5*v*path.ramp};
    double prev=a,goal=0,last=-1,x=0,s=0;
    bool cruise=false;
    for(double t=0;t<path.total+.0005;t+=.0005){
        path.sample(t,x,s,cruise);
        assert(x>=prev-1e-12 && x<=b+1e-12 && s>=0 && s<=v+1e-12);
        prev=x;
        if(cruise && grid.cross(x,t-last>=.0225,goal)){
            assert(std::abs(s-v)<1e-9 && std::abs(x-goal)<v*.000501);
            last=t;
        }
    }
    assert(std::abs(x-b)<1e-10 && !cruise && grid.next==grid.count() && grid.skipped==0);
    v2::CountRamp count(.038, .001, 12.5);
    int previous=30000, last_change=0, changes=0;
    for(int i=0; i<=14000; ++i){
        int next=count.tick(30000);
        if(next!=previous){
            assert(next==previous+1);
            assert(i-last_change==10 || i-last_change==11);
            ++changes;
            last_change=i;
        }
        previous=next;
    }
    assert(changes==int(14*.038*65535/25));
    // Observed frame 94: 22.2642 ms from previous write at target + 0.33 us.
    for(std::int64_t period : {17500000,22500000,41250000,44000000}){
        constexpr std::int64_t target=8384174946289LL;
        v2::EdgeWindow first(target,period,0);
        assert(first.due==target && first.valid(target));
        v2::EdgeWindow delay(target,period,target-period+236130);
        assert(!delay.valid(target+330) && delay.due==target+36130);
        assert(delay.valid(delay.due) && !delay.valid(target+500001));
        v2::EdgeWindow recover(target+period,period,delay.due+8000);
        assert(recover.due==target+period);
        v2::EdgeWindow old(target,period,target-period+253680);
        assert(old.due==target+53680);
        v2::EdgeWindow boundary(target,period,target-period+700000);
        assert(boundary.valid(target+500000));
        v2::EdgeWindow impossible(target,period,target-period+700001);
        assert(impossible.due>impossible.latest && !impossible.valid(impossible.due));
    }
    v2::Grid gap{0,.1,1};
    assert(!gap.cross(.1,false,goal));
    assert(gap.cross(.35,true,goal) && gap.skipped==3 && !gap.cross(.35,true,goal));
    printf("6 deg test: %d cruise triggers, no skipped grid positions\n",grid.next);
}
