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
    v2::Grid gap{0,.1,1};
    assert(!gap.cross(.1,false,goal));
    assert(gap.cross(.35,true,goal) && gap.skipped==3 && !gap.cross(.35,true,goal));
    printf("6 deg test: %d cruise triggers, no skipped grid positions\n",grid.next);
}
