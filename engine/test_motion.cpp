#include "motion.hpp"
#include "feedback.hpp"
#include <thread>
#include <cassert>
#include <cstdio>
int main(){
    {
    v2::Profile forward(-.897803,-.372511,.038),reverse(-.372511,-.897803,.038);
    v2::CountRamp counts(.038,.001,12.5);
    assert(forward.total==reverse.total);
    int last=31000;
    for(int i=0;i<=15000;i++){
        double a,b,x,y;bool c,d;
        forward.sample(i*.001,a,x,c);
        reverse.sample(i*.001,b,y,d);
        assert(c==d && std::abs(a+b+1.270314)<1e-10 && x==-y && y<=0);
        assert(b>=-.897803 && b<=-.372511);
        int code=counts.tick(31000,-1);
        assert(code<=last && code>=last-1);last=code;
    }
    assert(last==31000-int(15*.038*65535/25));
    v2::Grid g{-.4,-.01,-.6};
    double goal;
    assert(g.count()==21 && !g.cross(-.399,true,goal));
    assert(g.cross(-.4,true,goal) && goal==-.4);
    assert(!g.cross(-.42,false,goal));
    assert(g.cross(-.42,true,goal) && g.skipped==1 && std::abs(goal+.42)<1e-9);
    }
    {
    v2::FeedbackRing ring;
    v2::FeedbackSample s;
    assert(!ring.latest(s));
    // Pause the writer exactly while the trigger for frame 552 arrives.
    for(int i=1;i<=551;++i)ring.publish({double(i),.038,6986.252882,23.375});
    ring.publish({552,.038,6986.253881,23.376},[&]{
        assert(ring.latest(s) && s.pos==551 && s.valid(6986.253884));
    });
    assert(ring.latest(s) && s.pos==552 && s.valid(6986.253884));
    assert(!s.valid(6986.267) && !s.valid(6986.250));
    v2::FeedbackRing race;
    std::atomic<bool> done{false};
    std::thread writer([&]{
        for(int i=1;i<=1000000;++i)race.publish({double(i),2.*i,3.*i,4.*i});
        done=true;
    });
    do {
        if(race.latest(s))assert(s.vel==2*s.pos && s.sample==3*s.pos && s.elapsed==4*s.pos);
    }while(!done);
    writer.join();
    assert(race.latest(s) && s.pos==1000000);
    }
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
        // A 752.74 us wake delay used to miss the 500 us deadline with 120 us lead.
        constexpr std::int64_t wake_delay=752740;
        assert(!first.valid(target-120000+wake_delay));
        assert(first.wake_at()+wake_delay<first.due);
        assert(!first.valid(first.wake_at()) && !first.valid(first.due-1));
        assert(first.valid(target+500000) && !first.valid(target+500001));
        v2::EdgeWindow delay(target,period,target-period+236130);
        assert(!delay.valid(target+330) && delay.due==target+36130);
        assert(delay.wake_at()==delay.due-1000000);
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
