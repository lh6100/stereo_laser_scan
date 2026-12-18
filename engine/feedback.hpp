#pragma once
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
namespace v2 {
struct FeedbackSample {
    double pos=0, vel=0, sample=0, elapsed=0;
    bool valid(double now) const {
        return std::isfinite(pos) && std::isfinite(vel) && std::isfinite(sample)
            && std::isfinite(elapsed) && sample>0 && now-sample<=.012 && sample<=now+.002;
    }
};

// One motor producer. The trigger reads only published slots. Sequentially
// consistent atomics also guard against a preempted reader spanning a wrap.
class FeedbackRing {
    static_assert(std::atomic<double>::is_always_lock_free);
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    struct alignas(64) Slot {
        std::atomic<uint64_t> seq{0};
        std::atomic<double> pos{0}, vel{0}, sample{0}, elapsed{0};
    };
    std::array<Slot,64> slots{};
    alignas(64) std::atomic<uint64_t> head{0};
public:
    template<class BeforeCommit> void publish(FeedbackSample s,BeforeCommit before_commit) {
        const auto seq=head.load()+1;
        auto& slot=slots[seq%slots.size()];
        slot.seq=0;
        slot.pos=s.pos;slot.vel=s.vel;slot.sample=s.sample;slot.elapsed=s.elapsed;
        before_commit();
        slot.seq=seq;
        head=seq;
    }
    void publish(FeedbackSample s){publish(s,[]{});}
    bool latest(FeedbackSample& result) const {
        for(int retry=0;retry<3;++retry){
            const auto seq=head.load();
            if(!seq)return false;
            const auto& slot=slots[seq%slots.size()];
            if(slot.seq.load()!=seq)continue;
            FeedbackSample tmp{slot.pos.load(),slot.vel.load(),slot.sample.load(),slot.elapsed.load()};
            if(slot.seq.load()==seq){result=tmp;return true;}
        }
        return false;
    }
};
}
