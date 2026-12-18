#include "abi.hpp"
#include "motion.hpp"
#include "feedback.hpp"
#include <opencv2/imgcodecs.hpp>
#include <atomic>
#include <array>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <thread>
#include <future>
#include <sched.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <vector>

namespace v2 {
using namespace std::chrono_literals;
namespace fs=std::filesystem;
using U8=unsigned char;
struct RoiStage {
    double lower;
    int left,right;
    const int16_t *l1,*r1;
    const uint16_t *l2,*r2;
    const U8 *vl,*vr;
    const double *q;
};
struct Job {
    int w,h,rw,rh,frames,workers,slots,pulse,laser,dark_reference,clocked;
    double step,min_dt,first,last,speed,exposure;
    const char *source,*out;
    void *left,*right;
    const int16_t *l1;
    const uint16_t *l2;
    const int16_t *r1;
    const uint16_t *r2;
    const U8 *vl,*vr,*bg_l,*bg_r;
    const double *q;
    const ReconConfigC *cfg;
    U8* bank;         // Optional task-owned raw pairs plus one dark pair.
    float* peaks;     // Per-frame left candidates, reused only for a right-map correction.
    int bank_frames,cache_mode,capacity,encoders;
    const RoiStage* stages;
    const int* replay_stages;
    int (*move_roi)(int);
    int initial_stage,no_light,features;
};
struct Event {
    double time=0,goal=0,pos=0,vel=0,sample=0,elapsed=0,deadline=0,spacing_wait_us=0,gpio_write_us=0;
    int stage=0;
};
struct Frame {
    uint32_t clipped_l=0,clipped_r=0;
    cv::Mat a,b;
    Event event;
    GigeFrameMeta left{},right{};
    int id=0,count=0;
    bool ready=false,saved=false;
    std::vector<float> result;
    FrameFeatures features;
};
static uint32_t saturated(const cv::Mat& image){
    uint32_t n=0;
    for(int y=0;y<image.rows;y++){
        const auto* line=image.ptr<uint8_t>(y);
        for(int x=0;x<image.cols;x++)n+=line[x]==255;
    }
    return n;
}
static double now(){
    timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;
}
static std::string name(int i){
    char s[24];snprintf(s,sizeof(s),"%04d.png",i);return s;
}
static bool level(int fd,bool high){
    return fd>=0 && pwrite(fd,high?"1":"0",1,0)==1;
}
static void check(bool ok,const char* msg){
    if(!ok)throw std::runtime_error(msg);
}
static void png(const fs::path& file,const cv::Mat& im){
    auto tmp=file.string()+".part.png";
    // OpenCV's default PNG strategy is lossless and much faster on these mono frames.
    check(cv::imwrite(tmp,im),"PNG write failed");
    fs::rename(tmp,file);
}
static void decode(const fs::path& file,cv::Mat& buf){
    auto x=cv::imread(file,cv::IMREAD_UNCHANGED);
    check(x.size()==buf.size() && x.type()==CV_8UC1,"PNG missing, damaged or unexpected dimensions");
    x.copyTo(buf);
}
struct Pipeline {
    Job j;
    bool live;
    fs::path src,out;
    Grid grid;
    double lit_at=0;
    std::atomic<double> last_pulse{0};
    std::atomic<bool> lit{false},pending{false},stopping{false};
    std::mutex edge;
    int wake=-1;
    std::thread trigger;
    Event request;
    void signal_trigger(){
        // Only one outstanding request plus a possible shutdown notification.
        int rc;
        do { rc=eventfd_write(wake,1); } while(rc<0 && errno==EINTR);
        if(rc<0)fail("trigger notification failed");
    }
    // Single producer on the motor core. Publish the latest sample without waiting for GPIO.
    FeedbackRing feedback;
    std::thread mover;
    int roi_fd=-1;
    // Each switch can use the overlap for at most one extra image.
    // Separate tickets prevent a late wake from acting on a newer request.
    enum MoveState { waiting, issued, deferred };
    struct Move {
        std::atomic<MoveState> state{waiting};
        int frame=0,stage=0;
        double edge=0,wake=0,checked=0,ack=0;
        uint64_t left=0,right=0;
    };
    std::array<Move,6> moves;
    std::atomic<int> requested{0};
    std::array<std::array<cv::Mat,2>,4> backgrounds;
    // GPIO never waits for GVCP or Python. Verify the new position in BOTH
    // frame leaders before releasing pixels to the reconstruction workers.
    void move_loop(){
        pthread_setname_np(pthread_self(),"stereo-roi");
        // The trigger on CPU 6 has higher priority (FIFO 30). Network
        // readers and the Python GVCP workers retain their original masks.
        cpu_set_t set; CPU_ZERO(&set);CPU_SET(6,&set);
        sched_param sp{};sp.sched_priority=20;
        check(!sched_setaffinity(0,sizeof(set),&set) &&
              !sched_setscheduler(0,SCHED_FIFO,&sp),"ROI scheduling failed");
        for(int index=0;;++index){
            eventfd_t token;
            int rc;
            do{rc=eventfd_read(roi_fd,&token);}while(rc<0&&errno==EINTR);
            check(!rc,"ROI wake failed");
            if(stopping||failed)return;
            check(index<requested.load(),"ROI ticket missing");
            auto& m=moves[index];
            const auto count=uint64_t(refs+m.frame);
            const double edge_time=m.edge;
            m.wake=now();
            if(m.state==deferred)continue;
            // Short exposure does not mean that the current ROI has latched.
            // Wait for both GVSP leaders, never the much later image trailers.
            const auto when=llround((edge_time+std::max(.0065,j.exposure+.0005))*1e9);
            timespec ts{when/1000000000,when%1000000000};
            do{rc=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&ts,nullptr);}while(rc==EINTR);
            check(!rc,"ROI clock failed");
            // Reserve time to dispatch both control packets before the next
            // edge. Do not issue either one if the safe window has passed.
            const auto deadline=edge_time+j.min_dt-.0055;
            while(!stopping && !failed && now()<deadline &&
                (gige_rx_leaders(j.left)<count || gige_rx_leaders(j.right)<count))
                std::this_thread::sleep_for(60us);
            if(stopping||failed)return;
            m.left=gige_rx_leaders(j.left);
            m.right=gige_rx_leaders(j.right);
            m.checked=now();
            if(m.checked>=deadline || m.left<count || m.right<count){
                m.state=deferred;
                continue;
            }
            check(m.left==count && m.right==count,"ROI 切换前双目帧头序号异常");
            MoveState expected=waiting;
            if(!m.state.compare_exchange_strong(expected,issued))continue;
            check(j.move_roi(m.stage)==0,"双目 OffsetY 写入失败");
            m.ack=now();
        }
    }
    void verify_stage(const Frame& f,int s){
        auto& p=j.stages[s];
        if(int(f.left.offset_y)!=p.left || int(f.right.offset_y)!=p.right)
            throw std::runtime_error("ROI mismatch frame="+std::to_string(f.id)+" stage="+std::to_string(s)+
                " actual="+std::to_string(f.left.offset_y)+"/"+std::to_string(f.right.offset_y)+
                " expected="+std::to_string(p.left)+"/"+std::to_string(p.right));
    }
    bool launched=false;
    int slots_due=0;
    static int64_t ns(){
        timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);
        return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
    }
    void timed_loop(){
        const int64_t anchor=llround(request.time*1e9)+2500000;
        const int64_t period=llround(j.min_dt*1e9);
        int64_t previous=0;
        int stage=j.initial_stage;
        Move* pending_move=nullptr;
        bool retry=false;
        for(int i=0;i<slots_due;++i){
            const int64_t target=anchor+int64_t(i)*period;
            const EdgeWindow window(target,period,previous);
            if(window.due>window.latest){
                fail("上一帧 GPIO 写入延迟过大，无法在 500 微秒内满足双目最小触发间隔");return;
            }
            // During ROI capture a loaded CPU6 has taken >2 ms to wake.
            // Budget 3 ms for dispatch. Keep the absolute deadline and
            // the 500 us stop condition, including on the very first edge.
            const int64_t early=j.stages ? window.due-3000000 : window.wake_at();
            const timespec alarm{early/1000000000,early%1000000000};
            int rc;
            do{rc=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&alarm,nullptr);}while(rc==EINTR);
            if(rc){fail("trigger clock wait failed");return;}
            const auto woke=ns();
            if(stopping||failed||!lit)return;
            if(i-consumed.load()>=int(events.size())-1){fail("timed event queue full");return;}
            Event e{};
            e.deadline=target*1e-9;
            e.goal=grid.origin+grid.sign()*j.speed*(.0025+i*j.min_dt+.5*j.exposure);
            e.spacing_wait_us=(window.due-target)*.001;
            while(ns()<window.due){
                if(stopping||failed||!lit)return;
            }
            if(pending_move){
                // No waiting on the GPIO thread. Cancel any unclaimed ticket
                // before taking another image with the unchanged geometry.
                MoveState expected=waiting;
                pending_move->state.compare_exchange_strong(expected,deferred);
                if(expected==issued){
                    stage=pending_move->stage;
                    retry=false;
                }else if(retry || i+1>=slots_due){
                    fail("ROI 连续错过切换窗口或已到行程末端，见 roi_switch.csv");return;
                }else retry=true;
                pending_move=nullptr;
            }
            const auto lock_start=ns();
            {
                std::lock_guard<std::mutex> lk(edge);
                if(stopping||failed||!lit)return;
                FeedbackSample sample;
                const bool fresh=feedback.latest(sample);
                e.pos=sample.pos;e.vel=sample.vel;e.sample=sample.sample;e.elapsed=sample.elapsed;
                const auto before=ns();
                const double cur=before*1e-9;
                if(!fresh || !sample.valid(cur) || !window.valid(before)){
                    std::fprintf(stderr,"timed frame %d late_us=%.2f age_ms=%.2f interval_ms=%.4f fresh=%d "
                        "wake_delay_us=%.2f spin_overrun_us=%.2f lock_sample_us=%.2f spacing_wait_us=%.2f\n",
                        i+1,(before-target)*.001,fresh?(cur-e.sample)*1e3:-1.,(before-previous)*1e-6,int(fresh),
                        (woke-early)*.001,(lock_start-std::max(woke,window.due))*.001,
                        (before-lock_start)*.001,e.spacing_wait_us);
                    fail(!window.valid(before) ? "等时触发调度延迟超过 500 微秒，已停止扫描" :
                         (!fresh?"没有已提交的电机反馈，已停止扫描":"电机反馈过期或时间异常，已停止扫描"));return;
                }
                if(!level(j.pulse,true)){fail("camera trigger failed");return;}
                previous=ns();
                e.time=previous*1e-9;
                e.gpio_write_us=(previous-before)*.001;
            }
            e.stage=stage;
            const int next_stage=stage+grid.sign();
            // The shared boundary is the lower edge of the higher numbered stage.
            if(j.stages && i+1<slots_due && next_stage>=0 && next_stage<4 &&
               (retry || (grid.sign()>0 ? e.pos>=j.stages[next_stage].lower : e.pos<j.stages[stage].lower))){
                const int ticket=requested.load();
                if(ticket>=int(moves.size())){level(j.pulse,false);fail("ROI ticket overflow");return;}
                pending_move=&moves[ticket];
                pending_move->stage=next_stage;
                pending_move->edge=e.time;
                pending_move->frame=i+1;
                requested.store(ticket+1);
                if(eventfd_write(roi_fd,1)<0){level(j.pulse,false);fail("ROI notification failed");return;}
            }
            timespec pulse{0,300000};
            while(nanosleep(&pulse,&pulse)<0 && errno==EINTR){}
            if(!level(j.pulse,false)){fail("camera trigger reset failed");return;}
            events[i%events.size()]=e;
            fired.store(i+1);
            cv.notify_all();
        }
    }
    void trigger_loop(){
        for(;;){
            eventfd_t n;
            if(eventfd_read(wake,&n)<0){
                if(errno==EINTR)continue;
                fail("trigger wait failed");return;
            }
            if(stopping || failed)return;
            if(!pending)continue;
            if(j.clocked){timed_loop();return;}
            Event e=request;
            {
                std::lock_guard<std::mutex> lock(edge);
                if(stopping || failed || !lit)return;
                if(now()-e.time>0.001 || now()-e.sample>0.045){fail("late trigger request");return;}
                if(!level(j.pulse,true)){fail("camera trigger failed");return;}
                e.time=now();
                last_pulse=e.time;
            }
            timespec pulse{0,300000};
            while(nanosleep(&pulse,&pulse)<0 && errno==EINTR){}
            if(!level(j.pulse,false)){fail("camera trigger reset failed");return;}
            const int i=fired.load();
            events[i%events.size()]=e;
            fired.store(i+1);
            pending=false;
            cv.notify_all();
        }
    }
    void start_trigger(){
        wake=eventfd(0,EFD_CLOEXEC);
        check(wake>=0,"trigger eventfd");
        std::promise<void> ready;
        auto started=ready.get_future();
        trigger=std::thread([this,init=std::move(ready)]() mutable {
            try{
                pthread_setname_np(pthread_self(),"camera-pulse");
                if(auto cpu=getenv("STEREO_TRIGGER_CPU")){
                    int core=std::stoi(cpu);
                    auto priority=getenv("STEREO_TRIGGER_FIFO");
                    check(core>=0 && core<CPU_SETSIZE && priority,"invalid trigger scheduling");
                    cpu_set_t set; CPU_ZERO(&set); CPU_SET(core,&set);
                    sched_param param{};param.sched_priority=std::stoi(priority);
                    check(!sched_setaffinity(0,sizeof(set),&set) &&
                          !sched_setscheduler(0,SCHED_FIFO,&param),"trigger scheduling failed");
                }
                if(j.clocked){
                    cpu_set_t set; CPU_ZERO(&set);
                    sched_param param{};
                    check(!sched_getaffinity(0,sizeof(set),&set) && CPU_COUNT(&set)==1 &&
                          CPU_ISSET(6,&set) && sched_getscheduler(0)==SCHED_FIFO &&
                          !sched_getparam(0,&param) && param.sched_priority==30,
                          "timed mode requires verified CPU6 FIFO30");
                }
                init.set_value();
            }catch(...){init.set_exception(std::current_exception());return;}
            guarded(&Pipeline::trigger_loop);
        });
        started.get();
    }
    cv::Mat reference[2];
    int refs=0;
    std::array<Event,512> events{};
    std::atomic<int> fired{0},consumed{0},written{0},max_used{0};
    std::atomic<bool> done{false},failed{false};
    std::mutex mu,err_mu;
    std::condition_variable cv;
    std::string message;
    std::vector<Frame> ring;
    int produced=0,assigned=0;
    bool eof=false;
    std::vector<std::thread> workers;
    std::thread receiver,publisher;
    int released=0,save_next=0,save_done=0,computed=0;
    int save_peak=0,compute_peak=0;
    double decode_s=0,compute_s=0,encode_s=0,output_s=0,first_result=0;
    double first_pair=0,last_pair=0;
    bool save_png()const{return live && (!j.bank || j.encoders>0);}
    size_t pixels()const{return size_t(j.w)*j.h;}
    void attach(Frame& f,int i){
        if(!j.bank)return;
        check(i<j.bank_frames,"raw image bank exhausted");
        auto* ptr=j.bank+2*pixels()*i;
        f.a=cv::Mat(j.h,j.w,CV_8U,ptr);
        f.b=cv::Mat(j.h,j.w,CV_8U,ptr+pixels());
    }
    // A bank stores immutable full-scan images independently of ring slots.
    // Without it both the encoder and publisher must retire the slot.
    void retire(){
        while(released<written && ring[released%j.slots].saved)++released;
        cv.notify_all();
    }
    std::ofstream cloud,meta;
    std::ofstream peak_l,peak_r,pair_file,index_file;
    template<class T> static void append(std::ofstream& file,const std::vector<T>& records){
        if(!records.empty())file.write(reinterpret_cast<const char*>(records.data()),records.size()*sizeof(T));
    }
    Hooks hooks{this,tick_cb,off_cb};
    explicit Pipeline(const Job& desc):j(desc),live(j.left!=nullptr),src(j.source),out(j.out) {
        check(j.w>0 && j.h>0 && j.w<=2448 && j.h<=2048 && j.rw==(j.stages?1024:j.h) && j.rh==j.w,"invalid geometry");
        if(j.stages)check(j.w==2448 && j.h==512 && j.initial_stage>=0 && j.initial_stage<4 &&
            (live ? j.clocked && j.move_roi && std::abs(j.min_dt-1./60)<1e-9 : j.replay_stages!=nullptr),"invalid dynamic ROI");
        check(j.workers>0 && j.workers<=8 && j.slots>=j.workers && j.slots<=512,"invalid pool");
        if(live){
            check(j.right && j.laser>=0 && j.pulse>=0 && j.step>0 && j.speed>0 && j.min_dt>0,"invalid capture");
            Profile p(j.first,j.last,j.speed);
            check(std::isfinite(j.first) && std::isfinite(j.last) && j.first!=j.last,"invalid sweep");
            const int dir=j.last>j.first ? 1 : -1;
            const double origin=j.first+.5*p.v*p.ramp;
            grid={origin,dir*j.step,dir*std::max(dir*origin+j.step,dir*j.last-.5*j.speed*p.ramp-.001)};
            check(grid.count()>=2 && grid.count()<10000,"invalid grid");
            if(j.clocked){
                check(j.min_dt>=(j.stages?1./60:.0175) && j.min_dt<=.1 && j.exposure>0 && j.exposure<=.010,
                      "invalid timed capture parameters");
                // Leave 2 ms for the servo transition in addition to the full exposure.
                slots_due=1+int(std::floor((p.total-2*p.ramp-.0045-j.exposure)/j.min_dt));
                check(slots_due>=2 && slots_due<10000,"invalid timed frame count");
            }
        }
        check(j.encoders>=0 && j.encoders<=4,"invalid encoder count");
        check(!j.bank || (j.bank_frames>0 && j.bank_frames<=9999),"invalid image bank");
        check(!j.cache_mode || (j.peaks && j.capacity>0 && j.capacity<=9999),"invalid peak cache");
        ring.resize(j.slots);
        for(auto& f:ring){
            if(!j.bank){ f.a.create(j.h,j.w,CV_8UC1);f.b.create(j.h,j.w,CV_8UC1); }
            f.result.resize(size_t(j.rh)*4);
        }
        attach(ring.front(),0);
        cloud.exceptions(std::ios::failbit|std::ios::badbit);
        meta.exceptions(std::ios::failbit|std::ios::badbit);
        cloud.open(out/"stream.bin",std::ios::binary);
        if(j.features){
            check(!j.cache_mode && !j.no_light,"incompatible subpixel feature mode");
            auto open=[this](std::ofstream& f,const char* name){
                f.exceptions(std::ios::badbit|std::ios::failbit);
                f.open(out/name,std::ios::binary);
            };
            open(peak_l,"peaks_l.bin");open(peak_r,"peaks_r.bin");
            open(pair_file,"matches.bin");open(index_file,"feature_counts.bin");
        }
        meta.open(out/"frames.csv");
        meta<<std::setprecision(17)<<"trigger_index,t_trigger_mono,target_rad,motor_pos_rad,motor_vel_rad_s,feedback_mono,elapsed_s,block_id,left_ts_ns,right_ts_ns,points,trigger_deadline_mono,spacing_wait_us,gpio_write_us";
        if(j.stages)meta<<",roi_stage,left_offset_y,right_offset_y";
        meta<<",clipped_l,clipped_r";
        meta<<'\n';
    }
    void fail(const char* msg){
        std::lock_guard<std::mutex> lk(err_mu);
        if(!failed.exchange(true)) message=msg;
        cv.notify_all();
    }
    void dark(){
        if(live){
            std::lock_guard<std::mutex> lock(edge);
            const bool low=level(j.laser,false);
            if(!level(j.pulse,false) || !low)fail("GPIO reset failed");
            lit=false;
        }
    }
    static void off_cb(void* ptr){static_cast<Pipeline*>(ptr)->dark();}
    static int tick_cb(void* ptr,double pos,double vel,double sample,double elapsed,double cmd,bool sweep,bool cruise){
        auto& p=*static_cast<Pipeline*>(ptr);
        if(p.failed)return -1;
        if(!sweep || (!cruise && (p.grid.next>0 || p.launched))){
            if(p.lit)p.dark();
            return p.failed?-1:0;
        }
        if(!p.lit){
            if(!level(p.j.laser,!p.j.no_light)){p.fail("laser GPIO failed");return -1;}
            p.lit=true;p.lit_at=now();
        }
        const double t=now();
        if(!cruise || t-p.lit_at<0.05)return 0;
        if(t-sample>0.045 || sample>t+0.002){std::fprintf(stderr,"stale feedback: t-sample=%.4f\n",t-sample);p.fail("stale feedback at trigger");return -1;}
        if(p.j.clocked){
            p.feedback.publish({pos,vel,sample,elapsed});
            if(!p.launched){
                p.launched=true;
                p.request.time=t;
                p.pending=true;
                p.signal_trigger();
            }
            return p.failed?-1:0;
        }
        // Bounded extrapolation to estimated mid-exposure. No assumption of arrival at a commanded angle.
        double goal;
        double predicted=pos+cmd*(t-sample+0.5*p.j.exposure);
        if(!p.grid.cross(predicted,!p.pending && t-p.last_pulse.load()>=p.j.min_dt,goal))return 0;
        const int i=p.fired.load();
        if(i-p.consumed.load()>=int(p.events.size())-1){p.fail("trigger queue overflow");return -1;}
        // SPSC single slot. No pulse width delay or GPIO writes on the CAN path.
        p.request={t,goal,pos,vel,sample,elapsed};
        p.pending=true;
        p.signal_trigger();
        return p.failed?-1:0;
    }
    struct CameraStats {
        GigeFrameMeta last{};
        int popped=0, timeouts=0, invalid=0;
    } camera[2];
    // Called after joining both the receiver and the trigger. The GigE
    // handles still belong to the live Python rig until engine_free returns.
    void diagnostics() noexcept {
        if(!live)return;
        try{
            std::ofstream file(out/"camera_stats.csv");
            file<<"side,complete,incomplete,stale,popped,timeouts,invalid,block_id,timestamp_ns,received_packets,expected_packets,background_pairs,triggers,written,queue_peak\n";
            for(int i=0;i<2;++i){
                uint64_t good=0,bad=0,stale=0;
                gige_rx_get_stats(i?j.right:j.left,&good,&bad,&stale);
                const auto& c=camera[i];
                file<<(i?"right":"left")<<','<<good<<','<<bad<<','<<stale<<','<<c.popped<<','
                    <<c.timeouts<<','<<c.invalid<<','<<c.last.block_id<<','<<c.last.timestamp_ns<<','
                    <<c.last.received_packets<<','<<c.last.expected_packets<<','<<refs<<','
                    <<fired.load()<<','<<written.load()<<','<<max_used.load()<<'\n';
            }
            file.flush();
            if(!file)std::fprintf(stderr,"camera_stats.csv write failed\n");
            if(j.stages){
                std::ofstream log(out/"roi_switch.csv");
                log<<"frame,next_stage,expected_leaders,left_leaders,right_leaders,wake_us,check_us,ack_us,result\n";
                for(int i=0;i<requested.load();++i){
                    auto& m=moves[i];
                    auto us=[&](double t){return t?(t-m.edge)*1e6:-1.;};
                    log<<m.frame<<','<<m.stage<<','<<refs+m.frame<<','<<m.left<<','<<m.right
                       <<','<<us(m.wake)<<','<<us(m.checked)<<','<<us(m.ack)<<','
                       <<(m.state==issued?(m.ack?"ack":"sent"):(m.state==deferred?"deferred":"pending"))<<'\n';
                }
            }
        }catch(...){std::fprintf(stderr,"camera diagnostics unavailable\n");}
    }
    void pop(void* handle,cv::Mat& im,GigeFrameMeta& m){
        const bool right=handle==j.right;
        auto& c=camera[right];
        double end=now()+1.5;
        while(!failed && now()<end) {
            int rc=gige_rx_pop(handle,&m,im.data,j.w*j.h,25);
            if(rc==0)continue;
            if(rc==1){++c.popped;c.last=m;}
            if(rc!=1 || !m.complete || m.width!=unsigned(j.w) || m.height!=unsigned(j.h)
                  || m.received_packets!=m.expected_packets){
                ++c.invalid;
                throw std::runtime_error(right?"右目图像不完整或尺寸异常":"左目图像不完整或尺寸异常");
            }
            return;
        }
        if(!failed)++c.timeouts;
        throw std::runtime_error(right?"右目等待图像超时":"左目等待图像超时");
    }
    void background(int stage=0){
        dark();
        check(!failed,"GPIO not low");
        std::this_thread::sleep_for(60ms);
        cv::Mat sum[2]={cv::Mat::zeros(j.h,j.w,CV_16U),cv::Mat::zeros(j.h,j.w,CV_16U)};
        for(int k=0;k<3;++k){
            check(!failed && level(j.pulse,true),"background trigger");
            std::this_thread::sleep_for(300us);
            check(level(j.pulse,false),"background reset");
            auto& f=ring[0];
            pop(j.left,f.a,f.left);pop(j.right,f.b,f.right);
            check(f.left.block_id==f.right.block_id,"background mismatch");
            if(j.stages)verify_stage(f,stage);
            cv::add(sum[0],f.a,sum[0],cv::noArray(),CV_16U);
            cv::add(sum[1],f.b,sum[1],cv::noArray(),CV_16U);
            ++refs;
            std::this_thread::sleep_for(std::chrono::duration<double>(j.min_dt));
        }
        if(j.stages){
            for(int k=0;k<2;++k){
                auto& img=backgrounds[stage][k];
                sum[k].convertTo(img,CV_8U,1./3);
                png(out/("background_"+std::to_string(stage)+(k?"_right.png":"_left.png")),img);
            }
            return;
        }
        for(int k=0;k<2;++k)sum[k].convertTo(reference[k],CV_8U,1./refs);
        if(j.bank){
            auto* dst=j.bank+2*pixels()*j.bank_frames;
            std::memcpy(dst,reference[0].data,pixels());
            std::memcpy(dst+pixels(),reference[1].data,pixels());
        }
        if(save_png()){
            png(out/"background_left.png",reference[0]);
            png(out/"background_right.png",reference[1]);
        }
        j.bg_l=reference[0].data;j.bg_r=reference[1].data;
    }
    void acquire(){
        uint64_t block=0,lt=0,rt=0;double prev=0;
        for(int i=0;!failed && (live || i<j.frames);++i){
            std::unique_lock<std::mutex> lk(mu);
            if(live){
                while(!failed && fired<=i && !done) cv.wait_for(lk,5ms);
                if(failed || (done && fired<=i))break;
                check(i-released<j.slots,"capture pool exhausted");
            }else{
                while(!failed && i-released>=j.slots)cv.wait_for(lk,25ms);
                if(failed)break;
            }
            auto& f=ring[i%j.slots];lk.unlock();
            f.id=i+1;f.ready=false;f.saved=j.bank || !save_png();
            attach(f,i);
            check(!j.cache_mode || i<j.capacity,"peak cache exhausted");
            if(live){
                f.event=events[i%events.size()];consumed=i+1;
                pop(j.left,f.a,f.left);pop(j.right,f.b,f.right);
                if(j.stages)verify_stage(f,f.event.stage);
                auto l=f.left.timestamp_ns,r=f.right.timestamp_ns;
                if(f.left.block_id!=f.right.block_id || !l || !r)
                    throw std::runtime_error("双目帧号或时间戳异常 L="+std::to_string(f.left.block_id)+" R="+std::to_string(f.right.block_id));
                if(i){
                    check(f.left.block_id==(block==65535?1:block+1),"双目帧号不连续");
                    check(l>lt,"左目时间戳未递增");
                    check(r>rt,"右目时间戳未递增");
                    auto dl=double(l-lt)*1e-9,dr=double(r-rt)*1e-9;
                    check(std::abs(dl-dr)<0.002 && std::abs(dl-(f.event.time-prev))<0.008,"trigger timestamp mismatch");
                }
                block=f.left.block_id;lt=l;rt=r;prev=f.event.time;
            }else{
                if(j.stages){
                    int s=j.replay_stages[i];
                    check(s>=0 && s<4,"invalid replay ROI");
                    f.event.stage=s;
                    f.left.offset_y=j.stages[s].left;f.right.offset_y=j.stages[s].right;
                }
                fired=i+1;
            }
            lk.lock();++produced;
            last_pair=now();if(i==0)first_pair=last_pair;
            max_used=std::max(max_used.load(),produced-released);
            compute_peak=std::max(compute_peak,produced-computed);
            if(save_png())save_peak=std::max(save_peak,produced-save_done);
            cv.notify_all();
        }
        std::lock_guard<std::mutex> lk(mu);eof=true;cv.notify_all();
    }
    void encode(){
        pthread_setname_np(pthread_self(),"stereo-png");
        // Linux nice is per-thread. Keep socket readers ahead of background work.
        errno=0;
        if(live && nice(10)==-1 && errno)std::perror("stereo-png nice");
        for(;;){
            std::unique_lock<std::mutex> lk(mu);
            // At 60 Hz let the in-memory bank absorb the entire burst.
            // The bounded ring fallback must still drain during capture.
            while(!failed && !eof && ((j.stages && j.bank) || save_next==produced))
                cv.wait_for(lk,20ms);
            if(failed || save_next==produced)return;
            const int index=save_next++;
            lk.unlock();
            Frame from_bank;
            auto& f=j.bank?from_bank:ring[index%j.slots];
            if(j.bank){
                f.id=index+1;
                attach(f,index);
            }
            double begin=now();
            png(out/"left"/name(f.id),f.a);png(out/"right"/name(f.id),f.b);
            double elapsed=now()-begin;
            lk.lock();encode_s+=elapsed;++save_done;
            if(!j.bank){f.saved=true;retire();}
        }
    }
    void process(){
        pthread_setname_np(pthread_self(),"stereo-recon");
        errno=0;
        if(live && nice(4)==-1 && errno)std::perror("stereo-recon nice");
        std::unique_ptr<void,decltype(&stereo_recon_ws_destroy)> ws(stereo_recon_ws_create(j.rw,j.rh),stereo_recon_ws_destroy);
        cv::Mat dark_l,dark_r;
        for(;;){
            std::unique_lock<std::mutex> lk(mu);
            while(!failed && !eof && assigned==produced)cv.wait_for(lk,20ms);
            if(failed || (eof && assigned==produced))return;
            auto& f=ring[assigned++%j.slots];lk.unlock();
            const auto begin=now();
            if(!live && !j.bank){
                if(j.cache_mode!=2)decode(src/"left"/name(f.id),f.a);
                decode(src/"right"/name(f.id),f.b);
            }
            const auto loaded=now();
            const U8 *left=f.a.data,*right=f.b.data;
            // During cached realignment, retain the original capture's counters.
            if(j.cache_mode!=2){
                f.clipped_l=saturated(f.a);
                f.clipped_r=saturated(f.b);
            }
            int s=f.event.stage;
            auto* m=j.stages?j.stages+s:nullptr;
            const U8* bl=m?backgrounds[s][0].data:j.bg_l;
            const U8* br=m?backgrounds[s][1].data:j.bg_r;
            if(bl && br){
                if(j.cache_mode!=2){
                    cv::subtract(f.a,cv::Mat(j.h,j.w,CV_8U,const_cast<U8*>(bl)),dark_l);
                    left=dark_l.data;
                }
                cv::subtract(f.b,cv::Mat(j.h,j.w,CV_8U,const_cast<U8*>(br)),dark_r);
                right=dark_r.data;
            }
            ReconBatchItemC pair{left,right,j.w,j.h,j.w,j.w,j.h,j.w};
            float* cache=j.cache_mode?j.peaks+size_t(f.id-1)*j.rh*7:nullptr;
            f.count=j.no_light?0:stereo_recon_into_features(ws.get(),&pair,m?m->l1:j.l1,m?m->l2:j.l2,
                m?m->r1:j.r1,m?m->r2:j.r2,m?m->vl:j.vl,m?m->vr:j.vr,j.rw,j.rh,
                m?m->q:j.q,j.cfg,f.result.data(),cache,j.cache_mode,j.features?&f.features:nullptr,
                f.a.data,f.b.data);
            check(f.count>=0 && f.count<=j.rh,"invalid reconstruction result");
            const auto end=now();
            lk.lock();decode_s+=loaded-begin;compute_s+=end-loaded;
            f.ready=true;++computed;cv.notify_all();
        }
    }
    void publish_cloud(){
        pthread_setname_np(pthread_self(),"stereo-publish");
        for(;;){
            std::unique_lock<std::mutex> lk(mu);
            while(!failed && !(eof && written==produced) &&
                  !(written<produced && ring[written%j.slots].ready))cv.wait_for(lk,20ms);
            if(failed || written==produced)return;
            auto& f=ring[written%j.slots];lk.unlock();
            const auto start=now();
            if(f.count)cloud.write(reinterpret_cast<const char*>(f.result.data()),size_t(f.count)*16);
            if(j.features){
                const auto& v=f.features;
                check(v.matches.size()==size_t(f.count),"feature point count mismatch");
                append(peak_l,v.left);append(peak_r,v.right);append(pair_file,v.matches);
                uint32_t counts[]={uint32_t(v.left.size()),uint32_t(v.right.size()),uint32_t(v.matches.size())};
                index_file.write(reinterpret_cast<const char*>(counts),sizeof(counts));
            }
            cloud.flush();
            auto e=f.event;
            meta<<f.id<<','<<e.time<<','<<e.goal<<','<<e.pos<<','<<e.vel<<','<<e.sample<<','<<e.elapsed<<','
                <<f.left.block_id<<','<<f.left.timestamp_ns<<','<<f.right.timestamp_ns<<','<<f.count<<','<<e.deadline<<','<<e.spacing_wait_us<<','<<e.gpio_write_us;
            if(j.stages)meta<<','<<e.stage<<','<<f.left.offset_y<<','<<f.right.offset_y;
            meta<<','<<f.clipped_l<<','<<f.clipped_r;
            meta<<'\n';
            meta.flush();
            const auto end=now();
            lk.lock();output_s+=end-start;
            if(!written)first_result=end-first_pair;
            ++written;retire();
        }
    }
    void guarded(void(Pipeline::*fn)()){
        try{(this->*fn)();}catch(const std::exception& e){fail(e.what());}
        catch(...){fail("unknown worker failure");}
    }
    void start(){
        cv::setNumThreads(1);
        if(live)start_trigger();
        if(j.stages){
            if(j.dark_reference){
                for(int s=0;s<4;s++){
                    check(!failed,"cancelled before ROI reference");
                    if(live){
                        check(!j.move_roi(s),"ROI reference selection failed");
                        background(s);
                    }else for(int k=0;k<2;k++){
                        backgrounds[s][k].create(j.h,j.w,CV_8UC1);
                        decode(src/("background_"+std::to_string(s)+(k?"_right.png":"_left.png")),backgrounds[s][k]);
                    }
                }
            }
            if(live){
                check(!j.move_roi(j.initial_stage),"initial ROI selection failed");
                roi_fd=eventfd(0,EFD_CLOEXEC|EFD_SEMAPHORE);
                check(roi_fd>=0,"ROI eventfd failed");
                mover=std::thread(&Pipeline::guarded,this,&Pipeline::move_loop);
            }
        }else if(live && j.dark_reference)background();
        if(save_png())for(int k=0;k<std::max(1,j.encoders);++k)
            workers.emplace_back(&Pipeline::guarded,this,&Pipeline::encode);
        for(int k=0;k<j.workers;++k)workers.emplace_back(&Pipeline::guarded,this,&Pipeline::process);
        publisher=std::thread(&Pipeline::guarded,this,&Pipeline::publish_cloud);
        receiver=std::thread(&Pipeline::guarded,this,&Pipeline::acquire);
    }
    void join(){
        if(trigger.joinable()){
            stopping=true;signal_trigger();trigger.join();
        }
        if(wake>=0){close(wake);wake=-1;}
        if(roi_fd>=0){
            stopping=true;
            while(eventfd_write(roi_fd,1)<0 && errno==EINTR){}
            if(mover.joinable())mover.join();
            close(roi_fd);roi_fd=-1;
        }
        done=true;cv.notify_all();
        if(receiver.joinable())receiver.join();
        for(auto& t:workers)if(t.joinable())t.join();
        if(publisher.joinable())publisher.join();
    }
    void finish(){
        dark();join();
        cloud.close();meta.close();
        if(j.features){peak_l.close();peak_r.close();pair_file.close();index_file.close();}
        check(!save_png() || save_done==written,"image writer count mismatch");
        if(live){
            for(auto h:{j.left,j.right}){
                uint64_t good=0,bad=0,stale=0;gige_rx_get_stats(h,&good,&bad,&stale);
                check(!bad && !stale && good==uint64_t(fired+refs),h==j.left?"左目收帧统计不一致":"右目收帧统计不一致");
            }
        }
        check(written && written==fired && (live || written==j.frames),"frame count mismatch");
    }
    ~Pipeline(){if(live)dark();failed=true;join();diagnostics();}
};
}
using v2::Pipeline;
static thread_local std::string init_error;
extern "C" {
int engine_profile_abi(){return sizeof(ReconConfigC)*1000+sizeof(StripeFeature);}
const char* engine_init_error(){return init_error.c_str();}
size_t engine_job_size(){return sizeof(v2::Job);}
Pipeline* engine_start(v2::Job* j){
    try{
        auto p=std::make_unique<Pipeline>(*j);p->start();return p.release();
    }catch(const std::exception& e){init_error=e.what();fprintf(stderr,"%s\n",e.what());return nullptr;}
}
v2::Hooks* engine_hooks(Pipeline* p){return &p->hooks;}
int engine_progress(Pipeline* p,int* out){
    out[0]=p->fired;out[1]=p->written;out[2]=p->max_used;return p->failed;
}
void engine_cancel(Pipeline* p){p->fail("stopped");}
// Only completed, validated immutable bank entries may be read by video consumers.
int engine_received(Pipeline* p){
    std::lock_guard<std::mutex> lock(p->mu);
    return p->produced;
}
int engine_png_pairs(Pipeline* p){
    std::lock_guard<std::mutex> lock(p->mu);
    return p->save_done;
}
void engine_metrics(Pipeline* p,double* out){
    out[0]=p->produced;out[1]=p->save_done;out[2]=p->save_peak;out[3]=p->compute_peak;
    out[4]=p->decode_s;out[5]=p->compute_s;out[6]=p->encode_s;out[7]=p->output_s;
    out[8]=p->first_result;out[9]=p->last_pair-p->first_pair;
}
const char* engine_finish(Pipeline* p,int* missed){
    p->guarded(&Pipeline::finish);
    if(p->live)*missed=p->j.clocked?std::max(0,p->slots_due-p->fired.load()):p->grid.skipped+std::max(0,p->grid.count()-p->grid.next);
    return p->failed?p->message.c_str():nullptr;
}
void engine_free(Pipeline* p){delete p;}
}
