#include "abi.hpp"
#include "motion.hpp"
#include <opencv2/imgcodecs.hpp>
#include <atomic>
#include <array>
#include <chrono>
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
#include <unistd.h>
#include <vector>

namespace v2 {
using namespace std::chrono_literals;
namespace fs=std::filesystem;
using U8=unsigned char;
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
};
struct Event {
    double time=0,goal=0,pos=0,vel=0,sample=0,elapsed=0,deadline=0,spacing_wait_us=0,gpio_write_us=0;
};
struct Frame {
    cv::Mat a,b;
    Event event;
    GigeFrameMeta left{},right{};
    int id=0;
};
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
    check(cv::imwrite(tmp,im,{cv::IMWRITE_PNG_COMPRESSION,1}),"PNG write failed");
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
    std::atomic<uint64_t> version{0};
    std::atomic<double> snap_pos{0},snap_vel{0},snap_ts{0},snap_elapsed{0};
    bool launched=false;
    int slots_due=0;
    void publish(double pos,double vel,double sample,double elapsed){
        ++version;
        snap_pos=pos;snap_vel=vel;snap_ts=sample;snap_elapsed=elapsed;
        ++version;
    }
    static int64_t ns(){
        timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);
        return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
    }
    void timed_loop(){
        const int64_t anchor=llround(request.time*1e9)+2500000;
        const int64_t period=llround(j.min_dt*1e9);
        int64_t previous=0;
        for(int i=0;i<slots_due;++i){
            const int64_t target=anchor+int64_t(i)*period;
            const EdgeWindow window(target,period,previous);
            if(window.due>window.latest){
                fail("上一帧 GPIO 写入延迟过大，无法在 500 微秒内满足双目最小触发间隔");return;
            }
            const int64_t early=window.due-120000;
            const timespec alarm{early/1000000000,early%1000000000};
            int rc;
            do{rc=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&alarm,nullptr);}while(rc==EINTR);
            if(rc){fail("trigger clock wait failed");return;}
            if(stopping||failed||!lit)return;
            if(i-consumed.load()>=int(events.size())-1){fail("timed event queue full");return;}
            Event e{};
            e.deadline=target*1e-9;
            e.goal=grid.origin+j.speed*(.0025+i*j.min_dt+.5*j.exposure);
            e.spacing_wait_us=(window.due-target)*.001;
            while(ns()<window.due){} // short final wait on the dedicated trigger CPU
            {
                std::lock_guard<std::mutex> lk(edge);
                if(stopping||failed||!lit)return;
                bool fresh=false;
                for(int n=0;n<64;++n){
                    auto v=version.load();
                    if(v&1)continue;
                    e.pos=snap_pos;e.vel=snap_vel;e.sample=snap_ts;e.elapsed=snap_elapsed;
                    if(v==version.load()){fresh=true;break;}
                }
                const auto before=ns();
                const double cur=before*1e-9;
                if(!fresh || cur-e.sample>.012 || e.sample>cur+.002 || !window.valid(before)){
                    std::fprintf(stderr,"timed frame %d late_us=%.2f age_ms=%.2f interval_ms=%.4f fresh=%d\n",
                        i+1,(cur-e.deadline)*1e6,(cur-e.sample)*1e3,(before-previous)*1e-6,int(fresh));
                    fail(!window.valid(before) ? "等时触发调度延迟超过 500 微秒，已停止扫描" :
                         "触发前电机反馈时间异常或未取得一致样本，已停止扫描");return;
                }
                if(!level(j.pulse,true)){fail("camera trigger failed");return;}
                previous=ns();
                e.time=previous*1e-9;
                e.gpio_write_us=(previous-before)*.001;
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
    std::thread receiver;
    std::ofstream cloud,meta;
    Hooks hooks{this,tick_cb,off_cb};
    explicit Pipeline(const Job& desc):j(desc),live(j.left!=nullptr),src(j.source),out(j.out) {
        check(j.w>0 && j.h>0 && j.w<=2448 && j.h<=2048 && j.rw==j.h && j.rh==j.w,"invalid geometry");
        check(j.workers>0 && j.workers<=8 && j.slots>=j.workers && j.slots<=512,"invalid pool");
        if(live){
            check(j.right && j.laser>=0 && j.pulse>=0 && j.step>0 && j.speed>0 && j.min_dt>0,"invalid capture");
            Profile p(j.first,j.last,j.speed);
            grid={j.first+0.5*j.speed*p.ramp,j.step,std::max(j.first+0.5*j.speed*p.ramp+j.step,j.last-0.5*j.speed*p.ramp-0.001)};
            check(grid.count()>=2 && grid.count()<10000,"invalid grid");
            if(j.clocked){
                check(j.min_dt>=.0175 && j.min_dt<=.1 && j.exposure>0 && j.exposure<=.010,
                      "invalid timed capture parameters");
                // Leave 2 ms for the servo transition in addition to the full exposure.
                slots_due=1+int(std::floor((p.total-2*p.ramp-.0045-j.exposure)/j.min_dt));
                check(slots_due>=2 && slots_due<10000,"invalid timed frame count");
            }
        }
        ring.resize(j.slots);
        for(auto& f:ring){ f.a.create(j.h,j.w,CV_8UC1);f.b.create(j.h,j.w,CV_8UC1); }
        cloud.exceptions(std::ios::failbit|std::ios::badbit);
        meta.exceptions(std::ios::failbit|std::ios::badbit);
        cloud.open(out/"stream.bin",std::ios::binary);
        meta.open(out/"frames.csv");
        meta<<std::setprecision(17)<<"trigger_index,t_trigger_mono,target_rad,motor_pos_rad,motor_vel_rad_s,feedback_mono,elapsed_s,block_id,left_ts_ns,right_ts_ns,points,trigger_deadline_mono,spacing_wait_us,gpio_write_us\n";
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
            if(!level(p.j.laser,true)){p.fail("laser GPIO failed");return -1;}
            p.lit=true;p.lit_at=now();
        }
        const double t=now();
        if(!cruise || t-p.lit_at<0.05)return 0;
        if(t-sample>0.045 || sample>t+0.002){std::fprintf(stderr,"stale feedback: t-sample=%.4f\n",t-sample);p.fail("stale feedback at trigger");return -1;}
        if(p.j.clocked){
            p.publish(pos,vel,sample,elapsed);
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
    void pop(void* handle,cv::Mat& im,GigeFrameMeta& m){
        double end=now()+1.5;
        while(!failed && now()<end) {
            int rc=gige_rx_pop(handle,&m,im.data,j.w*j.h,25);
            if(rc==0)continue;
            check(rc==1 && m.complete && m.width==unsigned(j.w) && m.height==unsigned(j.h)
                  && m.received_packets==m.expected_packets,"incomplete camera frame");
            return;
        }
        throw std::runtime_error("camera timeout");
    }
    void background(){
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
            cv::add(sum[0],f.a,sum[0],cv::noArray(),CV_16U);
            cv::add(sum[1],f.b,sum[1],cv::noArray(),CV_16U);
            ++refs;
            std::this_thread::sleep_for(std::chrono::duration<double>(j.min_dt));
        }
        for(int k=0;k<2;++k)sum[k].convertTo(reference[k],CV_8U,1./refs);
        png(out/"background_left.png",reference[0]);
        png(out/"background_right.png",reference[1]);
        j.bg_l=reference[0].data;j.bg_r=reference[1].data;
    }
    void acquire(){
        uint64_t block=0,lt=0,rt=0;double prev=0;
        for(int i=0;!failed && (live || i<j.frames);++i){
            std::unique_lock<std::mutex> lk(mu);
            if(live){
                while(!failed && fired<=i && !done) cv.wait_for(lk,5ms);
                if(failed || (done && fired<=i))break;
                check(i-written<j.slots,"capture pool exhausted");
            }else{
                while(!failed && i-written>=j.slots)cv.wait_for(lk,25ms);
                if(failed)break;
            }
            auto& f=ring[i%j.slots];lk.unlock();
            f.id=i+1;
            if(live){
                f.event=events[i%events.size()];consumed=i+1;
                pop(j.left,f.a,f.left);pop(j.right,f.b,f.right);
                auto l=f.left.timestamp_ns,r=f.right.timestamp_ns;
                check(f.left.block_id==f.right.block_id && l && r,"stereo ID mismatch");
                if(i){
                    check(f.left.block_id==(block==65535?1:block+1) && l>lt && r>rt,"nonconsecutive frame");
                    auto dl=double(l-lt)*1e-9,dr=double(r-rt)*1e-9;
                    check(std::abs(dl-dr)<0.002 && std::abs(dl-(f.event.time-prev))<0.008,"trigger timestamp mismatch");
                }
                block=f.left.block_id;lt=l;rt=r;prev=f.event.time;
            }else{
                decode(src/"left"/name(i+1),f.a);decode(src/"right"/name(i+1),f.b);
                fired=i+1;
            }
            lk.lock();++produced;max_used=std::max(max_used.load(),produced-written.load());cv.notify_all();
        }
        std::lock_guard<std::mutex> lk(mu);eof=true;cv.notify_all();
    }
    void process(){
        std::unique_ptr<void,decltype(&stereo_recon_ws_destroy)> ws(stereo_recon_ws_create(j.rw,j.rh),stereo_recon_ws_destroy);
        std::vector<float> data;
        for(;;){
            std::unique_lock<std::mutex> lk(mu);
            while(!failed && !eof && assigned==produced)cv.wait_for(lk,20ms);
            if(failed || (eof && assigned==produced))return;
            auto& f=ring[assigned++%j.slots];lk.unlock();
            if(live){
                png(out/"left"/name(f.id),f.a);png(out/"right"/name(f.id),f.b);
            }
            if(j.bg_l && j.bg_r){
                cv::subtract(f.a,cv::Mat(j.h,j.w,CV_8U,const_cast<U8*>(j.bg_l)),f.a);
                cv::subtract(f.b,cv::Mat(j.h,j.w,CV_8U,const_cast<U8*>(j.bg_r)),f.b);
            }
            ReconBatchItemC pair{f.a.data,f.b.data,j.w,j.h,j.w,j.w,j.h,j.w};
            ReconResultC res{};
            struct Cleanup{ReconResultC* p;~Cleanup(){stereo_recon_free_results(p,1);}} cleanup{&res};
            check(stereo_recon_pair(ws.get(),&pair,j.l1,j.l2,j.r1,j.r2,j.vl,j.vr,j.rw,j.rh,j.q,j.cfg,&res,0)==0,"reconstruction failed");
            check(res.count>=0 && res.count<=j.rh,"invalid point count");
            data.resize(res.count*4);
            for(int k=0;k<res.count;++k){
                std::copy_n(res.xyz+3*k,3,data.data()+4*k);
                data[4*k+3]=res.intensity[k];
            }
            lk.lock();
            while(!failed && written+1!=f.id)cv.wait_for(lk,20ms);
            if(failed)return;
            // Only the next sequential frame can publish. Never hold the queue lock during disk IO.
            lk.unlock();
            if(!data.empty())cloud.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(float));
            cloud.flush();
            auto e=f.event;
            meta<<f.id<<','<<e.time<<','<<e.goal<<','<<e.pos<<','<<e.vel<<','<<e.sample<<','<<e.elapsed<<','
                <<f.left.block_id<<','<<f.left.timestamp_ns<<','<<f.right.timestamp_ns<<','<<res.count<<','<<e.deadline<<','<<e.spacing_wait_us<<','<<e.gpio_write_us<<'\n';
            lk.lock();++written;cv.notify_all();
        }
    }
    void guarded(void(Pipeline::*fn)()){
        try{(this->*fn)();}catch(const std::exception& e){fail(e.what());}
        catch(...){fail("unknown worker failure");}
    }
    void start(){
        cv::setNumThreads(1);
        if(live)start_trigger();
        if(live && j.dark_reference)background();
        for(int k=0;k<j.workers;++k)workers.emplace_back(&Pipeline::guarded,this,&Pipeline::process);
        receiver=std::thread(&Pipeline::guarded,this,&Pipeline::acquire);
    }
    void join(){
        if(trigger.joinable()){
            stopping=true;signal_trigger();trigger.join();
        }
        if(wake>=0){close(wake);wake=-1;}
        done=true;cv.notify_all();
        if(receiver.joinable())receiver.join();
        for(auto& t:workers)if(t.joinable())t.join();
    }
    void finish(){
        dark();join();
        cloud.close();meta.close();
        if(live){
            for(auto h:{j.left,j.right}){
                uint64_t good=0,bad=0,stale=0;gige_rx_get_stats(h,&good,&bad,&stale);
                check(!bad && !stale && good==uint64_t(fired+refs),"camera statistics disagree");
            }
        }
        check(written && written==fired && (live || written==j.frames),"frame count mismatch");
    }
    ~Pipeline(){if(live)dark();failed=true;join();}
};
}
using v2::Pipeline;
extern "C" {
size_t engine_job_size(){return sizeof(v2::Job);}
Pipeline* engine_start(v2::Job* j){
    try{
        auto p=std::make_unique<Pipeline>(*j);p->start();return p.release();
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return nullptr;}
}
v2::Hooks* engine_hooks(Pipeline* p){return &p->hooks;}
int engine_progress(Pipeline* p,int* out){
    out[0]=p->fired;out[1]=p->written;out[2]=p->max_used;return p->failed;
}
void engine_cancel(Pipeline* p){p->fail("stopped");}
const char* engine_finish(Pipeline* p,int* missed){
    p->guarded(&Pipeline::finish);
    if(p->live)*missed=p->j.clocked?std::max(0,p->slots_due-p->fired.load()):p->grid.skipped+std::max(0,p->grid.count()-p->grid.next);
    return p->failed?p->message.c_str():nullptr;
}
void engine_free(Pipeline* p){delete p;}
}
