#include "engine/motion.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iterator>
#include <cstring>

#include <linux/can.h>
#include <sys/socket.h>
#include <unistd.h>

struct Config {
    double left, right, speed, approach, dwell, duration, period;
    double kp, kd, pmax, vmax, tmax, guard_speed, lower, upper;
    std::uint32_t motor_id;
    int use_limits;
    double ki_torq, torq_ff_limit;
};

struct Feedback {
    double position, unwrapped, velocity, torque, timestamp;
    std::uint64_t sequence;
    int status, mos, rotor;
};

struct Sample {
    Feedback feedback;
    double target_velocity, elapsed;
    int scanning;
};

// Owned and prefaulted by Python before enabling. No disk I/O in the servo loop.
struct Cycle {
    std::int64_t deadline_ns, wake_ns, send_start_ns, send_end_ns, feedback_ns;
    double target_rad, actual_rad, reference_rad_s, limit_rad_s, velocity_rad_s, torque_nm;
    std::uint64_t feedback_seq, skipped, cruise, sent;
};
struct Trace {
    Cycle* rows;
    std::uint64_t capacity, count;
};

struct Timing {
    std::uint64_t ticks, missed, max_late_ns, max_interval_ns;
    double peak_velocity, peak_torque;
};

namespace {
constexpr std::int64_t second = 1'000'000'000;
constexpr std::int64_t feedback_timeout = 150'000'000;
constexpr std::int64_t heartbeat_timeout = 250'000'000;
constexpr double hard_margin = 6.0 * 3.14159265358979323846 / 180.0;
constexpr int cancelled = 1;

std::int64_t monotonic_ns() {
    timespec time{};
    clock_gettime(CLOCK_MONOTONIC, &time);
    return static_cast<std::int64_t>(time.tv_sec) * second + time.tv_nsec;
}

int sleep_until(std::int64_t deadline) {
    const timespec time{deadline / second, deadline % second};
    int error;
    do {
        error = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &time, nullptr);
    } while (error == EINTR);
    return error;
}

unsigned encode(double value, double lower, double upper, unsigned max_code) {
    return static_cast<unsigned>((std::clamp(value, lower, upper) - lower)
                                 * max_code / (upper - lower));
}

double decode(unsigned value, double limit, unsigned max_code) {
    return value * (2.0 * limit) / max_code - limit;
}

can_frame servo_frame(const Config& config, double position, double velocity, double torque_ff) {
    const unsigned p = encode(position, -config.pmax, config.pmax, 65535);
    const unsigned v = encode(velocity, -config.vmax, config.vmax, 4095);
    const unsigned kp = encode(config.kp, 0, 500, 4095);
    const unsigned kd = encode(config.kd, 0, 5, 4095);
    const unsigned t = encode(torque_ff, -config.tmax, config.tmax, 4095);
    can_frame frame{};
    frame.can_id = config.motor_id;
    frame.len = 8;
    frame.data[0] = p >> 8;
    frame.data[1] = p & 0xff;
    frame.data[2] = v >> 4;
    frame.data[3] = ((v & 0xf) << 4) | (kp >> 8);
    frame.data[4] = kp & 0xff;
    frame.data[5] = kd >> 4;
    frame.data[6] = ((kd & 0xf) << 4) | (t >> 8);
    frame.data[7] = t & 0xff;
    return frame;
}

bool send_frame(int fd, const can_frame& frame) {
    ssize_t count;
    do {
        count = send(fd, &frame, sizeof(frame), MSG_DONTWAIT | MSG_NOSIGNAL);
    } while (count < 0 && errno == EINTR);
    return count == sizeof(frame);
}

int read_feedback(int fd, const Config& config, Feedback& feedback, std::int64_t now) {
    // Bound work per deadline even if the bus socket has accumulated a backlog.
    for (int i = 0; i < 32; ++i) {
        can_frame frame{};
        const ssize_t bytes = recv(fd, &frame, sizeof(frame), MSG_DONTWAIT);
        if (bytes < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return 0;
        }
        if (bytes < 0 && errno == EINTR) {
            continue;
        }
        if (bytes != sizeof(frame)) {
            return -3;
        }
        if (frame.len != 8 || (frame.data[0] & 0xf) != (config.motor_id & 0xf)) {
            continue;
        }
        const auto* data = frame.data;
        const double position = decode((data[1] << 8) | data[2], config.pmax, 65535);
        const double full_turn = 2 * config.pmax;
        feedback.unwrapped += std::remainder(position - feedback.position, full_turn);
        feedback.position = position;
        feedback.velocity = decode((data[3] << 4) | (data[4] >> 4), config.vmax, 4095);
        feedback.torque = decode(((data[4] & 0xf) << 8) | data[5], config.tmax, 4095);
        feedback.timestamp = static_cast<double>(now) / second;
        ++feedback.sequence;
        feedback.status = data[0] >> 4;
        feedback.mos = data[6];
        feedback.rotor = data[7];
        if (feedback.status != 1 || std::max(feedback.mos, feedback.rotor) >= 65
            || std::abs(feedback.velocity) > config.guard_speed) {
            std::fprintf(stderr, "motor_native read_feedback -4: status=%d mos=%d rotor=%d vel=%.3f guard=%.3f\n",
                         feedback.status, feedback.mos, feedback.rotor, feedback.velocity, config.guard_speed);
            return -4;
        }
    }
    // A full drain budget leaves the freshness of queued samples uncertain.
    return -3;
}

class OneWayPath {
public:
    OneWayPath(const Config& config, double initial)
        : config_(config), position_(initial) {}

    bool tick(double elapsed, double dt, bool smooth) {
        if (dwell_until_ >= 0) {
            if (elapsed < dwell_until_) {
                scanning = false;
                return true;
            }
            dwell_until_ = -1;
            scan_start_ = elapsed;
            if (++stage_ > 1) {
                return false;
            }
        }
        if (smooth && stage_ == 1) {
            const v2::Profile profile(config_.left,config_.right,config_.speed);
            profile.sample(elapsed-scan_start_,position_,velocity_,scanning);
            if (elapsed-scan_start_ >= profile.total) dwell_until_=elapsed+0.10;
            return true;
        }
        const double target = stage_ == 0 ? config_.left : config_.right;
        const double speed = stage_ == 0 ? config_.approach : config_.speed;
        const double error = target - position_;
        const double accel = std::max(1.8, speed * 2.5);
        const double desired = std::copysign(std::min(speed, std::sqrt(2 * accel * std::abs(error))), error);
        velocity_ += std::clamp(desired - velocity_, -accel * dt, accel * dt);
        const double next = position_ + velocity_ * dt;
        if (std::abs(error) <= 0.0015 || (error > 0 && next >= target)
            || (error < 0 && next <= target)) {
            position_ = target;
            velocity_ = 0;
            scanning = false;
            dwell_until_ = elapsed + (stage_ == 0 ? config_.dwell : 0.10);
        } else {
            position_ = next;
            scanning = stage_ == 1;
        }
        return true;
    }

    bool in_scan_stage() const { return stage_ == 1; }
    bool sweep() const { return stage_ == 1 && dwell_until_ < 0; }
    double position() const { return position_; }
    double velocity() const { return velocity_; }
    bool scanning = false;

private:
    const Config& config_;
    double position_;
    double velocity_ = 0;
    double dwell_until_ = -1;
    double scan_start_=0;
    int stage_ = 0;
};

int read_control(int fd, std::int64_t now, std::int64_t& heartbeat) {
    for (int i = 0; i < 32; ++i) {
        char message = 0;
        const ssize_t count = recv(fd, &message, 1, MSG_DONTWAIT);
        if (count == 1 && message == 'S') {
            return cancelled;
        }
        if (count == 1 && message == 'H') {
            heartbeat = now;
            continue;
        }
        if (count < 0 && (errno == EINTR)) {
            continue;
        }
        if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
        }
        return -5;
    }
    return now - heartbeat > heartbeat_timeout ? -5 : 0;
}

// Rig-specific, bounded torque table indexed by the continuous command.
// Never index by quantized feedback (it can jump backwards at low speed).
struct Ripple {
    const double* table;
    double* logged;
    static constexpr int bins=2048;
    static constexpr double lo=-.897803, hi=-.372511;
    double at(double pos,const Config& c) const {
        const double u=std::clamp((pos-lo)*bins/(hi-lo),0.,double(bins));
        const int i=std::min(int(u),bins-1);
        const double margin=std::min(pos-c.left,c.right-pos)-.175*c.speed;
        const double a=std::clamp(margin/.006,0.,1.);
        return a*a*(3-2*a)*(table[i]+(u-i)*(table[i+1]-table[i]));
    }
};

int run_loop(int can_fd, int report_fd, const Config& config, Feedback feedback, Timing& timing, v2::Hooks* hooks=nullptr, Trace* trace=nullptr, bool mit=false, bool fixed=false, const Ripple* ripple=nullptr) {
    const auto period = static_cast<std::int64_t>(config.period * second);
    const auto started = monotonic_ns();
    auto last_tick = started;
    auto last_query = started;
    auto deadline = started;
    auto heartbeat = started;
    OneWayPath path(config, feedback.position);
    v2::CountRamp count(config.speed, config.period, config.pmax);
    double torq_integral = 0.0;
    const double ff_cap = std::min(config.torq_ff_limit, config.tmax);
    while (true) {
        if (sleep_until(deadline) != 0) {
            return -2;
        }
        const auto now = monotonic_ns();
        const auto interval = now - last_tick;
        timing.max_late_ns = std::max(timing.max_late_ns, static_cast<std::uint64_t>(std::max(now - deadline, std::int64_t{0})));
        timing.max_interval_ns = std::max(timing.max_interval_ns, static_cast<std::uint64_t>(interval));
        if (interval > feedback_timeout) {
            return -2;
        }
        last_tick = now;
        const int control = read_control(report_fd, now, heartbeat);
        if (control != 0) {
            return control;
        }
        const int incoming = read_feedback(can_fd, config, feedback, now);
        if (incoming != 0) {
            return incoming;
        }
        const auto feedback_age = now - static_cast<std::int64_t>(feedback.timestamp * second);
        if (feedback_age > feedback_timeout) {
            return -6;
        }
        timing.peak_velocity = std::max(timing.peak_velocity, std::abs(feedback.velocity));
        timing.peak_torque = std::max(timing.peak_torque, std::abs(feedback.torque));
        const double elapsed = static_cast<double>(now - started) / second;
        if (elapsed >= config.duration) {
            return -7;
        }
        if (config.use_limits
            && ((feedback.unwrapped < config.lower - hard_margin && feedback.velocity < -0.15)
                || (feedback.unwrapped > config.upper + hard_margin && feedback.velocity > 0.15))) {
            return -8;
        }
        const double dt = std::clamp(static_cast<double>(interval) / second, 0.0, 0.05);
        if (timing.ticks > 0 && !path.tick(fixed ? timing.ticks*config.period : elapsed,
                                          fixed ? config.period : dt, hooks || trace)) {
            return 0;
        }
        if (hooks || trace) {
            const double sweep_vel_guard = std::max(0.65, config.speed * 6.0);
            if (feedback.unwrapped < config.lower - 0.015 || feedback.unwrapped > config.upper + 0.015 ||
                std::abs(feedback.torque) > 3.5 || std::max(feedback.mos, feedback.rotor) >= 60 ||
                (path.sweep() && std::abs(feedback.velocity) > sweep_vel_guard)) {
                std::fprintf(stderr,
                    "motor_native hooks -4: pos=%.4f unwrapped=%.4f [%.4f,%.4f] torq=%.3f mos=%d rotor=%d vel=%.3f (guard=%.3f sweep=%d)\n",
                    feedback.position, feedback.unwrapped, config.lower, config.upper,
                    feedback.torque, feedback.mos, feedback.rotor, feedback.velocity, sweep_vel_guard, path.sweep() ? 1 : 0);
                return -4;
            }
            if (hooks && hooks->tick(hooks->ctx, feedback.position, feedback.velocity, feedback.timestamp,
                            elapsed, path.velocity(), path.sweep(), path.scanning)) return -9;
        }
        double position = path.position();
        if (config.use_limits) {
            position = std::clamp(position, config.lower - 0.02, config.upper + 0.02);
            position = std::clamp(position, feedback.position - 0.25, feedback.position + 0.25);
        }
        if (!path.scanning || config.ki_torq <= 0.0 || ff_cap <= 0.0) {
            // Reset across rewind/dwell so prior static holding bias does not carry into scan.
            torq_integral = 0.0;
        } else if (timing.ticks > 0) {
            const double pos_err = position - feedback.position;
            torq_integral = std::clamp(torq_integral + config.ki_torq * pos_err * dt, -ff_cap, ff_cap);
        }
        Cycle* row = nullptr;
        if (trace) {
            if (trace->count >= trace->capacity) return -10;
            position = std::clamp(position, config.lower, config.upper);
            if (feedback_age > 45000000 || std::abs(position-feedback.position) > 0.035)
                return -11;
            can_frame frame{};
            double target, ceiling = 0;
            if (mit) {
                double ff=torq_integral;
                if(ripple && path.scanning) {
                    if(feedback_age>5000000 || std::abs(position-feedback.position)>.004 ||
                       std::abs(feedback.velocity)>.35 || std::abs(feedback.torque)>1.) return -11;
                    const double delta=ripple->at(position,config);
                    ff=std::clamp(ff+delta,-ff_cap,ff_cap);
                    ripple->logged[trace->count]=ff-torq_integral;
                }
                frame = servo_frame(config, position, path.velocity(), ff);
                int code = (frame.data[0] << 8) | frame.data[1];
                if (fixed && path.scanning) code = count.tick(code,config.right<config.left?-1:1);
                // Both edge setpoints must be representable inside the software limits.
                const double scale = 65535 / (2*config.pmax);
                const int low = std::ceil((config.lower+config.pmax)*scale);
                const int high = std::floor((config.upper+config.pmax)*scale);
                if (low > high) return -1;
                code = std::clamp(code, low, high);
                frame.data[0] = code >> 8;
                frame.data[1] = code & 0xff;
                target = decode(code, config.pmax, 65535);
                if (std::abs(target-feedback.position) > 0.035) return -11;
            } else {
                static_assert(sizeof(float)==4 && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
                const float payload[2] = {float(position),float(path.in_scan_stage() ? config.speed : config.approach)};
                frame.can_id = 0x100 + config.motor_id;
                frame.len = sizeof(payload);
                std::memcpy(frame.data,payload,sizeof(payload));
                target = payload[0];
                ceiling = payload[1];
            }
            row = &trace->rows[trace->count++];
            *row = {deadline,now,0,0,std::int64_t(feedback.timestamp*second),
                    target,feedback.position,path.velocity(),ceiling,feedback.velocity,
                    feedback.torque,feedback.sequence,0,std::uint64_t(path.scanning),0};
            row->send_start_ns = monotonic_ns();
            row->sent = send_frame(can_fd,frame);
            row->send_end_ns = monotonic_ns();
            if (!row->sent) return -3;
        } else if (!send_frame(can_fd, servo_frame(config, position, path.velocity(), torq_integral))) {
            return -3;
        }
        if (feedback_age >= 30'000'000 && now - last_query >= 30'000'000) {
            can_frame query{};
            query.can_id = 0x7ff;
            query.len = 8;
            query.data[0] = config.motor_id & 0xff;
            query.data[1] = config.motor_id >> 8;
            query.data[2] = 0xcc;
            if (!send_frame(can_fd, query)) {
                return -3;
            }
            last_query = now;
        }

        Sample sample{feedback, path.velocity(), elapsed, path.scanning ? 1 : 0};
        const auto sent = send(report_fd, &sample, sizeof(sample), MSG_DONTWAIT | MSG_NOSIGNAL);
        if (sent < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return -5;
        }
        ++timing.ticks;
        deadline += period;
        const auto finished = monotonic_ns();
        if (deadline <= finished) {
            const auto skipped = (finished - deadline) / period + 1;
            deadline += skipped * period;
            timing.missed += skipped;
            if (row) row->skipped = skipped;
        }
    }
}

bool valid(const Config& config, bool bidirectional=false) {
    const double numbers[] = {
        config.left, config.right, config.speed, config.approach, config.dwell,
        config.duration, config.period, config.kp, config.kd, config.pmax,
        config.vmax, config.tmax, config.guard_speed, config.lower, config.upper,
        config.ki_torq, config.torq_ff_limit,
    };
    return std::all_of(std::begin(numbers), std::end(numbers),
                       [](double value) { return std::isfinite(value); })
        && config.pmax > 0 && config.vmax > 0 && config.tmax > 0
        && std::abs(config.left)<=config.pmax && std::abs(config.right)<=config.pmax
        && (config.left < config.right || (bidirectional && config.left > config.right))
        && config.speed > 0 && config.approach >= config.speed && config.approach <= config.vmax
        && config.dwell >= 0 && config.duration > 0 && config.period >= 0.001 && config.period <= 0.05
        && config.kp >= 0 && config.kp <= 500 && config.kd >= 0 && config.kd <= 5
        && config.ki_torq >= 0 && config.torq_ff_limit >= 0
        && config.motor_id > 0 && config.motor_id < 0x100
        && (!config.use_limits || config.lower < config.upper);
}
}  // namespace

extern "C" int motor_native_run(int can_fd, int report_fd, const Config* config,
                               const Feedback* initial, Timing* timing) {
    *timing = {};
    if (!valid(*config) || initial->status != 1 || !std::isfinite(initial->position)
        || !std::isfinite(initial->unwrapped) || !std::isfinite(initial->timestamp)) {
        return -1;
    }
    const int status = run_loop(can_fd, report_fd, *config, *initial, *timing);
    can_frame disable{};
    disable.can_id = config->motor_id;
    disable.len = 8;
    std::fill_n(disable.data, 7, 0xff);
    disable.data[7] = 0xfd;
    if (!send_frame(can_fd, disable) && status >= 0) {
        return -3;
    }
    return status;
}
extern "C" int motor_native_scan(int can_fd, int report_fd, const Config* config,
                               const Feedback* initial, Timing* timing, v2::Hooks* h) {
    *timing = {};
    if (!h || !config->use_limits || !valid(*config) || initial->status != 1 || !std::isfinite(initial->position)
        || !std::isfinite(initial->unwrapped) || !std::isfinite(initial->timestamp)) {
        return -1;
    }
    const int status = run_loop(can_fd, report_fd, *config, *initial, *timing, h);
    h->off(h->ctx);
    can_frame disable{};
    disable.can_id = config->motor_id;
    disable.len = 8;
    std::fill_n(disable.data, 7, 0xff);
    disable.data[7] = 0xfd;
    if (!send_frame(can_fd, disable) && status >= 0) {
        return -3;
    }
    return status;
}

static int traced_motion(bool mit, bool fixed, int can_fd, int report_fd, const Config* config,
                             const Feedback* initial, Timing* timing, v2::Hooks* h, Trace* trace, const Ripple* ripple=nullptr) {
    *timing = {};
    if (!trace || !trace->rows || !trace->capacity || trace->count ||
        !config->use_limits || !valid(*config,true) || std::min(config->left,config->right) < config->lower ||
        std::max(config->left,config->right) > config->upper || (ripple && config->left>config->right) || initial->status != 1 ||
        !std::isfinite(initial->position) || !std::isfinite(initial->unwrapped) ||
        !std::isfinite(initial->timestamp)) return -1;
    const bool allowed_period = config->period == 0.001 ||
        (!fixed && (config->period == 0.002 || config->period == 0.004 || config->period == 0.005));
    if (mit && (config->lower < -config->pmax || config->upper > config->pmax ||
                !allowed_period || config->speed*config->period*65535 > 2*config->pmax)) return -1;
    int status = run_loop(can_fd, report_fd, *config, *initial, *timing, h, trace, mit, fixed, ripple);
    if (h) h->off(h->ctx);
    can_frame disable{};
    disable.can_id = (mit ? 0 : 0x100) + config->motor_id;
    disable.len = 8;
    std::fill_n(disable.data, 7, 0xff);
    disable.data[7] = 0xfd;
    if (!send_frame(can_fd,disable) && status>=0) return -3;
    return status;
}

extern "C" int motor_pos_vel(int fd, int report, const Config* cfg, const Feedback* initial,
                             Timing* timing, v2::Hooks* h, Trace* trace) {
    return traced_motion(false, false, fd, report, cfg, initial, timing, h, trace);
}

extern "C" int motor_mit_rt(int fd, int report, const Config* cfg, const Feedback* initial,
                            Timing* timing, v2::Hooks* h, Trace* trace, int fixed) {
    return traced_motion(true, fixed != 0, fd, report, cfg, initial, timing, h, trace);
}

extern "C" int motor_mit_ripple(int fd, int report, const Config* cfg, const Feedback* initial,
        Timing* timing, v2::Hooks* h, Trace* trace, const double* table, int n, double* log) {
    if(!table || n!=Ripple::bins+1 || !log || cfg->period!=.001 || cfg->speed!=.038 ||
       cfg->lower!=Ripple::lo || cfg->upper!=Ripple::hi || cfg->kp!=400 || (cfg->kd!=1.2 && cfg->kd!=1.6) ||
       cfg->tmax!=10 || cfg->pmax!=12.5 || cfg->vmax!=50) return -1;
    for(int i=0;i<n;++i)
        if(!std::isfinite(table[i]) || std::abs(table[i])>.10 ||
           (i && std::abs(table[i]-table[i-1])>.06)) return -1;
    Ripple map{table,log};
    return traced_motion(true,false,fd,report,cfg,initial,timing,h,trace,&map);
}
