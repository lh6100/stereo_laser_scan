#include "engine/abi.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr std::size_t kMaxFrameBytes = 64u * 1024u * 1024u;

inline std::uint16_t read_be16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>((static_cast<std::uint16_t>(p[0]) << 8) | p[1]);
}

inline std::uint32_t read_be32(const std::uint8_t* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24)
         | (static_cast<std::uint32_t>(p[1]) << 16)
         | (static_cast<std::uint32_t>(p[2]) << 8)
         | static_cast<std::uint32_t>(p[3]);
}

inline std::uint64_t read_be64(const std::uint8_t* p) {
    return (static_cast<std::uint64_t>(read_be32(p)) << 32)
         | static_cast<std::uint64_t>(read_be32(p + 4));
}

double monotonic_sec() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

struct ActiveFrame {
    std::uint32_t offset_y = 0;
    std::vector<std::uint8_t> buf;
    std::uint32_t w = 0;
    std::uint32_t h = 0;
    std::uint64_t ts_ns = 0;
    double t_rx = 0.0;
    std::uint32_t pkt_count = 0;
    std::vector<uint8_t> seen;
};

struct ReadyFrame {
    GigeFrameMeta meta{};
    std::vector<std::uint8_t> pixels;
};

struct RxContext {
    int sock_fd;
    int wake_fd = -1;
    int packet_size;
    std::size_t chunk_stride;
    std::uint64_t tick_freq;
    std::uint32_t default_w;
    std::uint32_t default_h;
    std::size_t max_queue;

    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> flush_req{0};
    std::atomic<std::uint64_t> flush_ack{0};
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> leaders{0};
    std::atomic<std::uint64_t> incomplete{0};
    std::atomic<std::uint64_t> stale{0};

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<ReadyFrame> ready;
    std::vector<std::vector<std::uint8_t>> pool;
    std::thread worker;
};

void return_buf_locked(RxContext* ctx, std::vector<std::uint8_t>&& buf) {
    if (!buf.empty() && ctx->pool.size() < 24) {
        ctx->pool.push_back(std::move(buf));
    }
}

std::vector<std::uint8_t> borrow_buf(RxContext* ctx, std::size_t bytes_needed) {
    std::vector<std::uint8_t> out;
    {
        std::lock_guard<std::mutex> lk(ctx->mtx);
        while (!ctx->pool.empty()) {
            auto candidate = std::move(ctx->pool.back());
            ctx->pool.pop_back();
            if (candidate.capacity() >= bytes_needed) {
                out = std::move(candidate);
                break;
            }
        }
    }
    out.resize(bytes_needed);
    std::fill(out.begin(), out.end(), std::uint8_t{0});
    return out;
}

void drain_wake_fd(int fd) {
    std::uint64_t v = 0;
    while (read(fd, &v, sizeof(v)) == sizeof(v)) {
    }
}

void signal_wake_fd(int fd) {
    if (fd >= 0) {
        const std::uint64_t one = 1;
        const ssize_t ignored = write(fd, &one, sizeof(one));
        (void)ignored;
    }
}

void rx_worker(RxContext* ctx) {
    std::map<std::uint64_t, ActiveFrame> active;
    std::vector<std::uint8_t> pkt_buf(static_cast<std::size_t>(std::max(2048, ctx->packet_size + 256)));

    auto handle_flush = [&]() {
        const std::uint64_t req = ctx->flush_req.load(std::memory_order_acquire);
        if (req == ctx->flush_ack.load(std::memory_order_relaxed)) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(ctx->mtx);
            for (auto& kv : active) {
                return_buf_locked(ctx, std::move(kv.second.buf));
            }
            active.clear();
            for (auto& rf : ctx->ready) {
                return_buf_locked(ctx, std::move(rf.pixels));
            }
            ctx->ready.clear();
        }
        ctx->flush_ack.store(req, std::memory_order_release);
        ctx->cv.notify_all();
    };

    while (!ctx->stop.load(std::memory_order_acquire)) {
        handle_flush();

        pollfd pfds[2]{};
        pfds[0].fd = ctx->sock_fd;
        pfds[0].events = POLLIN;
        pfds[1].fd = ctx->wake_fd;
        pfds[1].events = POLLIN;
        const int pr = poll(pfds, 2, 50);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (pfds[1].revents & POLLIN) {
            drain_wake_fd(ctx->wake_fd);
        }
        handle_flush();
        if (ctx->stop.load(std::memory_order_acquire)) {
            break;
        }
        if (pr == 0 || !(pfds[0].revents & POLLIN)) {
            if ((pfds[0].revents & (POLLERR | POLLNVAL | POLLHUP)) && !(pfds[0].revents & POLLIN)) {
                break;
            }
            continue;
        }

        // Drain socket aggressively per wakeup to keep kernel SO_RCVBUF clear under high packet rates.
        for (int iter = 0; iter < 512 && !ctx->stop.load(std::memory_order_acquire); ++iter) {
            const ssize_t nbytes = recv(ctx->sock_fd, pkt_buf.data(), pkt_buf.size(), MSG_DONTWAIT);
            if (nbytes < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                if (errno == EINTR) {
                    continue;
                }
                ctx->stop.store(true, std::memory_order_release);
                break;
            }
            if (nbytes < 8) {
                continue;
            }

            const std::uint8_t* p = pkt_buf.data();
            const std::uint8_t fmt_byte = p[4];
            const bool ei = (fmt_byte & 0x80u) != 0;
            const std::uint8_t fmt = fmt_byte & 0x0Fu;

            std::uint64_t block_id = 0;
            std::uint32_t pkt_id = 0;
            std::size_t hdr_len = 0;
            if (ei) {
                if (nbytes < 20) {
                    continue;
                }
                block_id = read_be64(p + 8);
                pkt_id = read_be32(p + 16);
                hdr_len = 20;
            } else {
                block_id = read_be16(p + 2);
                pkt_id = (static_cast<std::uint32_t>(p[5]) << 16)
                       | (static_cast<std::uint32_t>(p[6]) << 8)
                       | static_cast<std::uint32_t>(p[7]);
                hdr_len = 8;
            }

            if (fmt == 1 && static_cast<std::size_t>(nbytes) >= hdr_len + 32) {
                const std::uint64_t ts_hi = read_be32(p + hdr_len + 4);
                const std::uint64_t ts_lo = read_be32(p + hdr_len + 8);
                const std::uint64_t ts_ticks = (ts_hi << 32) | ts_lo;
                const std::uint64_t ts_ns = static_cast<std::uint64_t>(
                    (static_cast<unsigned __int128>(ts_ticks) * 1000000000ULL) / ctx->tick_freq
                );
                const std::uint32_t sx = read_be32(p + hdr_len + 16);
                const std::uint32_t sy = read_be32(p + hdr_len + 20);
                const std::uint32_t w = sx ? sx : ctx->default_w;
                const std::uint32_t h = sy ? sy : ctx->default_h;
                const std::size_t bytes_needed = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
                if (w == 0 || h == 0 || bytes_needed > kMaxFrameBytes) {
                    continue;
                }

                ActiveFrame af;
                af.offset_y = read_be32(p + hdr_len + 28);
                ctx->leaders.fetch_add(1,std::memory_order_release);
                af.buf = borrow_buf(ctx, bytes_needed);
                af.w = w;
                af.h = h;
                af.ts_ns = ts_ns;
                af.t_rx = monotonic_sec();
                af.pkt_count = 0;
                af.seen.resize((bytes_needed+ctx->chunk_stride-1)/ctx->chunk_stride);
                active[block_id] = std::move(af);

                if (active.size() > 4) {
                    auto oldest = active.begin();
                    if (oldest->first != block_id) {
                        auto old_buf = std::move(oldest->second.buf);
                        active.erase(oldest);
                        {
                            std::lock_guard<std::mutex> lk(ctx->mtx);
                            return_buf_locked(ctx, std::move(old_buf));
                        }
                        ctx->stale.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else if (fmt == 3 && pkt_id >= 1) {
                auto it = active.find(block_id);
                if (it == active.end()) {
                    continue;
                }
                const std::size_t payload_len = static_cast<std::size_t>(nbytes) - hdr_len;
                const std::size_t offset = static_cast<std::size_t>(pkt_id - 1) * ctx->chunk_stride;
                auto& buf = it->second.buf;
                if (offset >= buf.size() || it->second.seen[pkt_id-1]) continue;
                const auto expected = std::min(ctx->chunk_stride,buf.size()-offset);
                if (payload_len < expected) continue;
                std::memcpy(buf.data()+offset,p+hdr_len,expected);
                it->second.seen[pkt_id-1]=1;
                ++it->second.pkt_count;
            } else if (fmt == 2) {
                auto it = active.find(block_id);
                if (it == active.end()) {
                    continue;
                }
                ActiveFrame af = std::move(it->second);
                active.erase(it);

                const std::size_t exp_pkts =
                    (af.buf.size() + ctx->chunk_stride - 1) / ctx->chunk_stride;
                const bool complete = static_cast<std::size_t>(af.pkt_count) >= exp_pkts;
                if (complete) {
                    ctx->completed.fetch_add(1, std::memory_order_relaxed);
                } else {
                    ctx->incomplete.fetch_add(1, std::memory_order_relaxed);
                }

                ReadyFrame rf;
                rf.meta.block_id = block_id;
                rf.meta.timestamp_ns = af.ts_ns;
                rf.meta.received_monotonic = af.t_rx;
                rf.meta.width = af.w;
                rf.meta.height = af.h;
                rf.meta.offset_y = af.offset_y;
                rf.meta.received_packets = af.pkt_count;
                rf.meta.expected_packets = static_cast<std::uint32_t>(exp_pkts);
                rf.meta.complete = complete ? 1u : 0u;
                rf.pixels = std::move(af.buf);

                {
                    std::lock_guard<std::mutex> lk(ctx->mtx);
                    while (ctx->ready.size() >= ctx->max_queue) {
                        return_buf_locked(ctx, std::move(ctx->ready.front().pixels));
                        ctx->ready.pop_front();
                        ctx->stale.fetch_add(1,std::memory_order_relaxed);
                    }
                    ctx->ready.push_back(std::move(rf));
                }
                ctx->cv.notify_one();
            }
        }
    }
    ctx->cv.notify_all();
}

}  // namespace

extern "C" {

void* gige_rx_start(
    int sock_fd,
    int packet_size,
    std::uint64_t tick_freq,
    std::uint32_t default_w,
    std::uint32_t default_h,
    int max_queue
) {
    if (sock_fd < 0 || packet_size <= 64 || tick_freq == 0) {
        return nullptr;
    }
    auto* ctx = new RxContext();
    ctx->sock_fd = sock_fd;
    ctx->wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    ctx->packet_size = packet_size;
    ctx->chunk_stride = static_cast<std::size_t>(packet_size - 28 - 8);
    ctx->tick_freq = tick_freq;
    ctx->default_w = default_w;
    ctx->default_h = default_h;
    ctx->max_queue = static_cast<std::size_t>(std::max(8, max_queue));
    ctx->worker = std::thread(rx_worker, ctx);
    return ctx;
}

int gige_rx_pop(
    void* handle,
    GigeFrameMeta* out_meta,
    std::uint8_t* out_buf,
    int buf_cap,
    int timeout_ms
) {
    if (!handle || !out_meta || !out_buf) {
        return -1;
    }
    auto* ctx = static_cast<RxContext*>(handle);
    std::unique_lock<std::mutex> lk(ctx->mtx);
    if (ctx->ready.empty() && !ctx->stop.load(std::memory_order_acquire)) {
        ctx->cv.wait_for(
            lk,
            std::chrono::milliseconds(std::max(1, timeout_ms)),
            [ctx]() { return !ctx->ready.empty() || ctx->stop.load(std::memory_order_acquire); }
        );
    }
    if (ctx->ready.empty()) {
        return ctx->stop.load(std::memory_order_acquire) ? -1 : 0;
    }
    ReadyFrame& front = ctx->ready.front();
    if (front.pixels.size() > static_cast<std::size_t>(std::max(0, buf_cap))) {
        *out_meta = front.meta;
        return -2;
    }
    *out_meta = front.meta;
    std::memcpy(out_buf, front.pixels.data(), front.pixels.size());
    return_buf_locked(ctx, std::move(front.pixels));
    ctx->ready.pop_front();
    return 1;
}

void gige_rx_flush(void* handle) {
    if (!handle) {
        return;
    }
    auto* ctx = static_cast<RxContext*>(handle);
    const std::uint64_t req = ctx->flush_req.fetch_add(1, std::memory_order_acq_rel) + 1;
    signal_wake_fd(ctx->wake_fd);
    std::unique_lock<std::mutex> lk(ctx->mtx);
    ctx->cv.wait_for(
        lk,
        std::chrono::milliseconds(50),
        [ctx, req]() { return ctx->flush_ack.load(std::memory_order_acquire) >= req || ctx->stop.load(std::memory_order_acquire); }
    );
}

std::uint64_t gige_rx_leaders(void* handle) {
    return static_cast<RxContext*>(handle)->leaders.load(std::memory_order_acquire);
}

void gige_rx_get_stats(
    void* handle,
    std::uint64_t* completed,
    std::uint64_t* incomplete,
    std::uint64_t* stale
) {
    if (!handle) {
        return;
    }
    auto* ctx = static_cast<RxContext*>(handle);
    if (completed) *completed = ctx->completed.load(std::memory_order_relaxed);
    if (incomplete) *incomplete = ctx->incomplete.load(std::memory_order_relaxed);
    if (stale) *stale = ctx->stale.load(std::memory_order_relaxed);
}

void gige_rx_request_stop(void* handle) {
    if (!handle) {
        return;
    }
    auto* ctx = static_cast<RxContext*>(handle);
    ctx->stop.store(true, std::memory_order_release);
    signal_wake_fd(ctx->wake_fd);
    ctx->cv.notify_all();
}

void gige_rx_destroy(void* handle) {
    if (!handle) {
        return;
    }
    auto* ctx = static_cast<RxContext*>(handle);
    ctx->stop.store(true, std::memory_order_release);
    signal_wake_fd(ctx->wake_fd);
    ctx->cv.notify_all();
    if (ctx->worker.joinable()) {
        ctx->worker.join();
    }
    if (ctx->wake_fd >= 0) {
        close(ctx->wake_fd);
    }
    delete ctx;
}

}  // extern "C"
