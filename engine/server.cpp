// One owner, one job. Only the local user can open the control socket.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <sys/socket.h>

enum ChildKind { CHILD_NONE = 0, CHILD_SCAN = 1, CHILD_HW = 2, CHILD_CALIB = 3 };

static volatile sig_atomic_t closing = 0;
static void stop(int) { closing = 1; }

static void reply(int fd, const std::string& s) {
    if (fd >= 0) send(fd, s.data(), s.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
}

static std::string packet(int fd) {
    char buf[16384];
    auto n = recv(fd, buf, sizeof(buf), MSG_DONTWAIT | MSG_TRUNC);
    return n > 0 && n <= ssize_t(sizeof(buf)) ? std::string(buf, n) : "";
}

static std::string error(const char* s) {
    return "{\"ok\":false,\"error\":\"" + std::string(s) + "\"}";
}

static bool read_laser_gpio() {
    int fd = open("/sys/class/gpio/gpio129/value", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char c = '0';
    ssize_t n = read(fd, &c, 1);
    close(fd);
    return n == 1 && c == '1';
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) return 2;
    const bool live = argc == 4 && std::string(argv[3]) == "--live";
    umask(0077);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (strlen(argv[1]) >= sizeof(addr.sun_path)) return 2;
    strcpy(addr.sun_path, argv[1]);
    int lock = open((std::string(argv[1]) + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) < 0) return 3;
    int sock = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    unlink(addr.sun_path);
    if (bind(sock, (sockaddr*)&addr, sizeof(addr)) < 0 || listen(sock, 12) < 0) {
        perror("IPC");
        return 4;
    }
    signal(SIGTERM, stop);
    signal(SIGINT, stop);

    pid_t child = -1;
    int channel = -1;
    int pending_client = -1;
    ChildKind kind = CHILD_NONE;
    bool cancel = false;

    const std::string idle_status = R"({"ok":true,"phase":"idle","busy":false,"calib_active":false,"message":"就绪"})";
    std::string status = idle_status;
    std::string saved_status = idle_status;
    std::string id, final_msg;

    while (!closing || child > 0) {
        if (closing && child > 0 && !cancel) {
            reply(channel, "STOP");
            cancel = true;
        }
        pollfd p[] = {{closing ? -1 : sock, POLLIN, 0}, {channel, POLLIN, 0}};
        if (poll(p, 2, 60) < 0) continue;

        if (child > 0) {
            auto drain = [&]() {
                for (;;) {
                    auto s = packet(channel);
                    if (s.empty()) break;
                    if (s.front() == '!') final_msg = s.substr(1);
                    else if (!cancel && kind != CHILD_HW) status = s;
                }
            };
            drain();
            int code = 0;
            if (waitpid(child, &code, WNOHANG) == child) {
                drain();
                if (kind == CHILD_HW) {
                    if (pending_client >= 0) {
                        if (!final_msg.empty() && WIFEXITED(code) && !WEXITSTATUS(code)) {
                            reply(pending_client, final_msg);
                        } else {
                            reply(pending_client, error("hardware worker exited unexpectedly"));
                        }
                        close(pending_client);
                        pending_client = -1;
                    }
                    status = saved_status;
                } else if (kind == CHILD_CALIB) {
                    status = idle_status;
                } else {
                    if (!final_msg.empty() && WIFEXITED(code) && !WEXITSTATUS(code)) status = final_msg;
                    else status = "{\"ok\":false,\"busy\":false,\"calib_active\":false,\"phase\":\"error\",\"active_scan_id\":\"" + id + "\",\"message\":\"worker exited unexpectedly\"}";
                }
                child = -1;
                kind = CHILD_NONE;
                close(channel);
                channel = -1;
            }
        }

        if (!(p[0].revents & POLLIN) || closing) continue;
        int client = accept4(sock, nullptr, nullptr, SOCK_CLOEXEC);
        if (client < 0) continue;
        pollfd ready{client, POLLIN, 0};
        if (poll(&ready, 1, 150) <= 0) {
            close(client);
            continue;
        }
        auto s = packet(client);

        if (s == "STATUS") {
            reply(client, status);
            close(client);
        } else if (s == "CAPS") {
            reply(client, live ? R"({"ok":true,"live":true})" : R"({"ok":true,"live":false})");
            close(client);
        } else if (s == "LASER") {
            reply(client, read_laser_gpio() ? R"({"ok":true,"on":true})" : R"({"ok":true,"on":false})");
            close(client);
        } else if (s == "STOP") {
            if (child > 0) {
                reply(channel, "STOP");
                cancel = true;
                if (kind != CHILD_HW) {
                    status = "{\"ok\":true,\"busy\":true,\"calib_active\":" + std::string(kind == CHILD_CALIB ? "true" : "false") + ",\"phase\":\"stopping\",\"active_scan_id\":\"" + id + "\"}";
                }
                reply(client, status);
                close(client);
            } else if (live) {
                // Idle emergency stop: run hardware worker to ensure laser OFF and motor disabled
                int pair[2];
                if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair)) {
                    reply(client, error("socketpair"));
                    close(client);
                    continue;
                }
                auto pid = getpid();
                child = fork();
                if (child == 0) {
                    close(client);
                    close(pair[0]);
                    prctl(PR_SET_PDEATHSIG, SIGTERM);
                    if (getppid() != pid) _exit(1);
                    std::string fd = std::to_string(pair[1]);
                    execl(argv[2], argv[2], "-B", "-u", "worker_hw_v2.py", fd.c_str(), nullptr);
                    _exit(127);
                }
                close(pair[1]);
                if (child < 0) {
                    close(pair[0]);
                    reply(client, error("fork"));
                    close(client);
                    continue;
                }
                channel = pair[0];
                kind = CHILD_HW;
                cancel = false;
                final_msg.clear();
                saved_status = status;
                pending_client = client;
                reply(channel, R"(H{"cmd":"emergency_stop"})");
            } else {
                reply(client, status);
                close(client);
            }
        } else if (child > 0) {
            reply(client, error("engine busy"));
            close(client);
        } else if (s.size() >= 3 && s[0] == 'H' && live) {
            int pair[2];
            if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair)) {
                reply(client, error("socketpair"));
                close(client);
                continue;
            }
            auto pid = getpid();
            child = fork();
            if (child == 0) {
                close(client);
                close(pair[0]);
                prctl(PR_SET_PDEATHSIG, SIGTERM);
                if (getppid() != pid) _exit(1);
                std::string fd = std::to_string(pair[1]);
                execl(argv[2], argv[2], "-B", "-u", "worker_hw_v2.py", fd.c_str(), nullptr);
                _exit(127);
            }
            close(pair[1]);
            if (child < 0) {
                close(pair[0]);
                reply(client, error("fork"));
                close(client);
                continue;
            }
            channel = pair[0];
            kind = CHILD_HW;
            cancel = false;
            final_msg.clear();
            saved_status = status;
            pending_client = client;
            reply(channel, s);
        } else if (s.size() >= 3 && s[0] == 'C' && live) {
            int pair[2];
            if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair)) {
                reply(client, error("socketpair"));
                close(client);
                continue;
            }
            id = "calib";
            auto pid = getpid();
            child = fork();
            if (child == 0) {
                close(client);
                close(pair[0]);
                prctl(PR_SET_PDEATHSIG, SIGTERM);
                if (getppid() != pid) _exit(1);
                std::string fd = std::to_string(pair[1]);
                execl(argv[2], argv[2], "-B", "-u", "worker_calib_v2.py", fd.c_str(), nullptr);
                _exit(127);
            }
            close(pair[1]);
            if (child < 0) {
                close(pair[0]);
                reply(client, error("fork"));
                close(client);
                continue;
            }
            channel = pair[0];
            kind = CHILD_CALIB;
            cancel = false;
            final_msg.clear();
            status = R"({"ok":true,"busy":true,"calib_active":true,"phase":"calibrating","active_scan_id":null,"message":"正在启动双目标定..."})";
            reply(channel, s);
            reply(client, status);
            close(client);
        } else if (s.size() >= 3 && (s[0] == 'R' || (s[0] == 'L' && live))) {
            int pair[2];
            if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair)) {
                reply(client, error("socketpair"));
                close(client);
                continue;
            }
            timespec ts{};
            clock_gettime(CLOCK_REALTIME, &ts);
            char base[64];
            strftime(base, sizeof(base), "scan_%Y%m%d_%H%M%S", gmtime(&ts.tv_sec));
            id = std::string(base) + "_" + std::to_string(ts.tv_nsec);
            auto pid = getpid();
            child = fork();
            if (child == 0) {
                close(client);
                close(pair[0]);
                prctl(PR_SET_PDEATHSIG, SIGTERM);
                if (getppid() != pid) _exit(1);
                std::string fd = std::to_string(pair[1]);
                execl(argv[2], argv[2], "-B", "-u", "worker_v2.py", fd.c_str(), id.c_str(), nullptr);
                _exit(127);
            }
            close(pair[1]);
            if (child < 0) {
                close(pair[0]);
                reply(client, error("fork"));
                close(client);
                continue;
            }
            channel = pair[0];
            kind = CHILD_SCAN;
            cancel = false;
            final_msg.clear();
            status = "{\"ok\":true,\"busy\":true,\"calib_active\":false,\"phase\":\"preparing\",\"active_scan_id\":\"" + id + "\"}";
            reply(channel, s);
            reply(client, status);
            close(client);
        } else {
            reply(client, error("unsupported or live disabled"));
            close(client);
        }
    }
    if (pending_client >= 0) close(pending_client);
    unlink(addr.sun_path);
}
