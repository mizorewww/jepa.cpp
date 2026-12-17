#pragma once
#include <cstdint>
#include <stdexcept>
#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

// One pinned user-mode CPU event. A zero TID selects the calling thread.
class cycle_counter {
    int fd = -1;

  public:
    explicit cycle_counter(bool requested, int tid = 0) {
        if (!requested)
            return;
#ifdef __linux__
        perf_event_attr attr{};
        attr.type = PERF_TYPE_HARDWARE;
        attr.size = sizeof(attr);
        attr.config = PERF_COUNT_HW_CPU_CYCLES;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        attr.pinned = 1;
        fd = int(syscall(SYS_perf_event_open, &attr, tid, -1, -1, PERF_FLAG_FD_CLOEXEC));
        if (fd < 0)
            throw std::runtime_error("cannot open Linux user cycle counter");
#else
        (void)tid;
        throw std::runtime_error("cycle counting requires Linux perf events");
#endif
    }
    cycle_counter(const cycle_counter &) = delete;
    cycle_counter &operator=(const cycle_counter &) = delete;
    ~cycle_counter() {
#ifdef __linux__
        if (enabled())
            close(fd);
#endif
    }
    bool enabled() const { return fd >= 0; }
    std::uint64_t read_count() const {
        std::uint64_t count = 0;
#ifdef __linux__
        if (enabled() && read(fd, &count, sizeof(count)) != sizeof(count))
            throw std::runtime_error("failed to read pinned CPU cycles");
#endif
        return count;
    }
};
