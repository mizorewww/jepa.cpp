#pragma once
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

namespace jepa::kernels::cpu {
// One caller per context. The caller performs slice zero. Remaining workers
// sleep between calls. All callbacks finish before the borrowed job expires.
class team {
    using callback = void (*)(void *, int) noexcept;
    std::mutex lock;
    std::condition_variable start, done;
    std::vector<std::thread> pool;
    callback task = nullptr;
    void *job = nullptr;
    size_t epoch = 0, remaining = 0;
    bool stop = false;

    void worker(int index) {
        std::unique_lock<std::mutex> guard(lock);
        size_t seen = 0;
        for (;;) {
            start.wait(guard, [&] { return stop || seen != epoch; });
            if (stop)
                return;
            seen = epoch;
            auto run = task;
            auto *data = job;
            guard.unlock();
            run(data, index);
            guard.lock();
            if (--remaining == 0)
                done.notify_one();
        }
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop = true;
        }
        start.notify_all();
        for (auto &t : pool)
            t.join();
    }

  public:
    explicit team(int workers) {
        try {
            for (int i = 1; i < workers; ++i)
                pool.emplace_back(&team::worker, this, i);
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~team() { shutdown(); }
    void apply(void *data, callback fn) {
        if (pool.empty())
            return fn(data, 0);
        {
            std::lock_guard<std::mutex> guard(lock);
            remaining = pool.size();
            task = fn;
            job = data;
            ++epoch;
        }
        start.notify_all();
        fn(data, 0);
        std::unique_lock<std::mutex> guard(lock);
        done.wait(guard, [&] { return remaining == 0; });
        job = nullptr;
    }
};
} // namespace jepa::kernels::cpu
