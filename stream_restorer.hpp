#pragma once
#include "tiled_restorer.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace srdeploy {

// load(index) and make_engine() may run concurrently. The caller runs
// emit(index, image) in order. Already emitted results survive errors.
// capacity counts images from reservation through emit, not bytes.
// Callbacks must eventually return or throw; cancellation is cooperative.
template<class Factory, class Load, class Emit>
void restore_stream(std::size_t total, int workers, int capacity, int core, int halo,
                    Factory make_engine, Load load, Emit emit) {
    if (workers <= 0 || capacity <= 0 || core <= 0 || halo < 0)
        throw std::invalid_argument("invalid stream settings");
    if (!total) return;
    const auto limit = std::min(total, static_cast<std::size_t>(capacity));
    const auto count = std::min(limit, static_cast<std::size_t>(workers));
    std::vector<std::optional<BgrImage>> ready(limit);
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t next = 0, consumed = 0;
    std::exception_ptr failure;
    auto fail = [&](std::exception_ptr error) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure) failure = error;
        }
        changed.notify_all();
    };
    auto worker = [&] {
        try {
            auto engine = make_engine();
            for (;;) {
                std::size_t i;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] {
                        return failure || next == total || next - consumed < limit;
                    });
                    if (failure || next == total) return;
                    i = next++;
                }
                // Reserve before decoding. A slow first image always has a slot.
                auto image = restore_tiled(engine, load(i), core, halo);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (failure) return;
                    ready[i % limit].emplace(std::move(image));
                }
                changed.notify_all();
            }
        } catch (...) { fail(std::current_exception()); }
    };

    std::vector<std::thread> pool;
    pool.reserve(count);
    try {
        for (std::size_t n = 0; n < count; ++n) pool.emplace_back(worker);
        for (std::size_t i = 0; i < total; ++i) {
            std::unique_lock<std::mutex> lock(mutex);
            auto& slot = ready[i % limit];
            changed.wait(lock, [&] { return failure || slot.has_value(); });
            if (failure) break;
            {
                auto image = std::move(*slot);
                slot.reset();
                lock.unlock();
                emit(i, std::move(image));
            }
            lock.lock();
            ++consumed;
            lock.unlock();
            changed.notify_all();
        }
    } catch (...) { fail(std::current_exception()); }
    for (auto& thread : pool) thread.join();
    if (failure) std::rethrow_exception(failure);
}
}  // namespace srdeploy
