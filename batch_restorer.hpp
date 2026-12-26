#pragma once
#include "tiled_restorer.hpp"
#include <exception>
#include <mutex>
#include <thread>

namespace srdeploy {

// Parallelize across images. Each worker constructs and reuses its own engine.
// make_engine() must be safe to call concurrently and return an engine by value.
// Example: restore_batch(images, 2, 128, 16, [&]{ return Restorer(model_dir); });
// All outputs remain in memory. Split large collections into smaller batches.
template<class Factory>
std::vector<BgrImage> restore_batch(const std::vector<BgrImage>& inputs,
                                    int workers, int core, int halo,
                                    Factory make_engine) {
    if (workers <= 0 || core <= 0 || halo < 0)
        throw std::invalid_argument("invalid batch settings");
    const auto count = std::min(inputs.size(), static_cast<std::size_t>(workers));
    std::vector<BgrImage> outputs(inputs.size());
    std::mutex mutex;
    std::size_t next = 0;
    std::exception_ptr failure;
    auto fail = [&](std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failure) failure = error;
    };
    auto run = [&] {
        try {
            auto engine = make_engine();
            for (;;) {
                std::size_t index;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (failure || next == inputs.size()) return;
                    index = next++;
                }
                // No vector resizing or shared engine access during inference.
                outputs[index] = restore_tiled(engine, inputs[index], core, halo);
            }
        } catch (...) {
            fail(std::current_exception());
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(count);
    try {
        for (std::size_t i = 0; i < count; ++i) pool.emplace_back(run);
    } catch (...) {
        // A thread creation failure must not destroy joinable threads.
        fail(std::current_exception());
    }
    for (auto& thread : pool) thread.join();
    if (failure) std::rethrow_exception(failure);
    return outputs;
}
}  // namespace srdeploy
