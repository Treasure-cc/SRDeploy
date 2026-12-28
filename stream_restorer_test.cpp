// g++ -std=c++17 -pthread -I"$MMDEPLOY_ROOT/include" stream_restorer_test.cpp -o stream_test
#include "stream_restorer.hpp"
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>

using namespace srdeploy;
static void check(bool ok) {
    if (!ok) throw std::logic_error("stream regression");
}

struct Fake {
    std::atomic<int>& live;
    explicit Fake(std::atomic<int>& n) : live(n) { ++live; }
    Fake(const Fake&) = delete;
    ~Fake() { --live; }
    BgrImage apply(const BgrImage& input) {
        if (input.pixels.front() == 255) throw std::runtime_error("engine");
        return {4*input.width, 4*input.height,
                std::vector<std::uint8_t>(16*input.pixels.size(), input.pixels.front())};
    }
};

int main() {
    std::atomic<int> live{0};
    auto factory = [&] { return Fake(live); };
    auto input = [](std::size_t i) {
        return BgrImage{5, 3, std::vector<std::uint8_t>(45, i%251)};
    };
    auto discard = [](std::size_t, BgrImage) {};
    for (int capacity : {1, 2, 7}) {
        std::atomic<int> pending{0};
        std::size_t delivered = 0;
        std::promise<void> second;
        auto signal = second.get_future();
        restore_stream(257, 4, capacity, 2, 1, factory, [&](std::size_t i) {
            check(++pending <= capacity);
            if (capacity > 1 && i == 0)
                check(signal.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
            if (i == 1) second.set_value();
            return input(i);
        }, [&](std::size_t i, BgrImage out) {
            check(i == delivered++ && out.width == 20 && out.height == 12);
            check(out.pixels == std::vector<std::uint8_t>(720, i%251));
            --pending;
        });
        check(delivered == 257 && pending == 0 && live == 0);
    }
    for (std::string stage : {"factory", "load", "engine", "emit"}) {
        try {
            restore_stream(30, 3, 2, 2, 1, [&] {
                if (stage == "factory") throw std::runtime_error(stage);
                return factory();
            }, [&](std::size_t i) {
                if (stage == "load" && i == 4) throw std::runtime_error(stage);
                auto img = input(i);
                if (stage == "engine" && i == 4) img.pixels[0] = 255;
                return img;
            }, [&](std::size_t i, BgrImage) {
                if (stage == "emit" && i == 4) throw std::runtime_error(stage);
            });
            check(false);
        } catch (const std::runtime_error& e) { check(stage == e.what()); }
        check(live == 0);
    }
    restore_stream(0, 2, 1, 2, 1, factory, input, discard);
    try {
        restore_stream(1, 2, 0, 2, 1, factory, input, discard);
        check(false);
    } catch (const std::invalid_argument&) {}
    restore_stream(1, 2, 1, 2, 1, factory, input, discard);
    check(live == 0);
    std::cout << "PASS: 771 ordered images, backpressure, failures and recovery\n";
}
