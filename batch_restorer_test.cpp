// g++ -std=c++17 -pthread -I"$MMDEPLOY_ROOT/include" batch_restorer_test.cpp -o batch_test
#include "batch_restorer.hpp"
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <utility>

using namespace srdeploy;
static void check(bool ok) {
    if (!ok) throw std::logic_error("batch regression");
}

struct State {
    std::atomic<int> created{0}, alive{0};
    std::promise<void> second;
    bool force_overlap = false;
    bool inject_error = false;
};

struct Engine {
    State& state;
    const std::thread::id owner = std::this_thread::get_id();
    explicit Engine(State& s) : state(s) { ++state.created; ++state.alive; }
    Engine(const Engine&) = delete;
    ~Engine() { --state.alive; }
    BgrImage apply(BgrImage& in) {
        check(owner == std::this_thread::get_id());
        const auto tag = in.pixels.at(0);
        if (state.force_overlap && tag == 1)
            check(state.second.get_future().wait_for(std::chrono::seconds(5))
                  == std::future_status::ready);
        if (state.force_overlap && tag == 2) state.second.set_value();
        if (state.inject_error && tag == 3) throw std::runtime_error("inference");
        BgrImage out{in.width*4, in.height*4, {}};
        for (int y = 0; y < out.height; ++y)
            for (int x = 0; x < out.width; ++x)
                for (int c = 0; c < 3; ++c)
                    out.pixels.push_back(in.pixels.at((y/4*in.width+x/4)*3+c));
        return out;
    }
};

template<class E, class F>
void expect(F f, const std::string& message) {
    try { f(); } catch (const E& e) { check(e.what() == message); return; }
    throw std::logic_error("missing exception");
}

int main() {
    State s;
    auto make = [&]{ return Engine(s); };
    std::vector<BgrImage> images{{1,1,{1,10,20}}, {1,1,{2,11,21}}};
    check(restore_batch({}, 4, 2, 1, make).empty() && s.created == 0);
    s.force_overlap = true;
    auto pair = restore_batch(images, 8, 2, 1, make);
    check(pair.size() == 2 && pair[0].pixels[0] == 1 && pair[1].pixels[0] == 2);
    check(s.created == 2 && s.alive == 0);
    s.force_overlap = false;
    for (int i = 3; i <= 32; ++i) {
        BgrImage img{1+i%9, 1+i%7, {}};
        for (int j = 0; j < img.width*img.height*3; ++j)
            img.pixels.push_back(static_cast<std::uint8_t>(i+j));
        images.push_back(std::move(img));
    }
    for (int workers : {1, 2, 4}) {
        auto out = restore_batch(images, workers, 3, 1, make);
        check(s.alive == 0 && out.size() == images.size());
        Engine serial(s);
        for (std::size_t i = 0; i < images.size(); ++i) {
            auto ref = serial.apply(images[i]);
            check(out[i].width == ref.width && out[i].height == ref.height &&
                  out[i].pixels == ref.pixels);
        }
    }
    expect<std::invalid_argument>([&]{ restore_batch(images,0,3,1,make); }, "invalid batch settings");
    s.inject_error = true;
    expect<std::runtime_error>([&]{ restore_batch(images,4,3,1,make); }, "inference");
    check(s.alive == 0);
    s.inject_error = false;
    std::atomic<int> attempts{0};
    expect<std::runtime_error>([&]{
        restore_batch(images, 3, 3, 1, [&] {
            if (++attempts == 2) throw std::runtime_error("factory");
            return Engine(s);
        });
    }, "factory");
    check(s.alive == 0);
    check(restore_batch(images, 2, 3, 1, make).size() == 32 && s.alive == 0);
    std::cout << "PASS: overlap, ordered x4 BGR parity, cleanup and recovery\n";
}
