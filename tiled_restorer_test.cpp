// g++ -std=c++17 -I"$MMDEPLOY_ROOT/include" tiled_restorer_test.cpp -o tile_test
#include "tiled_restorer.hpp"
#include <iostream>

using srdeploy::BgrImage;
using srdeploy::restore_tiled;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("tile regression");
}

// Radius-one filter with distinct subpixels. Missing context changes seams.
struct Filter {
    int calls = 0;
    BgrImage apply(const BgrImage& in) {
        ++calls;
        BgrImage out{4*in.width, 4*in.height, {}};
        for (int y = 0; y < out.height; ++y)
            for (int x = 0; x < out.width; ++x)
                for (int c = 0; c < 3; ++c) {
                    int sum = 0;
                    for (int j = -1; j <= 1; ++j)
                        for (int i = -1; i <= 1; ++i) {
                            int u = std::clamp(x/4+i, 0, in.width-1);
                            int v = std::clamp(y/4+j, 0, in.height-1);
                            sum += in.pixels.at((v*in.width+u)*3+c);
                        }
                    out.pixels.push_back(static_cast<std::uint8_t>(sum/9+x%4+4*(y%4)));
                }
        return out;
    }
};

template<class Error, class F>
void rejects(F fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("expected rejection");
}

int main() {
    Filter f;
    int cases = 0;
    constexpr int big = std::numeric_limits<int>::max();
    for (int w : {1, 2, 7, 16, 19})
        for (int h : {1, 3, 8, 13}) {
            BgrImage in{w, h, {}};
            for (int i = 0; i < w*h*3; ++i)
                in.pixels.push_back((i*37+13)%239);
            const auto ref = f.apply(in);
            for (int core : {1, 4, 8, big})
                for (int halo : {1, 2, big}) {
                    f.calls = 0;
                    const auto out = restore_tiled(f, in, core, halo);
                    check(f.calls == (1+(w-1)/core)*(1+(h-1)/core));
                    check(out.width == ref.width && out.height == ref.height);
                    check(out.pixels == ref.pixels);
                    ++cases;
                }
        }
    BgrImage pair{2, 1, {0, 1, 2, 90, 91, 92}};
    const auto ref = f.apply(pair);
    check(restore_tiled(f, pair, 1, 0).pixels != ref.pixels);
    check(restore_tiled(f, pair, 1, 1).pixels == ref.pixels);
    rejects<std::invalid_argument>([&]{ restore_tiled(f, pair, 0, 1); });
    rejects<std::invalid_argument>([&]{ restore_tiled(f, pair, 1, -1); });
    rejects<std::invalid_argument>([&]{ restore_tiled(f, {1,1,{}}, 1, 0); });
    rejects<std::overflow_error>([&]{ restore_tiled(f, {big,1,{}}, 1, 0); });
    struct Broken {
        BgrImage apply(BgrImage&) { return {4,4,{}}; }
    } bad;
    rejects<std::runtime_error>([&]{ restore_tiled(bad, pair, 1, 0); });
    std::cout << cases << " parity cases, seam control and 5 rejection tests passed\n";
}
