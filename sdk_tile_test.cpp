#include "tiled_restorer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using srdeploy::BgrImage;
constexpr int width = 35, height = 29, core = 20;
constexpr int seam = 4 * core;  // One internal boundary per axis.

struct CountingEngine {
    srdeploy::Restorer& engine;
    int calls = 0;
    BgrImage apply(BgrImage& patch) {
        ++calls;
        return engine.apply(patch);
    }
};

struct Error {
    std::uint64_t sum = 0, count = 0;
    int peak = 0;
    void add(int d) {
        sum += d;
        ++count;
        peak = std::max(peak, d);
    }
    double mae() const {
        if (!count) throw std::runtime_error("empty sample");
        return static_cast<double>(sum) / count;
    }
};

void check_shape(const BgrImage& image) {
    if (image.width != 4 * width || image.height != 4 * height ||
        image.pixels.size() != 48 * width * height)
        throw std::runtime_error("invalid x4 BGR8 output");
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: sdk_tile_test MODEL_DIR");
    srdeploy::Restorer engine(argv[1]);
    BgrImage input{width, height, {}};
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c)
                input.pixels.push_back(static_cast<std::uint8_t>(
                    (x * (7 + 3*c) + y * (13 - 2*c) + 61*c + x*y) % 256));

    auto reference_input = input;
    const auto full = engine.apply(reference_input);
    check_shape(full);
    double baseline = 0;
    for (int halo : {0, 4, 8, 12, core}) {
        CountingEngine counted{engine};
        const auto tiled = srdeploy::restore_tiled(counted, input, core, halo);
        check_shape(tiled);
        if (counted.calls != 4) throw std::runtime_error("expected four tiles");
        Error all, band;
        const auto near = [](int v) { return v >= seam - 4 && v < seam + 4; };
        for (int y = 0; y < full.height; ++y) {
            for (int x = 0; x < full.width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const auto i = (std::size_t(y) * full.width + x) * 3 + c;
                    const int d = std::abs(int(full.pixels[i]) - int(tiled.pixels[i]));
                    all.add(d);
                    if (near(x) || near(y)) band.add(d);
                }
            }
        }
        std::cout << "halo=" << halo << " mae=" << all.mae()
                  << " seam_mae=" << band.mae() << " max_abs=" << all.peak << '\n';
        if (halo == 0) baseline = band.mae();
        if (halo == 8 && band.mae() >= baseline)
            throw std::runtime_error("ESRGAN probe: halo 8 did not improve seam MAE");
        if (halo == core && all.peak != 0)
            throw std::runtime_error("full-context crops differ from reference");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
