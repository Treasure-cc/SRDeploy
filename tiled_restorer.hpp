#pragma once
#include "restorer.hpp"
#include <algorithm>

namespace srdeploy {

// Dynamic input shapes required. Core and halo are measured in LR pixels.
// Example: auto output = restore_tiled(restorer, input, 128, 16);
// Tune halo against full-image results for the actual model.
template<class Engine>
BgrImage restore_tiled(Engine& engine, const BgrImage& src, int core, int halo) {
    const int w = src.width, h = src.height;
    if (core <= 0 || halo < 0 || w <= 0 || h <= 0)
        throw std::invalid_argument("invalid tile geometry");
    constexpr int limit = std::numeric_limits<int>::max() / 4;
    if (w > limit || h > limit ||
        std::numeric_limits<std::size_t>::max() / 48 / w < static_cast<std::size_t>(h))
        throw std::overflow_error("x4 BGR image too large");

    const auto bytes = [](int width, int height) {
        return static_cast<std::size_t>(width) * height * 3;
    };
    if (src.pixels.size() != bytes(w, h))
        throw std::invalid_argument("expected packed BGR8 input");
    BgrImage dst{4*w, 4*h, {}};
    dst.pixels.resize(bytes(dst.width, dst.height));

    const auto copy_rect = [](const BgrImage& from, int sx, int sy,
                              BgrImage& to, int dx, int dy, int width, int height) {
        for (int row = 0; row < height; ++row) {
            const auto s = static_cast<std::size_t>(sy + row) * from.width + sx;
            const auto d = static_cast<std::size_t>(dy + row) * to.width + dx;
            std::copy_n(from.pixels.data() + 3*s, std::size_t{3} * width,
                        to.pixels.data() + 3*d);
        }
    };
    BgrImage patch{};
    for (int y = 0; y < h;) {
        const int ch = std::min(core, h-y);
        const int top = std::min(halo, y);
        const int ph = top + ch + std::min(halo, h-y-ch);
        for (int x = 0; x < w;) {
            const int cw = std::min(core, w-x);
            const int left = std::min(halo, x);
            const int pw = left + cw + std::min(halo, w-x-cw);
            patch.width = pw;
            patch.height = ph;
            patch.pixels.resize(bytes(pw, ph));
            copy_rect(src, x-left, y-top, patch, 0, 0, pw, ph);
            const auto result = engine.apply(patch);
            if (result.width != 4*pw || result.height != 4*ph ||
                result.pixels.size() != bytes(4*pw, 4*ph))
                throw std::runtime_error("invalid x4 tile output");
            // Discard context and write each output pixel exactly once.
            copy_rect(result, 4*left, 4*top, dst, 4*x, 4*y, 4*cw, 4*ch);
            x += cw;
        }
        y += ch;
    }
    return dst;
}
}  // namespace srdeploy
