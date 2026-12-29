// CPU smoke test for a dynamic-shape x4 MMDeploy Restorer package.
// verify_sdk_ort.py optionally pipes two reference frames in packed BGR8 order.
#include <cstdlib>
#include <string_view>
#include "restorer.hpp"
#include <exception>
#include <iostream>

static bool compare_frame(const srdeploy::BgrImage& frame, int index) {
    std::vector<std::uint8_t> ref(frame.pixels.size());
    if (!std::cin.read(reinterpret_cast<char*>(ref.data()), ref.size()))
        throw std::runtime_error("short reference frame");
    int peak = 0;
    std::size_t worst = 0, failed = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const int delta = std::abs(int(frame.pixels[i]) - int(ref[i]));
        if (delta > peak) {
            peak = delta;
            worst = i;
        }
        // Allow one code value for differences in rounding to uint8.
        if (delta > 1) ++failed;
    }
    std::cout << "frame=" << index << " max_abs=" << peak << " over_1=" << failed;
    if (failed)
        std::cout << " x=" << worst / 3 % frame.width << " y=" << worst / 3 / frame.width
                  << " channel=" << "BGR"[worst % 3];
    std::cout << '\n';
    return failed == 0;
}

int main(int argc, char** argv) {
    const bool compare = argc == 3 && std::string_view(argv[2]) == "--reference-stdin";
    if (argc != 2 && !compare) {
        std::cerr << "usage: sdk_smoke MODEL_DIR [--reference-stdin]\n";
        return 2;
    }
    try {
        constexpr int w = 32, h = 24;
        srdeploy::BgrImage input{w, h, std::vector<std::uint8_t>(w*h*3)};
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int i = 3 * (y*w + x);
                input.pixels[i] = 7*x;
                input.pixels[i+1] = 10*y;
                input.pixels[i+2] = 4*(x+y);
            }
        }
        srdeploy::Restorer engine(argv[1]);
        const auto first = engine.apply(input);
        for (auto& v : input.pixels) v = 255 - v;
        const auto second = engine.apply(input);
        // apply already enforces x4 dimensions, channel count and pixel type.
        if (first.pixels == second.pixels)
            throw std::runtime_error("identical outputs for complementary inputs");
        if (compare) {
            const bool a = compare_frame(first, 0);
            const bool b = compare_frame(second, 1);
            if (std::cin.peek() != std::char_traits<char>::eof() || std::cin.bad())
                throw std::runtime_error("invalid trailing reference data");
            if (!a || !b) return 1;
        }
        std::cout << "PASS: " << w << 'x' << h << " -> " << first.width << 'x'
                  << first.height << " BGR8, distinct outputs\n";
    } catch (const std::exception& e) {
        std::cerr << "SDK smoke failed: " << e.what() << '\n';
        return 1;
    }
}
