// CPU smoke test for a dynamic-shape x4 MMDeploy Restorer package.
// Checks the BGR8 contract and response to input changes, not numerical parity.
#include "restorer.hpp"
#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: sdk_smoke MODEL_DIR\n";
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
        std::cout << "PASS: " << w << 'x' << h << " -> " << first.width << 'x'
                  << first.height << " BGR8, distinct outputs\n";
    } catch (const std::exception& e) {
        std::cerr << "SDK smoke failed: " << e.what() << '\n';
        return 1;
    }
}
