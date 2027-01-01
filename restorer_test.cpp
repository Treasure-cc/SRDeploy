// Compile against MMDeploy 1.3.1 headers only. Do not link libmmdeploy here.
// g++ -std=c++17 -I"$MMDEPLOY_ROOT/include" restorer_test.cpp -o build/restorer_test
#include "restorer.hpp"
#include <iostream>
#include <utility>

using srdeploy::BgrImage;
using srdeploy::Restorer;
static_assert(!std::is_copy_constructible_v<Restorer>);
static_assert(std::is_nothrow_move_constructible_v<Restorer>);

struct mmdeploy_restorer {};
static int destroyed, released, calls;
enum class Mode { ok, rgb, gray, bad_shape, error, null_result };
static Mode mode = Mode::ok;

static void require(bool valid) {
    if (!valid) throw std::runtime_error("test failed");
}

extern "C" int mmdeploy_restorer_create_by_path(const char* path, const char*, int,
                                                 mmdeploy_restorer_t* out) {
    if (!*path) return 1;
    *out = new mmdeploy_restorer;
    return 0;
}

extern "C" void mmdeploy_restorer_destroy(mmdeploy_restorer_t p) {
    ++destroyed;
    delete p;
}

extern "C" int mmdeploy_restorer_apply(mmdeploy_restorer_t, const mmdeploy_mat_t* x,
                                        int n, mmdeploy_mat_t** out) {
    ++calls;
    if (mode == Mode::error || n != 1 || x->width != 2 || x->height != 1) return 1;
    if (mode == Mode::null_result) return 0;
    *out = new mmdeploy_mat_t{new std::uint8_t[96]{x->data[0]}, 4,
                              mode == Mode::bad_shape ? 7 : 8, 3,
                              MMDEPLOY_PIXEL_FORMAT_BGR, MMDEPLOY_DATA_TYPE_UINT8, nullptr};
    if (mode == Mode::gray) (*out)->format = MMDEPLOY_PIXEL_FORMAT_GRAYSCALE;
    if (mode == Mode::rgb) {
        (*out)->format = MMDEPLOY_PIXEL_FORMAT_RGB;
        for (int i = 0; i < 96; ++i) (*out)->data[i] = static_cast<std::uint8_t>(i);
    }
    return 0;
}

extern "C" void mmdeploy_restorer_release_result(mmdeploy_mat_t* p, int n) {
    if (n != 1) std::terminate();
    ++released;
    delete[] p->data;
    delete p;
}

template<class Exception, class F>
void expect(F fn) {
    try { fn(); } catch (const Exception&) { return; }
    throw std::runtime_error("expected exception");
}

int main() {
    expect<std::runtime_error>([] { Restorer bad(""); });
    BgrImage input{2, 1, {42, 1, 2, 3, 4, 5}};
    BgrImage output{};
    {
        Restorer first("model");
        Restorer engine(std::move(first));
        expect<std::logic_error>([&] { first.apply(input); });
        BgrImage short_input{2, 1, {1}};
        expect<std::invalid_argument>([&] { engine.apply(short_input); });
        BgrImage huge{std::numeric_limits<int>::max(), 1, {}};
        expect<std::overflow_error>([&] { engine.apply(huge); });
        require(calls == 0);
        output = engine.apply(input);
        require(released == 1);
        mode = Mode::rgb;
        const auto converted = engine.apply(input);
        require(released == 2);
        for (int i = 0; i < 96; i += 3) {
            require(converted.pixels[i] == i + 2 && converted.pixels[i + 1] == i + 1 &&
                    converted.pixels[i + 2] == i);
        }
        for (auto failure : {Mode::gray, Mode::bad_shape, Mode::error, Mode::null_result}) {
            mode = failure;
            expect<std::runtime_error>([&] { engine.apply(input); });
        }
    }
    require(destroyed == 1 && released == 4 && calls == 6);
    require(output.width == 8 && output.height == 4 && output.pixels.size() == 96);
    require(output.pixels.front() == 42);
    std::cout << "PASS: mock Restorer ownership, validation and error cleanup\n";
}
