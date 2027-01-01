#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <utility>
#include <mmdeploy/restorer.h>

namespace srdeploy {

// Packed interleaved BGR8 on the host. One Restorer per worker.
// Supply an MMDeploy SDK model directory, not a standalone ONNX file.
struct BgrImage {
    int width, height;
    std::vector<std::uint8_t> pixels;
};

class Restorer {
    struct Destroy {
        void operator()(mmdeploy_restorer_t p) const noexcept {
            mmdeploy_restorer_destroy(p);
        }
    };
    struct Release {
        void operator()(mmdeploy_mat_t* p) const noexcept {
            mmdeploy_restorer_release_result(p, 1);
        }
    };
    std::unique_ptr<std::remove_pointer_t<mmdeploy_restorer_t>, Destroy> handle_;

    static std::size_t bytes(int w, int h) {
        if (w <= 0 || h <= 0)
            throw std::invalid_argument("nonpositive dimensions");
        if (std::numeric_limits<std::size_t>::max() / 3 / w < static_cast<std::size_t>(h))
            throw std::overflow_error("image byte count overflow");
        return static_cast<std::size_t>(w) * h * 3;
    }

public:
    explicit Restorer(const std::string& directory) {
        mmdeploy_restorer_t raw = nullptr;
        int rc = mmdeploy_restorer_create_by_path(directory.c_str(), "cpu", 0, &raw);
        if (rc || !raw)
            throw std::runtime_error("restorer creation failed: " + std::to_string(rc));
        handle_.reset(raw);
    }

    BgrImage apply(BgrImage& src) {
        if (!handle_) throw std::logic_error("moved-from restorer");
        constexpr int limit = std::numeric_limits<int>::max() / 4;
        if (src.width > limit || src.height > limit)
            throw std::overflow_error("x4 dimension overflow");
        if (src.pixels.size() != bytes(src.width, src.height))
            throw std::invalid_argument("expected packed BGR8 input");
        const int w = src.width * 4, h = src.height * 4;
        const auto count = bytes(w, h);
        mmdeploy_mat_t input{src.pixels.data(), src.height, src.width, 3,
                             MMDEPLOY_PIXEL_FORMAT_BGR, MMDEPLOY_DATA_TYPE_UINT8, nullptr};
        mmdeploy_mat_t* raw = nullptr;
        int rc = mmdeploy_restorer_apply(handle_.get(), &input, 1, &raw);
        if (rc) throw std::runtime_error("restorer apply failed: " + std::to_string(rc));
        std::unique_ptr<mmdeploy_mat_t, Release> image(raw);
        if (!image || !image->data || image->width != w || image->height != h ||
            image->channel != 3 || (image->format != MMDEPLOY_PIXEL_FORMAT_BGR &&
                                    image->format != MMDEPLOY_PIXEL_FORMAT_RGB) ||
            image->type != MMDEPLOY_DATA_TYPE_UINT8)
            throw std::runtime_error("expected packed x4 RGB8 or BGR8 output");
        // The SDK owns the pixels until release_result. Return independent storage.
        BgrImage result{w, h, std::vector<std::uint8_t>(image->data, image->data + count)};
        // MMDeploy 1.3.1 TensorToImg returns RGB for three-channel output.
        if (image->format == MMDEPLOY_PIXEL_FORMAT_RGB) {
            for (std::size_t i = 0; i < count; i += 3)
                std::swap(result.pixels[i], result.pixels[i + 2]);
        }
        return result;
    }
};

}  // namespace srdeploy
