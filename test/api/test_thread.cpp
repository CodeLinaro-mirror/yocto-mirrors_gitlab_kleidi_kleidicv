// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>

#include "framework/array.h"
#include "framework/generator.h"
#include "kleidicv/ctypes.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv_thread/kleidicv_thread.h"
#include "multithreading_fake.h"
#include "thread_validation.h"

// Tuple of width, height, thread count.
typedef std::tuple<unsigned, unsigned, unsigned> P;

class Thread : public testing::TestWithParam<P> {
 public:
  template <typename SrcT, typename DstT, typename SingleThreadedFunc,
            typename MultithreadedFunc, typename... Args>
  void check_unary_op(SingleThreadedFunc single_threaded_func,
                      MultithreadedFunc multithreaded_func, DstT tolerance,
                      size_t src_channels, size_t dst_channels, Args... args) {
    unsigned width = 0, height = 0, thread_count = 0;
    std::tie(width, height, thread_count) = GetParam();
    test::Array2D<SrcT> src(size_t{width} * src_channels, height);
    test::Array2D<DstT> dst_single(size_t{width} * dst_channels, height),
        dst_multi(size_t{width} * dst_channels, height);

    test::PseudoRandomNumberGenerator<SrcT> generator;
    src.fill(generator);

    kleidicv_error_t single_result =
        single_threaded_func(src.data(), src.stride(), dst_single.data(),
                             dst_single.stride(), width, height, args...);

    kleidicv_error_t multi_result = multithreaded_func(
        src.data(), src.stride(), dst_multi.data(), dst_multi.stride(), width,
        height, args..., get_multithreading_fake(thread_count));

    EXPECT_EQ(single_result, multi_result);
    if (KLEIDICV_OK == single_result) {
      EXPECT_EQ_ARRAY2D_WITH_TOLERANCE(tolerance, dst_multi, dst_single);
    }
  }

  template <typename SrcT, typename DstT, typename SingleThreadedFunc,
            typename MultithreadedFunc, typename... Args>
  void check_binary_op(SingleThreadedFunc single_threaded_func,
                       MultithreadedFunc multithreaded_func,
                       size_t src_channels, size_t dst_channels, Args... args) {
    unsigned width = 0, height = 0, thread_count = 0;
    std::tie(width, height, thread_count) = GetParam();
    test::Array2D<SrcT> src_a(size_t{width} * src_channels, height),
        src_b(size_t{width} * src_channels, height);
    test::Array2D<DstT> dst_single(size_t{width} * dst_channels, height),
        dst_multi(size_t{width} * dst_channels, height);

    test::PseudoRandomNumberGenerator<SrcT> generator;
    src_a.fill(generator);
    src_b.fill(generator);

    kleidicv_error_t single_result = single_threaded_func(
        src_a.data(), src_a.stride(), src_b.data(), src_b.stride(),
        dst_single.data(), dst_single.stride(), width, height, args...);

    kleidicv_error_t multi_result = multithreaded_func(
        src_a.data(), src_a.stride(), src_b.data(), src_b.stride(),
        dst_multi.data(), dst_multi.stride(), width, height, args...,
        get_multithreading_fake(thread_count));

    EXPECT_EQ(KLEIDICV_OK, single_result);
    EXPECT_EQ(KLEIDICV_OK, multi_result);
    EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
  }

  template <typename T, typename SingleThreadedFunc, typename MultithreadedFunc>
  void check_separable_filter_2d(SingleThreadedFunc single_threaded_func,
                                 MultithreadedFunc multithreaded_func) {
    unsigned width = 0, height = 0, thread_count = 0;
    std::tie(width, height, thread_count) = GetParam();
    (void)thread_count;
    size_t channels = 1;
    const size_t kernel_width = 5;
    const size_t kernel_height = kernel_width;

    test::Array2D<T> kernel_x{kernel_width, 1};
    kernel_x.set(0, 0, {1, 2, 3, 4, 5});
    test::Array2D<T> kernel_y{kernel_height, 1};
    kernel_y.set(0, 0, {5, 6, 7, 8, 9});

    kleidicv_border_type_t border_type = KLEIDICV_BORDER_TYPE_REPLICATE;
    check_unary_op<T, T>(
        single_threaded_func, multithreaded_func, 0, channels /*src_channels*/,
        channels /*dst_channels*/,
        /*remaining arguments passed to separable_filter_2d_... functions*/
        channels, kernel_x.data(), kernel_width, kernel_y.data(), kernel_height,
        border_type);
  }

  template <typename T, typename SingleThreadedFunc, typename MultithreadedFunc>
  void check_median_blur(SingleThreadedFunc single_threaded_func,
                         MultithreadedFunc multithreaded_func) {
    auto [width, height, thread_count] = GetParam();
    (void)thread_count;
    size_t channels = 1;
    kleidicv_border_type_t border_type = KLEIDICV_BORDER_TYPE_REPLICATE;
    const auto &filter_size = std::vector<size_t>{3, 5, 7, 9, 17};
    for (auto ksize : filter_size) {
      check_unary_op<T, T>(single_threaded_func, multithreaded_func, 0,
                           channels, channels, channels, ksize, ksize,
                           border_type);
    }
  }

  template <typename T, typename SingleThreadedFunc, typename MultithreadedFunc,
            typename... Args>
  void check_remap_s16(SingleThreadedFunc single_threaded_func,
                       MultithreadedFunc multithreaded_func, size_t channels,
                       Args... args) {
    unsigned test_width = 0, height = 0, thread_count = 0;
    std::tie(test_width, height, thread_count) = GetParam();
    const unsigned src_width = 300, src_height = 300;
    // width < 8 are not supported, that's not tested here
    size_t width = test_width + 8;
    test::Array2D<T> src(size_t{src_width} * channels, src_height);
    test::Array2D<int16_t> mapxy(width * 2, height);
    test::Array2D<T> dst_single(width * channels, height),
        dst_multi(width * channels, height);

    test::PseudoRandomNumberGenerator<T> src_generator;
    src.fill(src_generator);
    test::PseudoRandomNumberGeneratorIntRange<int16_t> coord_generator{
        static_cast<int16_t>(-static_cast<int64_t>(src_width) / 4),
        static_cast<int16_t>(src_width * 4 / 3)};
    mapxy.fill(coord_generator);

    kleidicv_error_t single_result = single_threaded_func(
        src.data(), src.stride(), src_width, src_height, dst_single.data(),
        dst_single.stride(), width, height, channels, mapxy.data(),
        mapxy.stride(), args...);

    kleidicv_error_t multi_result = multithreaded_func(
        src.data(), src.stride(), src_width, src_height, dst_multi.data(),
        dst_multi.stride(), width, height, channels, mapxy.data(),
        mapxy.stride(), args..., get_multithreading_fake(thread_count));

    EXPECT_EQ(KLEIDICV_OK, single_result);
    EXPECT_EQ(KLEIDICV_OK, multi_result);
    EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
  }

  template <typename T, typename SingleThreadedFunc, typename MultithreadedFunc,
            typename... Args>
  void check_remap_s16point5(SingleThreadedFunc single_threaded_func,
                             MultithreadedFunc multithreaded_func,
                             size_t channels, Args... args) {
    unsigned test_width = 0, height = 0, thread_count = 0;
    std::tie(test_width, height, thread_count) = GetParam();
    const unsigned src_width = 300, src_height = 300;
    // width < 8 are not supported, that's not tested here
    size_t width = test_width + 8;
    test::Array2D<T> src(size_t{src_width} * channels, src_height);
    test::Array2D<int16_t> mapxy(width * 2, height);
    test::Array2D<uint16_t> mapfrac(width, height);
    test::Array2D<T> dst_single(width * channels, height),
        dst_multi(width * channels, height);

    test::PseudoRandomNumberGenerator<T> src_generator;
    src.fill(src_generator);
    test::PseudoRandomNumberGeneratorIntRange<int16_t> coord_generator{
        0, std::min(static_cast<int16_t>(src_height - 1),
                    static_cast<int16_t>(src_width - 1))};
    mapxy.fill(coord_generator);
    test::PseudoRandomNumberGeneratorIntRange<uint16_t> coordfrac_generator{
        0, (1 << 10) - 1};
    mapfrac.fill(coordfrac_generator);

    kleidicv_error_t single_result = single_threaded_func(
        src.data(), src.stride(), src_width, src_height, dst_single.data(),
        dst_single.stride(), width, height, channels, mapxy.data(),
        mapxy.stride(), mapfrac.data(), mapfrac.stride(), args...);

    kleidicv_error_t multi_result = multithreaded_func(
        src.data(), src.stride(), src_width, src_height, dst_multi.data(),
        dst_multi.stride(), width, height, channels, mapxy.data(),
        mapxy.stride(), mapfrac.data(), mapfrac.stride(), args...,
        get_multithreading_fake(thread_count));

    EXPECT_EQ(KLEIDICV_OK, single_result);
    EXPECT_EQ(KLEIDICV_OK, multi_result);
    EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
  }

  template <typename T, typename SingleThreadedFunc, typename MultithreadedFunc,
            typename... Args>
  void check_remap_f32(SingleThreadedFunc single_threaded_func,
                       MultithreadedFunc multithreaded_func, size_t channels,
                       Args... args) {
    unsigned test_width = 0, height = 0, thread_count = 0;
    std::tie(test_width, height, thread_count) = GetParam();
    const unsigned src_width = 300, src_height = 300;
    // width < 4 are not supported, that's not tested here
    size_t width = test_width + 4;
    test::Array2D<T> src(size_t{src_width} * channels, src_height);
    test::Array2D<float> mapx(width * 2, height);
    test::Array2D<float> mapy(width, height);
    test::Array2D<T> dst_single(width * channels, height),
        dst_multi(width * channels, height);

    test::PseudoRandomNumberGenerator<T> src_generator;
    src.fill(src_generator);
    test::PseudoRandomNumberGeneratorFloatRange<float> xcoord_generator{
        0, std::min(static_cast<float>(src_height - 1),
                    static_cast<float>(src_width - 1))};
    mapx.fill(xcoord_generator);
    test::PseudoRandomNumberGeneratorFloatRange<float> ycoord_generator{
        0, std::min(static_cast<float>(src_height - 1),
                    static_cast<float>(src_width - 1))};
    mapy.fill(ycoord_generator);

    kleidicv_error_t single_result = single_threaded_func(
        src.data(), src.stride(), src_width, src_height, dst_single.data(),
        dst_single.stride(), width, height, channels, mapx.data(),
        mapx.stride(), mapy.data(), mapy.stride(), args...);

    kleidicv_error_t multi_result = multithreaded_func(
        src.data(), src.stride(), src_width, src_height, dst_multi.data(),
        dst_multi.stride(), width, height, channels, mapx.data(), mapx.stride(),
        mapy.data(), mapy.stride(), args...,
        get_multithreading_fake(thread_count));

    EXPECT_EQ(KLEIDICV_OK, single_result);
    EXPECT_EQ(KLEIDICV_OK, multi_result);
    EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
  }

  template <typename T, typename SingleThreadedFunc, typename MultithreadedFunc,
            typename... Args>
  void check_warp_perspective(SingleThreadedFunc single_threaded_func,
                              MultithreadedFunc multithreaded_func,
                              size_t channels,
                              kleidicv_interpolation_type_t interpolation,
                              Args... args) {
    unsigned test_width = 0, height = 0, thread_count = 0;
    std::tie(test_width, height, thread_count) = GetParam();
    const unsigned src_width = 300, src_height = 300;
    // width < 8 are not supported, that's not tested here
    size_t width = test_width + 8;
    test::Array2D<T> src(size_t{src_width} * channels, src_height);
    test::Array2D<T> dst_single(width * channels, height),
        dst_multi(width * channels, height);
    // clang-format off
    const float transform[] = {
      0.8, 0.1, 2,
      0.1, 0.8, -2,
      0.001, 0.001, 1.0
    };
    // clang-format on
    kleidicv_error_t single_result = single_threaded_func(
        src.data(), src.stride(), src_width, src_height, dst_single.data(),
        dst_single.stride(), width, height, transform, channels, interpolation,
        args...);

    kleidicv_error_t multi_result = multithreaded_func(
        src.data(), src.stride(), src_width, src_height, dst_multi.data(),
        dst_multi.stride(), width, height, transform, channels, interpolation,
        args..., get_multithreading_fake(thread_count));

    EXPECT_EQ(KLEIDICV_OK, single_result);
    EXPECT_EQ(KLEIDICV_OK, multi_result);
    EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
  }

  void check_gaussian_blur_u8(size_t kernel_size) {
    size_t channels = 1;
    size_t kernel_width = kernel_size;
    size_t kernel_height = kernel_size;
    float sigma_x = 0.0F, sigma_y = 0.0F;
    kleidicv_border_type_t border_type = KLEIDICV_BORDER_TYPE_REPLICATE;
    check_unary_op<uint8_t, uint8_t>(
        kleidicv_gaussian_blur_u8, kleidicv_thread_gaussian_blur_u8, 0,
        channels /*src_channels*/, channels /*dst_channels*/,
        /*remaining arguments passed to gaussian_blur_u8 functions*/ channels,
        kernel_width, kernel_height, sigma_x, sigma_y, border_type);
  }
};

#define TEST_UNARY_OP(suffix, SrcT, DstT, ...)                                 \
  TEST_P(Thread, suffix) {                                                     \
    check_unary_op<SrcT, DstT>(kleidicv_##suffix, kleidicv_thread_##suffix, 0, \
                               __VA_ARGS__);                                   \
  }

#define TEST_UNARY_OP_WITH_TOLERANCE(suffix, SrcT, DstT, tolerance, ...)    \
  TEST_P(Thread, suffix) {                                                  \
    check_unary_op<SrcT, DstT>(kleidicv_##suffix, kleidicv_thread_##suffix, \
                               tolerance, __VA_ARGS__);                     \
  }

#define TEST_BINARY_OP(suffix, T, ...)                                 \
  TEST_P(Thread, suffix) {                                             \
    check_binary_op<T, T>(kleidicv_##suffix, kleidicv_thread_##suffix, \
                          __VA_ARGS__);                                \
  }

TEST_UNARY_OP(gray_to_rgb_u8, uint8_t, uint8_t, 1, 3);
TEST_UNARY_OP(gray_to_rgba_u8, uint8_t, uint8_t, 1, 4);
TEST_UNARY_OP(rgb_to_bgr_u8, uint8_t, uint8_t, 3, 3);
TEST_UNARY_OP(rgb_to_rgb_u8, uint8_t, uint8_t, 3, 3);
TEST_UNARY_OP(rgba_to_bgra_u8, uint8_t, uint8_t, 4, 4);
TEST_UNARY_OP(rgba_to_rgba_u8, uint8_t, uint8_t, 4, 4);
TEST_UNARY_OP(rgb_to_bgra_u8, uint8_t, uint8_t, 3, 4);
TEST_UNARY_OP(rgb_to_rgba_u8, uint8_t, uint8_t, 3, 4);
TEST_UNARY_OP(rgba_to_bgr_u8, uint8_t, uint8_t, 4, 3);
TEST_UNARY_OP(rgba_to_rgb_u8, uint8_t, uint8_t, 4, 3);
TEST_UNARY_OP(threshold_binary_u8, uint8_t, uint8_t, 1, 1, 100, 200);
TEST_UNARY_OP(scale_u8, uint8_t, uint8_t, 1, 1, 0.5F, 3.5F);
TEST_UNARY_OP(scale_f32, float, float, 1, 1, 0.123F, 45.6789F);
TEST_UNARY_OP(scale_u8_f16, uint8_t, float16_t, 1, 1, 0.123F, 45.6789F);
TEST_UNARY_OP_WITH_TOLERANCE(exp_f32, float, float, 1e-6, 1, 1);
TEST_UNARY_OP(f32_to_s8, float, int8_t, 1, 1);
TEST_UNARY_OP(f32_to_u8, float, uint8_t, 1, 1);
TEST_UNARY_OP(s8_to_f32, int8_t, float, 1, 1);
TEST_UNARY_OP(u8_to_f32, uint8_t, float, 1, 1);
TEST_UNARY_OP(in_range_u8, uint8_t, uint8_t, 1, 1, 1, 2);
TEST_UNARY_OP(in_range_f32, float, uint8_t, 1, 1, 1, 2);

namespace {

using ThreadUnaryValidation = test::ThreadValidation;

TEST_F(ThreadUnaryValidation, NullSourcesReturnBeforeScheduling) {
  uint8_t dst_u8 = 0;
  int8_t dst_s8 = 0;
  float dst_f32 = 0.0F;
  float16_t dst_f16 = 0.0F;

#define EXPECT_NULL(call) expect_rejected(KLEIDICV_ERROR_NULL_POINTER, call)

  EXPECT_NULL(kleidicv_thread_gray_to_rgb_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                             scheduler()));
  EXPECT_NULL(kleidicv_thread_gray_to_rgba_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                              scheduler()));
  EXPECT_NULL(
      kleidicv_thread_rgb_to_bgr_u8(nullptr, 1, &dst_u8, 1, 1, 2, scheduler()));
  EXPECT_NULL(
      kleidicv_thread_rgb_to_rgb_u8(nullptr, 1, &dst_u8, 1, 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_rgba_to_bgra_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                              scheduler()));
  EXPECT_NULL(kleidicv_thread_rgba_to_rgba_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                              scheduler()));
  EXPECT_NULL(kleidicv_thread_rgb_to_bgra_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                             scheduler()));
  EXPECT_NULL(kleidicv_thread_rgb_to_rgba_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                             scheduler()));
  EXPECT_NULL(kleidicv_thread_rgba_to_bgr_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                             scheduler()));
  EXPECT_NULL(kleidicv_thread_rgba_to_rgb_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                             scheduler()));
  EXPECT_NULL(kleidicv_thread_exp_f32(nullptr, sizeof(float), &dst_f32,
                                      sizeof(float), 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_f32_to_s8(nullptr, sizeof(float), &dst_s8, 1, 1,
                                        2, scheduler()));
  EXPECT_NULL(kleidicv_thread_f32_to_u8(nullptr, sizeof(float), &dst_u8, 1, 1,
                                        2, scheduler()));
  EXPECT_NULL(kleidicv_thread_s8_to_f32(nullptr, 1, &dst_f32, sizeof(float), 1,
                                        2, scheduler()));
  EXPECT_NULL(kleidicv_thread_u8_to_f32(nullptr, 1, &dst_f32, sizeof(float), 1,
                                        2, scheduler()));
  EXPECT_NULL(kleidicv_thread_in_range_u8(nullptr, 1, &dst_u8, 1, 1, 2, 0, 1,
                                          scheduler()));
  EXPECT_NULL(kleidicv_thread_in_range_f32(nullptr, sizeof(float), &dst_u8, 1,
                                           1, 2, 0.0F, 1.0F, scheduler()));
  EXPECT_NULL(kleidicv_thread_threshold_binary_u8(nullptr, 1, &dst_u8, 1, 1, 2,
                                                  0, 1, scheduler()));
  EXPECT_NULL(kleidicv_thread_scale_u8(nullptr, 1, &dst_u8, 1, 1, 2, 1.0, 0.0,
                                       scheduler()));
  EXPECT_NULL(kleidicv_thread_scale_f32(nullptr, sizeof(float), &dst_f32,
                                        sizeof(float), 1, 2, 1.0, 0.0,
                                        scheduler()));
  EXPECT_NULL(kleidicv_thread_scale_u8_f16(
      nullptr, 1, &dst_f16, sizeof(float16_t), 1, 2, 1.0, 0.0, scheduler()));

#undef EXPECT_NULL
}

TEST_F(ThreadUnaryValidation, PointerAndAlignmentPrecedence) {
  uint8_t src_u8 = 0;
  float src_f32 = 0.0F;
  float dst_f32 = 0.0F;
  float16_t dst_f16 = 0.0F;

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_gray_to_rgb_u8(&src_u8, 1, nullptr, 1, 1, 2,
                                                 scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_ALIGNMENT,
      kleidicv_thread_exp_f32(&src_f32, 1, nullptr, 1, 1, 2, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_exp_f32(&src_f32, sizeof(float), nullptr, 1,
                                          1, 2, scheduler()));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  kleidicv_thread_exp_f32(&src_f32, sizeof(float), &dst_f32, 1,
                                          1, 2, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_ALIGNMENT,
      kleidicv_thread_f32_to_u8(&src_f32, 1, nullptr, 1, 1, 2, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_ALIGNMENT,
      kleidicv_thread_u8_to_f32(&src_u8, 1, &dst_f32, 1, 1, 2, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_scale_u8(&src_u8, 1, nullptr, 1, 1, 2, 1.0,
                                           0.0, scheduler()));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  kleidicv_thread_scale_u8_f16(&src_u8, 1, &dst_f16, 1, 1, 2,
                                               1.0, 0.0, scheduler()));

  expect_dispatched(2,
                    kleidicv_thread_exp_f32(&src_f32, sizeof(float), &dst_f32,
                                            sizeof(float), 1, 2, scheduler()));
}

TEST_F(ThreadUnaryValidation, FullImageSizeReturnsBeforeScheduling) {
  uint8_t src_u8 = 0;
  uint8_t dst_u8 = 0;
  int8_t src_s8 = 0;
  int8_t dst_s8 = 0;
  float src_f32 = 0.0F;
  float dst_f32 = 0.0F;
  float16_t dst_f16 = 0.0F;
  constexpr size_t kLargeWidth = static_cast<size_t>(KLEIDICV_MAX_IMAGE_PIXELS);

#define EXPECT_RANGE(call) expect_rejected(KLEIDICV_ERROR_RANGE, call)

  EXPECT_RANGE(kleidicv_thread_gray_to_rgb_u8(&src_u8, 1, &dst_u8, 1,
                                              kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_exp_f32(&src_f32, sizeof(float), &dst_f32,
                                       sizeof(float), kLargeWidth, 2,
                                       scheduler()));
  EXPECT_RANGE(kleidicv_thread_f32_to_s8(&src_f32, sizeof(float), &dst_s8, 1,
                                         kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_f32_to_u8(&src_f32, sizeof(float), &dst_u8, 1,
                                         kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_s8_to_f32(&src_s8, 1, &dst_f32, sizeof(float),
                                         kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_u8_to_f32(&src_u8, 1, &dst_f32, sizeof(float),
                                         kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_scale_u8_f16(&src_u8, 1, &dst_f16,
                                            sizeof(float16_t), kLargeWidth, 2,
                                            1.0, 0.0, scheduler()));

#undef EXPECT_RANGE
}

}  // namespace

TEST_BINARY_OP(saturating_add_s8, int8_t, 1, 1);
TEST_BINARY_OP(saturating_add_u8, uint8_t, 1, 1);
TEST_BINARY_OP(saturating_add_s16, int16_t, 1, 1);
TEST_BINARY_OP(saturating_add_u16, uint16_t, 1, 1);
TEST_BINARY_OP(saturating_add_s32, int32_t, 1, 1);
TEST_BINARY_OP(saturating_add_u32, uint32_t, 1, 1);
TEST_BINARY_OP(saturating_add_s64, int64_t, 1, 1);
TEST_BINARY_OP(saturating_add_u64, uint64_t, 1, 1);
TEST_BINARY_OP(saturating_sub_s8, int8_t, 1, 1);
TEST_BINARY_OP(saturating_sub_u8, uint8_t, 1, 1);
TEST_BINARY_OP(saturating_sub_s16, int16_t, 1, 1);
TEST_BINARY_OP(saturating_sub_u16, uint16_t, 1, 1);
TEST_BINARY_OP(saturating_sub_s32, int32_t, 1, 1);
TEST_BINARY_OP(saturating_sub_u32, uint32_t, 1, 1);
TEST_BINARY_OP(saturating_sub_s64, int64_t, 1, 1);
TEST_BINARY_OP(saturating_sub_u64, uint64_t, 1, 1);
TEST_BINARY_OP(saturating_absdiff_u8, uint8_t, 1, 1);
TEST_BINARY_OP(saturating_absdiff_s8, int8_t, 1, 1);
TEST_BINARY_OP(saturating_absdiff_u16, uint16_t, 1, 1);
TEST_BINARY_OP(saturating_absdiff_s16, int16_t, 1, 1);
TEST_BINARY_OP(saturating_absdiff_s32, int32_t, 1, 1);
TEST_BINARY_OP(saturating_multiply_u8, uint8_t, 1, 1, 1.23);
TEST_BINARY_OP(saturating_multiply_s8, int8_t, 1, 1, -2.34);
TEST_BINARY_OP(saturating_multiply_u16, uint16_t, 1, 1, 0.321);
TEST_BINARY_OP(saturating_multiply_s16, int16_t, 1, 1, -0.543);
TEST_BINARY_OP(saturating_multiply_s32, int32_t, 1, 1, -0.0123);
TEST_BINARY_OP(bitwise_and, uint8_t, 1, 1);
TEST_BINARY_OP(compare_equal_u8, uint8_t, 1, 1);
TEST_BINARY_OP(compare_greater_u8, uint8_t, 1, 1);
TEST_BINARY_OP(saturating_add_abs_with_threshold_s16, int16_t, 1, 1, 123);

namespace {

using ThreadBinaryValidation = test::ThreadValidation;

TEST_F(ThreadBinaryValidation, NullSourcesReturnBeforeScheduling) {
  int8_t s8 = 0;
  uint8_t u8 = 0;
  int16_t s16 = 0;
  uint16_t u16 = 0;
  int32_t s32 = 0;
  uint32_t u32 = 0;
  int64_t s64 = 0;
  uint64_t u64 = 0;

#define EXPECT_NULL(call) expect_rejected(KLEIDICV_ERROR_NULL_POINTER, call)

  EXPECT_NULL(kleidicv_thread_saturating_add_s8(nullptr, sizeof(s8), &s8,
                                                sizeof(s8), &s8, sizeof(s8), 1,
                                                2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_u8(nullptr, sizeof(u8), &u8,
                                                sizeof(u8), &u8, sizeof(u8), 1,
                                                2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_s16(nullptr, sizeof(s16), &s16,
                                                 sizeof(s16), &s16, sizeof(s16),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_u16(nullptr, sizeof(u16), &u16,
                                                 sizeof(u16), &u16, sizeof(u16),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_s32(nullptr, sizeof(s32), &s32,
                                                 sizeof(s32), &s32, sizeof(s32),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_u32(nullptr, sizeof(u32), &u32,
                                                 sizeof(u32), &u32, sizeof(u32),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_s64(nullptr, sizeof(s64), &s64,
                                                 sizeof(s64), &s64, sizeof(s64),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_u64(nullptr, sizeof(u64), &u64,
                                                 sizeof(u64), &u64, sizeof(u64),
                                                 1, 2, scheduler()));

  EXPECT_NULL(kleidicv_thread_saturating_sub_s8(nullptr, sizeof(s8), &s8,
                                                sizeof(s8), &s8, sizeof(s8), 1,
                                                2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_sub_u8(nullptr, sizeof(u8), &u8,
                                                sizeof(u8), &u8, sizeof(u8), 1,
                                                2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_sub_s16(nullptr, sizeof(s16), &s16,
                                                 sizeof(s16), &s16, sizeof(s16),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_sub_u16(nullptr, sizeof(u16), &u16,
                                                 sizeof(u16), &u16, sizeof(u16),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_sub_s32(nullptr, sizeof(s32), &s32,
                                                 sizeof(s32), &s32, sizeof(s32),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_sub_u32(nullptr, sizeof(u32), &u32,
                                                 sizeof(u32), &u32, sizeof(u32),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_sub_s64(nullptr, sizeof(s64), &s64,
                                                 sizeof(s64), &s64, sizeof(s64),
                                                 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_sub_u64(nullptr, sizeof(u64), &u64,
                                                 sizeof(u64), &u64, sizeof(u64),
                                                 1, 2, scheduler()));

  EXPECT_NULL(kleidicv_thread_saturating_absdiff_u8(nullptr, sizeof(u8), &u8,
                                                    sizeof(u8), &u8, sizeof(u8),
                                                    1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_absdiff_s8(nullptr, sizeof(s8), &s8,
                                                    sizeof(s8), &s8, sizeof(s8),
                                                    1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_absdiff_u16(
      nullptr, sizeof(u16), &u16, sizeof(u16), &u16, sizeof(u16), 1, 2,
      scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_absdiff_s16(
      nullptr, sizeof(s16), &s16, sizeof(s16), &s16, sizeof(s16), 1, 2,
      scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_absdiff_s32(
      nullptr, sizeof(s32), &s32, sizeof(s32), &s32, sizeof(s32), 1, 2,
      scheduler()));

  EXPECT_NULL(kleidicv_thread_saturating_multiply_u8(
      nullptr, sizeof(u8), &u8, sizeof(u8), &u8, sizeof(u8), 1, 2, 1.0,
      scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_multiply_s8(
      nullptr, sizeof(s8), &s8, sizeof(s8), &s8, sizeof(s8), 1, 2, 1.0,
      scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_multiply_u16(
      nullptr, sizeof(u16), &u16, sizeof(u16), &u16, sizeof(u16), 1, 2, 1.0,
      scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_multiply_s16(
      nullptr, sizeof(s16), &s16, sizeof(s16), &s16, sizeof(s16), 1, 2, 1.0,
      scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_multiply_s32(
      nullptr, sizeof(s32), &s32, sizeof(s32), &s32, sizeof(s32), 1, 2, 1.0,
      scheduler()));

  EXPECT_NULL(kleidicv_thread_bitwise_and(nullptr, sizeof(u8), &u8, sizeof(u8),
                                          &u8, sizeof(u8), 1, 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_compare_equal_u8(nullptr, sizeof(u8), &u8,
                                               sizeof(u8), &u8, sizeof(u8), 1,
                                               2, scheduler()));
  EXPECT_NULL(kleidicv_thread_compare_greater_u8(nullptr, sizeof(u8), &u8,
                                                 sizeof(u8), &u8, sizeof(u8), 1,
                                                 2, scheduler()));
  EXPECT_NULL(kleidicv_thread_saturating_add_abs_with_threshold_s16(
      nullptr, sizeof(s16), &s16, sizeof(s16), &s16, sizeof(s16), 1, 2, 0,
      scheduler()));

#undef EXPECT_NULL
}

TEST_F(ThreadBinaryValidation, PointerAndAlignmentPrecedence) {
  int16_t src_a = 0;
  int16_t src_b = 0;
  int16_t dst = 0;

  expect_rejected(
      KLEIDICV_ERROR_ALIGNMENT,
      kleidicv_thread_saturating_add_s16(&src_a, 1, nullptr, sizeof(src_b),
                                         &dst, sizeof(dst), 1, 2, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_saturating_add_s16(
                      &src_a, sizeof(src_a), nullptr, sizeof(src_b), &dst,
                      sizeof(dst), 1, 2, scheduler()));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  kleidicv_thread_saturating_add_s16(
                      &src_a, sizeof(src_a), &src_b, 1, nullptr, sizeof(dst), 1,
                      2, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_saturating_add_s16(
                      &src_a, sizeof(src_a), &src_b, sizeof(src_b), nullptr,
                      sizeof(dst), 1, 2, scheduler()));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  kleidicv_thread_saturating_add_s16(
                      &src_a, sizeof(src_a), &src_b, sizeof(src_b), &dst, 1, 1,
                      2, scheduler()));

  expect_dispatched(2, kleidicv_thread_saturating_add_s16(
                           &src_a, sizeof(src_a), &src_b, sizeof(src_b), &dst,
                           sizeof(dst), 1, 2, scheduler()));
  expect_dispatched(2, kleidicv_thread_saturating_multiply_s16(
                           &src_a, sizeof(src_a), &src_b, sizeof(src_b), &dst,
                           sizeof(dst), 1, 2, 1.0, scheduler()));
  expect_dispatched(2, kleidicv_thread_saturating_add_abs_with_threshold_s16(
                           &src_a, sizeof(src_a), &src_b, sizeof(src_b), &dst,
                           sizeof(dst), 1, 2, 0, scheduler()));
}

TEST_F(ThreadBinaryValidation, FullImageSizeReturnsBeforeScheduling) {
  int8_t s8 = 0;
  uint8_t u8 = 0;
  int16_t s16 = 0;
  uint16_t u16 = 0;
  int32_t s32 = 0;
  uint64_t u64 = 0;
  constexpr size_t kLargeWidth = static_cast<size_t>(KLEIDICV_MAX_IMAGE_PIXELS);

#define EXPECT_RANGE(call) expect_rejected(KLEIDICV_ERROR_RANGE, call)

  EXPECT_RANGE(kleidicv_thread_saturating_add_s8(&s8, sizeof(s8), &s8,
                                                 sizeof(s8), &s8, sizeof(s8),
                                                 kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_saturating_sub_u64(
      &u64, sizeof(u64), &u64, sizeof(u64), &u64, sizeof(u64), kLargeWidth, 2,
      scheduler()));
  EXPECT_RANGE(kleidicv_thread_saturating_absdiff_u16(
      &u16, sizeof(u16), &u16, sizeof(u16), &u16, sizeof(u16), kLargeWidth, 2,
      scheduler()));
  EXPECT_RANGE(kleidicv_thread_saturating_multiply_s32(
      &s32, sizeof(s32), &s32, sizeof(s32), &s32, sizeof(s32), kLargeWidth, 2,
      1.0, scheduler()));
  EXPECT_RANGE(kleidicv_thread_bitwise_and(&u8, sizeof(u8), &u8, sizeof(u8),
                                           &u8, sizeof(u8), kLargeWidth, 2,
                                           scheduler()));
  EXPECT_RANGE(kleidicv_thread_compare_equal_u8(&u8, sizeof(u8), &u8,
                                                sizeof(u8), &u8, sizeof(u8),
                                                kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_compare_greater_u8(&u8, sizeof(u8), &u8,
                                                  sizeof(u8), &u8, sizeof(u8),
                                                  kLargeWidth, 2, scheduler()));
  EXPECT_RANGE(kleidicv_thread_saturating_add_abs_with_threshold_s16(
      &s16, sizeof(s16), &s16, sizeof(s16), &s16, sizeof(s16), kLargeWidth, 2,
      0, scheduler()));

#undef EXPECT_RANGE
}

TEST_F(ThreadBinaryValidation, EmptyImageRetainsPointerPrecedence) {
  uint8_t src_a = 0;
  uint8_t src_b = 0;
  uint8_t dst = 0;

  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_bitwise_and(&src_a, sizeof(src_a), &src_b, sizeof(src_b),
                                  &dst, sizeof(dst), 1, 0, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_NULL_POINTER,
      kleidicv_thread_bitwise_and(nullptr, sizeof(src_a), &src_b, sizeof(src_b),
                                  &dst, sizeof(dst), 1, 0, scheduler()));
}

}  // namespace

namespace {

using ThreadFilterValidation = test::ThreadValidation;

constexpr size_t kLargeWidth = static_cast<size_t>(KLEIDICV_MAX_IMAGE_PIXELS);

TEST_F(ThreadFilterValidation, GaussianBlur) {
  uint8_t src = 0;
  uint8_t dst = 0;

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_gaussian_blur_u8(
                      nullptr, 1, &dst, 1, 1, 1, 1, 3, 3, 0.0F, 0.0F,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_gaussian_blur_u8(
                      nullptr, 1, &dst, 1, 3, 3, 1, 3, 3, 0.0F, 0.0F,
                      KLEIDICV_BORDER_TYPE_TRANSPARENT, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_gaussian_blur_u8(
                      nullptr, 1, &dst, 1, 3, 3, 1, 3, 3, 0.0F, 0.0F,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_gaussian_blur_u8(
                      nullptr, 1, &dst, 1, kLargeWidth, 3, 1, 3, 3, 0.0F, 0.0F,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_gaussian_blur_u8(
                      &src, 1, &dst, 1, kLargeWidth, 3, 1, 3, 3, 0.0F, 0.0F,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
}

}  // namespace

TEST_P(Thread, gaussian_blur_fixed_u8) {
  unsigned width = 0, height = 0, thread_count = 0;
  std::tie(width, height, thread_count) = GetParam();
  (void)thread_count;
  check_gaussian_blur_u8(5);
  check_gaussian_blur_u8(9);
  check_gaussian_blur_u8(15);
  check_gaussian_blur_u8(21);
}

TEST_P(Thread, gaussian_blur_arbitrary_u8) {
  unsigned width = 0, height = 0, thread_count = 0;
  std::tie(width, height, thread_count) = GetParam();
  (void)thread_count;
  check_gaussian_blur_u8(11);
}

template <typename T, typename MultithreadedFunc>
void check_median_blur_not_implemented(MultithreadedFunc multithreaded_func) {
  constexpr size_t channels = 1;
  constexpr size_t kernel_width = 1;
  constexpr size_t kernel_height = kernel_width;
  test::Array2D<T> src(1, 1);
  test::Array2D<T> dst(1, 1);
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            multithreaded_func(src.data(), src.stride(), dst.data(),
                               dst.stride(), 1, 1, channels, kernel_width,
                               kernel_height, KLEIDICV_BORDER_TYPE_REPLICATE,
                               get_multithreading_fake(2)));

  constexpr size_t max_width = 25, max_height = 25;
  test::Array2D<T> src1(max_width, max_height);
  test::Array2D<T> dst1(max_width, max_height);
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            multithreaded_func(
                src1.data(), src1.stride(), dst1.data(), dst1.stride(),
                max_width, max_height, channels, kernel_width, kernel_height,
                KLEIDICV_BORDER_TYPE_TRANSPARENT, get_multithreading_fake(2)));

  EXPECT_EQ(
      KLEIDICV_ERROR_NOT_IMPLEMENTED,
      multithreaded_func(src1.data(), src1.stride(), src1.data(), src1.stride(),
                         25, 25, 1, 5, 5, KLEIDICV_BORDER_TYPE_REPLICATE,
                         get_multithreading_fake(2)));

  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            multithreaded_func(
                src1.data(), src1.stride(), dst1.data(), dst1.stride(), 25, 25,
                KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1, 5, 5,
                KLEIDICV_BORDER_TYPE_REPLICATE, get_multithreading_fake(2)));

  EXPECT_EQ(
      KLEIDICV_ERROR_NOT_IMPLEMENTED,
      multithreaded_func(src1.data(), src1.stride(), dst1.data(), dst1.stride(),
                         25, 25, 1, 5, 3, KLEIDICV_BORDER_TYPE_REPLICATE,
                         get_multithreading_fake(2)));

  // Only odd kernel sizes are supported for median filtering
  EXPECT_EQ(
      KLEIDICV_ERROR_NOT_IMPLEMENTED,
      multithreaded_func(src1.data(), src1.stride(), dst1.data(), dst1.stride(),
                         25, 25, 1, 4, 4, KLEIDICV_BORDER_TYPE_REPLICATE,
                         get_multithreading_fake(2)));

  EXPECT_EQ(
      KLEIDICV_ERROR_NOT_IMPLEMENTED,
      multithreaded_func(src1.data(), src1.stride(), dst1.data(), dst1.stride(),
                         25, 25, 1, 4, 4, KLEIDICV_BORDER_TYPE_REPLICATE,
                         get_multithreading_fake(2)));

  EXPECT_EQ(
      KLEIDICV_ERROR_NOT_IMPLEMENTED,
      multithreaded_func(src1.data(), src1.stride(), dst1.data(), dst1.stride(),
                         25, 25, 1, 9, 9, KLEIDICV_BORDER_TYPE_TRANSPARENT,
                         get_multithreading_fake(2)));
}

TEST(ThreadMedianBlur, NotImplemented) {
  check_median_blur_not_implemented<uint8_t>(kleidicv_thread_median_blur_u8);
  check_median_blur_not_implemented<uint16_t>(kleidicv_thread_median_blur_u16);
  check_median_blur_not_implemented<int16_t>(kleidicv_thread_median_blur_s16);
  check_median_blur_not_implemented<float>(kleidicv_thread_median_blur_f32);
}

TEST_P(Thread, median_blur_u8) {
  check_median_blur<uint8_t>(kleidicv_median_blur_u8,
                             kleidicv_thread_median_blur_u8);
}

TEST_P(Thread, median_blur_s16) {
  check_median_blur<int16_t>(kleidicv_median_blur_s16,
                             kleidicv_thread_median_blur_s16);
}

TEST_P(Thread, median_blur_u16) {
  check_median_blur<uint16_t>(kleidicv_median_blur_u16,
                              kleidicv_thread_median_blur_u16);
}

TEST_P(Thread, median_blur_f32) {
  check_median_blur<float>(kleidicv_median_blur_f32,
                           kleidicv_thread_median_blur_f32);
}

TEST(ThreadGaussianBlur, NotImplemented) {
  unsigned max_width = 10, max_height = 10;
  size_t channels = 1;
  size_t kernel_width = 5;
  size_t kernel_height = kernel_width;
  float sigma_x = 0.0F, sigma_y = 0.0F;
  uint8_t src[1] = {}, dst[1] = {};
  // Image too small
  EXPECT_EQ(
      KLEIDICV_ERROR_NOT_IMPLEMENTED,
      kleidicv_thread_gaussian_blur_u8(
          src, 1, dst, 1, 1, 1, channels, kernel_width, kernel_height, sigma_x,
          sigma_y, KLEIDICV_BORDER_TYPE_REPLICATE, get_multithreading_fake(2)));
  // Border not supported
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            kleidicv_thread_gaussian_blur_u8(
                src, 1, dst, 1, max_width, max_height, channels, kernel_width,
                kernel_height, sigma_x, sigma_y,
                KLEIDICV_BORDER_TYPE_TRANSPARENT, get_multithreading_fake(2)));
}

namespace {

TEST_F(ThreadFilterValidation, BlurAndDownsample) {
  uint8_t src = 0;
  uint8_t dst = 0;

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_blur_and_downsample_u8(
                      nullptr, 1, 3, 4, &dst, 1, 1,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_blur_and_downsample_u8(
                      nullptr, 1, 4, 4, &dst, 1, 1,
                      KLEIDICV_BORDER_TYPE_TRANSPARENT, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_blur_and_downsample_u8(
                      &src, 1, 4, 4, nullptr, 1, 1,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_blur_and_downsample_u8(
                      nullptr, 1, kLargeWidth, 4, &dst, 1, 1,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_blur_and_downsample_u8(
                      &src, 1, kLargeWidth, 4, &dst, 1, 1,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
}

}  // namespace

TEST(ThreadGaussianBlur, CustomSigmaMatchesSingle) {
  constexpr size_t kWidth = 12;
  constexpr size_t kHeight = 34;
  constexpr size_t kChannels = 1;
  constexpr size_t kKernelSize = 7;
  constexpr size_t kPadding = 7;
  constexpr float kSigma = 2.2F;

  test::Array2D<uint8_t> src{kWidth * kChannels, kHeight, kPadding, kChannels};
  test::PseudoRandomNumberGenerator<uint8_t> generator;
  src.fill(generator);

  for (kleidicv_border_type_t border_type : {
           KLEIDICV_BORDER_TYPE_REPLICATE,
           KLEIDICV_BORDER_TYPE_REFLECT,
           KLEIDICV_BORDER_TYPE_WRAP,
           KLEIDICV_BORDER_TYPE_REVERSE,
       }) {
    test::Array2D<uint8_t> dst_single{kWidth * kChannels, kHeight, kPadding,
                                      kChannels};
    test::Array2D<uint8_t> dst_multi{kWidth * kChannels, kHeight, kPadding,
                                     kChannels};

    EXPECT_EQ(KLEIDICV_OK,
              kleidicv_gaussian_blur_u8(
                  src.data(), src.stride(), dst_single.data(),
                  dst_single.stride(), kWidth, kHeight, kChannels, kKernelSize,
                  kKernelSize, kSigma, kSigma, border_type));
    EXPECT_EQ(KLEIDICV_OK, kleidicv_thread_gaussian_blur_u8(
                               src.data(), src.stride(), dst_multi.data(),
                               dst_multi.stride(), kWidth, kHeight, kChannels,
                               kKernelSize, kKernelSize, kSigma, kSigma,
                               border_type, get_multithreading_fake(5)));
    EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
  }
}

TEST_P(Thread, blur_and_downsample_u8) {
  unsigned src_width = 0, src_height = 0, thread_count = 0;
  std::tie(src_width, src_height, thread_count) = GetParam();
  kleidicv_border_type_t border_type = KLEIDICV_BORDER_TYPE_REPLICATE;

  test::PseudoRandomNumberGenerator<uint8_t> generator;

  for (size_t channels : {1U, 2U, 3U, 4U}) {
    test::Array2D<uint8_t> src(size_t{src_width} * channels, src_height);
    test::Array2D<uint8_t> dst_single(size_t{(src_width + 1) / 2} * channels,
                                      (src_height + 1) / 2),
        dst_multi(size_t{(src_width + 1) / 2} * channels, (src_height + 1) / 2);

    src.fill(generator);

    kleidicv_error_t single_result = kleidicv_blur_and_downsample_u8(
        src.data(), src.stride(), src_width, src_height, dst_single.data(),
        dst_single.stride(), channels, border_type);

    kleidicv_error_t multi_result = kleidicv_thread_blur_and_downsample_u8(
        src.data(), src.stride(), src_width, src_height, dst_multi.data(),
        dst_multi.stride(), channels, border_type,
        get_multithreading_fake(thread_count));

    EXPECT_EQ(single_result, multi_result);
    if (KLEIDICV_OK == single_result) {
      EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
    }
  }
}

TEST(ThreadBlurAndDownsample, NotImplemented) {
  unsigned max_width = 10, max_height = 10;
  size_t channels = 1;

  uint8_t src[1] = {}, dst[1] = {};
  // Image too small
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            kleidicv_thread_blur_and_downsample_u8(
                src, 1, 1, 1, dst, 1, channels, KLEIDICV_BORDER_TYPE_REPLICATE,
                get_multithreading_fake(2)));
  // Border not supported
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            kleidicv_thread_blur_and_downsample_u8(
                src, 1, max_width, max_height, dst, 1, channels,
                KLEIDICV_BORDER_TYPE_TRANSPARENT, get_multithreading_fake(2)));
}

namespace {

TEST_F(ThreadFilterValidation, Scharr) {
  uint8_t src = 0;
  int16_t dst = 0;

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_scharr_interleaved_s16_u8(
                      nullptr, 1, 2, 3, 1, &dst, sizeof(dst), scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_scharr_interleaved_s16_u8(
                      nullptr, 1, 3, 3, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1,
                      &dst, sizeof(dst), scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_NULL_POINTER,
      kleidicv_thread_scharr_interleaved_s16_u8(
          nullptr, 1, kLargeWidth, 3, 1, &dst, sizeof(dst), scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_scharr_interleaved_s16_u8(
                      &src, 1, 3, 3, 1, nullptr, sizeof(dst), scheduler()));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  kleidicv_thread_scharr_interleaved_s16_u8(
                      &src, 1, 3, 3, 1, &dst, 1, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_scharr_interleaved_s16_u8(
          &src, 1, kLargeWidth, 3, 1, &dst, sizeof(dst), scheduler()));
}

}  // namespace

TEST_P(Thread, scharr_interleaved_s16_u8) {
  unsigned src_width = 0, src_height = 0, thread_count = 0;
  std::tie(src_width, src_height, thread_count) = GetParam();

  for (size_t src_channels : {size_t{1}, size_t{2}, size_t{3}, size_t{4}}) {
    test::Array2D<uint8_t> src(size_t{src_width} * src_channels, src_height);
    test::Array2D<int16_t> dst_single(size_t{src_width} * src_channels * 2,
                                      src_height);
    test::Array2D<int16_t> dst_multi(size_t{src_width} * src_channels * 2,
                                     src_height);

    test::PseudoRandomNumberGenerator<uint8_t> generator;
    src.fill(generator);

    kleidicv_error_t single_result = kleidicv_scharr_interleaved_s16_u8(
        src.data(), src.stride(), src_width, src_height, src_channels,
        dst_single.data(), dst_single.stride());

    kleidicv_error_t multi_result = kleidicv_thread_scharr_interleaved_s16_u8(
        src.data(), src.stride(), src_width, src_height, src_channels,
        dst_multi.data(), dst_multi.stride(),
        get_multithreading_fake(thread_count));

    EXPECT_EQ(single_result, multi_result);
    if (KLEIDICV_OK == single_result) {
      EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
    }
  }
}

TEST(ThreadScharrInterleaved, ExcessiveChannels) {
  uint8_t src[1] = {};
  int16_t dst[1] = {};
  // Unsupported channel count
  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            kleidicv_thread_scharr_interleaved_s16_u8(
                src, 1, 3, 3, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1, dst,
                sizeof(dst), get_multithreading_fake(2)));
}

namespace {

TEST_F(ThreadFilterValidation, SeparableFilterU8) {
  uint8_t src = 0;
  uint8_t dst = 0;
  uint8_t kernel[5] = {};

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_separable_filter_2d_u8(
                      nullptr, 1, &dst, 1, 5, 5, 1, kernel, 3, kernel, 5,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_separable_filter_2d_u8(
                      nullptr, 1, &dst, 1, 5, 5, 1, kernel, 5, kernel, 5,
                      KLEIDICV_BORDER_TYPE_TRANSPARENT, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_separable_filter_2d_u8(
          &src, 1, &dst, 1, 5, 5, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1, nullptr,
          5, kernel, 5, KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_separable_filter_2d_u8(
                      nullptr, 1, &dst, 1, kLargeWidth, 5, 1, kernel, 5, kernel,
                      5, KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_separable_filter_2d_u8(
                      &src, 1, &dst, 1, kLargeWidth, 5, 1, nullptr, 5, kernel,
                      5, KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_separable_filter_2d_u8(
                      &src, 1, &dst, 1, kLargeWidth, 5, 1, kernel, 5, kernel, 5,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
}

TEST_F(ThreadFilterValidation, SeparableFilterU16) {
  uint16_t src = 0;
  uint16_t dst = 0;
  uint16_t kernel[5] = {};

  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  kleidicv_thread_separable_filter_2d_u16(
                      &src, sizeof(src), &dst, 1, 5, 5, 1, kernel, 5, kernel, 5,
                      KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_separable_filter_2d_u16(
          &src, sizeof(src), &dst, sizeof(dst), kLargeWidth, 5, 1, kernel, 5,
          kernel, 5, KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
}

}  // namespace

TEST_P(Thread, separable_filter_2d_u8) {
  check_separable_filter_2d<uint8_t>(kleidicv_separable_filter_2d_u8,
                                     kleidicv_thread_separable_filter_2d_u8);
}

TEST_P(Thread, separable_filter_2d_u16) {
  check_separable_filter_2d<uint16_t>(kleidicv_separable_filter_2d_u16,
                                      kleidicv_thread_separable_filter_2d_u16);
}

template <typename T, typename MultithreadedFunc>
void check_separable_filter_2d_not_implemented(
    MultithreadedFunc multithreaded_func) {
  unsigned max_width = 10, max_height = 10;
  size_t channels = 1;
  const size_t kernel_width = 5;
  const size_t kernel_height = kernel_width;

  test::Array2D<T> kernel_x{kernel_width, 1};
  kernel_x.set(0, 0, {1, 2, 3, 4, 5});
  test::Array2D<T> kernel_y{kernel_height, 1};
  kernel_y.set(0, 0, {5, 6, 7, 8, 9});

  T src[1] = {}, dst[1] = {};
  // Image too small
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            multithreaded_func(src, sizeof(T), dst, sizeof(T), 1, 1, channels,
                               kernel_x.data(), kernel_width, kernel_y.data(),
                               kernel_height, KLEIDICV_BORDER_TYPE_REPLICATE,
                               get_multithreading_fake(2)));
  // Border not supported
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            multithreaded_func(
                src, max_width, dst, max_width, max_width, max_height, channels,
                kernel_x.data(), kernel_width, kernel_y.data(), kernel_height,
                KLEIDICV_BORDER_TYPE_TRANSPARENT, get_multithreading_fake(2)));
}

TEST(ThreadSeparableFilter2D, NotImplemented) {
  check_separable_filter_2d_not_implemented<uint8_t>(
      kleidicv_thread_separable_filter_2d_u8);
  check_separable_filter_2d_not_implemented<uint16_t>(
      kleidicv_thread_separable_filter_2d_u16);
}

namespace {

using ThreadRemapValidation = test::ThreadValidation;

TEST_F(ThreadRemapValidation, ChecksPrecedeCapability) {
  uint8_t dst = 0;
  uint8_t border_value = 0;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_remap_s16_u8(nullptr, 1, 1, 1, &dst, 8, 7, 1,
                                               1, &mapxy, sizeof(mapxy),
                                               KLEIDICV_BORDER_TYPE_REPLICATE,
                                               &border_value, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_remap_s16point5_u8(
                      nullptr, 1, 1, 1, &dst, 8, 7, 1, 1, &mapxy, sizeof(mapxy),
                      &mapfrac, sizeof(mapfrac), KLEIDICV_BORDER_TYPE_REPLICATE,
                      &border_value, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_NULL_POINTER,
      kleidicv_thread_remap_f32_u8(
          nullptr, 1, 1, 1, &dst, 4, 3, 1, 1, &mapx, sizeof(mapx), &mapy,
          sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
          KLEIDICV_BORDER_TYPE_REPLICATE, &border_value, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_NULL_POINTER,
      kleidicv_thread_remap_f32_u8(
          nullptr, 1, size_t{1} << 24, 1, &dst, 4, 4, 1, 1, &mapx, sizeof(mapx),
          &mapy, sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
          KLEIDICV_BORDER_TYPE_REPLICATE, &border_value, scheduler()));
}

TEST_F(ThreadRemapValidation, ZeroChannelsReturnRange) {
  uint8_t src = 0;
  uint8_t dst = 0;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;

  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_remap_s16point5_u8(
                      &src, 1, 1, 1, &dst, 8, 8, 1, 0, &mapxy, sizeof(mapxy),
                      &mapfrac, sizeof(mapfrac), KLEIDICV_BORDER_TYPE_REPLICATE,
                      nullptr, scheduler()));
}

TEST_F(ThreadRemapValidation, PointersPrecedeCapabilityAndScheduling) {
  uint8_t src = 0;
  uint8_t dst = 0;
  uint8_t border_value = 0;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;

  auto s16 = [&](const uint8_t *src_ptr, uint8_t *dst_ptr,
                 const int16_t *mapxy_ptr, const uint8_t *border_ptr) {
    return kleidicv_thread_remap_s16_u8(
        src_ptr, 1, 1, 1, dst_ptr, 8, 7, 2, 1, mapxy_ptr, sizeof(mapxy),
        KLEIDICV_BORDER_TYPE_CONSTANT, border_ptr, scheduler());
  };
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16(nullptr, &dst, &mapxy, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16(&src, nullptr, &mapxy, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16(&src, &dst, nullptr, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16(&src, &dst, &mapxy, nullptr));

  auto s16point5 = [&](const uint8_t *src_ptr, uint8_t *dst_ptr,
                       const int16_t *mapxy_ptr, const uint16_t *mapfrac_ptr,
                       const uint8_t *border_ptr) {
    return kleidicv_thread_remap_s16point5_u8(
        src_ptr, 1, 1, 1, dst_ptr, 8, 7, 2, 1, mapxy_ptr, sizeof(mapxy),
        mapfrac_ptr, sizeof(mapfrac), KLEIDICV_BORDER_TYPE_CONSTANT, border_ptr,
        scheduler());
  };
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16point5(nullptr, &dst, &mapxy, &mapfrac, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16point5(&src, nullptr, &mapxy, &mapfrac, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16point5(&src, &dst, nullptr, &mapfrac, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16point5(&src, &dst, &mapxy, nullptr, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  s16point5(&src, &dst, &mapxy, &mapfrac, nullptr));

  auto f32 = [&](const uint8_t *src_ptr, uint8_t *dst_ptr,
                 const float *mapx_ptr, const float *mapy_ptr,
                 const uint8_t *border_ptr) {
    return kleidicv_thread_remap_f32_u8(
        src_ptr, 1, 1, 1, dst_ptr, 4, 3, 2, 1, mapx_ptr, sizeof(mapx), mapy_ptr,
        sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
        KLEIDICV_BORDER_TYPE_CONSTANT, border_ptr, scheduler());
  };
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  f32(nullptr, &dst, &mapx, &mapy, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  f32(&src, nullptr, &mapx, &mapy, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  f32(&src, &dst, nullptr, &mapy, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  f32(&src, &dst, &mapx, nullptr, &border_value));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  f32(&src, &dst, &mapx, &mapy, nullptr));
}

TEST_F(ThreadRemapValidation, StrideAlignmentPrecedesCapabilityAndScheduling) {
  uint16_t src = 0;
  uint16_t dst = 0;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;

  auto s16 = [&](size_t src_stride, size_t dst_stride, size_t mapxy_stride) {
    return kleidicv_thread_remap_s16_u16(
        &src, src_stride, 1, 2, &dst, dst_stride, 7, 2, 1, &mapxy, mapxy_stride,
        KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler());
  };
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT, s16(1, sizeof(dst), sizeof(mapxy)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT, s16(sizeof(src), 1, sizeof(mapxy)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT, s16(sizeof(src), sizeof(dst), 1));

  auto s16point5 = [&](size_t src_stride, size_t dst_stride,
                       size_t mapxy_stride, size_t mapfrac_stride) {
    return kleidicv_thread_remap_s16point5_u16(
        &src, src_stride, 1, 2, &dst, dst_stride, 7, 2, 1, &mapxy, mapxy_stride,
        &mapfrac, mapfrac_stride, KLEIDICV_BORDER_TYPE_REPLICATE, nullptr,
        scheduler());
  };
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  s16point5(1, sizeof(dst), sizeof(mapxy), sizeof(mapfrac)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  s16point5(sizeof(src), 1, sizeof(mapxy), sizeof(mapfrac)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  s16point5(sizeof(src), sizeof(dst), 1, sizeof(mapfrac)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  s16point5(sizeof(src), sizeof(dst), sizeof(mapxy), 1));

  auto f32 = [&](size_t src_stride, size_t dst_stride, size_t mapx_stride,
                 size_t mapy_stride) {
    return kleidicv_thread_remap_f32_u16(
        &src, src_stride, 1, 2, &dst, dst_stride, 3, 2, 1, &mapx, mapx_stride,
        &mapy, mapy_stride, KLEIDICV_INTERPOLATION_NEAREST,
        KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler());
  };
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  f32(1, sizeof(dst), sizeof(mapx), sizeof(mapy)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  f32(sizeof(src), 1, sizeof(mapx), sizeof(mapy)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  f32(sizeof(src), sizeof(dst), 1, sizeof(mapy)));
  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  f32(sizeof(src), sizeof(dst), sizeof(mapx), 1));
}

TEST_F(ThreadRemapValidation, RejectsFullDestinationGeometryBeforeScheduling) {
  uint8_t src = 0;
  uint8_t dst = 0;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;

  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_remap_s16_u8(
          &src, 1, 1, 1, &dst, 1, KLEIDICV_MAX_IMAGE_PIXELS, 2, 1, &mapxy,
          sizeof(mapxy), KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_remap_s16point5_u8(
          &src, 1, 1, 1, &dst, 1, std::numeric_limits<size_t>::max(), 2, 1,
          &mapxy, sizeof(mapxy), &mapfrac, sizeof(mapfrac),
          KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_remap_f32_u8(
          &src, 1, 1, 1, &dst, 1, KLEIDICV_MAX_IMAGE_PIXELS, 2, 1, &mapx,
          sizeof(mapx), &mapy, sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
          KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
}

TEST_F(ThreadRemapValidation, ValidRequestsReachScheduler) {
  uint8_t src = 0;
  uint8_t dst = 0;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;

  expect_dispatched(2,
                    kleidicv_thread_remap_s16_u8(
                        &src, 1, 1, 1, &dst, 8, 8, 2, 1, &mapxy, sizeof(mapxy),
                        KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_dispatched(
      2, kleidicv_thread_remap_s16point5_u8(
             &src, 1, 1, 1, &dst, 8, 8, 2, 1, &mapxy, sizeof(mapxy), &mapfrac,
             sizeof(mapfrac), KLEIDICV_BORDER_TYPE_REPLICATE, nullptr,
             scheduler()));
  expect_dispatched(
      2, kleidicv_thread_remap_f32_u8(
             &src, 1, 1, 1, &dst, 4, 4, 2, 1, &mapx, sizeof(mapx), &mapy,
             sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
             KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
}

TEST_F(ThreadRemapValidation, ZeroHeightRejectedBeforeScheduling) {
  uint8_t src = 0;
  uint8_t dst = 0;
  uint16_t src_u16 = 17;
  uint16_t dst_u16 = 42;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;

  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_remap_s16_u8(
                      &src, 1, 1, 1, &dst, 8, 8, 0, 1, &mapxy, sizeof(mapxy),
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_remap_s16point5_u8(
                      &src, 1, 1, 1, &dst, 8, 8, 0, 1, &mapxy, sizeof(mapxy),
                      &mapfrac, sizeof(mapfrac), KLEIDICV_BORDER_TYPE_REPLICATE,
                      nullptr, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_remap_f32_u8(
                      &src, 1, 1, 1, &dst, 4, 4, 0, 1, &mapx, sizeof(mapx),
                      &mapy, sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));

  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_remap_s16_u16(
                      &src_u16, sizeof(src_u16), 1, 1, &dst_u16,
                      8 * sizeof(dst_u16), 8, 0, 1, &mapxy, sizeof(mapxy),
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_remap_s16point5_u16(
          &src_u16, sizeof(src_u16), 1, 1, &dst_u16, 8 * sizeof(dst_u16), 8, 0,
          1, &mapxy, sizeof(mapxy), &mapfrac, sizeof(mapfrac),
          KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_remap_f32_u16(
                      &src_u16, sizeof(src_u16), 1, 1, &dst_u16,
                      4 * sizeof(dst_u16), 4, 0, 1, &mapx, sizeof(mapx), &mapy,
                      sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  EXPECT_EQ(42, dst_u16);
}

TEST_F(ThreadRemapValidation, ZeroHeightStillValidates) {
  uint8_t dst = 0;
  uint16_t dst_u16 = 42;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_remap_s16_u8(
                      nullptr, 1, 1, 1, &dst, 8, 8, 0, 1, &mapxy, sizeof(mapxy),
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_remap_s16point5_u8(
                      nullptr, 1, 1, 1, &dst, 8, 8, 0, 1, &mapxy, sizeof(mapxy),
                      &mapfrac, sizeof(mapfrac), KLEIDICV_BORDER_TYPE_REPLICATE,
                      nullptr, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_remap_f32_u8(
                      nullptr, 1, 1, 1, &dst, 4, 4, 0, 1, &mapx, sizeof(mapx),
                      &mapy, sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_remap_s16_u16(
                      nullptr, sizeof(uint16_t), 1, 1, &dst_u16,
                      8 * sizeof(dst_u16), 8, 0, 1, &mapxy, sizeof(mapxy),
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_NULL_POINTER,
      kleidicv_thread_remap_s16point5_u16(
          nullptr, sizeof(uint16_t), 1, 1, &dst_u16, 8 * sizeof(dst_u16), 8, 0,
          1, &mapxy, sizeof(mapxy), &mapfrac, sizeof(mapfrac),
          KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_remap_f32_u16(
                      nullptr, sizeof(uint16_t), 1, 1, &dst_u16,
                      4 * sizeof(dst_u16), 4, 0, 1, &mapx, sizeof(mapx), &mapy,
                      sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  EXPECT_EQ(42, dst_u16);
}

}  // namespace

TEST_P(Thread, remap_s16_u8_border_replicate) {
  check_remap_s16<uint8_t>(kleidicv_remap_s16_u8, kleidicv_thread_remap_s16_u8,
                           1, KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_s16_u16_border_replicate) {
  check_remap_s16<uint16_t>(kleidicv_remap_s16_u16,
                            kleidicv_thread_remap_s16_u16, 1,
                            KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_s16_u8_border_constant) {
  const uint8_t border_value = 0;
  check_remap_s16<uint8_t>(kleidicv_remap_s16_u8, kleidicv_thread_remap_s16_u8,
                           1, KLEIDICV_BORDER_TYPE_CONSTANT, &border_value);
}

TEST_P(Thread, remap_s16_u16_border_constant) {
  const uint16_t border_value = 0;
  check_remap_s16<uint16_t>(kleidicv_remap_s16_u16,
                            kleidicv_thread_remap_s16_u16, 1,
                            KLEIDICV_BORDER_TYPE_CONSTANT, &border_value);
}

template <typename T, typename MultithreadedFunc>
void check_remap_s16_not_implemented(MultithreadedFunc multithreaded_func,
                                     size_t channels,
                                     kleidicv_border_type_t border_type) {
  // width < 8 are not supported!
  size_t width = 8;
  size_t height = 1;
  test::Array2D<T> src(width * channels, height);
  test::Array2D<int16_t> mapxy(width * channels * 2, height);
  test::Array2D<T> dst(width * channels, height);
  T border_value[4] = {};

  kleidicv_error_t result = multithreaded_func(
      src.data(), src.stride(), width, height, dst.data(), dst.stride(), width,
      height, channels, mapxy.data(), mapxy.stride(), border_type, border_value,
      get_multithreading_fake(2));

  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED, result);
}

TEST(ThreadRemapS16, NotImplemented) {
  check_remap_s16_not_implemented<uint8_t>(kleidicv_thread_remap_s16_u8, 2,
                                           KLEIDICV_BORDER_TYPE_REPLICATE);
  check_remap_s16_not_implemented<uint8_t>(kleidicv_thread_remap_s16_u8, 1,
                                           KLEIDICV_BORDER_TYPE_REFLECT);
  check_remap_s16_not_implemented<uint16_t>(kleidicv_thread_remap_s16_u16, 2,
                                            KLEIDICV_BORDER_TYPE_REPLICATE);
  check_remap_s16_not_implemented<uint16_t>(kleidicv_thread_remap_s16_u16, 1,
                                            KLEIDICV_BORDER_TYPE_REFLECT);
}

TEST_P(Thread, remap_s16point5_u8_border_replicate) {
  check_remap_s16point5<uint8_t>(kleidicv_remap_s16point5_u8,
                                 kleidicv_thread_remap_s16point5_u8, 1,
                                 KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_s16point5_u8_border_replicate_4ch) {
  check_remap_s16point5<uint8_t>(kleidicv_remap_s16point5_u8,
                                 kleidicv_thread_remap_s16point5_u8, 4,
                                 KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_s16point5_u16_border_replicate) {
  check_remap_s16point5<uint16_t>(kleidicv_remap_s16point5_u16,
                                  kleidicv_thread_remap_s16point5_u16, 1,
                                  KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_s16point5_u16_border_replicate_4ch) {
  check_remap_s16point5<uint16_t>(kleidicv_remap_s16point5_u16,
                                  kleidicv_thread_remap_s16point5_u16, 4,
                                  KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_s16point5_u8_border_constant) {
  const uint8_t border_value = 0;
  check_remap_s16point5<uint8_t>(kleidicv_remap_s16point5_u8,
                                 kleidicv_thread_remap_s16point5_u8, 1,
                                 KLEIDICV_BORDER_TYPE_CONSTANT, &border_value);
}

TEST_P(Thread, remap_s16point5_u8_border_constant_4ch) {
  const uint8_t border_value[] = {1, 2, 3, 4};
  check_remap_s16point5<uint8_t>(kleidicv_remap_s16point5_u8,
                                 kleidicv_thread_remap_s16point5_u8, 4,
                                 KLEIDICV_BORDER_TYPE_CONSTANT, border_value);
}

TEST_P(Thread, remap_s16point5_u16_border_constant) {
  const uint16_t border_value = 0;
  check_remap_s16point5<uint16_t>(kleidicv_remap_s16point5_u16,
                                  kleidicv_thread_remap_s16point5_u16, 1,
                                  KLEIDICV_BORDER_TYPE_CONSTANT, &border_value);
}

TEST_P(Thread, remap_s16point5_u16_border_constant_4ch) {
  const uint16_t border_value[] = {1, 2, 3, 4};
  check_remap_s16point5<uint16_t>(kleidicv_remap_s16point5_u16,
                                  kleidicv_thread_remap_s16point5_u16, 4,
                                  KLEIDICV_BORDER_TYPE_CONSTANT, border_value);
}

template <typename T, typename MultithreadedFunc>
void check_remap_s16point5_not_implemented(MultithreadedFunc multithreaded_func,
                                           size_t channels,
                                           kleidicv_border_type_t border_type) {
  // width < 8 are not supported!
  size_t width = 8;
  size_t height = 1;
  test::Array2D<T> src(width * channels, height);
  test::Array2D<int16_t> mapxy(width * channels * 2, height);
  test::Array2D<uint16_t> mapfrac(width * channels, height);
  test::Array2D<T> dst(width * channels, height);
  T border_value[4] = {};

  kleidicv_error_t result = multithreaded_func(
      src.data(), src.stride(), width, height, dst.data(), dst.stride(), width,
      height, channels, mapxy.data(), mapxy.stride(), mapfrac.data(),
      mapfrac.stride(), border_type, border_value, get_multithreading_fake(2));

  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED, result);
}

TEST(ThreadRemapS16Point5, NotImplemented) {
  check_remap_s16point5_not_implemented<uint8_t>(
      kleidicv_thread_remap_s16point5_u8, 2, KLEIDICV_BORDER_TYPE_REPLICATE);
  check_remap_s16point5_not_implemented<uint8_t>(
      kleidicv_thread_remap_s16point5_u8, 1, KLEIDICV_BORDER_TYPE_REFLECT);
  check_remap_s16point5_not_implemented<uint16_t>(
      kleidicv_thread_remap_s16point5_u16, 2, KLEIDICV_BORDER_TYPE_REPLICATE);
  check_remap_s16point5_not_implemented<uint16_t>(
      kleidicv_thread_remap_s16point5_u16, 1, KLEIDICV_BORDER_TYPE_REFLECT);
}

TEST_P(Thread, remap_f32_u8_border_replicate) {
  check_remap_f32<uint8_t>(kleidicv_remap_f32_u8, kleidicv_thread_remap_f32_u8,
                           1, KLEIDICV_INTERPOLATION_LINEAR,
                           KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
  check_remap_f32<uint8_t>(kleidicv_remap_f32_u8, kleidicv_thread_remap_f32_u8,
                           2, KLEIDICV_INTERPOLATION_LINEAR,
                           KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_f32_u8_border_constant) {
  const uint8_t border_value[2] = {0, 0};
  check_remap_f32<uint8_t>(kleidicv_remap_f32_u8, kleidicv_thread_remap_f32_u8,
                           1, KLEIDICV_INTERPOLATION_LINEAR,
                           KLEIDICV_BORDER_TYPE_CONSTANT, border_value);
  check_remap_f32<uint8_t>(kleidicv_remap_f32_u8, kleidicv_thread_remap_f32_u8,
                           2, KLEIDICV_INTERPOLATION_LINEAR,
                           KLEIDICV_BORDER_TYPE_CONSTANT, border_value);
}

TEST_P(Thread, remap_f32_u16_border_replicate) {
  check_remap_f32<uint16_t>(
      kleidicv_remap_f32_u16, kleidicv_thread_remap_f32_u16, 1,
      KLEIDICV_INTERPOLATION_LINEAR, KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
  check_remap_f32<uint16_t>(
      kleidicv_remap_f32_u16, kleidicv_thread_remap_f32_u16, 2,
      KLEIDICV_INTERPOLATION_LINEAR, KLEIDICV_BORDER_TYPE_REPLICATE, nullptr);
}

TEST_P(Thread, remap_f32_u16_border_constant) {
  const uint16_t border_value[2] = {0, 0};
  check_remap_f32<uint16_t>(kleidicv_remap_f32_u16,
                            kleidicv_thread_remap_f32_u16, 1,
                            KLEIDICV_INTERPOLATION_LINEAR,
                            KLEIDICV_BORDER_TYPE_CONSTANT, border_value);
  check_remap_f32<uint16_t>(kleidicv_remap_f32_u16,
                            kleidicv_thread_remap_f32_u16, 2,
                            KLEIDICV_INTERPOLATION_LINEAR,
                            KLEIDICV_BORDER_TYPE_CONSTANT, border_value);
}

template <typename T, typename MultithreadedFunc>
void check_remap_f32_not_implemented(MultithreadedFunc multithreaded_func,
                                     size_t channels,
                                     kleidicv_border_type_t border_type) {
  // width < 4 are not supported!
  size_t width = 4;
  size_t height = 1;
  test::Array2D<T> src(width * channels, height);
  test::Array2D<float> mapx(width * channels, height);
  test::Array2D<float> mapy(width * channels, height);
  test::Array2D<T> dst(width, height);
  T border_value[4] = {};

  kleidicv_error_t result = multithreaded_func(
      src.data(), src.stride(), width, height, dst.data(), dst.stride(), width,
      height, channels, mapx.data(), mapx.stride(), mapy.data(), mapy.stride(),
      KLEIDICV_INTERPOLATION_LINEAR, border_type, border_value,
      get_multithreading_fake(2));

  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED, result);
}

TEST(ThreadRemapF32, NotImplemented) {
  check_remap_f32_not_implemented<uint8_t>(kleidicv_thread_remap_f32_u8, 3,
                                           KLEIDICV_BORDER_TYPE_REPLICATE);
  check_remap_f32_not_implemented<uint8_t>(kleidicv_thread_remap_f32_u8, 1,
                                           KLEIDICV_BORDER_TYPE_REFLECT);
  check_remap_f32_not_implemented<uint16_t>(kleidicv_thread_remap_f32_u16, 3,
                                            KLEIDICV_BORDER_TYPE_REPLICATE);
  check_remap_f32_not_implemented<uint16_t>(kleidicv_thread_remap_f32_u16, 1,
                                            KLEIDICV_BORDER_TYPE_REFLECT);
}

TEST_P(Thread, warp_perspective_u8_border_replicate) {
  const uint8_t border_value = 0;
  check_warp_perspective<uint8_t>(
      kleidicv_warp_perspective_u8, kleidicv_thread_warp_perspective_u8, 1,
      KLEIDICV_INTERPOLATION_NEAREST, KLEIDICV_BORDER_TYPE_REPLICATE,
      &border_value);
}

TEST_P(Thread, warp_perspective_u8_linear_border_replicate) {
  const uint8_t border_value = 0;
  check_warp_perspective<uint8_t>(
      kleidicv_warp_perspective_u8, kleidicv_thread_warp_perspective_u8, 1,
      KLEIDICV_INTERPOLATION_LINEAR, KLEIDICV_BORDER_TYPE_REPLICATE,
      &border_value);
}

template <typename T, typename MultithreadedFunc>
void check_warp_perspective_not_implemented(
    MultithreadedFunc multithreaded_func, size_t channels,
    kleidicv_interpolation_type_t inter_type,
    kleidicv_border_type_t border_type) {
  // width < 8 are not supported!
  size_t width = 8;
  size_t height = 1;
  test::Array2D<T> src(width * channels, height);
  test::Array2D<T> dst(width * channels, height);
  const float transform[9] = {};
  T border_value[4] = {};

  kleidicv_error_t result = multithreaded_func(
      src.data(), src.stride(), width, height, dst.data(), dst.stride(), width,
      height, transform, channels, inter_type, border_type, border_value,
      get_multithreading_fake(2));

  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED, result);
}

TEST(ThreadWarpPerspective, NotImplemented) {
  check_warp_perspective_not_implemented<uint8_t>(
      kleidicv_thread_warp_perspective_u8, 2, KLEIDICV_INTERPOLATION_NEAREST,
      KLEIDICV_BORDER_TYPE_REPLICATE);
  check_warp_perspective_not_implemented<uint8_t>(
      kleidicv_thread_warp_perspective_u8, 1, KLEIDICV_INTERPOLATION_NEAREST,
      KLEIDICV_BORDER_TYPE_REFLECT);
  check_warp_perspective_not_implemented<uint8_t>(
      kleidicv_thread_warp_perspective_u8, 2, KLEIDICV_INTERPOLATION_LINEAR,
      KLEIDICV_BORDER_TYPE_REPLICATE);
  check_warp_perspective_not_implemented<uint8_t>(
      kleidicv_thread_warp_perspective_u8, 1, KLEIDICV_INTERPOLATION_LINEAR,
      KLEIDICV_BORDER_TYPE_REFLECT);
}

namespace {

TEST_F(ThreadFilterValidation, SobelHorizontal) {
  uint8_t src = 0;
  int16_t dst = 0;

  expect_rejected(KLEIDICV_ERROR_NULL_POINTER,
                  kleidicv_thread_sobel_3x3_horizontal_s16_u8(
                      nullptr, 1, &dst, sizeof(dst), 1, 3, 1, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_NULL_POINTER,
      kleidicv_thread_sobel_3x3_horizontal_s16_u8(
          nullptr, 1, &dst, sizeof(dst), kLargeWidth, 3, 1, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_sobel_3x3_horizontal_s16_u8(
                      &src, 1, &dst, sizeof(dst), 3, 3,
                      KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1, scheduler()));
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_sobel_3x3_horizontal_s16_u8(
                      &src, 1, &dst, sizeof(dst), kLargeWidth, 3,
                      KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1, scheduler()));
}

TEST_F(ThreadFilterValidation, SobelVertical) {
  uint8_t src = 0;
  int16_t dst = 0;

  expect_rejected(KLEIDICV_ERROR_ALIGNMENT,
                  kleidicv_thread_sobel_3x3_vertical_s16_u8(&src, 1, &dst, 1, 3,
                                                            3, 1, scheduler()));
  expect_rejected(
      KLEIDICV_ERROR_RANGE,
      kleidicv_thread_sobel_3x3_vertical_s16_u8(
          &src, 1, &dst, sizeof(dst), kLargeWidth, 3, 1, scheduler()));
}

}  // namespace

TEST_P(Thread, SobelHorizontal1Channel) {
  check_unary_op<uint8_t, int16_t>(kleidicv_sobel_3x3_horizontal_s16_u8,
                                   kleidicv_thread_sobel_3x3_horizontal_s16_u8,
                                   0, 1, 1, 1);
}

TEST_P(Thread, SobelHorizontal3Channels) {
  check_unary_op<uint8_t, int16_t>(kleidicv_sobel_3x3_horizontal_s16_u8,
                                   kleidicv_thread_sobel_3x3_horizontal_s16_u8,
                                   0, 3, 3, 3);
}

TEST_P(Thread, SobelVertical1Channel) {
  check_unary_op<uint8_t, int16_t>(kleidicv_sobel_3x3_vertical_s16_u8,
                                   kleidicv_thread_sobel_3x3_vertical_s16_u8, 0,
                                   1, 1, 1);
}

TEST_P(Thread, SobelVertical3Channels) {
  check_unary_op<uint8_t, int16_t>(kleidicv_sobel_3x3_vertical_s16_u8,
                                   kleidicv_thread_sobel_3x3_vertical_s16_u8, 0,
                                   3, 3, 3);
}

TEST(ThreadSobel, NotImplemented) {
  uint8_t src[1] = {};
  int16_t dst[1] = {};
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            kleidicv_thread_sobel_3x3_vertical_s16_u8(
                src, sizeof(src), dst, sizeof(dst), 1, 1, 1,
                get_multithreading_fake(2)));
  EXPECT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            kleidicv_thread_sobel_3x3_horizontal_s16_u8(
                src, sizeof(src), dst, sizeof(dst), 1, 1, 1,
                get_multithreading_fake(2)));
}

INSTANTIATE_TEST_SUITE_P(
    , Thread,
    testing::Values(P{1, 1, 1}, P{1, 2, 1}, P{1, 2, 2}, P{2, 1, 2}, P{2, 2, 1},
                    P{1, 3, 2}, P{2, 3, 1}, P{6, 4, 1}, P{4, 5, 2}, P{2, 6, 3},
                    P{1, 7, 4}, P{12, 34, 5}, P{1, 16, 1}, P{1, 32, 1},
                    P{1, 32, 2}, P{2, 16, 2}, P{2, 32, 1}, P{1, 48, 2},
                    P{2, 48, 1}, P{6, 64, 1}, P{4, 80, 2}, P{2, 96, 3},
                    P{1, 112, 4}, P{12, 34, 5}, P{40, 34, 5}));

TEST(ThreadScaleU8, OversizeImage) {
  test::Array2D<uint8_t> src(size_t{1}, 1), dst(size_t{1}, 1);
  kleidicv_error_t result = kleidicv_thread_scale_u8(
      src.data(), src.stride(), dst.data(), dst.stride(),
      KLEIDICV_MAX_IMAGE_PIXELS + 1, 2, 2, 0, get_multithreading_fake(2));
  EXPECT_EQ(KLEIDICV_ERROR_RANGE, result);
}

TEST(ThreadScaleU8, InvalidArguments) {
  uint8_t src[2] = {}, dst[2] = {};
  const auto mt = get_multithreading_fake(2);

  EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
            kleidicv_thread_scale_u8(nullptr, sizeof(src), dst, sizeof(dst), 1,
                                     2, 2, 0, mt));
  EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
            kleidicv_thread_scale_u8(src, sizeof(src), nullptr, sizeof(dst), 1,
                                     2, 2, 0, mt));
  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            kleidicv_thread_scale_u8(src, sizeof(src), dst, sizeof(dst),
                                     KLEIDICV_MAX_IMAGE_PIXELS,
                                     KLEIDICV_MAX_IMAGE_PIXELS, 2, 0, mt));
}

TEST(ThreadScaleU8, ZerosizeImage) {
  test::Array2D<uint8_t> src(size_t{1}, 1), dst(size_t{1}, 1);
  kleidicv_error_t result = kleidicv_thread_scale_u8(
      src.data(), src.stride(), dst.data(), dst.stride(), 0, 2, 2, 0,
      get_multithreading_fake(2));
  EXPECT_EQ(KLEIDICV_ERROR_RANGE, result);
}

void check_scale_u8_consistency(size_t width, size_t height, float scale,
                                float shift) {
  test::Array2D<uint8_t> src(width, height), dst_single(width, height),
      dst_multi(width, height);

  // Check full input data range
  test::GenerateLinearSeries<uint8_t> generator(0);
  src.fill(generator);

  kleidicv_error_t single_result =
      kleidicv_scale_u8(src.data(), src.stride(), dst_single.data(),
                        dst_single.stride(), width, height, scale, shift);

  kleidicv_error_t multi_result = kleidicv_thread_scale_u8(
      src.data(), src.stride(), dst_multi.data(), dst_multi.stride(), width,
      height, scale, shift, get_multithreading_fake(2));

  EXPECT_EQ(KLEIDICV_OK, multi_result);
  EXPECT_EQ(KLEIDICV_OK, single_result);
  EXPECT_EQ_ARRAY2D(dst_multi, dst_single);
}

// Test below and above the magic 675 (number of pixels).
// Multi-thread ScaleU8 always uses the Table method, and the single-thread
// ScaleU8 uses Calculate for smaller inputs and Table for bigger ones.
TEST(ThreadScaleU8, ConsistencyCalculate) {
  check_scale_u8_consistency(30, 20, 1.3, -5.5);
}
TEST(ThreadScaleU8, ConsistencyTable) {
  check_scale_u8_consistency(37, 23, 0.8, 3.3);
}

// Operations in the Neon backend have both a vector path and a scalar path.
// The vector path is used to process most data and the scalar path is used to
// process the parts of the data that don't fit into the vector width.
// For floating point operations in particular, the results may be very
// slightly different between vector and scalar paths. When using
// multithreading, images are divided into parts to be processed by each
// thread, and this can change which parts of the data end up being processed
// by the vector and scalar paths. Since the threading may be
// non-deterministic in how it divides up the image, this non-determinism
// could leak through in the values of the output. This could cause subtle
// bugs and must be avoided. Prior to the fix, these tests were found to
// trigger the bug when run via qemu-aarch64 8.0.4 on an x86 machine, but
// passed in other environments.
class SingleMultiThreadInconsistency : public testing::TestWithParam<P> {};

TEST_P(SingleMultiThreadInconsistency, ScaleF32) {
  const auto [width, height, thread_count] = GetParam();

  const float src_val = -407.727905F, scale = 0.123F, shift = 45.6789F;
  test::Array2D<float> src(size_t{width}, height),
      dst_single(size_t{width}, height), dst_multi(size_t{width}, height);

  src.fill(src_val);

  kleidicv_error_t single_result =
      kleidicv_scale_f32(src.data(), src.stride(), dst_single.data(),
                         dst_single.stride(), width, height, scale, shift);

  kleidicv_error_t multi_result = kleidicv_thread_scale_f32(
      src.data(), src.stride(), dst_multi.data(), dst_multi.stride(), width,
      height, scale, shift, get_multithreading_fake(thread_count));

  EXPECT_EQ(KLEIDICV_OK, multi_result);
  EXPECT_EQ(KLEIDICV_OK, single_result);
  EXPECT_EQ_ARRAY2D_WITH_TOLERANCE(1e-6, dst_multi, dst_single);
}

TEST_P(SingleMultiThreadInconsistency, ExpF32) {
  const auto [width, height, thread_count] = GetParam();

  test::Array2D<float> src(size_t{width}, height),
      dst_single(size_t{width}, height), dst_multi(size_t{width}, height);

  // Approximately -1.900039
  unsigned value_bits = 0xBFF3347D;
  float value = 0;
  memcpy(&value, &value_bits, sizeof(value));

  src.fill(value);

  kleidicv_error_t single_result =
      kleidicv_exp_f32(src.data(), src.stride(), dst_single.data(),
                       dst_single.stride(), width, height);

  kleidicv_error_t multi_result = kleidicv_thread_exp_f32(
      src.data(), src.stride(), dst_multi.data(), dst_multi.stride(), width,
      height, get_multithreading_fake(thread_count));

  EXPECT_EQ(KLEIDICV_OK, multi_result);
  EXPECT_EQ(KLEIDICV_OK, single_result);
  EXPECT_EQ_ARRAY2D_WITH_TOLERANCE(1e-6, dst_multi, dst_single);
}

INSTANTIATE_TEST_SUITE_P(, SingleMultiThreadInconsistency,
                         testing::Values(P{1, 7, 4}, P{1, 17, 17}, P{1, 33, 33},
                                         P{2, 2, 2}, P{6, 3, 2}));

namespace {

constexpr size_t kEmptyTestMax = std::numeric_limits<size_t>::max();
constexpr std::array<std::array<size_t, 2>, 5> kEmptyImageShapes = {
    {{0, 0}, {0, 8}, {8, 0}, {0, kEmptyTestMax}, {kEmptyTestMax, 0}}};

TEST_F(ThreadUnaryValidation, EmptyInputsReturnBeforeScheduling) {
  uint8_t src = 0;
  uint8_t dst = 42;
  float src_f32 = 0.0F;
  float dst_f32 = 42.0F;
  for (const auto &shape : kEmptyImageShapes) {
    const auto [width, height] = shape;
    SCOPED_TRACE(testing::Message()
                 << "width=" << width << ", height=" << height);
    for (auto function :
         {kleidicv_thread_gray_to_rgb_u8, kleidicv_thread_gray_to_rgba_u8,
          kleidicv_thread_rgb_to_bgr_u8, kleidicv_thread_rgb_to_rgb_u8,
          kleidicv_thread_rgba_to_bgra_u8, kleidicv_thread_rgba_to_rgba_u8,
          kleidicv_thread_rgb_to_bgra_u8, kleidicv_thread_rgb_to_rgba_u8,
          kleidicv_thread_rgba_to_bgr_u8, kleidicv_thread_rgba_to_rgb_u8}) {
      expect_rejected(KLEIDICV_ERROR_RANGE,
                      function(&src, 1, &dst, 1, width, height, scheduler()));
      EXPECT_EQ(42, dst);
    }
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_scale_u8(&src, 1, &dst, 1, width, height,
                                             1.0F, 0.0F, scheduler()));
    expect_rejected(
        KLEIDICV_ERROR_RANGE,
        kleidicv_thread_exp_f32(&src_f32, sizeof(src_f32), &dst_f32,
                                sizeof(dst_f32), width, height, scheduler()));
    EXPECT_EQ(42, dst);
    EXPECT_EQ(42.0F, dst_f32);
  }
}

TEST_F(ThreadBinaryValidation, EmptyInputsReturnBeforeScheduling) {
  uint8_t src_a = 0;
  uint8_t src_b = 1;
  uint8_t dst = 42;
  for (const auto &shape : kEmptyImageShapes) {
    const auto [width, height] = shape;
    SCOPED_TRACE(testing::Message()
                 << "width=" << width << ", height=" << height);
    for (auto function :
         {kleidicv_thread_saturating_add_u8, kleidicv_thread_saturating_sub_u8,
          kleidicv_thread_saturating_absdiff_u8, kleidicv_thread_bitwise_and,
          kleidicv_thread_compare_equal_u8,
          kleidicv_thread_compare_greater_u8}) {
      expect_rejected(
          KLEIDICV_ERROR_RANGE,
          function(&src_a, 1, &src_b, 1, &dst, 1, width, height, scheduler()));
      EXPECT_EQ(42, dst);
    }
  }
}

using ThreadTransformValidation = test::ThreadValidation;

TEST_F(ThreadTransformValidation, EmptyInputsReturnBeforeScheduling) {
  uint8_t src = 0;
  uint8_t dst = 42;
  for (const auto &shape : kEmptyImageShapes) {
    const auto [width, height] = shape;
    SCOPED_TRACE(testing::Message()
                 << "width=" << width << ", height=" << height);
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_transpose(&src, 1, &dst, 1, width, height,
                                              1, scheduler()));
    expect_rejected(
        KLEIDICV_ERROR_RANGE,
        kleidicv_thread_flip(&src, 1, width, height, &dst, 1,
                             KLEIDICV_FLIP_HORIZONTAL, 1, scheduler()));
    expect_rejected(
        KLEIDICV_ERROR_RANGE,
        kleidicv_thread_rotate(&src, 1, width, height, &dst, 1,
                               KLEIDICV_ROTATE_90_CLOCKWISE, 1, scheduler()));
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_add_padding_by_copy(
                        &src, 1, &dst, 1, width, height, 1, 1, 1, 1, 1,
                        KLEIDICV_BORDER_TYPE_CONSTANT, &src, scheduler()));
    EXPECT_EQ(42, dst);
  }
}

TEST_F(ThreadFilterValidation,
       EmptyInputsAndInvalidChannelsReturnBeforeScheduling) {
  uint8_t src = 0;
  uint8_t dst = 42;
  int16_t dst_s16 = 42;
  uint8_t kernel[5] = {1, 1, 1, 1, 1};
  for (const auto &shape : std::array<std::array<size_t, 3>, 8>{
           {{0, 0, 1},
            {0, 5, 1},
            {5, 0, 1},
            {0, kEmptyTestMax, 1},
            {kEmptyTestMax, 0, 1},
            {5, 5, 0},
            {5, 5, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1},
            {5, 5, kEmptyTestMax}}}) {
    const auto [width, height, channels] = shape;
    SCOPED_TRACE(testing::Message() << "width=" << width << ", height="
                                    << height << ", channels=" << channels);
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_gaussian_blur_u8(
                        &src, 1, &dst, 1, width, height, channels, 3, 3, 0.0F,
                        0.0F, KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_blur_and_downsample_u8(
                        &src, 1, width, height, &dst, 1, channels,
                        KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_median_blur_u8(
                        &src, 1, &dst, 1, width, height, channels, 3, 3,
                        KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
    expect_rejected(
        KLEIDICV_ERROR_RANGE,
        kleidicv_thread_separable_filter_2d_u8(
            &src, 1, &dst, 1, width, height, channels, kernel, 5, kernel, 5,
            KLEIDICV_BORDER_TYPE_REPLICATE, scheduler()));
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_scharr_interleaved_s16_u8(
                        &src, 1, width, height, channels, &dst_s16,
                        sizeof(dst_s16), scheduler()));
    for (auto function : {kleidicv_thread_sobel_3x3_horizontal_s16_u8,
                          kleidicv_thread_sobel_3x3_vertical_s16_u8}) {
      expect_rejected(KLEIDICV_ERROR_RANGE,
                      function(&src, 1, &dst_s16, sizeof(dst_s16), width,
                               height, channels, scheduler()));
    }
    EXPECT_EQ(42, dst);
    EXPECT_EQ(42, dst_s16);
  }
}

TEST_F(ThreadRemapValidation,
       EmptyInputsAndInvalidChannelsReturnBeforeScheduling) {
  uint8_t src = 0;
  uint8_t dst = 42;
  int16_t mapxy = 0;
  uint16_t mapfrac = 0;
  float mapx = 0.0F;
  float mapy = 0.0F;
  for (const auto &shape : std::array<std::array<size_t, 3>, 8>{
           {{0, 0, 1},
            {0, 8, 1},
            {8, 0, 1},
            {0, kEmptyTestMax, 1},
            {kEmptyTestMax, 0, 1},
            {1, 1, 0},
            {1, 1, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1},
            {1, 1, kEmptyTestMax}}}) {
    const auto [width, height, channels] = shape;
    SCOPED_TRACE(testing::Message() << "width=" << width << ", height="
                                    << height << ", channels=" << channels);
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_remap_s16_u8(
                        &src, 1, width, height, &dst, 8, 8, 1, channels, &mapxy,
                        sizeof(mapxy), KLEIDICV_BORDER_TYPE_REPLICATE, nullptr,
                        scheduler()));
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_remap_s16point5_u8(
                        &src, 1, width, height, &dst, 8, 8, 1, channels, &mapxy,
                        sizeof(mapxy), &mapfrac, sizeof(mapfrac),
                        KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
    expect_rejected(
        KLEIDICV_ERROR_RANGE,
        kleidicv_thread_remap_f32_u8(
            &src, 1, width, height, &dst, 8, 8, 1, channels, &mapx,
            sizeof(mapx), &mapy, sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
            KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
    EXPECT_EQ(42, dst);
  }
}

using ThreadWarpValidation = test::ThreadValidation;

TEST_F(ThreadWarpValidation,
       EmptyInputsAndInvalidChannelsReturnBeforeScheduling) {
  uint8_t src = 0;
  uint8_t dst = 42;
  const float identity[9] = {1.0F, 0.0F, 0.0F, 0.0F, 1.0F,
                             0.0F, 0.0F, 0.0F, 1.0F};
  for (const auto &shape : std::array<std::array<size_t, 3>, 8>{
           {{0, 0, 1},
            {0, 8, 1},
            {8, 0, 1},
            {0, kEmptyTestMax, 1},
            {kEmptyTestMax, 0, 1},
            {8, 8, 0},
            {8, 8, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1},
            {8, 8, kEmptyTestMax}}}) {
    const auto [width, height, channels] = shape;
    SCOPED_TRACE(testing::Message() << "width=" << width << ", height="
                                    << height << ", channels=" << channels);
    expect_rejected(KLEIDICV_ERROR_RANGE,
                    kleidicv_thread_warp_perspective_u8(
                        &src, 1, width, height, &dst, 8, 8, 1, identity,
                        channels, KLEIDICV_INTERPOLATION_NEAREST,
                        KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
    EXPECT_EQ(42, dst);
  }
  expect_rejected(KLEIDICV_ERROR_RANGE,
                  kleidicv_thread_warp_perspective_u8(
                      &src, 1, 8, 8, &dst, 8, 8, 0, identity, 1,
                      KLEIDICV_INTERPOLATION_NEAREST,
                      KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, scheduler()));
  EXPECT_EQ(42, dst);
}

}  // namespace
