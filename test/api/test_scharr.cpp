// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "framework/array.h"
#include "framework/generator.h"
#include "framework/kernel.h"
#include "framework/types.h"
#include "framework/utils.h"
#include "kleidicv/ctypes.h"
#include "kleidicv/filters/scharr.h"
#include "kleidicv/kleidicv.h"
#include "test_config.h"

// Test for Scharr operator with interleaved output.
class ScharrInterleavedTest {
  using InputType = uint8_t;
  using IntermediateType = int16_t;
  using OutputType = int16_t;

 public:
  ScharrInterleavedTest()
      : vertical_mask_{create_vertical_mask()},
        horizontal_mask_{create_horizontal_mask()} {}

  void test() {
    // Use the default array layouts for testing.
    for (auto layout : test::default_array_layouts(1, 1)) {
      test(layout);
    }
  }

 private:
  static test::Array2D<IntermediateType> create_vertical_mask() {
    test::Array2D<IntermediateType> mask{3, 3};

    mask.set(0, 0, {-3, -10, -3});
    mask.set(1, 0, {0, 0, 0});
    mask.set(2, 0, {3, 10, 3});

    return mask;
  }

  static test::Array2D<IntermediateType> create_horizontal_mask() {
    test::Array2D<IntermediateType> mask{3, 3};

    mask.set(0, 0, {-3, 0, 3});
    mask.set(1, 0, {-10, 0, 10});
    mask.set(2, 0, {-3, 0, 3});

    return mask;
  }

  void test(const test::ArrayLayout& layout) {
    // Input
    input_ = test::Array2D<InputType>{layout};
    ASSERT_TRUE(input_.valid());
    test::PseudoRandomNumberGenerator<InputType> element_generator;
    input_.fill(element_generator);

    test::ArrayLayout output_layout{layout.width * 2, layout.height,
                                    layout.padding, layout.channels * 2};

    // Expected
    expected_ = test::Array2D<OutputType>{output_layout};
    ASSERT_TRUE(expected_.valid());
    calculate_expected();

    // Actual
    actual_ = test::Array2D<OutputType>{output_layout};
    ASSERT_TRUE(actual_.valid());
    EXPECT_EQ(KLEIDICV_OK,
              kleidicv_scharr_interleaved_s16_u8(
                  input_.data(), input_.stride(),
                  input_.width() / input_.channels(), input_.height(),
                  input_.channels(), actual_.data(), actual_.stride()));

    // Check results
    EXPECT_EQ_ARRAY2D(expected_, actual_);
  }

  void calculate_expected() {
    size_t src_channels = input_.channels();
    size_t src_width = input_.width() / src_channels;
    size_t dst_channels = src_channels * 2;

    for (size_t row = 0; row < expected_.height(); ++row) {
      for (size_t column = 0; column < src_width; ++column) {
        size_t dst_base = column * dst_channels;
        for (size_t channel = 0; channel < src_channels; ++channel) {
          IntermediateType horizontal_result = calculate_expected_at(
              horizontal_mask_, input_, row, column, channel);
          expected_.at(row, dst_base + channel * 2)[0] =
              static_cast<OutputType>(horizontal_result);

          IntermediateType vertical_result = calculate_expected_at(
              vertical_mask_, input_, row, column, channel);
          expected_.at(row, dst_base + channel * 2 + 1)[0] =
              static_cast<OutputType>(vertical_result);
        }
      }
    }
  }

  // Map a coordinate in a row with one reflected pixel at each end.
  static size_t reflected_index(size_t padded_index, size_t length) {
    if (length == 1) {
      return 0;
    }
    if (padded_index == 0) {
      return 1;
    }
    if (padded_index == length + 1) {
      return length - 2;
    }
    return padded_index - 1;
  }

  IntermediateType calculate_expected_at(
      const test::Kernel<IntermediateType>& kernel,
      const test::TwoDimensional<InputType>& source, size_t row, size_t column,
      size_t channel) {
    IntermediateType result{0};
    for (size_t height = 0; height < kernel.height(); ++height) {
      for (size_t width = 0; width < kernel.width(); ++width) {
        IntermediateType coefficient = kernel.at(height, width)[0];
        const size_t y = reflected_index(row + height, source.height());
        const size_t x =
            reflected_index(column + width, source.width() / source.channels());
        InputType value = source.at(y, x * source.channels() + channel)[0];
        result = test::saturating_add(
            result, test::saturating_mul(coefficient,
                                         static_cast<IntermediateType>(value)));
      }
    }

    return result;
  }

  const test::Kernel<IntermediateType> vertical_mask_;
  const test::Kernel<IntermediateType> horizontal_mask_;

  test::Array2D<InputType> input_;
  test::Array2D<OutputType> expected_;
  test::Array2D<OutputType> actual_;
};  // end of class ScharrInterleavedTest

// Tests kleidicv_scharr_interleaved_s16_u8 API.
TEST(ScharrInterleaved, API) { ScharrInterleavedTest{}.test(); }

TEST(ScharrInterleaved, Reflect101SingleRowAndColumn) {
  const std::array<uint8_t, 3> src{1, 4, 8};
  // At the middle pixel the derivative along the line is 16 * (8 - 1).
  const std::array<int16_t, 6> horizontal{0, 0, 112, 0, 0, 0};
  const std::array<int16_t, 6> vertical{0, 0, 0, 112, 0, 0};
  for (auto scharr : {kleidicv_scharr_interleaved_s16_u8,
                      kleidicv_scharr_interleaved_s16_u8_sme}) {
    std::array<int16_t, 6> dst{};
    dst.fill(-1);
    ASSERT_EQ(KLEIDICV_OK,
              scharr(src.data(), 3, 3, 1, 1, dst.data(), sizeof(dst)));
    EXPECT_EQ(horizontal, dst);
    dst.fill(-1);
    ASSERT_EQ(KLEIDICV_OK,
              scharr(src.data(), 1, 1, 3, 1, dst.data(), 2 * sizeof(int16_t)));
    EXPECT_EQ(vertical, dst);
  }
}

TEST(ScharrInterleaved, NullPointer) {
  uint8_t src[1] = {};
  int16_t dst[1];
  test::test_null_args(kleidicv_scharr_interleaved_s16_u8, src, sizeof(uint8_t),
                       3, 3, 1, dst, sizeof(int16_t));
}

TEST(ScharrInterleaved, ErrorPrecedence) {
  int16_t dst[1] = {};

  EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
            kleidicv_scharr_interleaved_s16_u8(nullptr, sizeof(uint8_t), 2, 3,
                                               1, dst, sizeof(int16_t)));
  EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
            kleidicv_scharr_interleaved_s16_u8(
                nullptr, sizeof(uint8_t), 3, 3,
                KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1, dst, sizeof(int16_t)));
  EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
            kleidicv_scharr_interleaved_s16_u8(nullptr, sizeof(uint8_t),
                                               KLEIDICV_MAX_IMAGE_PIXELS, 3, 1,
                                               dst, sizeof(int16_t)));
}

TEST(ScharrInterleaved, Misalignment) {
  uint8_t src[1] = {};
  int16_t dst[1];
  EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
            kleidicv_scharr_interleaved_s16_u8(src, sizeof(uint8_t), 3, 4, 1,
                                               dst, 1));
}

TEST(ScharrInterleaved, OversizedImage) {
  uint8_t src[1] = {};
  int16_t dst[1];
  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            kleidicv_scharr_interleaved_s16_u8(src, sizeof(uint8_t),
                                               KLEIDICV_MAX_IMAGE_PIXELS + 1, 3,
                                               1, dst, sizeof(int16_t)));
  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            kleidicv_scharr_interleaved_s16_u8(
                src, sizeof(uint8_t), KLEIDICV_MAX_IMAGE_PIXELS,
                KLEIDICV_MAX_IMAGE_PIXELS, 1, dst, sizeof(int16_t)));
}

TEST(ScharrInterleaved, ChannelNumber) {
  uint8_t src[1] = {};
  int16_t dst[1];
  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            kleidicv_scharr_interleaved_s16_u8(
                src, sizeof(uint8_t), 3, 3, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1,
                dst, sizeof(int16_t)));

  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            kleidicv_scharr_interleaved_s16_u8(src, sizeof(uint8_t), 3, 3, 0,
                                               dst, sizeof(int16_t)));
}

#ifdef KLEIDICV_ALLOCATION_TESTS
TEST(ScharrInterleaved, Allocation) {
  uint8_t src[1] = {};
  int16_t dst[1];
  AllocationFailureMock::enable();
  kleidicv_error_t ret = kleidicv_scharr_interleaved_s16_u8(
      src, sizeof(uint8_t), 3, 3, 1, dst, sizeof(int16_t));
  AllocationFailureMock::disable();

  EXPECT_EQ(KLEIDICV_ERROR_ALLOCATION, ret);
}
#endif

namespace {

TEST(FilterStripeWorkers, ScharrHonorsRowRange) {
  constexpr size_t kSrcWidth = 7;
  constexpr size_t kSrcHeight = 6;
  constexpr size_t kSrcChannels = 1;
  constexpr size_t kDstWidth = kSrcWidth * kSrcChannels * 2;
  constexpr size_t kDstHeight = kSrcHeight;
  constexpr size_t kDstStride = kDstWidth * sizeof(int16_t);
  constexpr size_t kBegin = 1;
  constexpr size_t kEnd = 3;
  constexpr int16_t kUntouched = -12345;
  std::array<uint8_t, kSrcWidth * kSrcHeight> src = {};
  std::array<int16_t, kDstWidth * kDstHeight> expected = {};
  std::array<int16_t, kDstWidth * kDstHeight> actual = {};
  for (size_t index = 0; index < src.size(); ++index) {
    src[index] = static_cast<uint8_t>((index * index + 17 * index + 3) % 251);
  }
  actual.fill(kUntouched);
  auto expected_partial = actual;

  ASSERT_EQ(KLEIDICV_OK, kleidicv::scharr_interleaved_validate(
                             src.data(), kSrcWidth, kSrcWidth, kSrcHeight,
                             kSrcChannels, actual.data(), kDstStride));
  ASSERT_EQ(KLEIDICV_OK, kleidicv_scharr_interleaved_s16_u8(
                             src.data(), kSrcWidth, kSrcWidth, kSrcHeight,
                             kSrcChannels, expected.data(), kDstStride));
  ASSERT_EQ(KLEIDICV_OK,
            kleidicv_scharr_interleaved_stripe_s16_u8(
                src.data(), kSrcWidth, kSrcWidth, kSrcHeight, kSrcChannels,
                actual.data(), kDstStride, kBegin, kEnd));

  std::copy(expected.begin() + kDstWidth * kBegin,
            expected.begin() + kDstWidth * kEnd,
            expected_partial.begin() + kDstWidth * kBegin);
  EXPECT_EQ(expected_partial, actual);
}

}  // namespace

TEST(ScharrEmptyInput, RejectsInvalidImageWithoutWriting) {
  const uint8_t src[] = {7};
  int16_t gradient[] = {123};
  for (const auto& [width, height, channels] :
       {std::array<size_t, 3>{0, 0, 1},
        {0, 8, 1},
        {8, 0, 1},
        {8, 8, 0},
        {8, 8, KLEIDICV_MAXIMUM_CHANNEL_COUNT + 1},
        {8, 8, SIZE_MAX},
        {0, SIZE_MAX, 1},
        {SIZE_MAX, 0, 1}}) {
    SCOPED_TRACE(::testing::Message()
                 << width << 'x' << height << ", channels=" << channels);
    for (bool use_sme : {false, true}) {
      SCOPED_TRACE(use_sme);
      EXPECT_EQ(KLEIDICV_ERROR_RANGE,
                (use_sme ? kleidicv_scharr_interleaved_s16_u8_sme
                         : kleidicv_scharr_interleaved_s16_u8)(
                    src, 0, width, height, channels, gradient, 0));
      EXPECT_EQ(123, gradient[0]);
    }
  }
}
