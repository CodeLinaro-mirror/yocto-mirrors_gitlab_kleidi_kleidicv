// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "framework/array.h"
#include "framework/generator.h"
#include "framework/utils.h"
#include "kleidicv/dispatch.h"
#include "kleidicv/resize/resize_linear.h"

namespace {

class ResizeLinearTestBackendComparison final {
 public:
  void test_regression_values(size_t scale) {
    // Cover multiply-add contraction and differences in the evaluation order
    // of interpolation between the first and last rows.
    const float kValues[][2][2] = {{{205.48390197753906F, 178.02554321289062F},
                                    {86.76388549804688F, 39.647274017333984F}},
                                   {{6.766672134399414F, 50.7036018371582F},
                                    {165.7205352783203F, 138.9600830078125F}}};
    for (const auto& values : kValues) {
      SCOPED_TRACE(values[0][0]);
      test(
          2,
          [&](size_t row, size_t column) {
            return values[row % 2][column % 2];
          },
          scale);
    }
  }

  void test_random_values(size_t scale) {
    test(19,
         test::PseudoRandomNumberGeneratorFloatRange<float>{-1000.0F, 1000.0F},
         scale);
  }

 private:
  template <typename InputValues>
  static void test(size_t height, const InputValues& input_values,
                   size_t scale) {
    const size_t kVectorLength = test::Options::vector_lanes<float>();
    // Cover scalar-only, full-vector and tail paths. Interpolation needs
    // adjacent source columns, so include one extra input column.
    for (size_t width :
         {size_t{1}, size_t{2}, size_t{5}, size_t{6}, kVectorLength + 1,
          kVectorLength + 2, 3 * kVectorLength + 1, 3 * kVectorLength + 2}) {
      SCOPED_TRACE(width);
      for (auto [input_padding, output_padding] :
           {std::pair<size_t, size_t>{0, 0}, {7, 5}}) {
        SCOPED_TRACE(input_padding);
        test::Array2D<float> input{width, height, input_padding};
        ASSERT_TRUE(input.valid());
        // Start each layout with the same values, including the random seed.
        auto values = input_values;
        input.fill(values);
        compare_backends(input, output_padding, scale);
      }
    }
  }

  static void compare_backends(const test::Array2D<float>& input,
                               size_t output_padding, size_t scale) {
    static const std::array kBackends = {
        std::pair{"SVE2", &kleidicv::sve2::kleidicv_resize_linear_stripe_f32},
        std::pair{"SME", &kleidicv::sme::kleidicv_resize_linear_stripe_f32},
        std::pair{"SME2", &kleidicv::sme2::kleidicv_resize_linear_stripe_f32},
    };

    // Use Neon as the reference; equality to it compares all four backends.
    test::Array2D<float> reference{input.width() * scale,
                                   input.height() * scale};
    ASSERT_TRUE(reference.valid());
    ASSERT_EQ(KLEIDICV_OK,
              kleidicv::neon::kleidicv_resize_linear_stripe_f32(
                  input.data(), input.stride(), input.width(), input.height(),
                  0, input.height(), reference.data(), reference.stride(),
                  reference.width(), reference.height()));

    for (const auto& [name, function] : kBackends) {
      SCOPED_TRACE(name);
      test::Array2D<float> actual{reference.width(), reference.height(),
                                  output_padding};
      ASSERT_TRUE(actual.valid());
      actual.fill(42);
      ASSERT_EQ(KLEIDICV_OK,
                function(input.data(), input.stride(), input.width(),
                         input.height(), 0, input.height(), actual.data(),
                         actual.stride(), actual.width(), actual.height()));
      for (size_t row = 0; row < reference.height(); ++row) {
        EXPECT_EQ(0, std::memcmp(reference.at(row, 0), actual.at(row, 0),
                                 reference.width() * sizeof(float)))
            << "row " << row;
      }
    }
  }
};

class ResizeLinearComparisonTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!kleidicv::is_sve2_supported() || !kleidicv::is_sme_supported() ||
        !kleidicv::is_sme2_supported()) {
      GTEST_SKIP() << "Backend comparison requires SVE2, SME and SME2";
    }
  }
};

class ResizeLinearBackendComparison
    : public ResizeLinearComparisonTest,
      public testing::WithParamInterface<size_t> {};

TEST_P(ResizeLinearBackendComparison, RegressionValues) {
  ResizeLinearTestBackendComparison{}.test_regression_values(GetParam());
}

TEST_P(ResizeLinearBackendComparison, RandomValues) {
  ResizeLinearTestBackendComparison{}.test_random_values(GetParam());
}

INSTANTIATE_TEST_SUITE_P(ResizeLinear, ResizeLinearBackendComparison,
                         testing::Values(2, 4, 8));

class ResizeLinearU8HorizontalRounding : public ResizeLinearComparisonTest {
 protected:
  struct ResizeShape {
    size_t src_width, src_height;
    size_t dst_width, dst_height;
  };

  template <int kRatio, int kChannels, bool kUpsize>
  static void check_horizontal_rounding(ResizeShape shape, size_t src_x,
                                        std::array<uint8_t, 2> neighbors,
                                        size_t dst_x, uint8_t expected) {
    SCOPED_TRACE(::testing::Message()
                 << shape.src_width << "x" << shape.src_height << " to "
                 << shape.dst_width << "x" << shape.dst_height << ", channels "
                 << kChannels);
    // Identical source rows isolate horizontal rounding from vertical rounding.
    // Identical channels must give identical bytes across block boundaries.
    test::Array2D<uint8_t> src{shape.src_width * kChannels, shape.src_height};
    ASSERT_TRUE(src.valid());
    src.fill(0);
    for (size_t y = 0; y < shape.src_height; ++y) {
      for (size_t i = 0; i < neighbors.size(); ++i) {
        std::fill_n(src.at(y, (src_x + i) * kChannels), kChannels,
                    neighbors[i]);
      }
    }
    const auto run = [&](auto resize, test::Array2D<uint8_t>& output) {
      output.fill(255);
      return resize(src.data(), src.stride(), shape.src_width, shape.src_height,
                    0, shape.dst_height, output.data(), output.stride(),
                    shape.dst_width, shape.dst_height);
    };

    test::Array2D<uint8_t> reference{shape.dst_width * kChannels,
                                     shape.dst_height};
    ASSERT_TRUE(reference.valid());
    ASSERT_EQ(
        KLEIDICV_OK,
        run(kleidicv::neon::kleidicv_resize_generic_stripe_u8<kRatio, kChannels,
                                                              kUpsize>,
            reference));
    // Check the known rounding result before using Neon as the reference.
    for (size_t y = 0; y < shape.dst_height; ++y) {
      for (size_t c = 0; c < kChannels; ++c) {
        EXPECT_EQ(expected, *reference.at(y, dst_x * kChannels + c))
            << "Neon row " << y << ", channel " << c;
      }
    }

    test::Array2D<uint8_t> actual{reference.width(), reference.height()};
    ASSERT_TRUE(actual.valid());
    static const std::array kBackends = {
        std::pair{"SVE2", &kleidicv::sve2::kleidicv_resize_generic_stripe_u8<
                              kRatio, kChannels, kUpsize>},
        std::pair{"SME", &kleidicv::sme::kleidicv_resize_generic_stripe_u8<
                             kRatio, kChannels, kUpsize>},
        std::pair{"SME2", &kleidicv::sme2::kleidicv_resize_generic_stripe_u8<
                              kRatio, kChannels, kUpsize>},
    };
    for (const auto& [name, function] : kBackends) {
      SCOPED_TRACE(name);
      ASSERT_EQ(KLEIDICV_OK, run(function, actual));
      EXPECT_EQ_ARRAY2D(reference, actual);
    }
  }

  template <int kChannels>
  static void check_generic_u8_rounding() {
    // The absolute destination columns give Q15 weights 17183, 14457, 5462 and
    // 16384, respectively. Each pair of source bytes straddles a rounding tie
    // if the weight changes by one unit.
    check_horizontal_rounding<1, kChannels, true>({16, 5, 41, 9}, 14,
                                                  {237, 196}, 38, 216);
    check_horizontal_rounding<2, kChannels, true>({32, 5, 34, 9}, 24, {181, 62},
                                                  26, 128);
    check_horizontal_rounding<2, kChannels, false>({32, 9, 18, 5}, 18,
                                                   {171, 114}, 10, 161);
    check_horizontal_rounding<3, kChannels, false>({48, 9, 18, 5}, 27,
                                                   {187, 212}, 10, 200);
  }
};

TEST_F(ResizeLinearU8HorizontalRounding, AbsoluteColumn) {
  check_generic_u8_rounding<1>();
  check_generic_u8_rounding<2>();
  check_generic_u8_rounding<3>();
  check_generic_u8_rounding<4>();
}

TEST_F(ResizeLinearU8HorizontalRounding, OverlappingTail) {
  // RGB pixel 2 spans two eight-byte Neon blocks. In the single-channel case
  // the final block rewrites column 1.
  check_horizontal_rounding<2, 3, true>({6, 1, 7, 1}, 1, {0, 7}, 2, 4);
  check_horizontal_rounding<2, 1, false>({16, 1, 9, 1}, 2, {0, 3}, 1, 1);
}

TEST_F(ResizeLinearU8HorizontalRounding, RGBLookupCrossesThreeVectors) {
  // Packing 32 output bytes per block would put pixel 21 beyond three
  // 32-byte source vectors. Its exact source x is 63 + 21/64.
  check_horizontal_rounding<4, 3, false>({95, 1, 32, 1}, 63, {64, 128}, 21, 85);
}

}  // namespace
