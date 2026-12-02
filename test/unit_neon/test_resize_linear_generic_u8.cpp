// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "kleidicv/src/resize/resize_linear_generic_u8_neon.h"

// As the tests reuse internals of the implementations the tests are added to
// the production namespace
namespace kleidicv::neon::resize_linear_generic_u8 {

template <int kRatio, int kChannels, bool kUpsize>
void generator_test(size_t src_width, size_t dst_width) {
  constexpr size_t kStep = kVectorLength;
  constexpr size_t kHalfStep = kStep / 2;
  constexpr size_t kFullRead = kStep * kRatio;
  constexpr size_t kHalfRead =
      !kUpsize && (kRatio >= 3 || kChannels == 3) ? 2 * kStep : kStep;
  const size_t src_bytes = src_width * kChannels;
  const size_t dst_bytes = dst_width * kChannels;

  ResizeGenericU8Backend<kRatio, kChannels, kUpsize> backend{src_width,
                                                             dst_width};
  ASSERT_EQ(KLEIDICV_OK, backend.pack_horizontal_tables());

  auto check_block = [&](const auto& block, size_t start, size_t read_size) {
    constexpr size_t kLanes = sizeof(block.left_idx);
    ASSERT_GE(block.src_element_index, 0);
    ASSERT_LE(static_cast<size_t>(block.src_element_index) + read_size,
              src_bytes);
    for (size_t lane = 0; lane < kLanes; ++lane) {
      const size_t x = (start + lane) / kChannels;
      const size_t channel = (start + lane) % kChannels;
      // Compute the expected coordinates before applying the table's load base.
      const int64_t center_q16 = static_cast<int64_t>(
          ((2 * x + 1) * src_width * 32768 + dst_width / 2) / dst_width);
      const int64_t coordinate = center_q16 - 32768 + 1;
      const int64_t sx = coordinate >> 16;
      const auto last = static_cast<int64_t>(src_width - 1);
      const size_t left =
          std::clamp(sx, int64_t{0}, last) * kChannels + channel;
      const size_t right =
          std::clamp(sx + 1, int64_t{0}, last) * kChannels + channel;
      const uint16_t weight = static_cast<uint16_t>(coordinate) >> 1;

      EXPECT_EQ(left, block.src_element_index + block.left_idx[lane]) << x;
      EXPECT_EQ(right, block.src_element_index + block.right_idx[lane]) << x;
      EXPECT_EQ(weight, block.xfrac[lane]) << x;
      EXPECT_LT(block.left_idx[lane], read_size) << x;
      EXPECT_LT(block.right_idx[lane], read_size) << x;
    }
  };

  const size_t full_count =
      src_bytes >= kFullRead ? dst_bytes / (2 * kStep) * 2 : 0;
  ASSERT_EQ(full_count, backend.full_vector_count());
  for (size_t i = 0; i < full_count; ++i) {
    check_block(backend.full_vector_constants_array()[i], i * kStep, kFullRead);
  }

  const size_t remaining = dst_bytes - full_count * kStep;
  const size_t half_count = (remaining + kHalfStep - 1) / kHalfStep;
  ASSERT_EQ(half_count, backend.half_vector_count());
  for (size_t i = 0; i < half_count; ++i) {
    const auto& block = backend.half_vector_constants_array()[i];
    const size_t start =
        std::min(full_count * kStep + i * kHalfStep, dst_bytes - kHalfStep);
    ASSERT_EQ(start, block.dst_element_index);
    check_block(block, start, kHalfRead);
  }
}

}  // namespace kleidicv::neon::resize_linear_generic_u8

TEST(GenericResize_u8, rounding_div) {
  using kleidicv::neon::resize_linear_generic_u8::ResizeGenericU8Operation;
  EXPECT_EQ(1, ResizeGenericU8Operation::rounding_div(4, 5));
}

TEST(GenericResize_u8, q15_fraction_carry) {
  using kleidicv::neon::resize_linear_generic_u8::ResizeGenericU8Operation;
  int64_t coordinate =
      ResizeGenericU8Operation::aligned_scale(13888, 26548, 34717);
  EXPECT_EQ(0x297C0000, coordinate);
  EXPECT_EQ(0, ResizeGenericU8Operation::interpolation_fraction(coordinate));
  EXPECT_EQ(32767, ResizeGenericU8Operation::interpolation_fraction(0xFFFF));
}

TEST(GenericResize_u8_Generator, 1channel_r2_up_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 1, true>(16, 17);
}

TEST(GenericResize_u8_Generator, 1channel_r1_short_big) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 1, true>(16, 23);
}

TEST(GenericResize_u8_Generator, 1channel_r2_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 1, false>(29, 15);
}

TEST(GenericResize_u8_Generator, 1channel_r2_long) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 1, false>(33, 17);
}

TEST(GenericResize_u8_Generator, 1channel_r3_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<3, 1, false>(44, 15);
}

TEST(GenericResize_u8_Generator, 1channel_r3_long) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<3, 1, false>(49, 17);
}

TEST(GenericResize_u8_Generator, 2channels_r2_up_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, true>(9, 10);
}

TEST(GenericResize_u8_Generator, 2channels_r1_short_big) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 2, true>(9, 15);
}

TEST(GenericResize_u8_Generator, 2channels_r2_up_mid) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, true>(31, 32);
}

TEST(GenericResize_u8_Generator, 2channels_two_x_only_no_pullback) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, false>(63, 32);
}

TEST(GenericResize_u8_Generator, 2channels_two_x_only_with_pullback) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, false>(33, 32);
}

TEST(GenericResize_u8_Generator, 2channels_half_only_with_pullback) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, false>(17, 16);
}

TEST(GenericResize_u8_Generator, 2channels_long) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, false>(149,
                                                                        101);
}

TEST(GenericResize_u8_Generator, 2channels_r2_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, false>(13, 7);
}

TEST(GenericResize_u8_Generator, 2channels_r3_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<3, 2, false>(17, 7);
}

TEST(GenericResize_u8_Generator, 3channels_half_only_with_pullback) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<3, 3, false>(11, 5);
}

TEST(GenericResize_u8_Generator, 3channels_r2_up_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 3, true>(11, 12);
}

TEST(GenericResize_u8_Generator, 3channels_r1_short_big1) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 3, true>(7, 11);
}

TEST(GenericResize_u8_Generator, 3channels_r1_short_big2) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 3, true>(11, 17);
}

TEST(GenericResize_u8_Generator, 3channels_r1_short_big3) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 3, true>(12, 23);
}

TEST(GenericResize_u8_Generator, 3channels_r1_short_big4) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 3, true>(13, 23);
}

TEST(GenericResize_u8_Generator, 3channels_r1_mid1) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 3, true>(23, 35);
}

TEST(GenericResize_u8_Generator, 3channels_r1_mid2) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 3, true>(43, 71);
}

TEST(GenericResize_u8_Generator, 3channels_r1_long) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 3, true>(142,
                                                                       283);
}

TEST(GenericResize_u8_Generator, 3channels_r2_long) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 3, false>(149,
                                                                        101);
}

TEST(GenericResize_u8_Generator, 3channels_r3_short) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<3, 3, false>(11, 4);
}

TEST(GenericResize_u8_Generator, 3channels_r3_at_cutoff) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<3, 3, false>(70, 25);
}

TEST(GenericResize_u8_Generator, 3channels_r4_mid) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<4, 3, false>(17, 6);
}

TEST(GenericResize_u8_Generator, 3channels_r4_long1) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<4, 3, false>(32, 11);
}

TEST(GenericResize_u8_Generator, 3channels_r4_long2) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<4, 3, false>(98, 33);
}

TEST(GenericResize_u8_Generator, 2channels_extra_long) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 2, false>(1479,
                                                                        813);
}

TEST(GenericResize_u8_Generator, long_row_coordinate_precision) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<1, 1, true>(9697,
                                                                       11381);
}

TEST(GenericResize_u8_Generator, source_columns_beyond_16_bits) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 1, false>(65539,
                                                                        32771);
}

TEST(GenericResize_u8_Generator, 4channels_full_and_half) {
  kleidicv::neon::resize_linear_generic_u8::generator_test<2, 4, true>(17, 19);
}
