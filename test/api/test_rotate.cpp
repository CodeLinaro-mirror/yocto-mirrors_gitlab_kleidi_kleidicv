// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "framework/array.h"
#include "framework/generator.h"
#include "kleidicv/config.h"
#include "kleidicv/kleidicv.h"

static constexpr kleidicv_rotate_mode_t kRotateModes[3]{
    KLEIDICV_ROTATE_90_CLOCKWISE, KLEIDICV_ROTATE_90_COUNTERCLOCKWISE,
    KLEIDICV_ROTATE_180};

class Rotate : public testing::TestWithParam<size_t> {
 public:
  void scalar_test(size_t padding) {
    size_t first_dim = test::Options::vector_lanes<uint8_t>() - 1;
    size_t second_dim = test::Options::vector_lanes<uint8_t>() + 1;
    // Exercise horizontal scalar path
    test(first_dim, second_dim, padding);
    test(second_dim, first_dim, padding);
  }

  void vector_test(size_t padding) {
    // Make at least two full vector passes
    size_t src_width = 2 * test::Options::vector_lanes<uint8_t>();
    // Set height to be different from width but still larger than vector_lanes
    size_t src_height = 3 * test::Options::vector_lanes<uint8_t>();
    test(src_width, src_height, padding);
  }

  void vector_plus_scalar_test(size_t padding) {
    size_t first_dim = 3 * test::Options::vector_lanes<uint8_t>() - 1;
    size_t second_dim = 3 * test::Options::vector_lanes<uint8_t>() - 1;
    test(first_dim, second_dim, padding);
    test(second_dim, first_dim, padding);
  }

 protected:
  template <typename ScalarType, size_t kChannels>
  void test_impl(size_t src_width, size_t src_height, size_t padding) const {
    const size_t element_size = sizeof(ScalarType) * kChannels;
    const size_t src_width_elements = src_width * kChannels;
    const size_t padding_elements = padding * kChannels;

    test::Array2D<ScalarType> source(src_width_elements, src_height,
                                     padding_elements, kChannels);
    test::PseudoRandomNumberGenerator<ScalarType> input_value_random_range;
    source.fill(input_value_random_range);

    for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
      const size_t dst_width =
          rotate_mode == KLEIDICV_ROTATE_180 ? src_width : src_height;
      const size_t dst_height =
          rotate_mode == KLEIDICV_ROTATE_180 ? src_height : src_width;
      const size_t dst_width_elements = dst_width * kChannels;
      test::Array2D<ScalarType> expected(dst_width_elements, dst_height,
                                         padding_elements, kChannels);
      test::Array2D<ScalarType> actual(dst_width_elements, dst_height,
                                       padding_elements, kChannels);

      calculate_expected(reinterpret_cast<const uint8_t *>(source.data()),
                         reinterpret_cast<uint8_t *>(expected.data()),
                         src_width, src_height, source.stride(),
                         expected.stride(), element_size, rotate_mode);

      ASSERT_EQ(KLEIDICV_OK,
                kleidicv_rotate(source.data(), source.stride(), src_width,
                                src_height, actual.data(), actual.stride(),
                                rotate_mode, element_size));

      if (src_width <= 100 && src_height <= 100 &&
          expected.compare_to(actual)) {
        std::cout << "source:\n";
        dump(&source);
        std::cout << "expected:\n";
        dump(&expected);
        std::cout << "actual:\n";
        dump(&actual);
      }

      EXPECT_EQ_ARRAY2D(expected, actual);

      if (rotate_mode == KLEIDICV_ROTATE_180) {
        auto in_place = source;
        ASSERT_EQ(
            KLEIDICV_OK,
            kleidicv_rotate(in_place.data(), in_place.stride(), src_width,
                            src_height, in_place.data(), in_place.stride(),
                            rotate_mode, element_size));
        EXPECT_EQ_ARRAY2D(expected, in_place);
      }
    }
  }

  void test(size_t src_width, size_t src_height, size_t padding) const {
    switch (GetParam()) {
      case sizeof(uint8_t):
        test_impl<uint8_t, 1>(src_width, src_height, padding);
        break;
      case sizeof(uint16_t):
        test_impl<uint16_t, 1>(src_width, src_height, padding);
        break;
      case sizeof(uint32_t):
        test_impl<uint32_t, 1>(src_width, src_height, padding);
        break;
      case sizeof(uint64_t):
        test_impl<uint64_t, 1>(src_width, src_height, padding);
        break;
      case sizeof(uint8_t) * 3:
        test_impl<uint8_t, 3>(src_width, src_height, padding);
        break;
      case sizeof(uint16_t) * 3:
        test_impl<uint16_t, 3>(src_width, src_height, padding);
        break;
      default:
        FAIL() << "Unsupported element size for rotate test.";
    }
  }

  void calculate_expected(const uint8_t *source, uint8_t *expected,
                          size_t src_width, size_t src_height,
                          size_t src_stride, size_t dst_stride,
                          size_t element_size,
                          kleidicv_rotate_mode_t rotate_mode) const {
    for (size_t i = 0; i < src_height; i++) {
      for (size_t j = 0; j < src_width; j++) {
        if (rotate_mode == KLEIDICV_ROTATE_90_CLOCKWISE) {
          // dst[j][src_height - i - 1] = src[i][j]
          memcpy(
              expected + j * dst_stride + (src_height - i - 1) * element_size,
              source + i * src_stride + j * element_size, element_size);
        } else if (rotate_mode == KLEIDICV_ROTATE_180) {
          // dst[src_height - i - 1][src_width - j - 1] = src[i][j]
          memcpy(expected + (src_height - i - 1) * dst_stride +
                     (src_width - j - 1) * element_size,
                 source + i * src_stride + j * element_size, element_size);
        } else {
          // dst[src_width - j - 1][i] = src[i][j]
          memcpy(expected + (src_width - j - 1) * dst_stride + i * element_size,
                 source + i * src_stride + j * element_size, element_size);
        }
      }
    }
  }
};

TEST_P(Rotate, ScalarNoPadding) { scalar_test(0); }

TEST_P(Rotate, VectorNoPadding) { vector_test(0); }

TEST_P(Rotate, ScalarWithPadding) { scalar_test(1); }

TEST_P(Rotate, VectorWithPadding) { vector_test(1); }

TEST_P(Rotate, VectorPlusScalarNoPadding) { vector_plus_scalar_test(0); }

TEST_P(Rotate, VectorPlusScalarWithPadding) { vector_plus_scalar_test(1); }

TEST_P(Rotate, NullPointer) {
  std::vector<uint8_t> src(1, 0);
  std::vector<uint8_t> dst(1, 0);
  size_t element_size = GetParam();
  for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
    test::test_null_args(kleidicv_rotate, src.data(), element_size, 1, 1,
                         dst.data(), element_size, rotate_mode, element_size);
  }
}

TEST_P(Rotate, BothPointersNull) {
  const size_t element_size = GetParam();
  for (auto function : {kleidicv_rotate, kleidicv_rotate_sme}) {
    for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
      EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
                function(nullptr, element_size, 1, 1, nullptr, element_size,
                         rotate_mode, element_size));
    }
  }
}

TEST_P(Rotate, ZeroImageSize) {
  std::vector<uint8_t> src(1, 0);
  std::vector<uint8_t> dst(1, 0);
  const size_t element_size = GetParam();
  for (auto function : {kleidicv_rotate, kleidicv_rotate_sme}) {
    for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
      for (size_t extent : {size_t{1}, size_t{128}}) {
        EXPECT_EQ(KLEIDICV_ERROR_RANGE,
                  function(src.data(), element_size, 0, extent, dst.data(),
                           element_size, rotate_mode, element_size));
        EXPECT_EQ(KLEIDICV_ERROR_RANGE,
                  function(src.data(), element_size, extent, 0, dst.data(),
                           element_size, rotate_mode, element_size));
      }
      EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
                function(nullptr, element_size, 0, 0, dst.data(), element_size,
                         rotate_mode, element_size));
    }
  }
}

TEST_P(Rotate, OversizeImage) {
  std::vector<uint8_t> src(1, 0);
  std::vector<uint8_t> dst(1, 0);
  size_t element_size = GetParam();
  for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
    EXPECT_EQ(KLEIDICV_ERROR_RANGE,
              kleidicv_rotate(src.data(), element_size,
                              KLEIDICV_MAX_IMAGE_PIXELS + 1, 1, dst.data(),
                              element_size, rotate_mode, element_size));
    EXPECT_EQ(
        KLEIDICV_ERROR_RANGE,
        kleidicv_rotate(src.data(), element_size, KLEIDICV_MAX_IMAGE_PIXELS,
                        KLEIDICV_MAX_IMAGE_PIXELS, dst.data(), element_size,
                        rotate_mode, element_size));
  }
}

TEST_P(Rotate, Misalignment) {
  size_t element_size = GetParam();
  if (element_size == 1 || element_size == 3) {
    // misalignment impossible
    return;
  }

  const size_t kBufSize = element_size * 10;
  std::vector<uint8_t> src(kBufSize, 0);
  std::vector<uint8_t> dst(kBufSize, 0);

  for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
    EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
              kleidicv_rotate(src.data() + 1, element_size, 1, 1, dst.data(),
                              element_size, rotate_mode, element_size));
    EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
              kleidicv_rotate(src.data(), element_size + 1, 1, 2, dst.data(),
                              element_size, rotate_mode, element_size));
    EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
              kleidicv_rotate(src.data(), element_size, 1, 1, dst.data() + 1,
                              element_size, rotate_mode, element_size));
    EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
              kleidicv_rotate(src.data(), 2 * element_size, 2, 2, dst.data(),
                              2 * element_size + 1, rotate_mode, element_size));
    // Ignore stride if there's only one row
    EXPECT_EQ(KLEIDICV_OK,
              kleidicv_rotate(src.data(), element_size + 1, 1, 1, dst.data(),
                              element_size, rotate_mode, element_size));
    EXPECT_EQ(KLEIDICV_OK,
              kleidicv_rotate(src.data(), element_size, 1, 1, dst.data(),
                              element_size + 1, rotate_mode, element_size));
  }
}

INSTANTIATE_TEST_SUITE_P(, Rotate, testing::Values(1, 2, 3, 4, 6, 8),
                         testing::PrintToStringParamName());

TEST(RotateNotImplemented, InPlace) {
  const size_t width = 1;
  const size_t height = 1;
  const size_t element_size = 1;
  const size_t stride = width * element_size;

  uint8_t source[width * height] = {};
  for (kleidicv_rotate_mode_t rotate_mode :
       {KLEIDICV_ROTATE_90_CLOCKWISE, KLEIDICV_ROTATE_90_COUNTERCLOCKWISE}) {
    ASSERT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
              kleidicv_rotate(source, stride, width, height, source, stride,
                              rotate_mode, element_size));
  }
}

TEST(RotateNotImplemented, InvalidMode) {
  const size_t width = 1;
  const size_t height = 1;
  const size_t element_size = 1;
  const size_t stride = width * element_size;
  const auto rotate_mode = static_cast<kleidicv_rotate_mode_t>(3);

  uint8_t source[width * height] = {};
  uint8_t dst[width * height] = {};
  ASSERT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
            kleidicv_rotate(source, stride, width, height, dst, stride,
                            rotate_mode, element_size));
}

TEST(RotateNotImplemented, ElementSize) {
  const size_t width = 1;
  const size_t height = 1;
  const size_t stride = 16;

  std::vector<uint8_t> source(stride * height, 0);
  std::vector<uint8_t> dst(stride * height, 0);
  for (auto rotate_fn : {kleidicv_rotate, kleidicv_rotate_sme}) {
    for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
      for (size_t element_size : {0U, 5U, 16U}) {
        ASSERT_EQ(KLEIDICV_ERROR_NOT_IMPLEMENTED,
                  rotate_fn(source.data(), stride, width, height, dst.data(),
                            stride, rotate_mode, element_size));
      }
    }
  }
}

TEST_P(Rotate, HalfTurnInPlaceStrideMismatch) {
  const size_t element_size = GetParam();
  std::vector<uint64_t> storage(8, 0);
  for (auto rotate_fn : {kleidicv_rotate, kleidicv_rotate_sme}) {
    EXPECT_EQ(KLEIDICV_ERROR_RANGE,
              rotate_fn(storage.data(), element_size, 1, 2, storage.data(),
                        2 * element_size, KLEIDICV_ROTATE_180, element_size));
  }
}

namespace {

TEST(RotateValidation, ErrorPrecedence) {
  uint8_t dst = 0;
  constexpr size_t kLargeWidth = static_cast<size_t>(KLEIDICV_MAX_IMAGE_PIXELS);
  alignas(uint16_t) std::array<uint8_t, 4> misaligned_storage{};
  void *misaligned_dst = misaligned_storage.data() + 1;

  for (auto function : {kleidicv_rotate, kleidicv_rotate_sme}) {
    EXPECT_EQ(KLEIDICV_ERROR_NULL_POINTER,
              function(nullptr, 1, kLargeWidth, 2, &dst, 1,
                       KLEIDICV_ROTATE_90_CLOCKWISE, 1));
    EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
              function(nullptr, sizeof(uint16_t), 1, 1, misaligned_dst,
                       sizeof(uint16_t), KLEIDICV_ROTATE_90_CLOCKWISE,
                       sizeof(uint16_t)));
  }
}

}  // namespace

TEST(RotateEmptyInput, RejectsEmptyImagesWithoutWriting) {
  const uint8_t src[] = {7};
  uint8_t dst[] = {42};
  for (const auto &[width, height] : {std::array<size_t, 2>{0, 0},
                                      {0, 8},
                                      {8, 0},
                                      {0, SIZE_MAX},
                                      {SIZE_MAX, 0}}) {
    for (auto function : {kleidicv_rotate, kleidicv_rotate_sme}) {
      for (kleidicv_rotate_mode_t rotate_mode : kRotateModes) {
        EXPECT_EQ(KLEIDICV_ERROR_RANGE,
                  function(src, 0, width, height, dst, 0, rotate_mode, 1));
        EXPECT_EQ(42, dst[0]);
      }
    }
  }
}
