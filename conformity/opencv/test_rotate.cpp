// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <limits>
#include <vector>

#include "empty_input.h"
#include "opencv2/imgproc.hpp"
#include "tests.h"

template <int RotateCode, bool InPlace = false>
static cv::Mat exec_rotate(cv::Mat& input_mat) {
  if constexpr (InPlace) {
    cv::Mat result = input_mat.clone();
    cv::rotate(result, result, RotateCode);
    return result;
  }
  cv::Mat result;
  cv::rotate(input_mat, result, RotateCode);
  return result;
}

#if MANAGER
template <int RotateCode, typename TypeParam, size_t Channels,
          bool InPlace = false>
bool test_rotate(int index, RecreatedMessageQueue& request_queue,
                 RecreatedMessageQueue& reply_queue) {
  cv::RNG rng(0);

  for (size_t height = 1; height <= 16; ++height) {
    for (size_t width = 1; width <= 16; ++width) {
      cv::Mat input(height, width,
                    get_opencv_matrix_type<TypeParam, Channels>());
      rng.fill(input, cv::RNG::UNIFORM, std::numeric_limits<TypeParam>::min(),
               std::numeric_limits<TypeParam>::max());

      cv::Mat actual = exec_rotate<RotateCode, InPlace>(input);
      cv::Mat expected = get_expected_from_subordinate(index, request_queue,
                                                       reply_queue, input);

      if (are_matrices_different<TypeParam>(0, actual, expected)) {
        fail_print_matrices(input.rows, input.cols, input, actual, expected);
        return true;
      }
    }
  }

  return false;
}

bool test_rotate_180_large(int index, RecreatedMessageQueue& request_queue,
                           RecreatedMessageQueue& reply_queue) {
  // Packed three-channel flip uses threading at 320 * 240 pixels.
  // Odd dimensions also exercise the final row and column.
  cv::Mat input(241, 321, CV_8UC3);
  cv::RNG rng(0);
  rng.fill(input, cv::RNG::UNIFORM, 0, 256);

  cv::Mat actual = exec_rotate<cv::ROTATE_180>(input);
  cv::Mat expected =
      get_expected_from_subordinate(index, request_queue, reply_queue, input);

  return are_matrices_different<uint8_t>(0, actual, expected);
}
#endif

#define ROTATE_90_TEST(code, type, channels, label)           \
  TEST("Rotate " #code ", " #channels " channel (" label ")", \
       (test_rotate<cv::code, type, channels>), (exec_rotate<cv::code>))

#define ROTATE_180_TEST(type, channels, inplace, label)        \
  TEST("Rotate ROTATE_180, " #channels " channel (" label      \
       "), in-place=" #inplace,                                \
       (test_rotate<cv::ROTATE_180, type, channels, inplace>), \
       (exec_rotate<cv::ROTATE_180, inplace>))

static void empty_rotate(const cv::Mat& input, cv::Mat& output) {
  cv::rotate(input, output, cv::ROTATE_90_CLOCKWISE);
}

std::vector<test>& rotate_tests_get() {
  static std::vector<test> tests = {
      EMPTY_INPUT_TEST("rotate cv::ROTATE_90_CLOCKWISE", CV_8UC1,
                       exec_empty_input<empty_rotate>),
      EMPTY_INPUT_TEST("rotate cv::ROTATE_90_CLOCKWISE", CV_8UC3,
                       exec_empty_input<empty_rotate>),
      EMPTY_INPUT_TEST("rotate cv::ROTATE_90_CLOCKWISE", CV_8UC4,
                       exec_empty_input<empty_rotate>),
      EMPTY_INPUT_TEST("rotate cv::ROTATE_90_CLOCKWISE", CV_8SC1,
                       exec_empty_input<empty_rotate>),
      EMPTY_INPUT_TEST("rotate cv::ROTATE_90_CLOCKWISE", CV_16UC1,
                       exec_empty_input<empty_rotate>),
      EMPTY_INPUT_TEST("rotate cv::ROTATE_90_CLOCKWISE", CV_16SC1,
                       exec_empty_input<empty_rotate>),
      EMPTY_INPUT_TEST("rotate cv::ROTATE_90_CLOCKWISE", CV_32FC1,
                       exec_empty_input<empty_rotate>),

      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint8_t, 1, "U8"),
      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint8_t, 2, "U8"),
      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint8_t, 3, "U8"),
      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint8_t, 4, "U8"),
      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint16_t, 1, "U16"),
      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint16_t, 2, "U16"),
      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint16_t, 3, "U16"),
      ROTATE_90_TEST(ROTATE_90_CLOCKWISE, uint16_t, 4, "U16"),

      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint8_t, 1, "U8"),
      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint8_t, 2, "U8"),
      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint8_t, 3, "U8"),
      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint8_t, 4, "U8"),
      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint16_t, 1, "U16"),
      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint16_t, 2, "U16"),
      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint16_t, 3, "U16"),
      ROTATE_90_TEST(ROTATE_90_COUNTERCLOCKWISE, uint16_t, 4, "U16"),

      ROTATE_180_TEST(uint8_t, 1, false, "U8"),
      ROTATE_180_TEST(uint8_t, 1, true, "U8"),
      ROTATE_180_TEST(uint8_t, 2, false, "U8"),
      ROTATE_180_TEST(uint8_t, 2, true, "U8"),
      ROTATE_180_TEST(uint8_t, 3, false, "U8"),
      ROTATE_180_TEST(uint8_t, 3, true, "U8"),
      ROTATE_180_TEST(uint8_t, 4, false, "U8"),
      ROTATE_180_TEST(uint8_t, 4, true, "U8"),
      ROTATE_180_TEST(uint16_t, 1, false, "U16"),
      ROTATE_180_TEST(uint16_t, 1, true, "U16"),
      ROTATE_180_TEST(uint16_t, 2, false, "U16"),
      ROTATE_180_TEST(uint16_t, 2, true, "U16"),
      ROTATE_180_TEST(uint16_t, 3, false, "U16"),
      ROTATE_180_TEST(uint16_t, 3, true, "U16"),
      ROTATE_180_TEST(uint16_t, 4, false, "U16"),
      ROTATE_180_TEST(uint16_t, 4, true, "U16"),

      TEST("Rotate ROTATE_180, large 3 channel (U8)", test_rotate_180_large,
           (exec_rotate<cv::ROTATE_180>)),
  };
  return tests;
}
