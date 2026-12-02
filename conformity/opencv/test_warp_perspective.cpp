// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <limits>
#include <type_traits>
#include <vector>

#include "empty_input.h"
#include "opencv2/core/hal/interface.h"
#include "opencv2/imgproc/hal/interface.h"
#include "utils.h"

// clang-format off
double transform1[] = {
  0.8, 0.1, 2,
  0.1, 0.8, -2,
  0.001, 0.001, 1.7
};

// Division by zero
double transform2[] = {
    1, 0, 0,
    0, 1, 0,
    1.0 / 8, 1.0 / 4, -1
};

// Inverse mapping samples x - 0.5 or y - 0.5, including negative half ties.
double transform_half_x[] = {
    1, 0, 0.5,
    0, 1, 0,
    0, 0, 1
};
double transform_half_y[] = {
    1, 0, 0,
    0, 1, 0.5,
    0, 0, 1
};
// clang-format on

// BorderValue is interpreted as 1/1000, i.e. 500 for 0.5
template <class ScalarType, int Format, int Interpolation, int BorderMode,
          int BorderValue, int SelectedTransform>
cv::Mat exec_warp_perspective(cv::Mat& source_mat) {
  cv::Mat result(source_mat.rows, source_mat.cols, Format);
  double* transforms[] = {transform1, transform2, transform_half_x,
                          transform_half_y};
  cv::Mat M(3, 3, CV_64FC1, transforms[SelectedTransform]);
  cv::warpPerspective(source_mat, result, M, result.size(), Interpolation,
                      BorderMode, BorderValue / 1000.0);
  return result;
}

#if MANAGER
const int kMaxHeight = 16, kMaxWidth = 65;

template <class ScalarType, int Format, int Interpolation, int BorderMode,
          int BorderValue, int SelectedTransform>
bool test_warp_perspective(int index, RecreatedMessageQueue& request_queue,
                           RecreatedMessageQueue& reply_queue) {
  for (size_t w = 8; w <= kMaxWidth; w += 3) {
    for (size_t h = 8; h <= kMaxHeight; h += 4) {
      cv::Mat source_mat(h, w, Format);
      constexpr int kMaxVal = std::numeric_limits<ScalarType>::max();
      ScalarType tolerance;

      if constexpr (SelectedTransform == 2 || SelectedTransform == 3) {
        // For these special transforms use the same alternating source pattern
        // as the remap conformity tests.
        // Large differences between neighbours expose incorrect pixel
        // selection.
        for (size_t row = 0; row < h; ++row) {
          for (size_t column = 0; column < w; ++column) {
            size_t counter = row + column;
            source_mat.at<ScalarType>(row, column) =
                (counter % 2) ? kMaxVal : (counter % (kMaxVal + 1));
          }
        }
        tolerance = 0;
      } else {
        // Perspective calculation in float greatly amplifies any small errors
        // coming from precision innaccuracies, let it be Fused-Multiply-Add or
        // just the limitation of the single precision float. Taking the
        // fractional part of a value in the thousands' range decreases the
        // precision by 3 decimal digits, and the single precision float only
        // has 7 decimal digits. Doing a linear interpolation between 0 and 255
        // would decrease it even more, but ensuring that neighbouring pixels
        // have neighbouring values decreases this effect by more than 2 decimal
        // digits so it can be expected that the error won't be bigger than 1.
        for (size_t row = 0; row < h; ++row) {
          for (size_t column = 0; column < w; ++column) {
            source_mat.at<ScalarType>(row, column) = abs(
                static_cast<int>(row + column) % (2 * kMaxVal + 1) - kMaxVal);
          }
        }
        // For Constant borders, the neighbouring values cannot be ensured
        tolerance = BorderMode == cv::BORDER_CONSTANT ? 2 : 1;
      }

      cv::Mat actual_mat =
          exec_warp_perspective<ScalarType, Format, Interpolation, BorderMode,
                                BorderValue, SelectedTransform>(source_mat);
      cv::Mat expected_mat = get_expected_from_subordinate(
          index, request_queue, reply_queue, source_mat);
      bool success = !are_matrices_different<ScalarType>(tolerance, actual_mat,
                                                         expected_mat);
      if (!success) {
        fail_print_matrices(h, w, source_mat, actual_mat, expected_mat);
        return true;
      }
    }
  }
  return false;
}
#endif

static void empty_warp_perspective(const cv::Mat& input, cv::Mat& output) {
  cv::warpPerspective(input, output, cv::Mat::eye(3, 3, CV_64F),
                      cv::Size(4, 4));
}

std::vector<test>& warp_perspective_tests_get() {
  // clang-format off
  static std::vector<test> tests = {
      EMPTY_INPUT_TEST("warp_perspective", CV_8UC1, exec_empty_input<empty_warp_perspective>),

    TEST("WarpPerspectiveNearest uint8 replicate", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 0>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 0>)),
    TEST("WarpPerspectiveLinear uint8 replicate", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_REPLICATE, 0, 0>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_REPLICATE, 0, 0>)),
    TEST("WarpPerspectiveNearest uint8 constant", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 0>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 0>)),
    TEST("WarpPerspectiveNearest uint8 replicate half x", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 2>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 2>)),
    TEST("WarpPerspectiveNearest uint8 constant half x", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 2>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 2>)),
    TEST("WarpPerspectiveNearest uint8 replicate half y", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 3>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 3>)),
    TEST("WarpPerspectiveNearest uint8 constant half y", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 3>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 3>)),
    TEST("WarpPerspectiveLinear uint8 constant", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 200000, 0>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 200000, 0>)),
    TEST("WarpPerspectiveNearest uint8 replicate DivisionByZero", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 1>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_REPLICATE, 0, 1>)),
    TEST("WarpPerspectiveNearest uint8 constant DivisionByZero", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 1>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 200000, 1>)),
    TEST("WarpPerspectiveLinear uint8 replicate DivisionByZero", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_REPLICATE, 0, 1>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_REPLICATE, 0, 1>)),
    TEST("WarpPerspectiveLinear uint8 constant DivisionByZero", (test_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 200000, 1>), (exec_warp_perspective<uint8_t, CV_8UC1, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 200000, 1>)),
  };
  // clang-format on
  return tests;
}
