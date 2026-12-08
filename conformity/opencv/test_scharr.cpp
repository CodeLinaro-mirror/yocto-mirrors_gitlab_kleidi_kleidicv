// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <vector>

#include "tests.h"

template <int Border = cv::BORDER_DEFAULT>
cv::Mat exec_scharr_interleaved(cv::Mat& input) {
  std::vector<cv::Mat> pyramid;
  if constexpr (Border == cv::BORDER_TRANSPARENT) {
    // Make a read from the unwritten halo reproducible.
    pyramid.emplace_back(input.rows + 6, input.cols + 6, input.type(),
                         cv::Scalar::all(255));
    pyramid.emplace_back();
  }
  cv::buildOpticalFlowPyramid(input, pyramid, cv::Size(3, 3), 0, true, Border);
  return pyramid[1].clone();
}

#if MANAGER
template <size_t Channels, int Border = cv::BORDER_DEFAULT>
bool test_scharr_interleaved(int index, RecreatedMessageQueue& request_queue,
                             RecreatedMessageQueue& reply_queue) {
  cv::RNG rng(0);

  for (size_t x = 1; x <= 16; ++x) {
    for (size_t y = 1; y <= 16; ++y) {
      cv::Mat input(x, y, CV_8UC(Channels));
      rng.fill(input, cv::RNG::UNIFORM, 0, 255);

      cv::Mat actual = exec_scharr_interleaved<Border>(input);
      cv::Mat expected = get_expected_from_subordinate(index, request_queue,
                                                       reply_queue, input);

      if (are_matrices_different<int16_t>(0, actual, expected)) {
        fail_print_matrices(x, y, input, actual, expected);
        return true;
      }
    }
  }

  return false;
}
#endif

std::vector<test>& scharr_interleaved_tests_get() {
  // clang-format off
  static std::vector<test> tests = {
    TEST("Scharr Interleaved, 1 channel", (test_scharr_interleaved<1>), exec_scharr_interleaved<>),
    TEST("Scharr Interleaved, 2 channel", (test_scharr_interleaved<2>), exec_scharr_interleaved<>),
    TEST("Scharr Interleaved, 3 channels", (test_scharr_interleaved<3>), exec_scharr_interleaved<>),
    TEST("Scharr Interleaved, 4 channels", (test_scharr_interleaved<4>), exec_scharr_interleaved<>),
    TEST("Scharr Interleaved, transparent border", (test_scharr_interleaved<3, cv::BORDER_TRANSPARENT>), exec_scharr_interleaved<cv::BORDER_TRANSPARENT>)
  };
  // clang-format on
  return tests;
}
