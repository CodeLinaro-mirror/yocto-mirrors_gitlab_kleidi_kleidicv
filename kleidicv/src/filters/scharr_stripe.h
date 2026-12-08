// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_SRC_FILTERS_SCHARR_STRIPE_H
#define KLEIDICV_SRC_FILTERS_SCHARR_STRIPE_H

#include <algorithm>
#include <cstdlib>
#include <memory>

#include "kleidicv/ctypes.h"
#include "kleidicv/types.h"

namespace KLEIDICV_TARGET_NAMESPACE {

// The vertical pass produces two temporary rows. Reserve
// one extra pixel at each end for the horizontal pass.
template <typename ScharrFilter>
static kleidicv_error_t scharr_stripe(const uint8_t *src, size_t src_stride,
                                      size_t src_width, size_t src_height,
                                      size_t channels, int16_t *dst,
                                      size_t dst_stride, size_t y_begin,
                                      size_t y_end) KLEIDICV_STREAMING {
  constexpr size_t kBorderPixels = 1;
  const size_t buffer_width = src_width + 2 * kBorderPixels;
  // Scalable interleaved tail stores can write extra lanes after the last
  // pixel.
  constexpr size_t kTailPaddingElements = KLEIDICV_TARGET_NEON ? 0 : 3;
  const size_t buffer_stride_elements =
      buffer_width * channels + kTailPaddingElements;
  std::unique_ptr<int16_t, decltype(&std::free)> deriv_storage(
      static_cast<int16_t *>(
          std::malloc(2 * buffer_stride_elements * sizeof(int16_t))),
      &std::free);
  if (!deriv_storage) {
    return KLEIDICV_ERROR_ALLOCATION;
  }

  Rows<int16_t> hori_deriv_buffer{
      deriv_storage.get(), buffer_stride_elements * sizeof(int16_t), channels};
  auto vert_deriv_buffer = hori_deriv_buffer.at(1);
  ScharrFilter vertical_pass(hori_deriv_buffer.at(0, kBorderPixels),
                             vert_deriv_buffer.at(0, kBorderPixels), src_width);
  ScharrFilter horizontal_pass(hori_deriv_buffer, vert_deriv_buffer,
                               buffer_width);
  Rows<int16_t> dst_rows{dst, dst_stride, channels * 2};

  for (size_t y = y_begin; y < y_end; ++y) {
    const size_t top_src_y =
        y > 0 ? y - 1 : std::min<size_t>(1, src_height - 1);
    const size_t bottom_src_y = y + 1 < src_height ? y + 1 : top_src_y;
    const uint8_t *src_row_ptrs[] = {src + top_src_y * src_stride,
                                     src + y * src_stride,
                                     src + bottom_src_y * src_stride};
    vertical_pass.process_vertical(
        IndirectRows<const uint8_t>{src_row_ptrs, src_stride, channels});
    // Buffer column 1 holds the first source pixel.
    const size_t left_reflected_col = src_width > 1 ? 2 : 1;
    const size_t right_reflected_col = src_width > 1 ? src_width - 1 : 1;
    const auto left_src = static_cast<ptrdiff_t>(left_reflected_col * channels);
    const auto right_src =
        static_cast<ptrdiff_t>(right_reflected_col * channels);
    const auto right_dst = static_cast<ptrdiff_t>((src_width + 1) * channels);
    for (ptrdiff_t channel = 0; channel < static_cast<ptrdiff_t>(channels);
         ++channel) {
      hori_deriv_buffer[channel] = hori_deriv_buffer[left_src + channel];
      vert_deriv_buffer[channel] = vert_deriv_buffer[left_src + channel];
      hori_deriv_buffer[right_dst + channel] =
          hori_deriv_buffer[right_src + channel];
      vert_deriv_buffer[right_dst + channel] =
          vert_deriv_buffer[right_src + channel];
    }
    horizontal_pass.process_horizontal(dst_rows.at(static_cast<ptrdiff_t>(y)));
  }
  return KLEIDICV_OK;
}

}  // namespace KLEIDICV_TARGET_NAMESPACE

#endif  // KLEIDICV_SRC_FILTERS_SCHARR_STRIPE_H
