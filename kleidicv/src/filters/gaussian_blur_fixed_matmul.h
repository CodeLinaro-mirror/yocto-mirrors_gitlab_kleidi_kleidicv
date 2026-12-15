// SPDX-FileCopyrightText: 2025 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_GAUSSIAN_BLUR_FIXED_MATMUL_H
#define KLEIDICV_GAUSSIAN_BLUR_FIXED_MATMUL_H

#include <arm_sme.h>
#include <arm_sve.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>

#include "gaussian_blur_fixed_sc.h"
#include "kleidicv/config.h"
#include "kleidicv/ctypes.h"
#include "kleidicv/filters/gaussian_blur.h"
#include "kleidicv/filters/sigma.h"
#include "kleidicv/sve2.h"
#include "kleidicv/types.h"
#include "kleidicv/utils.h"
#include "kleidicv/workspace/border_types.h"

namespace KLEIDICV_TARGET_NAMESPACE {

// Gaussian blur separates into two 1D convolutions. Express each as a matrix
// multiplication so that UMOPA can accumulate four input positions at a time.
//
// Consider a single channel away from image borders at a streaming vector
// length (SVL) of 256 bits. One vector holds 32 bytes and one ZA32 tile holds
// 8x8 accumulators. This example uses three taps to keep the matrices small.
// The implementation uses this path for supported kernel widths of seven and
// above with nonzero sigma. For weights [1, 2, 1] / 4, the fixed-point
// coefficients are k0 = 64, k1 = 128 and k2 = 64.
//
// Vertical pass: C (8x8) = LHS (8x12) x RHS (12x8).
// Xj contains eight adjacent pixels from source row row_start + j. The eight
// output rows need ten source rows. Padding to a multiple of four gives
// three panels of four rows, each contributing one UMOPA to this tile.
//
// clang-format off
// LHS:
// [k0 k1 k2  0 |  0  0  0  0 |  0  0  0  0]
// [ 0 k0 k1 k2 |  0  0  0  0 |  0  0  0  0]
// [ 0  0 k0 k1 | k2  0  0  0 |  0  0  0  0]
// [ 0  0  0 k0 | k1 k2  0  0 |  0  0  0  0]
// [ 0  0  0  0 | k0 k1 k2  0 |  0  0  0  0]
// [ 0  0  0  0 |  0 k0 k1 k2 |  0  0  0  0]
// [ 0  0  0  0 |  0  0 k0 k1 | k2  0  0  0]
// [ 0  0  0  0 |  0  0  0 k0 | k1 k2  0  0]
//
// RHS: [X-1 X0 X1 X2 | X3 X4 X5 X6 | X7 X8 X9 X10]^T
//
// C:
// [c00 c01 c02 c03 c04 c05 c06 c07]
// [c10 c11 c12 c13 c14 c15 c16 c17]
// [c20 c21 c22 c23 c24 c25 c26 c27]
// [c30 c31 c32 c33 c34 c35 c36 c37]
// [c40 c41 c42 c43 c44 c45 c46 c47]
// [c50 c51 c52 c53 c54 c55 c56 c57]
// [c60 c61 c62 c63 c64 c65 c66 c67]
// [c70 c71 c72 c73 c74 c75 c76 c77]
// clang-format on
//
// X9 and X10 are loaded but have zero coefficients. Let tij be cij after
// rounding, shifting right by 8 and narrowing to uint8_t. The vertical store
// reads four columns at a time, interleaves them into row order and writes
// two 32-byte records for this tile:
//
// clang-format off
// record 0, columns 0..3:
// [t00 t01 t02 t03 | t10 t11 t12 t13 |
//  t20 t21 t22 t23 | t30 t31 t32 t33 |
//  t40 t41 t42 t43 | t50 t51 t52 t53 |
//  t60 t61 t62 t63 | t70 t71 t72 t73]
//
// record 1, columns 4..7:
// [t04 t05 t06 t07 | t14 t15 t16 t17 |
//  t24 t25 t26 t27 | t34 t35 t36 t37 |
//  t44 t45 t46 t47 | t54 t55 t56 t57 |
//  t64 t65 t66 t67 | t74 t75 t76 t77]
// clang-format on
//
// The next ZA32 tile produces records 2 and 3 for columns 8..15. Call its
// narrowed values uij, where j = 0 denotes column 8. Together the four ZA32
// tiles produce eight records (256 bytes) for an 8-row by 32-column band.
//
// The horizontal pass loads each record as one vector containing four
// adjacent pixels from each of the eight rows. The first output tile uses
// records 0, 1 and 2. Its first output is centered on input column 1.
//
// clang-format off
// Horizontal pass: H (8x8) = LHS (8x12) x RHS (12x8).
//
// LHS:
// [t00 t01 t02 t03 | t04 t05 t06 t07 | u00 u01 u02 u03]
// [t10 t11 t12 t13 | t14 t15 t16 t17 | u10 u11 u12 u13]
// [t20 t21 t22 t23 | t24 t25 t26 t27 | u20 u21 u22 u23]
// [t30 t31 t32 t33 | t34 t35 t36 t37 | u30 u31 u32 u33]
// [t40 t41 t42 t43 | t44 t45 t46 t47 | u40 u41 u42 u43]
// [t50 t51 t52 t53 | t54 t55 t56 t57 | u50 u51 u52 u53]
// [t60 t61 t62 t63 | t64 t65 t66 t67 | u60 u61 u62 u63]
// [t70 t71 t72 t73 | t74 t75 t76 t77 | u70 u71 u72 u73]
//
// RHS:
// [k0  0  0  0  0  0  0  0]  // input column 0
// [k1 k0  0  0  0  0  0  0]  // input column 1
// [k2 k1 k0  0  0  0  0  0]  // input column 2
// [ 0 k2 k1 k0  0  0  0  0]  // input column 3
// [ 0  0 k2 k1 k0  0  0  0]  // input column 4
// [ 0  0  0 k2 k1 k0  0  0]  // input column 5
// [ 0  0  0  0 k2 k1 k0  0]  // input column 6
// [ 0  0  0  0  0 k2 k1 k0]  // input column 7
// [ 0  0  0  0  0  0 k2 k1]  // input column 8
// [ 0  0  0  0  0  0  0 k2]  // input column 9
// [ 0  0  0  0  0  0  0  0]  // input column 10
// [ 0  0  0  0  0  0  0  0]  // input column 11
// clang-format on
//
// For each record, one UMOPA multiplies its pixels by the corresponding
// kernel weights and adds the partial sums to H. The example shows one tile.
// The implementation accumulates into all four ZA tiles. For each output
// row, it reads eight values from each tile in left-to-right order, applies
// a rounding right shift by 8, narrows the results to uint8_t and stores
// 32 consecutive pixels in the destination row.

class GaussianBlurBorderInfo final {
 public:
  GaussianBlurBorderInfo(size_t length,
                         FixedBorderType border_type) KLEIDICV_STREAMING
      : length_{static_cast<ptrdiff_t>(length)},
        border_type_{border_type} {}

  KLEIDICV_FORCE_INLINE ptrdiff_t
  translate_index(ptrdiff_t raw_index) const KLEIDICV_STREAMING {
    if (0 <= raw_index && raw_index < length_) {
      return raw_index;
    }

    switch (border_type_) {
      case FixedBorderType::REPLICATE:
        return raw_index < 0 ? 0 : length_ - 1;
      case FixedBorderType::REFLECT:
        return reflect(raw_index, /*repeat_edge=*/true);
      case FixedBorderType::WRAP:
        return wrap(raw_index);
      case FixedBorderType::REVERSE:
        return reflect(raw_index, /*repeat_edge=*/false);
    }

    return 0;  // GCOVR_EXCL_LINE
  }

 private:
  KLEIDICV_FORCE_INLINE ptrdiff_t
  wrap(ptrdiff_t raw_index) const KLEIDICV_STREAMING {
    ptrdiff_t result = raw_index % length_;
    return result < 0 ? result + length_ : result;
  }

  KLEIDICV_FORCE_INLINE ptrdiff_t
  reflect(ptrdiff_t raw_index, bool repeat_edge) const KLEIDICV_STREAMING {
    ptrdiff_t period = repeat_edge ? 2 * length_ : 2 * (length_ - 1);
    ptrdiff_t index = raw_index % period;
    if (index < 0) {
      index += period;
    }

    if (repeat_edge) {
      return index < length_ ? index : period - index - 1;
    }
    return index < length_ ? index : period - index;
  }

  ptrdiff_t length_;
  FixedBorderType border_type_;
};

template <size_t KernelSize, size_t Channels>
class GaussianBlurMatmul {
 public:
  using SourceType = uint8_t;
  using BufferType = uint8_t;
  using DestinationType = uint8_t;

  static constexpr size_t kKernelSize = KernelSize;
  static constexpr size_t kBorderSize = KernelSize / 2;
  static constexpr size_t kKernelIterationStep = 4;

  // A panel contains four input positions for every output. Advancing the row
  // index by four with this stride advances by one full panel: 4 * svcntsw()
  // bytes.
  explicit GaussianBlurMatmul(const uint8_t *half_kernel,
                              uint8_t *kernel_buffer,
                              svuint8_t &conversion_index) KLEIDICV_STREAMING
      : kernel_(build_full_kernel(half_kernel)),
        kernel_panels_{kernel_buffer, svcntsw()},
        svqrshr_wrapper_{conversion_index} {
    build_kernel_panels(kernel_buffer);
  }

  KLEIDICV_NEW_ZA void process(Rows<const SourceType> src_rows,
                               Rows<SourceType> packed_buffer_rows,
                               Rows<DestinationType> dst_rows, Rectangle rect,
                               size_t y_begin, size_t y_end,
                               FixedBorderType border_type) KLEIDICV_STREAMING {
    // gaussian_blur_is_implemented guarantees both dimensions are at least
    // KernelSize - 1, so each dimension contains both complete borders.
    const Rectangle padded_rect{rect.width() + 2 * kBorderSize,
                                rect.height() + 2 * kBorderSize};
    const GaussianBlurBorderInfo horizontal_border{rect.width(), border_type};
    const GaussianBlurBorderInfo vertical_border{rect.height(), border_type};

    svzero_za();
    const size_t row_step = svcntw();
    const ptrdiff_t input_span =
        static_cast<ptrdiff_t>(row_step + kKernelSize - 1);
    const ptrdiff_t rounded_input_span = static_cast<ptrdiff_t>(
        align_up(static_cast<size_t>(input_span), kKernelIterationStep));
    const ptrdiff_t vertical_border_padding =
        static_cast<ptrdiff_t>(rect.height()) +
        static_cast<ptrdiff_t>(kBorderSize) + 1 - rounded_input_span;
    const size_t vertical_borderless_end =
        vertical_border_padding < 0 ? 0 : vertical_border_padding;
    size_t horizontal_borderless_end = 0;
    if constexpr (Channels == 4) {
      const ptrdiff_t horizontal_border_padding =
          static_cast<ptrdiff_t>(rect.width()) +
          static_cast<ptrdiff_t>(kBorderSize) + 1 - rounded_input_span;
      horizontal_borderless_end =
          horizontal_border_padding < 0 ? 0 : horizontal_border_padding;
    }

    for (size_t row_start = y_begin; row_start < y_end; row_start += row_step) {
      const size_t rows = std::min(row_step, y_end - row_start);
      // Select the border specialization once for the whole row band. The
      // interior panel loop contains no runtime border check.
      if (row_start < kBorderSize || row_start >= vertical_borderless_end) {
        vertical_process<true>(src_rows, packed_buffer_rows, rect, padded_rect,
                               row_start, input_span, vertical_border);
      } else {
        vertical_process<false>(src_rows, packed_buffer_rows, rect, padded_rect,
                                row_start, input_span, vertical_border);
      }

      horizontal_process(packed_buffer_rows, dst_rows, rect, padded_rect,
                         row_start, rows, horizontal_borderless_end, input_span,
                         horizontal_border);
    }
  }

 private:
  // Pass orchestration.
  template <bool EnableBorderTranslation>
  void vertical_process(
      Rows<const SourceType> src_rows, Rows<BufferType> dst_rows,
      Rectangle rect, Rectangle padded_rect, size_t row_start,
      ptrdiff_t input_span,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const size_t col_step = svcntb();
    const size_t elements_per_row = rect.width() * Channels;
    auto *record_ptr = &dst_rows[0];
    size_t record_phase = 0;
    size_t chunks_remaining = vertical_chunk_count(rect.width());
    svuint8_t first_chunk = svdup_u8(0);
    svuint8_t second_chunk = svdup_u8(0);

    for (size_t col = 0; col < elements_per_row; col += col_step) {
      const svbool_t pred_col = svwhilelt_b8_u64(col, elements_per_row);
      Rows<const SourceType> src_col{&src_rows[static_cast<ptrdiff_t>(col)],
                                     src_rows.stride()};
      vertical_accumulate<EnableBorderTranslation>(
          src_col, padded_rect, row_start, input_span, pred_col, border_info);

      vertical_store<0>(dst_rows, col, record_ptr, record_phase, first_chunk,
                        second_chunk, chunks_remaining);
      vertical_store<1>(dst_rows, col, record_ptr, record_phase, first_chunk,
                        second_chunk, chunks_remaining);
      vertical_store<2>(dst_rows, col, record_ptr, record_phase, first_chunk,
                        second_chunk, chunks_remaining);
      vertical_store<3>(dst_rows, col, record_ptr, record_phase, first_chunk,
                        second_chunk, chunks_remaining);
      svzero_za();
    }

    // Only C3 can leave a partial packed record after the final ZA tile.
    if constexpr (Channels == 3) {
      const svuint8_t zero = svdup_u8(0);
      while (chunks_remaining != 0) {
        vertical_store_chunk(dst_rows, record_ptr, record_phase, first_chunk,
                             second_chunk, zero);
        --chunks_remaining;
      }
    }
  }

  void horizontal_process(
      Rows<const SourceType> packed_rows, Rows<DestinationType> dst_rows,
      Rectangle rect, Rectangle padded_rect, size_t row_start, size_t rows,
      size_t borderless_end, ptrdiff_t input_span,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    if constexpr (Channels <= 3) {
      size_t col = 0;
      size_t col_step = 0;
      if constexpr (Channels == 1) {
        col_step = svcntb();
        horizontal_packed_path<true>(packed_rows, dst_rows, col, row_start,
                                     rows, kBorderSize, input_span,
                                     border_info);
      } else {
        constexpr size_t kOutputBlocks = 4 / Channels;
        col_step = kOutputBlocks * svcntw();
        for (; col < kBorderSize; col += col_step) {
          horizontal_packed_path<true>(packed_rows, dst_rows, col, row_start,
                                       rows, kBorderSize, input_span,
                                       border_info);
        }
      }

      col = kBorderSize;
      for (; col + col_step + kBorderSize <= rect.width(); col += col_step) {
        horizontal_packed_path<false>(packed_rows, dst_rows, col, row_start,
                                      rows, rect.width(), input_span,
                                      border_info);
      }
      for (; col < rect.width(); col += col_step) {
        horizontal_packed_path<true>(packed_rows, dst_rows, col, row_start,
                                     rows, rect.width(), input_span,
                                     border_info);
      }
    } else {
      const size_t col_step = svcntw();

      size_t col = 0;
      for (; col < kBorderSize; col += col_step) {
        horizontal_four_channel_path<true>(packed_rows, dst_rows, rect,
                                           padded_rect, col, row_start, rows,
                                           input_span, border_info);
      }
      for (; col < borderless_end; col += col_step) {
        horizontal_four_channel_path<false>(packed_rows, dst_rows, rect,
                                            padded_rect, col, row_start, rows,
                                            input_span, border_info);
      }
      for (; col < rect.width(); col += col_step) {
        horizontal_four_channel_path<true>(packed_rows, dst_rows, rect,
                                           padded_rect, col, row_start, rows,
                                           input_span, border_info);
      }
    }
  }

  template <bool EnableBorderTranslation>
  KLEIDICV_FORCE_INLINE void horizontal_packed_path(
      Rows<const SourceType> packed_rows, Rows<DestinationType> dst_rows,
      size_t col_start, size_t row_start, size_t rows, size_t col_end,
      ptrdiff_t input_span,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    if constexpr (Channels == 1) {
      horizontal_single_channel_path<EnableBorderTranslation>(
          packed_rows, dst_rows, col_start, row_start, rows, col_end,
          input_span, border_info);
    } else if constexpr (EnableBorderTranslation) {
      horizontal_planar_packed_border_path(packed_rows, dst_rows, col_start,
                                           row_start, rows, col_end, input_span,
                                           border_info);
    } else {
      horizontal_planar_packed_interior_path(packed_rows, dst_rows, col_start,
                                             row_start, rows, col_end,
                                             input_span);
    }
  }

  // Per-layout path controllers.
  template <bool EnableBorderTranslation>
  void vertical_accumulate(
      Rows<const SourceType> src_rows, Rectangle padded_rect, size_t row_start,
      ptrdiff_t input_span, svbool_t pred_col,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const ptrdiff_t source_row =
        static_cast<ptrdiff_t>(row_start) - kBorderSize;
    ptrdiff_t input_span_end = input_span;
    if constexpr (EnableBorderTranslation) {
      const ptrdiff_t padded_height =
          static_cast<ptrdiff_t>(padded_rect.height());
      input_span_end = std::min(
          input_span,
          padded_height - static_cast<ptrdiff_t>(kBorderSize) - source_row);
    }

    // Accumulate four source rows per kernel panel. At 512 bits with
    // KernelSize 7, panel_input_offset visits 0, 4, ..., 20: six panels in all.
    // When all panels are accumulated, ZA tiles 0-3 together contain the
    // ordinary vertical convolution for 16 output rows by 64 columns.
    for (ptrdiff_t panel_input_offset = 0; panel_input_offset < input_span_end;
         panel_input_offset += kKernelIterationStep) {
      vertical_accumulate_panel<EnableBorderTranslation>(
          panel_input_offset, source_row, pred_col, src_rows, border_info);
    }
  }

  template <bool EnableBorderTranslation>
  void horizontal_single_channel_path(
      Rows<const SourceType> packed_rows, Rows<DestinationType> dst_rows,
      size_t col_start, size_t row_start, size_t rows, size_t col_end,
      ptrdiff_t input_span,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const ptrdiff_t source_col =
        static_cast<ptrdiff_t>(col_start) - kBorderSize;
    if constexpr (EnableBorderTranslation) {
      for (ptrdiff_t panel_input_offset = 0; panel_input_offset < input_span;
           panel_input_offset += kKernelIterationStep) {
        horizontal_single_channel_accumulate_border(
            panel_input_offset, source_col, packed_rows, border_info);
      }
    } else {
      horizontal_single_channel_accumulate_interior(input_span, source_col,
                                                    packed_rows);
    }

    horizontal_store<EnableBorderTranslation>(dst_rows, col_start, row_start,
                                              rows, col_end);
    svzero_za();
  }

  KLEIDICV_ATTR_NOINLINE void horizontal_planar_packed_border_path(
      Rows<const SourceType> packed_rows, Rows<DestinationType> dst_rows,
      size_t col_start, size_t row_start, size_t rows, size_t col_end,
      ptrdiff_t input_span,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const ptrdiff_t source_col =
        static_cast<ptrdiff_t>(col_start) - kBorderSize;
    for (ptrdiff_t panel_input_offset = 0; panel_input_offset < input_span;
         panel_input_offset += kKernelIterationStep) {
      horizontal_planar_packed_accumulate_border(panel_input_offset, source_col,
                                                 packed_rows, border_info);
    }

    horizontal_store<true>(dst_rows, col_start, row_start, rows, col_end);
    svzero_za();
  }

  void horizontal_planar_packed_interior_path(
      Rows<const SourceType> packed_rows, Rows<DestinationType> dst_rows,
      size_t col_start, size_t row_start, size_t rows, size_t col_end,
      ptrdiff_t input_span) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const ptrdiff_t source_col =
        static_cast<ptrdiff_t>(col_start) - kBorderSize;
    horizontal_planar_packed_accumulate_interior(input_span, source_col,
                                                 packed_rows);
    horizontal_store<false>(dst_rows, col_start, row_start, rows, col_end);
    svzero_za();
  }

  template <bool EnableBorderTranslation>
  void horizontal_four_channel_path(
      Rows<const SourceType> packed_rows, Rows<DestinationType> dst_rows,
      Rectangle rect, Rectangle padded_rect, size_t col_start, size_t row_start,
      size_t rows, ptrdiff_t input_span,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const ptrdiff_t source_col =
        static_cast<ptrdiff_t>(col_start) - kBorderSize;
    ptrdiff_t input_span_end = input_span;
    if constexpr (EnableBorderTranslation) {
      const ptrdiff_t padded_width =
          static_cast<ptrdiff_t>(padded_rect.width());
      input_span_end = std::min(
          input_span,
          padded_width - static_cast<ptrdiff_t>(kBorderSize) - source_col);
    }

    for (ptrdiff_t panel_input_offset = 0; panel_input_offset < input_span_end;
         panel_input_offset += kKernelIterationStep) {
      horizontal_four_channel_accumulate_panel<EnableBorderTranslation>(
          panel_input_offset, source_col, packed_rows, border_info);
    }

    horizontal_store<EnableBorderTranslation>(dst_rows, col_start, row_start,
                                              rows, rect.width());
    svzero_za();
  }

  // Packed input loaders used by border paths.
  KLEIDICV_FORCE_INLINE svuint8_t load_single_channel_packed_column(
      Rows<const SourceType> packed_rows,
      size_t col) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const size_t record = col / kKernelIterationStep;
    const svuint8_t packed = svld1_u8(
        svptrue_b8(), &packed_rows.at(static_cast<ptrdiff_t>(record))[0]);
    const uint8_t lane = static_cast<uint8_t>(col % kKernelIterationStep);
    return svtbl_u8(packed, svindex_u8(lane, kKernelIterationStep));
  }

  // Keep the comparatively large border gather out of the main process body,
  // but share ZA so the call does not save and restore accumulator state.
  KLEIDICV_ATTR_NOINLINE svuint8_t load_translated_single_channel_group(
      Rows<const SourceType> packed_rows, ptrdiff_t raw_col,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const size_t col0 =
        static_cast<size_t>(border_info.translate_index(raw_col + 0));
    const size_t col1 =
        static_cast<size_t>(border_info.translate_index(raw_col + 1));
    const size_t col2 =
        static_cast<size_t>(border_info.translate_index(raw_col + 2));
    const size_t col3 =
        static_cast<size_t>(border_info.translate_index(raw_col + 3));
    const svuint8x4_t columns =
        svcreate4(load_single_channel_packed_column(packed_rows, col0),
                  load_single_channel_packed_column(packed_rows, col1),
                  load_single_channel_packed_column(packed_rows, col2),
                  load_single_channel_packed_column(packed_rows, col3));
    return svget4(svzip_wrapper(columns), 0);
  }

  // C2/C3 share this operation in their border loaders. The deliberately
  // out-of-line C1 loader keeps the same zip expression local.
  KLEIDICV_FORCE_INLINE svuint8_t
  pack_four_columns(svuint8_t col0, svuint8_t col1, svuint8_t col2,
                    svuint8_t col3) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    return svget4(svzip_wrapper(svcreate4(col0, col1, col2, col3)), 0);
  }

  KLEIDICV_FORCE_INLINE auto load_planar_packed_column(
      Rows<const SourceType> packed_rows,
      size_t col) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const size_t record = col / kKernelIterationStep;
    const auto *record_ptr =
        &packed_rows.at(static_cast<ptrdiff_t>(Channels * record))[0];
    const uint8_t lane = static_cast<uint8_t>(col % kKernelIterationStep);
    const svuint8_t indices = svindex_u8(lane, kKernelIterationStep);
    if constexpr (Channels == 2) {
      const svuint8x2_t channels = svld2_u8(svptrue_b8(), record_ptr);
      return svcreate2(svtbl_u8(svget2(channels, 0), indices),
                       svtbl_u8(svget2(channels, 1), indices));
    } else {
      const svuint8x3_t channels = svld3_u8(svptrue_b8(), record_ptr);
      return svcreate3(svtbl_u8(svget3(channels, 0), indices),
                       svtbl_u8(svget3(channels, 1), indices),
                       svtbl_u8(svget3(channels, 2), indices));
    }
  }

  KLEIDICV_FORCE_INLINE auto load_translated_planar_packed_group(
      Rows<const SourceType> packed_rows, ptrdiff_t raw_col,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const size_t col0 =
        static_cast<size_t>(border_info.translate_index(raw_col + 0));
    const size_t col1 =
        static_cast<size_t>(border_info.translate_index(raw_col + 1));
    const size_t col2 =
        static_cast<size_t>(border_info.translate_index(raw_col + 2));
    const size_t col3 =
        static_cast<size_t>(border_info.translate_index(raw_col + 3));
    const auto values0 = load_planar_packed_column(packed_rows, col0);
    const auto values1 = load_planar_packed_column(packed_rows, col1);
    const auto values2 = load_planar_packed_column(packed_rows, col2);
    const auto values3 = load_planar_packed_column(packed_rows, col3);

    if constexpr (Channels == 2) {
      return svcreate2(
          pack_four_columns(svget2(values0, 0), svget2(values1, 0),
                            svget2(values2, 0), svget2(values3, 0)),
          pack_four_columns(svget2(values0, 1), svget2(values1, 1),
                            svget2(values2, 1), svget2(values3, 1)));
    } else {
      return svcreate3(
          pack_four_columns(svget3(values0, 0), svget3(values1, 0),
                            svget3(values2, 0), svget3(values3, 0)),
          pack_four_columns(svget3(values0, 1), svget3(values1, 1),
                            svget3(values2, 1), svget3(values3, 1)),
          pack_four_columns(svget3(values0, 2), svget3(values1, 2),
                            svget3(values2, 2), svget3(values3, 2)));
    }
  }

  // UMOPA accumulation kernels.

  // The number of padding rows in the final four-row panel is:
  //
  //   align_up(svcntw() + KernelSize - 1, 4)
  //       - (svcntw() + KernelSize - 1)
  //
  // Since svcntw() is a multiple of four and KernelSize is odd, this is always
  // zero when KernelSize % 4 == 1 (9, 13, 17, 21, ...) and two when
  // KernelSize % 4 == 3 (7, 11, 15, 19, ...). Padded rows are loaded to keep
  // every UMOPA iteration uniform, but all matching coefficients are zero.
  // Non-border callers only use this path when the complete rounded block is
  // in bounds; border callers translate every row index to a valid source row.
  template <bool EnableBorderTranslation>
  void vertical_accumulate_panel(
      ptrdiff_t panel_input_offset, ptrdiff_t source_row, svbool_t pred_col,
      Rows<const SourceType> src_rows,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    // Kernel data is already prepared for use in build_kernel_panels.
    // No additional zip is needed.
    const svuint8_t kernel =
        svld1_u8(svptrue_b8(), &kernel_panels_.at(panel_input_offset)[0]);

    ptrdiff_t row0 = source_row + panel_input_offset + 0;
    ptrdiff_t row1 = source_row + panel_input_offset + 1;
    ptrdiff_t row2 = source_row + panel_input_offset + 2;
    ptrdiff_t row3 = source_row + panel_input_offset + 3;
    if constexpr (EnableBorderTranslation) {
      row0 = border_info.translate_index(row0);
      row1 = border_info.translate_index(row1);
      row2 = border_info.translate_index(row2);
      row3 = border_info.translate_index(row3);
    }

    const svuint8_t row_values0 = svld1_u8(pred_col, &src_rows.at(row0)[0]);
    const svuint8_t row_values1 = svld1_u8(pred_col, &src_rows.at(row1)[0]);
    const svuint8_t row_values2 = svld1_u8(pred_col, &src_rows.at(row2)[0]);
    const svuint8_t row_values3 = svld1_u8(pred_col, &src_rows.at(row3)[0]);

    // Reshape four row-major vectors into column-major four-byte groups.
    // Before zip:
    //   row_values0 = [r0c0 r0c1 ... r0c63]
    //   ...
    //   row_values3 = [r3c0 r3c1 ... r3c63]
    // After zip at 512 bits:
    //   row_values[0] = [r0c0  r1c0  r2c0  r3c0  ... columns 0-15]
    //   row_values[1] = [r0c16 r1c16 r2c16 r3c16 ... columns 16-31]
    //   row_values[2] = [r0c32 r1c32 r2c32 r3c32 ... columns 32-47]
    //   row_values[3] = [r0c48 r1c48 r2c48 r3c48 ... columns 48-63]
    //
    // The kernel has one four-byte group per output row. UMOPA takes the dot
    // product of every kernel group with every column group, so each ZA tile
    // accumulates 16 output rows by 16 columns.
    const svuint8x4_t row_values = svzip_wrapper(
        svcreate4(row_values0, row_values1, row_values2, row_values3));

    // For every output row o and column x, multiply the four pixel values by
    // the four matching kernel coefficients, sum them, and accumulate into ZA:
    //
    //   ZA[o][x] += sum(q=0..3, kernel_group[o][q] * pixel_group[x][q])
    //
    // Repeating this for every kernel panel completes the vertical filter.
    svmopa_za32_u8_m(0, svptrue_b8(), svptrue_b8(), kernel,
                     svget4(row_values, 0));
    svmopa_za32_u8_m(1, svptrue_b8(), svptrue_b8(), kernel,
                     svget4(row_values, 1));
    svmopa_za32_u8_m(2, svptrue_b8(), svptrue_b8(), kernel,
                     svget4(row_values, 2));
    svmopa_za32_u8_m(3, svptrue_b8(), svptrue_b8(), kernel,
                     svget4(row_values, 3));
  }

  void horizontal_single_channel_accumulate_interior(
      ptrdiff_t input_span, ptrdiff_t source_col,
      Rows<const SourceType> packed_rows) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const size_t source_record =
        static_cast<size_t>(source_col) / kKernelIterationStep;
    const size_t tile_record_step = svcntw() / kKernelIterationStep;
    const size_t packed_stride = packed_rows.stride();
    const auto *data0 =
        &packed_rows.at(static_cast<ptrdiff_t>(source_record))[0];
    const auto *data1 = data0 + tile_record_step * packed_stride;
    const auto *data2 = data1 + tile_record_step * packed_stride;
    const auto *data3 = data2 + tile_record_step * packed_stride;
    const auto *kernel_ptr = &kernel_panels_.at(0)[0];
    const size_t vector_step = svcntb();
    const svbool_t pg = svptrue_b8();

    for (ptrdiff_t panel_input_offset = 0; panel_input_offset < input_span;
         panel_input_offset += kKernelIterationStep) {
      const svuint8_t kernel_values = svld1_u8(pg, kernel_ptr);
      svmopa_za32_u8_m(0, pg, pg, svld1_u8(pg, data0), kernel_values);
      svmopa_za32_u8_m(1, pg, pg, svld1_u8(pg, data1), kernel_values);
      svmopa_za32_u8_m(2, pg, pg, svld1_u8(pg, data2), kernel_values);
      svmopa_za32_u8_m(3, pg, pg, svld1_u8(pg, data3), kernel_values);

      kernel_ptr += vector_step;
      data0 += vector_step;
      data1 += vector_step;
      data2 += vector_step;
      data3 += vector_step;
    }
  }

  void horizontal_planar_packed_accumulate_interior(
      ptrdiff_t input_span, ptrdiff_t source_col,
      Rows<const SourceType> packed_rows) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const size_t source_record =
        static_cast<size_t>(source_col) / kKernelIterationStep;
    const size_t packed_stride = packed_rows.stride();
    const auto *data =
        &packed_rows.at(static_cast<ptrdiff_t>(Channels * source_record))[0];
    [[maybe_unused]] const auto *second_block_data =
        data + Channels * (svcntw() / kKernelIterationStep) * packed_stride;
    const auto *kernel_ptr = &kernel_panels_.at(0)[0];
    const size_t vector_step = svcntb();
    const svbool_t pg = svptrue_b8();

    for (ptrdiff_t panel_input_offset = 0; panel_input_offset < input_span;
         panel_input_offset += kKernelIterationStep) {
      const svuint8_t kernel_values = svld1_u8(pg, kernel_ptr);
      if constexpr (Channels == 2) {
        const svuint8x2_t first_block = svld2_u8(pg, data);
        const svuint8x2_t second_block = svld2_u8(pg, second_block_data);
        svmopa_za32_u8_m(0, pg, pg, svget2(first_block, 0), kernel_values);
        svmopa_za32_u8_m(1, pg, pg, svget2(first_block, 1), kernel_values);
        svmopa_za32_u8_m(2, pg, pg, svget2(second_block, 0), kernel_values);
        svmopa_za32_u8_m(3, pg, pg, svget2(second_block, 1), kernel_values);
      } else {
        const svuint8x3_t channel_values = svld3_u8(pg, data);
        svmopa_za32_u8_m(0, pg, pg, svget3(channel_values, 0), kernel_values);
        svmopa_za32_u8_m(1, pg, pg, svget3(channel_values, 1), kernel_values);
        svmopa_za32_u8_m(2, pg, pg, svget3(channel_values, 2), kernel_values);
      }

      kernel_ptr += vector_step;
      data += Channels * packed_stride;
      if constexpr (Channels == 2) {
        second_block_data += Channels * packed_stride;
      }
    }
  }

  template <bool EnableBorderTranslation>
  void horizontal_four_channel_accumulate_panel(
      ptrdiff_t panel_input_offset, ptrdiff_t source_col,
      Rows<const SourceType> packed_rows,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    // Kernel data is already prepared for use in build_kernel_panels.
    // No additional zip is needed.
    const svuint8_t kernel =
        svld1_u8(svptrue_b8(), &kernel_panels_.at(panel_input_offset)[0]);

    const ptrdiff_t col0 = source_col + panel_input_offset + 0;
    const ptrdiff_t col1 = source_col + panel_input_offset + 1;
    const ptrdiff_t col2 = source_col + panel_input_offset + 2;
    const ptrdiff_t col3 = source_col + panel_input_offset + 3;
    svuint8x4_t columns;
    if constexpr (EnableBorderTranslation) {
      const svuint8_t column0 = svld1_u8(
          svptrue_b8(), &packed_rows.at(border_info.translate_index(col0))[0]);
      const svuint8_t column1 = svld1_u8(
          svptrue_b8(), &packed_rows.at(border_info.translate_index(col1))[0]);
      const svuint8_t column2 = svld1_u8(
          svptrue_b8(), &packed_rows.at(border_info.translate_index(col2))[0]);
      const svuint8_t column3 = svld1_u8(
          svptrue_b8(), &packed_rows.at(border_info.translate_index(col3))[0]);
      columns = svcreate4(column0, column1, column2, column3);
    } else {
      columns = svld1_u8_x4_wrapper(&packed_rows.at(col0)[0]);
    }

    columns = svzip_wrapper(columns);

    svmopa_za32_u8_m(0, svptrue_b8(), svptrue_b8(), svget4(columns, 0), kernel);
    svmopa_za32_u8_m(1, svptrue_b8(), svptrue_b8(), svget4(columns, 1), kernel);
    svmopa_za32_u8_m(2, svptrue_b8(), svptrue_b8(), svget4(columns, 2), kernel);
    svmopa_za32_u8_m(3, svptrue_b8(), svptrue_b8(), svget4(columns, 3), kernel);
  }

  void horizontal_single_channel_accumulate_border(
      ptrdiff_t panel_input_offset, ptrdiff_t source_col,
      Rows<const SourceType> packed_rows,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const svbool_t pg = svptrue_b8();
    const svuint8_t kernel =
        svld1_u8(pg, &kernel_panels_.at(panel_input_offset)[0]);
    const ptrdiff_t tile_step = static_cast<ptrdiff_t>(svcntw());
    const ptrdiff_t col0 = source_col + panel_input_offset;
    const ptrdiff_t col1 = col0 + tile_step;
    const ptrdiff_t col2 = col1 + tile_step;
    const ptrdiff_t col3 = col2 + tile_step;

    const svuint8_t data0 =
        load_translated_single_channel_group(packed_rows, col0, border_info);
    const svuint8_t data1 =
        load_translated_single_channel_group(packed_rows, col1, border_info);
    const svuint8_t data2 =
        load_translated_single_channel_group(packed_rows, col2, border_info);
    const svuint8_t data3 =
        load_translated_single_channel_group(packed_rows, col3, border_info);

    svmopa_za32_u8_m(0, pg, pg, data0, kernel);
    svmopa_za32_u8_m(1, pg, pg, data1, kernel);
    svmopa_za32_u8_m(2, pg, pg, data2, kernel);
    svmopa_za32_u8_m(3, pg, pg, data3, kernel);
  }

  void horizontal_planar_packed_accumulate_border(
      ptrdiff_t panel_input_offset, ptrdiff_t source_col,
      Rows<const SourceType> packed_rows,
      GaussianBlurBorderInfo border_info) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const svbool_t pg = svptrue_b8();
    const svuint8_t kernel =
        svld1_u8(pg, &kernel_panels_.at(panel_input_offset)[0]);
    const ptrdiff_t raw_col = source_col + panel_input_offset;
    if constexpr (Channels == 2) {
      const svuint8x2_t first_block = load_translated_planar_packed_group(
          packed_rows, raw_col, border_info);
      const svuint8x2_t second_block = load_translated_planar_packed_group(
          packed_rows, raw_col + static_cast<ptrdiff_t>(svcntw()), border_info);
      svmopa_za32_u8_m(0, pg, pg, svget2(first_block, 0), kernel);
      svmopa_za32_u8_m(1, pg, pg, svget2(first_block, 1), kernel);
      svmopa_za32_u8_m(2, pg, pg, svget2(second_block, 0), kernel);
      svmopa_za32_u8_m(3, pg, pg, svget2(second_block, 1), kernel);
    } else {
      const svuint8x3_t channels = load_translated_planar_packed_group(
          packed_rows, raw_col, border_info);
      svmopa_za32_u8_m(0, pg, pg, svget3(channels, 0), kernel);
      svmopa_za32_u8_m(1, pg, pg, svget3(channels, 1), kernel);
      svmopa_za32_u8_m(2, pg, pg, svget3(channels, 2), kernel);
    }
  }

  // Vertical intermediate-output helpers.
  KLEIDICV_FORCE_INLINE size_t vertical_chunk_count(size_t width)
      KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    if constexpr (Channels == 2 || Channels == 3) {
      const size_t record_count =
          align_up(width, kKernelIterationStep) / kKernelIterationStep;
      return Channels * record_count;
    }
    return 0;
  }

  template <size_t TileIndex>
  KLEIDICV_FORCE_INLINE void vertical_store(
      Rows<SourceType> packed_rows, size_t col_start, SourceType *&record_ptr,
      size_t &phase, svuint8_t &first, svuint8_t &second,
      size_t &chunks_remaining) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    if constexpr (Channels == 1 || Channels == 4) {
      // Each ZA tile holds 16 output rows by 16 byte-columns at 512 bits. Four
      // adjacent columns form either four C1 pixels or one complete C4 pixel.
      const size_t tile_col_start = col_start + TileIndex * svcntw();
      auto *packed_row = &packed_rows.at(
          static_cast<ptrdiff_t>(tile_col_start / kKernelIterationStep))[0];
      for (size_t tile_col = 0; tile_col < svcntw();
           tile_col += kKernelIterationStep) {
        svst1_u8(svptrue_b8(), packed_row,
                 read_vertical_chunk<TileIndex>(tile_col));
        packed_row += packed_rows.stride();
      }
    } else {
      vertical_store_records<TileIndex>(packed_rows, record_ptr, phase, first,
                                        second, chunks_remaining);
    }
  }

  template <size_t TileIndex>
  KLEIDICV_FORCE_INLINE void vertical_store_records(
      Rows<SourceType> packed_rows, SourceType *&record_ptr, size_t &phase,
      svuint8_t &first, svuint8_t &second,
      size_t &chunks_remaining) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    size_t tile_col = 0;

    // Complete a record carried from the preceding tile before entering
    // the branch-free full-record loop.
    if constexpr (Channels == 2) {
      if (phase != 0) {
        vertical_store_chunk(packed_rows, record_ptr, phase, first, second,
                             read_vertical_chunk<TileIndex>(tile_col));
        tile_col += kKernelIterationStep;
        --chunks_remaining;
      }
    } else {
      while (phase != 0 && tile_col < svcntw() && chunks_remaining != 0) {
        vertical_store_chunk(packed_rows, record_ptr, phase, first, second,
                             read_vertical_chunk<TileIndex>(tile_col));
        tile_col += kKernelIterationStep;
        --chunks_remaining;
      }
    }

    constexpr size_t kChunksPerRecord = Channels;
    constexpr size_t kColumnsPerRecord =
        kChunksPerRecord * kKernelIterationStep;
    while (tile_col + kColumnsPerRecord <= svcntw() &&
           chunks_remaining >= kChunksPerRecord) {
      vertical_store_record<TileIndex>(packed_rows, record_ptr, tile_col);
      tile_col += kColumnsPerRecord;
      chunks_remaining -= kChunksPerRecord;
    }

    if constexpr (Channels == 2) {
      if (tile_col < svcntw() && chunks_remaining != 0) {
        vertical_store_chunk(packed_rows, record_ptr, phase, first, second,
                             read_vertical_chunk<TileIndex>(tile_col));
        --chunks_remaining;
      }
    } else {
      while (tile_col < svcntw() && chunks_remaining != 0) {
        vertical_store_chunk(packed_rows, record_ptr, phase, first, second,
                             read_vertical_chunk<TileIndex>(tile_col));
        tile_col += kKernelIterationStep;
        --chunks_remaining;
      }
    }
  }

  template <size_t TileIndex>
  KLEIDICV_FORCE_INLINE void vertical_store_record(
      Rows<SourceType> packed_rows, SourceType *&record_ptr,
      size_t tile_col) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    const svuint8_t chunk0 = read_vertical_chunk<TileIndex>(tile_col);
    const svuint8_t chunk1 =
        read_vertical_chunk<TileIndex>(tile_col + kKernelIterationStep);
    if constexpr (Channels == 2) {
      vertical_store_record(packed_rows, record_ptr, chunk0, chunk1);
    } else {
      const svuint8_t chunk2 =
          read_vertical_chunk<TileIndex>(tile_col + 2 * kKernelIterationStep);
      vertical_store_record(packed_rows, record_ptr, chunk0, chunk1, chunk2);
    }
  }

  template <size_t TileIndex>
  KLEIDICV_FORCE_INLINE svuint8_t read_vertical_chunk(size_t tile_col)
      KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    svuint32x4_t values = svread_ver_za32_u32_vg4_wrapper<TileIndex>(
        static_cast<uint32_t>(tile_col));
    // C1-C3 need four adjacent columns per row. C4 already reads one channel
    // plane from each ZA slice, so it must keep the original order.
    if constexpr (Channels != 4) {
      values = svzip_wrapper(values);
    }
    return svqrshr_wrapper_.operator()<8>(values);
  }

  KLEIDICV_FORCE_INLINE void vertical_store_chunk(
      Rows<SourceType> packed_rows, SourceType *&record_ptr, size_t &phase,
      svuint8_t &first, svuint8_t &second,
      svuint8_t chunk) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    if (phase == 0) {
      first = chunk;
      phase = 1;
    } else if constexpr (Channels == 2) {
      vertical_store_record(packed_rows, record_ptr, first, chunk);
      phase = 0;
    } else if (phase == 1) {
      second = chunk;
      phase = 2;
    } else {
      vertical_store_record(packed_rows, record_ptr, first, second, chunk);
      phase = 0;
    }
  }

  KLEIDICV_FORCE_INLINE void vertical_store_record(
      Rows<SourceType> packed_rows, SourceType *&record_ptr, svuint8_t first,
      svuint8_t second) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    // Consecutive four-byte chunks contain four interleaved pixels for every
    // band row. A structured store turns them into the channel planes consumed
    // directly by the horizontal LD2/LD3 path.
    auto *store_ptr = reinterpret_cast<uint32_t *>(record_ptr);
    svst2_u32(
        svptrue_b32(), store_ptr,
        svcreate2(svreinterpret_u32_u8(first), svreinterpret_u32_u8(second)));
    record_ptr += 2 * packed_rows.stride();
  }

  KLEIDICV_FORCE_INLINE void vertical_store_record(
      Rows<SourceType> packed_rows, SourceType *&record_ptr, svuint8_t first,
      svuint8_t second, svuint8_t third) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    auto *store_ptr = reinterpret_cast<uint32_t *>(record_ptr);
    svst3_u32(
        svptrue_b32(), store_ptr,
        svcreate3(svreinterpret_u32_u8(first), svreinterpret_u32_u8(second),
                  svreinterpret_u32_u8(third)));
    record_ptr += 3 * packed_rows.stride();
  }

  // Horizontal final-output helpers.

  // Restore the row-major output layout represented by the four ZA tiles.
  // Every channel/layout choice is compile-time, so no channel branch reaches
  // the generated loop.
  template <bool EnableBorderTranslation>
  void horizontal_store(Rows<DestinationType> dst_rows, size_t col,
                        size_t row_start, size_t rows,
                        size_t col_end) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    svbool_t pg = svptrue_b8();
    if constexpr (Channels == 1) {
      if constexpr (EnableBorderTranslation) {
        pg = svwhilelt_b8_u64(col, col_end);
      }
    } else if constexpr (Channels == 3) {
      constexpr size_t kOutputBlocks = 4 / Channels;
      const size_t block_end =
          std::min<size_t>(col_end, col + kOutputBlocks * svcntw());
      pg = svwhilelt_b8_u64(Channels * col, Channels * block_end);
    } else {
      pg = svwhilelt_b8_u64(Channels * col, Channels * col_end);
    }

    svuint8_t interleave_indices;
    if constexpr (Channels == 3) {
      // To interleave three channel vectors, build svtbl indices in this
      // pattern: 0, SVL/4, SVL/2, 1, SVL/4 + 1, SVL/2 + 1, ...
      // This is the sequence (i % 3) * SVL / 4 + i / 3.
      const svuint8_t indices = svindex_u8(0, 1);
      // floor(i / 3) == ((i * 171) >> 8) >> 1 for every uint8_t i.
      // Keep both shifts in bytes so the calculation is valid at every
      // architectural streaming vector length.
      const svuint8_t indices_div3 =
          svlsr_n_u8_x(svptrue_b8(),
                       svmulh_u8_z(svptrue_b8(), indices,
                                   svdup_n_u8(static_cast<uint8_t>(171))),
                       1);
      const svuint8_t indices_mod3 =
          svsub_u8_z(svptrue_b8(), indices,
                     svmul_z(svptrue_b8(), svdup_u8(3), indices_div3));
      const uint8_t channel_plane_size =
          static_cast<uint8_t>(svcntb() / kKernelIterationStep);
      interleave_indices = svadd_z(
          svptrue_b8(), indices_div3,
          svmul_z(svptrue_b8(), svdup_u8(channel_plane_size), indices_mod3));
    }

    auto *dst_row = &dst_rows.at(static_cast<ptrdiff_t>(row_start),
                                 static_cast<ptrdiff_t>(col))[0];
    for (size_t row = 0; row < rows; ++row) {
      svuint8_t result;
      if constexpr (Channels == 1) {
        result = svqrshr_wrapper_.operator()<8>(read_za_row(row));
      } else if constexpr (Channels == 2) {
        const svuint32x4_t values = read_za_row(row);
        const svuint32x2_t first_block =
            svzip_wrapper(svcreate2(svget4(values, 0), svget4(values, 1)));
        const svuint32x2_t second_block =
            svzip_wrapper(svcreate2(svget4(values, 2), svget4(values, 3)));
        result = svqrshr_wrapper_.operator()<8>(
            svcreate4(svget2(first_block, 0), svget2(first_block, 1),
                      svget2(second_block, 0), svget2(second_block, 1)));
      } else if constexpr (Channels == 3) {
        result = svtbl(svqrshr_wrapper_.operator()<8>(read_za_row(row)),
                       interleave_indices);
      } else {
        result =
            svqrshr_wrapper_.operator()<8>(svzip_wrapper(read_za_row(row)));
      }
      svst1(pg, dst_row, result);
      dst_row += dst_rows.stride();
    }
  }

  KLEIDICV_FORCE_INLINE svuint32x4_t read_za_row(size_t row)
      KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
    // ZA32 tiles 0-3 at one row are consecutive slices in the ZA8 view.
    return svread_hor_za32_u32_x4_wrapper(static_cast<uint32_t>(row));
  }

  // Kernel construction helpers.
  static std::array<uint8_t, KernelSize> build_full_kernel(
      const uint8_t *half_kernel) KLEIDICV_STREAMING {
    constexpr size_t kHalfKernelSize = get_half_kernel_size(KernelSize);
    std::array<uint8_t, KernelSize> full_kernel{};

    for (size_t index = 0; index < kHalfKernelSize; ++index) {
      full_kernel[index] = half_kernel[index];
    }

    for (size_t index = kHalfKernelSize; index < KernelSize; ++index) {
      full_kernel[index] = half_kernel[KernelSize - 1 - index];
    }

    return full_kernel;
  }

  // Store the kernel's Toeplitz matrix in panel-major order. Each panel is one
  // vector containing one four-byte UMOPA group for every output position.
  void build_kernel_panels(uint8_t *kernel_buffer) KLEIDICV_STREAMING {
    constexpr size_t kInputPositionsPerPanel = kKernelIterationStep;
    const size_t output_count = svcntsw();
    const size_t input_span = output_count + kKernelSize - 1;
    const size_t aligned_input_span =
        align_up(input_span, kInputPositionsPerPanel);
    const size_t panel_count = aligned_input_span / kInputPositionsPerPanel;

    for (size_t panel = 0; panel < panel_count; ++panel) {
      auto *panel_buffer = kernel_buffer + panel * svcntsb();
      const size_t panel_input_start = panel * kInputPositionsPerPanel;

      for (size_t output = 0; output < output_count; ++output) {
        auto *output_group = panel_buffer + output * kInputPositionsPerPanel;

        for (size_t lane = 0; lane < kInputPositionsPerPanel; ++lane) {
          // Each panel covers four consecutive global input positions. For
          // panel p, lane q within that panel, and output position o:
          //
          //   q is in [0, 3]
          //   o is in [0, output_count)
          //   p is in [0, panel_count), where
          //     panel_count = align_up(output_count + KernelSize - 1, 4) / 4
          //
          // With a 512-bit vector and KernelSize 7, o is in [0, 15] and p is
          // in [0, 5]. The coefficient location is:
          //
          //   input_position = 4 * p + q
          //   kernel_index = input_position - o = 4 * p + q - o
          //
          // For KernelSize 7, panel 1, lane 2, output 3 gives kernel index
          // 4 * 1 + 2 - 3 = 3, so k3 is stored. Panel 0, lane 0, output 2
          // gives 4 * 0 + 0 - 2 = -2, so zero is stored. In general, store
          // kernel_[kernel_index] only when 0 <= kernel_index < kKernelSize;
          // otherwise this position is outside the shifted kernel and must
          // be zero.
          const ptrdiff_t input_position =
              static_cast<ptrdiff_t>(panel_input_start + lane);
          const ptrdiff_t kernel_index =
              input_position - static_cast<ptrdiff_t>(output);

          output_group[lane] =
              kernel_index >= 0 &&
                      kernel_index < static_cast<ptrdiff_t>(kKernelSize)
                  ? kernel_[static_cast<size_t>(kernel_index)]
                  : 0;
        }
      }
    }
  }

  const std::array<uint8_t, KernelSize> kernel_;
  Rows<const SourceType> kernel_panels_;
  SvqrshrWrapper svqrshr_wrapper_;
};

template <size_t KernelSize>
static KLEIDICV_FORCE_INLINE size_t compute_kernel_buffer_size()
    KLEIDICV_STREAMING {
  // Match the panel-major Toeplitz layout built by
  // GaussianBlurMatmul::build_kernel_panels.
  const size_t output_positions = svcntsw();
  constexpr size_t kInputPositionsPerPanel = 4;
  const size_t input_positions = output_positions + KernelSize - 1;
  const size_t aligned_input_positions =
      align_up(input_positions, kInputPositionsPerPanel);
  const size_t panel_count = aligned_input_positions / kInputPositionsPerPanel;
  return panel_count * svcntsb();
}

template <size_t Channels>
static KLEIDICV_FORCE_INLINE size_t compute_packed_buffer_size(size_t width)
    KLEIDICV_STREAMING {
  constexpr size_t kPixelsPerRecord = 4;
  if constexpr (Channels == 1) {
    // One vector stores four columns for an SVLW-row band. The vertical pass
    // writes complete SVLB-column tiles, including the final predicated tile.
    return (align_up(width, svcntsb()) / kPixelsPerRecord) * svcntsb();
  }

  if constexpr (Channels == 4) {
    // One vector stores all channels of one column for an SVLW-row band. The
    // vertical pass produces SVLW columns per block directly in this layout.
    return align_up(width, svcntsw()) * svcntsb();
  }

  // One C2/C3 record contains four adjacent pixels for an SVLW-row band. Its
  // channel vectors hold the operands in the layout consumed directly by
  // horizontal UMOPA.
  const size_t record_count =
      align_up(width, kPixelsPerRecord) / kPixelsPerRecord;
  return record_count * Channels * svcntsb();
}

using GaussianBlurWorkspaceAllocation =
    std::unique_ptr<uint8_t, decltype(&std::free)>;

template <size_t KernelSize, size_t Channels>
static kleidicv_error_t gaussian_blur_fixed_kernel_size(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    Rectangle rect, size_t y_begin, size_t y_end, float sigma,
    FixedBorderType border_type) KLEIDICV_STREAMING {
  constexpr size_t kHalfKernelSize = get_half_kernel_size(KernelSize);
  uint8_t half_kernel[kHalfKernelSize];
  bool success =
      generate_gaussian_half_kernel(half_kernel, kHalfKernelSize, sigma);
  if (!success) {
    Rows<const uint8_t> src_rows{src, src_stride, Channels};
    Rows<uint8_t> dst_rows{dst, dst_stride, Channels};
    CopyNonOverlappingRows<uint8_t>::copy_rows(
        Rectangle{rect.width(), y_end - y_begin},
        src_rows.at(static_cast<ptrdiff_t>(y_begin)),
        dst_rows.at(static_cast<ptrdiff_t>(y_begin)));
    return KLEIDICV_OK;
  }

  const size_t kernel_buffer_size = compute_kernel_buffer_size<KernelSize>();
  const size_t packed_buffer_size =
      compute_packed_buffer_size<Channels>(rect.width());
  const size_t workspace_alignment = svcntsb();
  const size_t allocation_size =
      kernel_buffer_size + packed_buffer_size + 2 * (workspace_alignment - 1);
  GaussianBlurWorkspaceAllocation workspace{
      reinterpret_cast<uint8_t *>(std::malloc(allocation_size)), &std::free};
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }

  // Keep vector loads and stores within streaming-vector-aligned regions.
  auto *kernel_buffer = align_up(workspace.get(), workspace_alignment);
  auto *packed_buffer =
      align_up(kernel_buffer + kernel_buffer_size, workspace_alignment);
  Rows<const uint8_t> src_rows{src, src_stride, Channels};
  Rows<uint8_t> dst_rows{dst, dst_stride, Channels};
  Rows<uint8_t> packed_buffer_rows{packed_buffer, svcntsb()};

  svuint8_t conversion_index;
  GaussianBlurMatmul<KernelSize, Channels> filter{half_kernel, kernel_buffer,
                                                  conversion_index};
  filter.process(src_rows, packed_buffer_rows, dst_rows, rect, y_begin, y_end,
                 border_type);
  return KLEIDICV_OK;
}

template <size_t Channels>
static kleidicv_error_t dispatch_kernel_size(
    size_t kernel_size, const uint8_t *src, size_t src_stride, uint8_t *dst,
    size_t dst_stride, Rectangle rect, size_t y_begin, size_t y_end,
    float sigma, FixedBorderType border_type) KLEIDICV_STREAMING {
  switch (kernel_size) {
    case 7:
      return gaussian_blur_fixed_kernel_size<7, Channels>(
          src, src_stride, dst, dst_stride, rect, y_begin, y_end, sigma,
          border_type);
    case 9:
      return gaussian_blur_fixed_kernel_size<9, Channels>(
          src, src_stride, dst, dst_stride, rect, y_begin, y_end, sigma,
          border_type);
    case 15:
      return gaussian_blur_fixed_kernel_size<15, Channels>(
          src, src_stride, dst, dst_stride, rect, y_begin, y_end, sigma,
          border_type);
    default:
      return gaussian_blur_fixed_kernel_size<21, Channels>(
          src, src_stride, dst, dst_stride, rect, y_begin, y_end, sigma,
          border_type);
  }
}

static kleidicv_error_t dispatch_channels(
    size_t kernel_size, const uint8_t *src, size_t src_stride, uint8_t *dst,
    size_t dst_stride, Rectangle rect, size_t y_begin, size_t y_end,
    size_t channels, float sigma,
    FixedBorderType border_type) KLEIDICV_STREAMING {
  switch (channels) {
    case 1:
      return dispatch_kernel_size<1>(kernel_size, src, src_stride, dst,
                                     dst_stride, rect, y_begin, y_end, sigma,
                                     border_type);
    case 2:
      return dispatch_kernel_size<2>(kernel_size, src, src_stride, dst,
                                     dst_stride, rect, y_begin, y_end, sigma,
                                     border_type);
    case 3:
      return dispatch_kernel_size<3>(kernel_size, src, src_stride, dst,
                                     dst_stride, rect, y_begin, y_end, sigma,
                                     border_type);
    default:
      return dispatch_kernel_size<4>(kernel_size, src, src_stride, dst,
                                     dst_stride, rect, y_begin, y_end, sigma,
                                     border_type);
  }
}

static kleidicv_error_t gaussian_blur_fixed_stripe_u8_sme2(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, float sigma_x, float sigma_y,
    FixedBorderType fixed_border_type) KLEIDICV_STREAMING {
  if (sigma_x == 0.0F || kernel_width < 7) {
    return gaussian_blur_fixed_stripe_u8_sc(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_width, kernel_height, sigma_x, sigma_y,
        fixed_border_type);
  }

  Rectangle rect{width, height};
  return dispatch_channels(kernel_width, src, src_stride, dst, dst_stride, rect,
                           y_begin, y_end, channels, sigma_x,
                           fixed_border_type);
}

}  // namespace KLEIDICV_TARGET_NAMESPACE

#endif  // KLEIDICV_GAUSSIAN_BLUR_FIXED_MATMUL_H
