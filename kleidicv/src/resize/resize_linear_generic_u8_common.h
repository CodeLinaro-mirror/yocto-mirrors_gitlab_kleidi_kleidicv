// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_RESIZE_LINEAR_GENERIC_U8_COMMON_H
#define KLEIDICV_RESIZE_LINEAR_GENERIC_U8_COMMON_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>

#include "kleidicv/kleidicv.h"
#include "kleidicv/types.h"

namespace KLEIDICV_TARGET_NAMESPACE::resize_linear_generic_u8 {

//------------------------------------------------------
/// Generic uint8 linear downscaling and upscaling for 1-4 channels.
/// Supports horizontal scaling factors >= 1/3 and any vertical scaling factor.
/// Each stripe prepares its horizontal lookup tables once.
//------------------------------------------------------
class ResizeGenericU8Operation final {
 public:
  // Fixed-point coordinates
  // - Map pixel centers using (position + 0.5) * src_size / dst_size - 0.5.
  // - In Q16, half a pixel is 1 << 15.
  // - After rounding, shift right by 16 to get the source index.
  // - The low 16 bits hold the fraction. Its upper 15 bits give the Q15 weight.
  static constexpr ptrdiff_t kFixpBits = 16;
  static constexpr ptrdiff_t kFixpHalf = 1L << (kFixpBits - 1);
  static constexpr ptrdiff_t kInterpolationBits = 15;
  static constexpr ptrdiff_t kWeightShift = kFixpBits - kInterpolationBits;
  static constexpr uint32_t kFractionMask = (uint32_t{1} << kFixpBits) - 1;

  template <typename T = size_t>
  static T rounding_div(size_t numerator,
                        size_t denominator) KLEIDICV_STREAMING {
    return static_cast<T>((numerator + denominator / 2) / denominator);
  }

  // Coordinate of the destination pixel center in Q16, with half a Q15 step
  // added so that extracting the interpolation fraction rounds the weight.
  static int64_t aligned_scale(size_t position, size_t src_size,
                               size_t dst_size) KLEIDICV_STREAMING {
    return rounding_div<int64_t>(pixel_center_numerator(position, src_size),
                                 dst_size) +
           kCoordinateBias;
  }

  static uint16_t interpolation_fraction(int64_t coordinate)
      KLEIDICV_STREAMING {
    return static_cast<uint16_t>(coordinate) >> kWeightShift;
  }

  // Map each horizontal block from its absolute output position. Each lane
  // adds its quotient offset and a carry from the block's division remainder
  // so both backends round the coordinate identically.
  template <size_t kChannels, size_t kMaxLanes>
  struct HorizontalOffsets {
    struct Block {
      size_t source_base;
      size_t phase;
      int32_t relative_coordinate;
      uint32_t remainder;
    };

    // Repeat each pixel's quotient and carry threshold for its channels.
    // Extra entries cover blocks starting partway through a pixel.
    uint32_t quotient[kMaxLanes + kChannels - 1];
    uint32_t threshold[kMaxLanes + kChannels - 1];
    uint16_t channel[kMaxLanes + kChannels - 1];

    // The loop initializes every entry a block can read, including the channel
    // phase offset. Zeroing the unused lanes would add work to each stripe.
    // NOLINTBEGIN(hicpp-member-init)
    HorizontalOffsets(size_t src_width, size_t dst_width,
                      size_t lanes) KLEIDICV_STREAMING : src_width_(src_width),
                                                         dst_width_(dst_width) {
      // NOLINTEND(hicpp-member-init)
      // Divide once to get the Q16 step per output pixel and its remainder.
      const size_t stride = src_width << kFixpBits;
      const size_t step = stride / dst_width;
      const size_t step_remainder = stride % dst_width;

      size_t offset = 0, remainder = 0;
      for (size_t lane = 0; lane < lanes + kChannels - 1; ++lane) {
        // All channels of this pixel share its offset and carry threshold.
        const size_t component = lane % kChannels;
        quotient[lane] = static_cast<uint32_t>(offset);
        // The block remainder must reach this value to add one Q16 unit.
        threshold[lane] = static_cast<uint32_t>(dst_width - remainder);
        channel[lane] = static_cast<uint16_t>(component);

        // Advance to the next pixel after recording the last channel.
        if (component == kChannels - 1) {
          // Each full dst_width in the accumulated remainder adds one Q16 unit.
          remainder += step_remainder;
          const bool carry = remainder >= dst_width;
          offset += step + carry;
          remainder -= carry ? dst_width : 0;
        }
      }
    }

    Block start(size_t dst_element, size_t lanes,
                size_t maximum_base) const KLEIDICV_STREAMING {
      // Find the output pixel and channel where this block begins.
      const size_t x = dst_element / kChannels;
      const size_t phase = dst_element % kChannels;

      // Map the pixel centre to Q16. Keep the remainder for rounding later
      // lanes.
      const size_t numerator =
          pixel_center_numerator(x, src_width_) + dst_width_ / 2;
      const auto coordinate =
          static_cast<int64_t>(numerator / dst_width_) + kCoordinateBias;
      const auto remainder = static_cast<uint32_t>(numerator % dst_width_);

      // Clamp the left source column, then find its byte for the first channel.
      const auto last = static_cast<int64_t>(src_width_ - 1);
      auto first =
          std::clamp(coordinate >> kFixpBits, int64_t{0}, last) * kChannels +
          phase;

      if constexpr (kChannels > 1) {
        // A block starting mid-pixel may also need channel 0 of the same
        // source column. Use the earlier byte so both lookups fit.
        if (phase != 0 && lanes > kChannels - phase) {
          const auto next = coordinate + quotient[kChannels] +
                            (remainder >= threshold[kChannels]);
          first =
              std::min(first, std::clamp(next >> kFixpBits, int64_t{0}, last) *
                                  kChannels);
        }
      }

      // Limit the load base to the backend's last safe byte offset, then
      // express the Q16 coordinate relative to the pixel containing that byte.
      const size_t base = std::min<size_t>(first, maximum_base);
      const auto relative =
          coordinate - static_cast<int64_t>((base / kChannels) << kFixpBits);
      return {base, phase, static_cast<int32_t>(relative), remainder};
    }

   private:
    const size_t src_width_;
    const size_t dst_width_;
  };

  template <template <int, int, bool> class Backend, int kRatio, int kChannels,
            bool kUpsize>
  static kleidicv_error_t process_stripe(const uint8_t *src, size_t src_stride,
                                         size_t src_width, size_t src_height,
                                         size_t y_begin, size_t y_end,
                                         uint8_t *dst, size_t dst_stride,
                                         size_t dst_width,
                                         size_t dst_height) KLEIDICV_STREAMING {
    ResizeGenericU8Operation operation{
        Rows<const uint8_t>{src, src_stride, kChannels},
        Rows<uint8_t>{dst, dst_stride, kChannels},
        src_height,
        dst_height,
        y_begin,
        y_end,
        dst_width * kChannels};
    Backend<kRatio, kChannels, kUpsize> backend{src_width, dst_width};
    return operation.process_rows(backend);
  }

 private:
  static constexpr ptrdiff_t kCoordinateBias =
      (1 << (kWeightShift - 1)) - kFixpHalf;

  static size_t pixel_center_numerator(size_t position,
                                       size_t src_size) KLEIDICV_STREAMING {
    return ((position << kFixpBits) + kFixpHalf) * src_size;
  }

  ResizeGenericU8Operation(Rows<const uint8_t> src_rows, Rows<uint8_t> dst_rows,
                           size_t src_height, size_t dst_height, size_t y_begin,
                           size_t y_end, size_t dst_length) KLEIDICV_STREAMING
      : src_rows_(src_rows),
        dst_rows_(dst_rows),
        src_height_(src_height),
        dst_height_(dst_height),
        y_begin_(y_begin),
        y_end_(y_end),
        dst_length_(static_cast<ptrdiff_t>(dst_length)) {}

  struct SourceRowPair {
    ptrdiff_t top;
    ptrdiff_t bottom;
    uint16_t yfrac;
  };

  SourceRowPair source_rows_for_y(size_t dst_y) const KLEIDICV_STREAMING {
    int64_t sy_fixp = aligned_scale(dst_y, src_height_, dst_height_);
    ptrdiff_t sy = static_cast<ptrdiff_t>(sy_fixp >> kFixpBits);
    ptrdiff_t last = static_cast<ptrdiff_t>(src_height_ - 1);
    return {std::clamp(sy, ptrdiff_t{0}, last),
            std::clamp(sy + 1, ptrdiff_t{0}, last),
            interpolation_fraction(sy_fixp)};
  }

  template <typename Backend>
  kleidicv_error_t process_rows(Backend &backend) const KLEIDICV_STREAMING {
    if (auto err = backend.pack_horizontal_tables()) {
      return err;
    }
    // Larger vertical reductions leave fewer source rows to reuse.
    const double inverse_vertical_scale =
        static_cast<double>(src_height_) / static_cast<double>(dst_height_);
    if (inverse_vertical_scale >= Backend::kRowCacheCutoff) {
      process_rows_direct(backend);
      return KLEIDICV_OK;
    }
    return process_rows_cached(backend);
  }

  template <typename Backend>
  void process_rows_direct(const Backend &backend) const KLEIDICV_STREAMING {
    for (size_t dst_y = y_begin_; dst_y < y_end_; ++dst_y) {
      const auto [top, bottom, yfrac] = source_rows_for_y(dst_y);
      backend.interpolate_row(&src_rows_.at(top)[0], &src_rows_.at(bottom)[0],
                              &dst_rows_.at(static_cast<ptrdiff_t>(dst_y))[0],
                              yfrac);
    }
  }

  template <typename Backend>
  kleidicv_error_t process_rows_cached(const Backend &backend) const
      KLEIDICV_STREAMING {
    // Each stripe owns two horizontal rows at destination width.
    std::unique_ptr<uint8_t, decltype(&std::free)> cache{
        static_cast<uint8_t *>(std::malloc(2 * dst_length_)), std::free};
    if (!cache) {
      return KLEIDICV_ERROR_ALLOCATION;
    }
    // Adjacent source rows occupy different slots. At a clamped edge both
    // lookups refer to the same cached row.
    struct CachedRow {
      ptrdiff_t source_y;
      uint8_t *pixels;
    };
    CachedRow rows[] = {{-1, cache.get()}, {-1, cache.get() + dst_length_}};
    auto cached_row = [&](ptrdiff_t y) KLEIDICV_STREAMING {
      auto &row = rows[y % 2];
      if (row.source_y != y) {
        backend.interpolate_row_horizontal(&src_rows_.at(y)[0], row.pixels);
        row.source_y = y;
      }
      return row.pixels;
    };

    for (size_t dst_y = y_begin_; dst_y < y_end_; ++dst_y) {
      const auto [top, bottom, yfrac] = source_rows_for_y(dst_y);
      backend.interpolate_row_vertical(
          cached_row(top), cached_row(bottom),
          &dst_rows_.at(static_cast<ptrdiff_t>(dst_y))[0], dst_length_, yfrac);
    }
    return KLEIDICV_OK;
  }

  Rows<const uint8_t> src_rows_;
  Rows<uint8_t> dst_rows_;
  size_t src_height_;
  size_t dst_height_;
  size_t y_begin_;
  size_t y_end_;
  ptrdiff_t dst_length_;
};

}  // namespace KLEIDICV_TARGET_NAMESPACE::resize_linear_generic_u8

#endif  // KLEIDICV_RESIZE_LINEAR_GENERIC_U8_COMMON_H
