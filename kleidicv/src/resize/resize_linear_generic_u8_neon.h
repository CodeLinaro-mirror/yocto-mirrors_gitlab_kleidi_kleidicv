// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_RESIZE_RESIZE_LINEAR_GENERIC_U8_NEON_H
#define KLEIDICV_RESIZE_RESIZE_LINEAR_GENERIC_U8_NEON_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <type_traits>

#include "kleidicv/neon.h"
#include "kleidicv/utils.h"
#include "resize_linear_generic_u8_common.h"

namespace kleidicv::neon::resize_linear_generic_u8 {

template <int kRatio, int kChannels, bool kUpsize>
class ResizeGenericU8Backend final {
 private:
  using Operation = ResizeGenericU8Operation;
  static constexpr ptrdiff_t kVectorBytes = kVectorLength;
  static constexpr ptrdiff_t kHalfVectorBytes = kVectorBytes / 2;

  struct HorizontalTableBlock {
    uint8_t left_idx[kVectorBytes];
    uint8_t right_idx[kVectorBytes];
    uint16_t xfrac[kVectorBytes];
    ptrdiff_t src_element_index;
  };

  struct HalfHorizontalTableBlock {
    uint8_t left_idx[kHalfVectorBytes];
    uint8_t right_idx[kHalfVectorBytes];
    uint16_t xfrac[kHalfVectorBytes];
    ptrdiff_t src_element_index;
    ptrdiff_t dst_element_index;
  };

  static constexpr bool kLoadTwo = !kUpsize && (kRatio >= 3 || kChannels == 3);
  // A full RGB block near a 3:1 reduction can span four source vectors.
  using SrcVecType = std::conditional_t<
      kRatio == 1, uint8x16_t,
      std::conditional_t<
          kRatio == 2, uint8x16x2_t,
          std::conditional_t<kRatio == 3, uint8x16x3_t, uint8x16x4_t>>>;
  using HalfSrcVecType = std::conditional_t<kLoadTwo, uint8x16x2_t, uint8x16_t>;
  static constexpr size_t kFullVectorSrcReadSize = sizeof(SrcVecType);
  static constexpr size_t kHalfVectorSrcReadSize = sizeof(HalfSrcVecType);

 public:
  static constexpr double kRowCacheCutoff = 1.6;

  ResizeGenericU8Backend(size_t src_width, size_t dst_width)
      : src_width_{src_width},
        dst_width_{dst_width},
        full_vector_count_{src_width * kChannels >= kFullVectorSrcReadSize
                               ? dst_width * kChannels / (2 * kVectorBytes) * 2
                               : 0},
        half_vector_count_{
            align_up(dst_width * kChannels - full_vector_count_ * kVectorBytes,
                     kHalfVectorBytes) /
            kHalfVectorBytes} {}

  size_t full_vector_count() const { return full_vector_count_; }
  size_t half_vector_count() const { return half_vector_count_; }
  const HorizontalTableBlock *full_vector_constants_array() const {
    return tables_.get();
  }
  const HalfHorizontalTableBlock *half_vector_constants_array() const {
    return reinterpret_cast<const HalfHorizontalTableBlock *>(
        tables_.get() + full_vector_count_);
  }

  kleidicv_error_t pack_horizontal_tables() {
    const Operation::HorizontalOffsets<kChannels, kVectorBytes> offsets{
        src_width_, dst_width_, kVectorBytes};
    const size_t bytes = full_vector_count_ * sizeof(HorizontalTableBlock) +
                         half_vector_count_ * sizeof(HalfHorizontalTableBlock);
    auto *full = static_cast<HorizontalTableBlock *>(std::malloc(bytes));
    if (!full) {
      return KLEIDICV_ERROR_ALLOCATION;
    }
    tables_.reset(full);
    auto *half =
        reinterpret_cast<HalfHorizontalTableBlock *>(full + full_vector_count_);
    size_t dst_element = 0;
    for (size_t i = 0; i < full_vector_count_; ++i) {
      fill_horizontal_block(offsets, dst_element, kFullVectorSrcReadSize,
                            full[i]);
      dst_element += kVectorBytes;
    }
    const size_t last_start = dst_width_ * kChannels - kHalfVectorBytes;
    for (size_t i = 0; i < half_vector_count_; ++i) {
      // The last eight-byte store may overlap the preceding block.
      const size_t start = std::min(dst_element, last_start);
      half[i].dst_element_index = static_cast<ptrdiff_t>(start);
      fill_horizontal_block(offsets, start, kHalfVectorSrcReadSize, half[i]);
      dst_element += kHalfVectorBytes;
    }
    return KLEIDICV_OK;
  }

  void interpolate_row(const uint8_t *src_top, const uint8_t *src_bottom,
                       uint8_t *dst, uint16_t yfrac) const {
    interpolate_row_impl<false>(src_top, src_bottom, dst, yfrac);
  }

  void interpolate_row_horizontal(const uint8_t *src, uint8_t *dst) const {
    interpolate_row_impl<true>(src, src, dst, 0);
  }

  static void interpolate_row_vertical(const uint8_t *cached_top,
                                       const uint8_t *cached_bottom,
                                       uint8_t *dst, ptrdiff_t dst_length,
                                       uint16_t yfrac) {
    ptrdiff_t dst_element_index = 0;
    ptrdiff_t max2x = dst_length - 2 * kVectorBytes;

    for (; dst_element_index <= max2x; dst_element_index += kVectorBytes * 2) {
      uint8x16x2_t top, bottom;
      VecTraits<uint8_t>::load(&cached_top[dst_element_index], top);
      VecTraits<uint8_t>::load(&cached_bottom[dst_element_index], bottom);

      uint8x16x2_t res = lerp(top, bottom, yfrac);
      VecTraits<uint8_t>::store(res, &dst[dst_element_index]);
    }

    for (; dst_element_index < dst_length;
         dst_element_index += kHalfVectorBytes) {
      dst_element_index =
          std::min(dst_element_index, dst_length - kHalfVectorBytes);
      uint8x8_t top = vld1_u8(&cached_top[dst_element_index]);
      uint8x8_t bottom = vld1_u8(&cached_bottom[dst_element_index]);
      uint8x8_t res = lerp(top, bottom, yfrac);
      vst1(&dst[dst_element_index], res);
    }
  }

 private:
  template <typename Block>
  void fill_horizontal_block(
      const Operation::HorizontalOffsets<kChannels, kVectorBytes> &offsets,
      size_t dst_element, size_t src_read_size, Block &block) const {
    // Pick a source base that keeps the block's vector load inside the row.
    constexpr size_t kLanes = sizeof(block.left_idx);
    const auto mapping = offsets.start(dst_element, kLanes,
                                       src_width_ * kChannels - src_read_size);
    block.src_element_index = mapping.source_base;

    // Only columns reachable by a byte lookup can contribute to this block.
    constexpr size_t kMaxLookupIndex = std::numeric_limits<uint8_t>::max();
    const auto last = vdupq_n_s16(static_cast<int16_t>(std::min<size_t>(
        src_width_ - 1 - mapping.source_base / kChannels, kMaxLookupIndex)));

    const auto relative_coordinate = [&](size_t lane) {
      // A lane needs a carry when the block remainder reaches its threshold.
      const auto carry = vcgeq_u32(vdupq_n_u32(mapping.remainder),
                                   vld1q_u32(offsets.threshold + lane));
      const auto coordinate = vaddq_u32(
          vdupq_n_u32(static_cast<uint32_t>(mapping.relative_coordinate)),
          vld1q_u32(offsets.quotient + lane));
      // A true Neon mask has all bits set, so subtracting it adds one Q16 unit.
      return vreinterpretq_s32_u32(vsubq_u32(coordinate, carry));
    };

    constexpr size_t kWeightLanes = VecTraits<uint16_t>::num_lanes();
    constexpr size_t kCoordinateLanes = VecTraits<uint32_t>::num_lanes();
    KLEIDICV_FORCE_LOOP_UNROLL
    for (size_t i = 0; i < kLanes; i += kWeightLanes) {
      // Compute eight coordinates in two groups of four 32-bit lanes.
      const size_t lane = mapping.phase + i;
      const auto low = relative_coordinate(lane);
      const auto high = relative_coordinate(lane + kCoordinateLanes);

      // Take the integer part and clamp both neighbours at the image edges.
      const auto index = vshrn_high_n_s32(
          vshrn_n_s32(low, Operation::kFixpBits), high, Operation::kFixpBits);
      auto left = vmaxq_s16(vdupq_n_s16(0), vminq_s16(index, last));
      auto right = vmaxq_s16(vdupq_n_s16(0),
                             vminq_s16(vaddq_s16(index, vdupq_n_s16(1)), last));
      if constexpr (kChannels > 1) {
        // Convert pixel columns to byte offsets for each lane's channel.
        const auto channel = vsubq_s16(
            vreinterpretq_s16_u16(vld1q_u16(offsets.channel + lane)),
            vdupq_n_s16(static_cast<int16_t>(mapping.source_base % kChannels)));
        left = vmlaq_n_s16(channel, left, kChannels);
        right = vmlaq_n_s16(channel, right, kChannels);
      }

      // The low 16 bits of each coordinate hold its fractional part.
      const auto fraction =
          vreinterpretq_u16_s16(vmovn_high_s32(vmovn_s32(low), high));

      // Save the two byte offsets and the right neighbour's Q15 weight.
      vst1_u8(block.left_idx + i, vmovn_u16(vreinterpretq_u16_s16(left)));
      vst1_u8(block.right_idx + i, vmovn_u16(vreinterpretq_u16_s16(right)));
      vst1q_u16(block.xfrac + i,
                vshrq_n_u16(fraction, Operation::kWeightShift));
    }
  }

  template <bool kHorizontalOnly>
  void interpolate_row_impl(const uint8_t *src_top, const uint8_t *src_bottom,
                            uint8_t *dst, uint16_t yfrac) const {
    // Capture the table limits before the byte stores in the vector loops.
    const size_t pair_count = full_vector_count_ / 2;
    const size_t tail_count = half_vector_count_;
    const auto *full_array = full_vector_constants_array();
    const auto *half_array = half_vector_constants_array();
    ptrdiff_t dst_element_index = 0;

    for (size_t i = 0; i < pair_count; ++i) {
      uint8x16x2_t res{};
      res.val[0] = interpolate_vector<kHorizontalOnly>(
          full_array[2 * i], src_top, src_bottom, yfrac);
      res.val[1] = interpolate_vector<kHorizontalOnly>(
          full_array[2 * i + 1], src_top, src_bottom, yfrac);
      VecTraits<uint8_t>::store(res, &dst[dst_element_index]);
      dst_element_index += kVectorBytes * 2;
    }

    for (size_t i = 0; i < tail_count; ++i) {
      auto res = interpolate_vector<kHorizontalOnly>(half_array[i], src_top,
                                                     src_bottom, yfrac);
      vst1(&dst[half_array[i].dst_element_index], res);
    }
  }

  template <bool kHorizontalOnly>
  uint8x8_t interpolate_vector(const HalfHorizontalTableBlock &block,
                               const uint8_t *src_top,
                               const uint8_t *src_bottom,
                               uint16_t yfrac) const {
    uint8x8_t left_idx = vld1_u8(block.left_idx);
    uint8x8_t right_idx = vld1_u8(block.right_idx);
    ptrdiff_t src_element_index = block.src_element_index;
    uint16x8_t weights;
    VecTraits<uint16_t>::load(block.xfrac, weights);

    auto interpolate_horizontal = [&](const uint8_t *src) {
      HalfSrcVecType data;
      VecTraits<uint8_t>::load(&src[src_element_index], data);
      uint8x8_t left, right;
      if constexpr (kLoadTwo) {
        left = vqtbl2_u8(data, left_idx);
        right = vqtbl2_u8(data, right_idx);
      } else {
        left = vqtbl1_u8(data, left_idx);
        right = vqtbl1_u8(data, right_idx);
      }
      return lerp(left, right, weights);
    };

    auto top = interpolate_horizontal(src_top);
    if constexpr (!kHorizontalOnly) {
      top = lerp(top, interpolate_horizontal(src_bottom), yfrac);
    }
    return top;
  }

  template <bool kHorizontalOnly>
  uint8x16_t interpolate_vector(const HorizontalTableBlock &block,
                                const uint8_t *src_top,
                                const uint8_t *src_bottom,
                                uint16_t yfrac) const {
    uint8x16_t left_idx = vld1q_u8(block.left_idx);
    uint8x16_t right_idx = vld1q_u8(block.right_idx);
    uint16x8x2_t weights;
    VecTraits<uint16_t>::load(block.xfrac, weights);
    ptrdiff_t src_element_index = block.src_element_index;

    auto interpolate_horizontal = [&](const uint8_t *src) {
      SrcVecType data;
      VecTraits<uint8_t>::load(&src[src_element_index], data);
      uint8x16_t left, right;
      if constexpr (kRatio == 1) {
        left = vqtbl1q_u8(data, left_idx);
        right = vqtbl1q_u8(data, right_idx);
      } else if constexpr (kRatio == 2) {
        left = vqtbl2q_u8(data, left_idx);
        right = vqtbl2q_u8(data, right_idx);
      } else if constexpr (kRatio == 3) {
        left = vqtbl3q_u8(data, left_idx);
        right = vqtbl3q_u8(data, right_idx);
      } else {
        left = vqtbl4q_u8(data, left_idx);
        right = vqtbl4q_u8(data, right_idx);
      }
      return lerp(left, right, weights);
    };

    auto top = interpolate_horizontal(src_top);
    if constexpr (!kHorizontalOnly) {
      top = lerp(top, interpolate_horizontal(src_bottom), yfrac);
    }
    return top;
  }

  static int16x8_t lerp_delta(uint8x8_t a, uint8x8_t b, uint16_t weight) {
    int16x8_t difference = vreinterpretq_s16_u16(vsubl_u8(b, a));
    return vqrdmulhq_n_s16(difference, static_cast<int16_t>(weight));
  }

  static int16x8_t lerp_delta(uint8x8_t a, uint8x8_t b, uint16x8_t weight) {
    int16x8_t difference = vreinterpretq_s16_u16(vsubl_u8(b, a));
    return vqrdmulhq_s16(difference, vreinterpretq_s16_u16(weight));
  }

  static uint8x8_t lerp(uint8x8_t a, uint8x8_t b, uint16_t weight) {
    int16x8_t delta = lerp_delta(a, b, weight);
    return vadd_u8(a, vreinterpret_u8_s8(vmovn_s16(delta)));
  }

  static uint8x8_t lerp(uint8x8_t a, uint8x8_t b, uint16x8_t weight) {
    int16x8_t delta = lerp_delta(a, b, weight);
    return vadd_u8(a, vreinterpret_u8_s8(vmovn_s16(delta)));
  }

  static uint8x16_t lerp(uint8x16_t a, uint8x16_t b, uint16_t weight) {
    int16x8_t delta_lo = lerp_delta(vget_low_u8(a), vget_low_u8(b), weight);
    int16x8_t delta_hi = lerp_delta(vget_high_u8(a), vget_high_u8(b), weight);
    uint8x16_t delta = vuzp1q_u8(vreinterpretq_u8_s16(delta_lo),
                                 vreinterpretq_u8_s16(delta_hi));
    return vaddq_u8(a, delta);
  }

  static uint8x16x2_t lerp(uint8x16x2_t a, uint8x16x2_t b, uint16_t weight) {
    return uint8x16x2_t{lerp(a.val[0], b.val[0], weight),
                        lerp(a.val[1], b.val[1], weight)};
  }

  static uint8x16_t lerp(uint8x16_t a, uint8x16_t b, uint16x8x2_t weight) {
    int16x8_t delta_lo =
        lerp_delta(vget_low_u8(a), vget_low_u8(b), weight.val[0]);
    int16x8_t delta_hi =
        lerp_delta(vget_high_u8(a), vget_high_u8(b), weight.val[1]);
    uint8x16_t delta = vuzp1q_u8(vreinterpretq_u8_s16(delta_lo),
                                 vreinterpretq_u8_s16(delta_hi));
    return vaddq_u8(a, delta);
  }

  const size_t src_width_;
  const size_t dst_width_;
  const size_t full_vector_count_;
  const size_t half_vector_count_;
  std::unique_ptr<HorizontalTableBlock, decltype(&std::free)> tables_{
      nullptr, &std::free};
};

}  // namespace kleidicv::neon::resize_linear_generic_u8

#endif  // KLEIDICV_RESIZE_RESIZE_LINEAR_GENERIC_U8_NEON_H
