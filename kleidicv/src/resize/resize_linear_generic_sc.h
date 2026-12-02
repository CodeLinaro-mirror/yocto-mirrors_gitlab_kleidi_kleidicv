// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_RESIZE_LINEAR_GENERIC_SC_H
#define KLEIDICV_RESIZE_LINEAR_GENERIC_SC_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>

#include "kleidicv/config.h"
#include "kleidicv/sve2.h"
#include "resize_linear_generic_u8_common.h"

namespace KLEIDICV_TARGET_NAMESPACE {

namespace resize_linear_generic_u8 {

// kChannels is the number of interleaved channels per pixel (1 to 4).
// kRatio counts the source vectors per row for one output block. If that
// lookup spans more than 256 bytes, a smaller block uses one source vector.
// When kUpsize is true (dst_width >= src_width), kRatio is 1 or 2.
// Downscaling uses 2 or 3, or 4 for RGB when src_width / dst_width > 2.8.
template <int kRatio, int kChannels, bool kUpsize>
class ResizeGenericU8Backend final {
  using Operation = ResizeGenericU8Operation;

 public:
  static constexpr double kRowCacheCutoff = 1.5;

  ResizeGenericU8Backend(size_t src_width, size_t dst_width) KLEIDICV_STREAMING
      : src_width_{src_width},
        dst_width_{dst_width},
        // The vector length is a multiple of 16 bytes, so SV_MUL4 counts every
        // byte. Division must also work for lengths such as 48 bytes.
        vector_length_{static_cast<ptrdiff_t>(svcntb_pat(SV_MUL4))},
        block_length_{output_block_length(vector_length_)} {}

  kleidicv_error_t pack_horizontal_tables() KLEIDICV_STREAMING {
    if (!allocate_horizontal_tables()) {
      return KLEIDICV_ERROR_ALLOCATION;
    }

    const size_t src_length = src_width_ * kChannels;
    const size_t dst_length = dst_width_ * kChannels;
    const size_t vector_bytes = static_cast<size_t>(vector_length_);
    const size_t block_bytes = kTableBytesPerElement * vector_bytes;
    const HorizontalOffsets offsets{src_width_, dst_width_,
                                    static_cast<size_t>(block_length_)};
    for (size_t index = 0; index < vector_count_; ++index) {
      const size_t dst_element = index * block_length_;
      const size_t lanes =
          std::min<size_t>(block_length_, dst_length - dst_element);
      const auto mapping = offsets.start(dst_element, lanes, src_length - 1);
      const size_t source_base = mapping.source_base;
      const auto block = horizontal_block(
          source_base, indices_fractions_.get() + index * block_bytes);
      src_indices_.get()[index] = source_base;
      fill_horizontal_block(offsets, mapping, lanes, block);

      if (lanes == vector_bytes &&
          source_base + kRatio * vector_bytes <= src_length) {
        full_vector_count_ = index + 1;
      }
    }
    return KLEIDICV_OK;
  }

  void interpolate_row(const uint8_t *src_top, const uint8_t *src_bottom,
                       uint8_t *dst, uint16_t yfrac) const KLEIDICV_STREAMING {
    interpolate_row_impl<false>(src_top, src_bottom, dst, yfrac);
  }

  void interpolate_row_horizontal(const uint8_t *src,
                                  uint8_t *dst) const KLEIDICV_STREAMING {
    interpolate_row_impl<true>(src, src, dst, 0);
  }

  void interpolate_row_vertical(const uint8_t *cached_top,
                                const uint8_t *cached_bottom, uint8_t *dst,
                                ptrdiff_t dst_length,
                                uint16_t yfrac) const KLEIDICV_STREAMING {
    ptrdiff_t dst_element_index = 0;
    ptrdiff_t max2x = dst_length - 2 * vector_length_;

    for (; dst_element_index <= max2x;
         dst_element_index += 2 * vector_length_) {
      svuint8x2_t top = load8x2_u8(&cached_top[dst_element_index]);
      svuint8x2_t bottom = load8x2_u8(&cached_bottom[dst_element_index]);

      svuint8_t res0 =
          lerp(svget2(top, 0), svget2(bottom, 0), static_cast<int16_t>(yfrac));
      svuint8_t res1 =
          lerp(svget2(top, 1), svget2(bottom, 1), static_cast<int16_t>(yfrac));

      store8x2_u8(dst + dst_element_index, res0, res1);
    }

    for (; dst_element_index < dst_length;
         dst_element_index += vector_length_) {
      svbool_t pg = svwhilelt_b8_s64(dst_element_index, dst_length);
      svuint8_t top = svld1_u8(pg, &cached_top[dst_element_index]);
      svuint8_t bottom = svld1_u8(pg, &cached_bottom[dst_element_index]);
      svuint8_t res = lerp(top, bottom, static_cast<int16_t>(yfrac));
      svst1(pg, &dst[dst_element_index], res);
    }
  }

 private:
  static constexpr ptrdiff_t kMaxLookupBytes =
      std::numeric_limits<uint8_t>::max() + 1;
  using HorizontalOffsets =
      Operation::HorizontalOffsets<kChannels, kMaxLookupBytes>;
  static constexpr size_t kTableBytesPerElement =
      2 * sizeof(uint8_t) + sizeof(uint16_t);

  // Index generation and row stores use the same output block size.
  // For RGB r4, four 64-byte vectors fit the 256-byte lookup limit exactly,
  // so each full block writes 64 bytes. With 128-byte vectors, the fallback
  // uses one source vector and writes 14 whole RGB pixels (42 bytes).
  static ptrdiff_t output_block_length(ptrdiff_t vector_bytes)
      KLEIDICV_STREAMING {
    ptrdiff_t output_bytes = vector_bytes;
    if (kRatio * vector_bytes > kMaxLookupBytes) {
      // Size the block in whole pixels. RGB r4 can need a fourth vector for
      // the right neighbour, but source positions advance by at most 3 pixels
      // per output pixel. At 3 bytes per RGB pixel, that budgets 9 bytes.
      constexpr int kSourceBytesPerOutputPixel =
          std::min(kRatio, 3) * kChannels;
      const ptrdiff_t output_pixels = vector_bytes / kSourceBytesPerOutputPixel;
      output_bytes = output_pixels * kChannels;
    }
    return output_bytes;
  }

  // Each output vector has one source base, two byte-index vectors and two
  // vectors of 16-bit interpolation weights.
  struct HorizontalTableBlock {
    uint64_t src_element_index;
    uint8_t *left_idx;
    uint8_t *right_idx;
    uint16_t *xfrac;
  };

  void fill_horizontal_block(
      const HorizontalOffsets &offsets,
      const typename HorizontalOffsets::Block &mapping, size_t lanes,
      const HorizontalTableBlock &block) const KLEIDICV_STREAMING {
    using WeightTraits = VecTraits<uint16_t>;
    svbool_t all_weights = WeightTraits::svptrue();
    Context weight_ctx{all_weights};
    if (lanes < static_cast<size_t>(vector_length_)) {
      // A partial block still feeds full-vector lookups. Clear both adjacent
      // index vectors and both weight vectors before filling the active lanes.
      const auto zero_index = VecTraits<uint8_t>::svdup(0);
      store8x2_u8(block.left_idx, zero_index, zero_index);
      const auto zero_weight = WeightTraits::svdup(0);
      WeightTraits::store_consecutive(weight_ctx, zero_weight, zero_weight,
                                      block.xfrac);
    }

    const auto base_coordinate =
        static_cast<uint32_t>(mapping.relative_coordinate);
    const auto last_column =
        static_cast<int32_t>(src_width_ - 1 - mapping.source_base / kChannels);
    for (size_t i = 0; i < lanes; i += VecTraits<uint32_t>::num_lanes()) {
      // Load offsets for active lanes, starting at the block's first channel.
      const auto pg = VecTraits<uint32_t>::svwhilelt(i, lanes);
      const size_t lane = mapping.phase + i;
      const auto quotient = svld1(pg, offsets.quotient + lane);
      const auto threshold = svld1(pg, offsets.threshold + lane);

      // Add one Q16 unit wherever the block remainder reaches a lane's
      // threshold.
      const auto carry = svcmple(pg, threshold, mapping.remainder);
      const auto coordinate =
          svadd_m(carry, svadd_x(pg, quotient, base_coordinate), 1U);

      // Take the integer part and clamp both neighbours at the image edges.
      const auto column =
          svasr_x(pg, svreinterpret_s32(coordinate), Operation::kFixpBits);
      auto left = svmin_x(pg, svmax_x(pg, column, 0), last_column);
      auto right =
          svmin_x(pg, svmax_x(pg, svadd_x(pg, column, 1), 0), last_column);
      if constexpr (kChannels > 1) {
        // Convert pixel columns to byte offsets for this lane's channel.
        const auto channel =
            svsub_x(pg, svld1uh_s32(pg, offsets.channel + lane),
                    static_cast<int32_t>(mapping.source_base % kChannels));
        left = svmla_x(pg, channel, left, kChannels);
        right = svmla_x(pg, channel, right, kChannels);
      }

      // Store the two byte offsets used by the horizontal lookup.
      svst1b(pg, block.left_idx + i, svreinterpret_u32(left));
      svst1b(pg, block.right_idx + i, svreinterpret_u32(right));

      // The fractional part gives the right neighbour's weight in Q15.
      const auto fraction = svand_x(pg, coordinate, Operation::kFractionMask);
      svst1h(pg, block.xfrac + i,
             svlsr_x(pg, fraction, Operation::kWeightShift));
    }

    // Interpolation consumes even weights first, then odd weights.
    const auto weights = svld2(all_weights, block.xfrac);
    WeightTraits::store_consecutive(weight_ctx, svget2(weights, 0),
                                    svget2(weights, 1), block.xfrac);
  }

  HorizontalTableBlock horizontal_block(
      uint64_t src_index, uint8_t *indices_fractions) const KLEIDICV_STREAMING {
    return {
        src_index, indices_fractions, indices_fractions + vector_length_,
        reinterpret_cast<uint16_t *>(indices_fractions + 2 * vector_length_)};
  }

  bool allocate_horizontal_tables() KLEIDICV_STREAMING {
    // Count output blocks, including any partial final block.
    vector_count_ =
        (dst_width_ * kChannels + block_length_ - 1) / block_length_;
    // SIMD table loads read one full vector even for a shorter output block.
    const size_t table_lanes = vector_count_ * vector_length_;
    indices_fractions_.reset(static_cast<uint8_t *>(
        std::malloc(table_lanes * kTableBytesPerElement)));
    if (!indices_fractions_) {
      return false;
    }
    size_t src_bases_bytes = sizeof(uint64_t) * vector_count_;
    src_indices_.reset(static_cast<uint64_t *>(std::malloc(src_bases_bytes)));
    return static_cast<bool>(src_indices_);
  }

  static svuint8x2_t load8x2_u8(const uint8_t *p) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    return svld1_x2(svptrue_c8(), p);
#else
    return svcreate2(svld1(svptrue_b8(), p), svld1_vnum(svptrue_b8(), p, 1));
#endif
  }

  svuint8x2_t load8x2_while_u8(const uint8_t *p, uint64_t i,
                               uint64_t n) const KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    return svld1_x2(svwhilelt_c8(i, n, 2), p);
#else
    svbool_t pg1 = svwhilelt_b8(i, n);
    svbool_t pg2 = svwhilelt_b8(i + vector_length_, n);
    return svcreate2(svld1(pg1, p), svld1_vnum(pg2, p, 1));
#endif
  }

  static svuint8x3_t load8x3_u8(const uint8_t *p) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    svuint8x2_t sv2 = svld1_x2(svptrue_c8(), p);
    return svcreate3(svget2(sv2, 0), svget2(sv2, 1),
                     svld1_vnum(svptrue_b8(), p, 2));
#else
    return svcreate3(svld1(svptrue_b8(), p), svld1_vnum(svptrue_b8(), p, 1),
                     svld1_vnum(svptrue_b8(), p, 2));
#endif
  }

  svuint8x3_t load8x3_while_u8(const uint8_t *p, uint64_t i,
                               uint64_t n) const KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    svcount_t pgc = svwhilelt_c8(i, n, 2);
    svbool_t pgb = svwhilelt_b8(i + 2 * vector_length_, n);
    svuint8x2_t sv2 = svld1_x2(pgc, p);
    return svcreate3(svget2(sv2, 0), svget2(sv2, 1), svld1_vnum(pgb, p, 2));
#else
    svbool_t pg1 = svwhilelt_b8(i, n);
    svbool_t pg2 = svwhilelt_b8(i + vector_length_, n);
    svbool_t pg3 = svwhilelt_b8(i + 2 * vector_length_, n);
    return svcreate3(svld1(pg1, p), svld1_vnum(pg2, p, 1),
                     svld1_vnum(pg3, p, 2));
#endif
  }

  // The full-block path guarantees all four vectors fit in the source row.
  static svuint8x4_t load8x4_u8(const uint8_t *table_base) KLEIDICV_STREAMING {
    svbool_t all_lanes = svptrue_b8();
    svuint8_t src0, src1, src2, src3;
    VecTraits<uint8_t>::load_consecutive(Context{all_lanes}, table_base, src0,
                                         src1, src2, src3);
    return svcreate4(src0, src1, src2, src3);
  }

  // Mask lanes past the end of the row when the tail table spans fewer bytes.
  svuint8x4_t load8x4_while_u8(const uint8_t *table_base, uint64_t byte_offset,
                               uint64_t row_bytes) const KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    return svld1_x4(svwhilelt_c8(byte_offset, row_bytes, 4), table_base);
#else
    const svuint8x2_t first_pair =
        load8x2_while_u8(table_base, byte_offset, row_bytes);
    const svbool_t third_lanes =
        svwhilelt_b8(byte_offset + 2 * vector_length_, row_bytes);
    const svbool_t fourth_lanes =
        svwhilelt_b8(byte_offset + 3 * vector_length_, row_bytes);
    return svcreate4(svget2(first_pair, 0), svget2(first_pair, 1),
                     svld1_vnum(third_lanes, table_base, 2),
                     svld1_vnum(fourth_lanes, table_base, 3));
#endif
  }

  static void store8x2_u8(uint8_t *dst, svuint8_t first,
                          svuint8_t second) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    svst1(svptrue_c8(), dst, svcreate2(first, second));
#else
    svst1(svptrue_b8(), dst, first);
    svst1_vnum(svptrue_b8(), dst, 1, second);
#endif
  }

  static svint16x2_t lerp_delta(svuint8_t a, svuint8_t b,
                                int16_t weight) KLEIDICV_STREAMING {
    svint16_t delta_b = svreinterpret_s16_u16(svsublb(b, a));
    svint16_t delta_t = svreinterpret_s16_u16(svsublt(b, a));
    return svcreate2(svqrdmulh_n_s16(delta_b, weight),
                     svqrdmulh_n_s16(delta_t, weight));
  }

  static svint16x2_t lerp_delta(svuint8_t a, svuint8_t b, svuint16_t weight_b,
                                svuint16_t weight_t) KLEIDICV_STREAMING {
    svint16_t delta_b = svreinterpret_s16_u16(svsublb(b, a));
    svint16_t delta_t = svreinterpret_s16_u16(svsublt(b, a));
    return svcreate2(svqrdmulh_s16(delta_b, svreinterpret_s16_u16(weight_b)),
                     svqrdmulh_s16(delta_t, svreinterpret_s16_u16(weight_t)));
  }

  static svuint8_t lerp(svuint8_t a, svuint8_t b,
                        int16_t weight) KLEIDICV_STREAMING {
    svint16x2_t delta = lerp_delta(a, b, weight);

    // Interleave the low bytes of the even- and odd-lane signed deltas.
    svint8_t packed_delta = svtrn1_s8(svreinterpret_s8_s16(svget2(delta, 0)),
                                      svreinterpret_s8_s16(svget2(delta, 1)));
    return svadd_u8_x(svptrue_b8(), a, svreinterpret_u8_s8(packed_delta));
  }

  static svuint8_t lerp(svuint8_t a, svuint8_t b, svuint16_t weight_b,
                        svuint16_t weight_t) KLEIDICV_STREAMING {
    svint16x2_t delta = lerp_delta(a, b, weight_b, weight_t);

    // Interleave the low bytes of the even- and odd-lane signed deltas.
    svint8_t packed_delta = svtrn1_s8(svreinterpret_s8_s16(svget2(delta, 0)),
                                      svreinterpret_s8_s16(svget2(delta, 1)));
    return svadd_u8_x(svptrue_b8(), a, svreinterpret_u8_s8(packed_delta));
  }

  template <bool kHorizontalOnly>
  void interpolate_row_impl(const uint8_t *src_top, const uint8_t *src_bottom,
                            uint8_t *dst,
                            uint16_t yfrac) const KLEIDICV_STREAMING {
    auto *src_index = src_indices_.get();
    auto *indices_fractions = indices_fractions_.get();
    const auto *full_end = src_index + full_vector_count_ / 2 * 2;
    const auto *end = src_index + vector_count_;
    const ptrdiff_t block_bytes = kTableBytesPerElement * vector_length_;
    ptrdiff_t dst_element_index = 0;

    for (; src_index != full_end; src_index += 2) {
      auto first = horizontal_block(*src_index, indices_fractions);
      auto second =
          horizontal_block(src_index[1], indices_fractions + block_bytes);
      svuint8_t res0 = interpolate_vector<kHorizontalOnly, false>(
          first, src_top, src_bottom, yfrac);
      svuint8_t res1 = interpolate_vector<kHorizontalOnly, false>(
          second, src_top, src_bottom, yfrac);
      store8x2_u8(dst + dst_element_index, res0, res1);
      indices_fractions += 2 * block_bytes;
      dst_element_index += 2 * vector_length_;
    }

    // Choose the lookup width once for all remaining blocks in this row.
    if constexpr (kRatio > 1) {
      if (kRatio * vector_length_ > kMaxLookupBytes) {
        process_remaining_blocks<kHorizontalOnly, 1>(
            src_index, end, indices_fractions, src_top, src_bottom, yfrac, dst,
            dst_element_index);
        return;
      }
    }
    process_remaining_blocks<kHorizontalOnly, kRatio>(
        src_index, end, indices_fractions, src_top, src_bottom, yfrac, dst,
        dst_element_index);
  }

  template <bool kHorizontalOnly, int kLookupRatio>
  void process_remaining_blocks(
      const uint64_t *src_index, const uint64_t *end,
      uint8_t *indices_fractions, const uint8_t *src_top,
      const uint8_t *src_bottom, uint16_t yfrac, uint8_t *dst,
      ptrdiff_t dst_element_index) const KLEIDICV_STREAMING {
    const ptrdiff_t block_bytes = kTableBytesPerElement * vector_length_;
    const ptrdiff_t dst_length = static_cast<ptrdiff_t>(dst_width_ * kChannels);
    for (; src_index != end; ++src_index) {
      const auto lanes =
          std::min(block_length_, dst_length - dst_element_index);
      svbool_t pgdst = svwhilelt_b8_s64(0, lanes);
      svuint8_t res = interpolate_vector<kHorizontalOnly, true, kLookupRatio>(
          horizontal_block(*src_index, indices_fractions), src_top, src_bottom,
          yfrac);
      svst1(pgdst, dst + dst_element_index, res);
      indices_fractions += block_bytes;
      dst_element_index += block_length_;
    }
  }

  template <bool kPredicated, int kLookupRatio>
  svuint8_t interpolate_horizontal(
      const HorizontalTableBlock &block, const uint8_t *src_row,
      svuint8_t left_idx, svuint8_t right_idx,
      svuint16x2_t weights) const KLEIDICV_STREAMING {
    const uint64_t src_element_index = block.src_element_index;
    const uint64_t src_length = src_width_ * kChannels;
    const uint8_t *src = src_row + src_element_index;
    svuint8_t left, right;
    if constexpr (kLookupRatio == 1) {
      svbool_t pg = kPredicated ? svwhilelt_b8(src_element_index, src_length)
                                : svptrue_b8();
      svuint8_t data = svld1(pg, src);
      left = svtbl_u8(data, left_idx);
      right = svtbl_u8(data, right_idx);
    } else if constexpr (kLookupRatio == 2) {
      svuint8x2_t data =
          kPredicated ? load8x2_while_u8(src, src_element_index, src_length)
                      : load8x2_u8(src);
      left = svtbl2_u8(data, left_idx);
      right = svtbl2_u8(data, right_idx);
    } else if constexpr (kLookupRatio == 3) {
      svuint8x3_t data =
          kPredicated ? load8x3_while_u8(src, src_element_index, src_length)
                      : load8x3_u8(src);
      svuint8x2_t first_two = svcreate2(svget3(data, 0), svget3(data, 1));
      left = svtbl2_u8(first_two, left_idx);
      right = svtbl2_u8(first_two, right_idx);
      const uint8_t third_base = static_cast<uint8_t>(2 * vector_length_);
      svuint8_t third = svget3(data, 2);
      left = svtbx_u8(left, third,
                      svsub_n_u8_x(svptrue_b8(), left_idx, third_base));
      right = svtbx_u8(right, third,
                       svsub_n_u8_x(svptrue_b8(), right_idx, third_base));
    } else {
      const svuint8x4_t data =
          kPredicated ? load8x4_while_u8(src, src_element_index, src_length)
                      : load8x4_u8(src);
      const auto lookup_bytes = [&](svuint8x4_t row_table,
                                    svuint8_t byte_indices) KLEIDICV_STREAMING {
        const svuint8x2_t first_pair =
            svcreate2(svget4(row_table, 0), svget4(row_table, 1));
        const svuint8x2_t second_pair =
            svcreate2(svget4(row_table, 2), svget4(row_table, 3));
        // Index the second pair from its first byte. TBL2 returns zero for an
        // out-of-range index, so OR selects the matching byte in each lane.
        const svuint8_t second_pair_indices =
            svsub_n_u8_x(svptrue_b8(), byte_indices,
                         static_cast<uint8_t>(2 * vector_length_));
        return svorr_u8_x(svptrue_b8(), svtbl2_u8(first_pair, byte_indices),
                          svtbl2_u8(second_pair, second_pair_indices));
      };
      left = lookup_bytes(data, left_idx);
      right = lookup_bytes(data, right_idx);
    }
    return lerp(left, right, svget2(weights, 0), svget2(weights, 1));
  }

  template <bool kHorizontalOnly, bool kPredicated, int kLookupRatio = kRatio>
  svuint8_t interpolate_vector(const HorizontalTableBlock &block,
                               const uint8_t *src_top,
                               const uint8_t *src_bottom,
                               uint16_t yfrac) const KLEIDICV_STREAMING {
    svuint8_t left_idx = svld1(svptrue_b8(), block.left_idx);
    svuint8_t right_idx = svld1(svptrue_b8(), block.right_idx);
#if KLEIDICV_TARGET_SME2
    svuint16x2_t weights = svld1_x2(svptrue_c8(), block.xfrac);
#else
    svuint16x2_t weights = svcreate2(svld1(svptrue_b16(), block.xfrac),
                                     svld1_vnum(svptrue_b16(), block.xfrac, 1));
#endif
    svuint8_t top = interpolate_horizontal<kPredicated, kLookupRatio>(
        block, src_top, left_idx, right_idx, weights);
    if constexpr (!kHorizontalOnly) {
      svuint8_t bottom = interpolate_horizontal<kPredicated, kLookupRatio>(
          block, src_bottom, left_idx, right_idx, weights);
      top = lerp(top, bottom, static_cast<int16_t>(yfrac));
    }
    return top;
  }

  const size_t src_width_;
  const size_t dst_width_;
  const ptrdiff_t vector_length_;
  const ptrdiff_t block_length_;
  size_t vector_count_{0};
  // First blocks whose source loads and destination stores fit in the row.
  size_t full_vector_count_{0};
  std::unique_ptr<uint64_t, decltype(&std::free)> src_indices_{nullptr,
                                                               &std::free};
  std::unique_ptr<uint8_t, decltype(&std::free)> indices_fractions_{nullptr,
                                                                    &std::free};
};

}  // namespace resize_linear_generic_u8

// kChannels is the number of interleaved channels per pixel (1 to 4).
// kRatio counts the source vectors per row for one output block. If that
// lookup spans more than 256 bytes, a smaller block uses one source vector.
// When kUpsize is true (dst_width >= src_width), kRatio is 1 or 2.
// Downscaling uses 2 or 3, or 4 for RGB when src_width / dst_width > 2.8.
template <int kRatio, int kChannels, bool kUpsize>
kleidicv_error_t kleidicv_resize_generic_stripe_u8_sc(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end,
    uint8_t *dst,  // NOLINT
    size_t dst_stride, size_t dst_width, size_t dst_height) KLEIDICV_STREAMING {
  return resize_linear_generic_u8::ResizeGenericU8Operation::process_stripe<
      resize_linear_generic_u8::ResizeGenericU8Backend, kRatio, kChannels,
      kUpsize>(src, src_stride, src_width, src_height, y_begin, y_end, dst,
               dst_stride, dst_width, dst_height);
}

}  // namespace KLEIDICV_TARGET_NAMESPACE

#endif  // KLEIDICV_RESIZE_LINEAR_GENERIC_SC_H
