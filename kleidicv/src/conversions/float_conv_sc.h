// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_FLOAT_CONV_SC_H
#define KLEIDICV_FLOAT_CONV_SC_H

#include <cstdint>
#include <limits>
#include <type_traits>

#include "kleidicv/kleidicv.h"
#include "kleidicv/operation_validation.h"
#include "kleidicv/sve2.h"

namespace KLEIDICV_TARGET_NAMESPACE {
template <typename OutputType, typename Conversion>
class ConvertRowFromFloat {
 public:
  using SrcVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<float>;
  using SrcVectorType = typename SrcVecTraits::VectorType;
  using SrcVector4Type = typename SrcVecTraits::Vector4Type;
  using IntermediateVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<
      std::conditional_t<std::is_signed_v<OutputType>, int32_t, uint32_t>>;
  using IntermediateVectorType = typename IntermediateVecTraits::VectorType;
  using DstVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<OutputType>;
  using DstVectorType = typename DstVecTraits::VectorType;

  explicit ConvertRowFromFloat(Conversion& conversion) KLEIDICV_STREAMING
      : conversion_(conversion) {}

  void process_row(size_t width, Columns<const float> src,
                   Columns<OutputType> dst) KLEIDICV_STREAMING {
    LoopUnroll{width, SrcVecTraits::num_lanes()}
        .unroll_n_times<4>([&](size_t step) KLEIDICV_STREAMING {
          svbool_t pg = DstVecTraits::svptrue();
#if KLEIDICV_TARGET_SME2
          svcount_t pg_counter = DstVecTraits::svptrue_c();
          SrcVector4Type src4 = svld1_x4(pg_counter, &src[0]);
          SrcVectorType src_v0 = svget4(src4, 0);
          SrcVectorType src_v1 = svget4(src4, 1);
          SrcVectorType src_v2 = svget4(src4, 2);
          SrcVectorType src_v3 = svget4(src4, 3);
#else
          SrcVectorType src_v0 = svld1(pg, &src[0]);
          SrcVectorType src_v1 = svld1_vnum(pg, &src[0], 1);
          SrcVectorType src_v2 = svld1_vnum(pg, &src[0], 2);
          SrcVectorType src_v3 = svld1_vnum(pg, &src[0], 3);
#endif  // KLEIDICV_TARGET_SME2
          DstVectorType res0 =
              conversion_.vector_path(pg, src_v0, src_v1, src_v2, src_v3);
          svst1(pg, &dst[0], res0);
          src += ptrdiff_t(step);
          dst += ptrdiff_t(step);
        })
        .remaining([&](size_t length, size_t) KLEIDICV_STREAMING {
          size_t index = 0;
          svbool_t pg = SrcVecTraits::svwhilelt(index, length);
          while (svptest_first(SrcVecTraits::svptrue(), pg)) {
            SrcVectorType src_vector = svld1(pg, &src[ptrdiff_t(index)]);
            IntermediateVectorType result_vector =
                conversion_.remaining_path(pg, src_vector);
            svst1b(pg, &dst[ptrdiff_t(index)], result_vector);
            // Update loop counter and calculate the next governing predicate.
            index += SrcVecTraits::num_lanes();
            pg = SrcVecTraits::svwhilelt(index, length);
          }
        });
  }

 private:
  Conversion conversion_;
};  // end of class ConvertRowFromFloat<OutputType, Conversion>

template <typename OutputType>
class BiasAndExtractFromFloat {
  using SrcVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<float>;
  using SrcVectorType = typename SrcVecTraits::VectorType;
  using IntermediateVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<
      std::conditional_t<std::is_signed_v<OutputType>, int32_t, uint32_t>>;
  using IntermediateVectorType = typename IntermediateVecTraits::VectorType;
  using DstVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<OutputType>;
  using DstVectorType = typename DstVecTraits::VectorType;

 public:
  DstVectorType vector_path(svbool_t full_pg, SrcVectorType fsrc0,
                            SrcVectorType fsrc1, SrcVectorType fsrc2,
                            SrcVectorType fsrc3) KLEIDICV_STREAMING {
    fsrc0 = round_and_encode<OutputType>(full_pg, fsrc0);
    fsrc1 = round_and_encode<OutputType>(full_pg, fsrc1);
    fsrc2 = round_and_encode<OutputType>(full_pg, fsrc2);
    fsrc3 = round_and_encode<OutputType>(full_pg, fsrc3);

    // Keep the low byte of each encoded float, in source order.
    svuint8x4_t bytes =
        svcreate4(svreinterpret_u8_f32(fsrc0), svreinterpret_u8_f32(fsrc1),
                  svreinterpret_u8_f32(fsrc2), svreinterpret_u8_f32(fsrc3));
    svuint8_t result = svget4(svuzp_wrapper(bytes), 0);
    return convert<OutputType>(result);
  }

  IntermediateVectorType remaining_path(svbool_t pg,
                                        SrcVectorType src) KLEIDICV_STREAMING {
    SrcVectorType encoded = round_and_encode<OutputType>(pg, src);
    if constexpr (std::is_signed_v<OutputType>) {
      return svreinterpret_s32_f32(encoded);
    } else {
      return svreinterpret_u32_f32(encoded);
    }
  }

 private:
  // Round and convert float values by encoding the int8_t result in the lowest
  // byte of the resulting float's bit representation.
  // Use bias = 12,582,912 (0x1.8p23F). Between bias - 128 and bias + 127,
  // adjacent floats are exactly 1 integer apart, so the addition rounds using
  // the current rounding mode. The bias has float bits
  // 0x4B400000: its low byte starts at zero and records the rounded offset.
  //
  // Example with src = -2.7F and round-to-nearest:
  // 1. Add bias: 12,582,912 - 2.7 rounds to 12,582,909 (bias - 3).
  // 2. Clamp to [bias - 128, bias + 127]; this value is already in range.
  // 3. Its float bits are 0x4B3FFFFD. The low byte 0xFD represents int8_t -3.
  // This implementation expects FPCR.AH == 0 so NaNs survive clamping.
  // They are then mapped to +0, whose low byte encodes zero.
  template <typename O, std::enable_if_t<std::is_signed_v<O>, bool> = true>
  static SrcVectorType round_and_encode(svbool_t pg,
                                        SrcVectorType src) KLEIDICV_STREAMING {
    constexpr float bias = 0x1.8p23F;
    SrcVectorType zero = svdup_n_f32(bias);
    SrcVectorType lower = svdup_n_f32(bias + std::numeric_limits<O>::lowest());
    SrcVectorType upper = svdup_n_f32(bias + std::numeric_limits<O>::max());
    // Add before clamping to quiet signaling NaNs.
    SrcVectorType encoded = svadd_f32_x(pg, src, zero);
    // With AH == 0, preserve NaNs through clamping.
    encoded = svmax_f32_x(pg, encoded, lower);
    encoded = svmin_f32_x(pg, encoded, upper);
    // Finite encodings are positive; map quiet NaNs to +0 (low byte 0).
    return svmaxnm_n_f32_x(pg, encoded, 0.0F);
  }

  // Round and convert float values by encoding the uint8_t result in the lowest
  // byte of the resulting float's bit representation.
  // Use bias = 8,388,608 (0x1p23F). From bias to bias + 255, adjacent floats
  // are exactly 1 integer apart, so the addition rounds using the current
  // rounding mode. The bias has float bits
  // 0x4B000000: its low byte starts at zero and records the rounded offset.
  //
  // Example with src = 2.7F and round-to-nearest:
  // 1. Add bias: 8,388,608 + 2.7 rounds to 8,388,611 (bias + 3).
  // 2. Clamp to [bias, bias + 255]; this value is already in range.
  // 3. Its float bits are 0x4B000003. The low byte 0x03 represents uint8_t 3.
  // The bias addition quiets signaling NaNs; clamping then maps NaNs to
  // bias, whose low byte encodes zero. Negative inputs also map to bias;
  // large inputs saturate at 255.
  template <typename O, std::enable_if_t<!std::is_signed_v<O>, bool> = true>
  static SrcVectorType round_and_encode(svbool_t pg,
                                        SrcVectorType src) KLEIDICV_STREAMING {
    constexpr float bias = 0x1p23F;
    SrcVectorType zero = svdup_n_f32(bias);
    SrcVectorType upper = svdup_n_f32(bias + std::numeric_limits<O>::max());
    // Add before clamping to quiet signaling NaNs.
    SrcVectorType encoded = svadd_f32_x(pg, src, zero);
    return svclamp_wrapper(encoded, zero, upper);
  }

  // Preserve packed byte bits while selecting the output vector's signedness.
  template <typename O, std::enable_if_t<std::is_signed_v<O>, bool> = true>
  decltype(auto) convert(svuint8_t in) KLEIDICV_STREAMING {
    return svreinterpret_s8_u8(in);
  }

  template <typename O, std::enable_if_t<!std::is_signed_v<O>, bool> = true>
  decltype(auto) convert(svuint8_t in) KLEIDICV_STREAMING {
    return in;
  }
};  // end of class BiasAndExtractFromFloat<OutputType>

template <typename OutputType>
class DirectConvertFromFloat {
  using SrcVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<float>;
  using SrcVectorType = typename SrcVecTraits::VectorType;
  using IntermediateVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<
      std::conditional_t<std::is_signed_v<OutputType>, int32_t, uint32_t>>;
  using IntermediateVectorType = typename IntermediateVecTraits::VectorType;
  using DstVecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<OutputType>;
  using DstVectorType = typename DstVecTraits::VectorType;

 public:
  explicit DirectConvertFromFloat(svuint8_t& index) KLEIDICV_STREAMING
      : svqvct_wrapper(index) {}

  DstVectorType vector_path(svbool_t full_pg, SrcVectorType fsrc0,
                            SrcVectorType fsrc1, SrcVectorType fsrc2,
                            SrcVectorType fsrc3) KLEIDICV_STREAMING {
    fsrc0 = svrinti_f32_x(full_pg, fsrc0);
    fsrc1 = svrinti_f32_x(full_pg, fsrc1);
    fsrc2 = svrinti_f32_x(full_pg, fsrc2);
    fsrc3 = svrinti_f32_x(full_pg, fsrc3);

    auto _32bit_res0 = convert<OutputType>(full_pg, fsrc0);
    auto _32bit_res1 = convert<OutputType>(full_pg, fsrc1);
    auto _32bit_res2 = convert<OutputType>(full_pg, fsrc2);
    auto _32bit_res3 = convert<OutputType>(full_pg, fsrc3);

    return svqvct_wrapper(
        svcreate4(_32bit_res0, _32bit_res1, _32bit_res2, _32bit_res3));
  }
  IntermediateVectorType remaining_path(svbool_t& pg,
                                        SrcVectorType src) KLEIDICV_STREAMING {
    src = svrinti_f32_x(pg, src);

    if constexpr (std::is_signed_v<OutputType>) {
      constexpr float min_val = std::numeric_limits<OutputType>::lowest();
      svbool_t less = svcmplt_n_f32(pg, src, min_val);
      src = svdup_n_f32_m(src, less, min_val);
    }

    constexpr float max_val = std::numeric_limits<OutputType>::max();
    svbool_t greater = svcmpgt_n_f32(pg, src, max_val);
    src = svdup_n_f32_m(src, greater, max_val);

    if constexpr (std::is_signed_v<OutputType>) {
      return svcvt_s32_f32_x(pg, src);
    } else {
      return svcvt_u32_f32_x(pg, src);
    }
  }

 private:
  template <typename O, std::enable_if_t<std::is_signed_v<O>, int> = 0>
  decltype(auto) convert(svbool_t full_pg,
                         SrcVectorType in) KLEIDICV_STREAMING {
    return svcvt_s32_f32_x(full_pg, in);
  }

  template <typename O, std::enable_if_t<!std::is_signed_v<O>, int> = 0>
  decltype(auto) convert(svbool_t full_pg,
                         SrcVectorType in) KLEIDICV_STREAMING {
    return svcvt_u32_f32_x(full_pg, in);
  }

  SvqvctWrapper svqvct_wrapper;
};  // end of class DirectConvertFromFloat<OutputType>

template <typename InputType>
class ConvertToFloat {
 public:
  using VecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<float>;
  using VectorType = typename VecTraits::VectorType;
  using Vector2Type = typename VecTraits::Vector2Type;

  void process_row(size_t width, Columns<const InputType> src,
                   Columns<float> dst) KLEIDICV_STREAMING {
    LoopUnroll{width, VecTraits::num_lanes()}
        .unroll_twice([&](size_t step) KLEIDICV_STREAMING {
          svbool_t pg = VecTraits::svptrue();
          auto src_vect1 = load_src(pg, &src[0], 0);
          auto src_vect2 = load_src(pg, &src[0], 1);

          VectorType dst_vector1 = vector_path(pg, src_vect1);
          VectorType dst_vector2 = vector_path(pg, src_vect2);
#if KLEIDICV_TARGET_SME2
          svcount_t pg_counter = VecTraits::svptrue_c();
          Vector2Type res2 = svcreate2(dst_vector1, dst_vector2);
          svst1(pg_counter, &dst[0], res2);
#else
          svst1(pg, &dst[0], dst_vector1);
          svst1_vnum(pg, &dst[0], 1, dst_vector2);
#endif  // KLEIDICV_TARGET_SME2
          src += ptrdiff_t(step);
          dst += ptrdiff_t(step);
        })
        .remaining([&](size_t length, size_t) KLEIDICV_STREAMING {
          size_t index = 0;
          svbool_t pg = VecTraits::svwhilelt(index, length);
          while (svptest_first(VecTraits::svptrue(), pg)) {
            auto src_vect = load_src(pg, &src[ptrdiff_t(index)], 0);
            VectorType dst_vector = vector_path(pg, src_vect);
            svst1(pg, &dst[ptrdiff_t(index)], dst_vector);
            // Update loop counter and calculate the next governing predicate.
            index += VecTraits::num_lanes();
            pg = VecTraits::svwhilelt(index, length);
          }
        });
  }

 private:
  template <typename I, std::enable_if_t<std::is_same_v<I, svint32_t>, int> = 0>
  VectorType vector_path(svbool_t& pg, I src_vector) KLEIDICV_STREAMING {
    return svcvt_f32_s32_x(pg, src_vector);
  }
  template <typename I,
            std::enable_if_t<std::is_same_v<I, svuint32_t>, int> = 0>
  VectorType vector_path(svbool_t& pg, I src_vector) KLEIDICV_STREAMING {
    return svcvt_f32_u32_x(pg, src_vector);
  }

  template <
      typename I,
      std::enable_if_t<std::is_integral_v<I> && std::is_signed_v<I>, int> = 0>
  svint32_t load_src(svbool_t& pg, const I* src,
                     size_t vnum) KLEIDICV_STREAMING {
    svint32_t src_vect = svld1sb_vnum_s32(pg, src, vnum);
    return src_vect;
  }

  template <
      typename I,
      std::enable_if_t<std::is_integral_v<I> && !std::is_signed_v<I>, int> = 0>
  svuint32_t load_src(svbool_t& pg, const I* src,
                      size_t vnum) KLEIDICV_STREAMING {
    svuint32_t src_vect = svld1ub_vnum_u32(pg, src, vnum);
    return src_vect;
  }
};  // end of class ConvertToFloat<InputType>

template <typename InputType, typename OutputType>
static kleidicv_error_t float_conversion_sc(const InputType* src,
                                            size_t src_stride, OutputType* dst,
                                            size_t dst_stride, size_t width,
                                            size_t height) KLEIDICV_STREAMING {
  if (kleidicv_error_t err = unary_operation_validate(
          src, src_stride, dst, dst_stride, width, height)) {
    return err;
  }

  Rectangle rect{width, height};
  Rows<const InputType> src_rows{src, src_stride};
  Rows<OutputType> dst_rows{dst, dst_stride};
  // Use the original signed conversion for alternate handling or rounding
  // toward zero: the positive bias would encode -2.7 as -3 instead of -2.
  if constexpr (std::is_same_v<InputType, float>) {
    if constexpr (std::is_signed_v<OutputType>) {
      constexpr uint64_t kAlternateHandling = uint64_t{1} << 1;
      constexpr uint64_t kRoundingModeMask = uint64_t{3} << 22;
      uint64_t fpcr{};
      asm volatile("mrs %0, fpcr" : "=r"(fpcr));
      // FPCR.RMode[23:22] == 0b11 selects rounding toward zero.
      if ((fpcr & kAlternateHandling) != 0 ||
          (fpcr & kRoundingModeMask) == kRoundingModeMask) {
        svuint8_t index;
        DirectConvertFromFloat<OutputType> conversion{index};
        ConvertRowFromFloat<OutputType, decltype(conversion)> operation{
            conversion};
        zip_rows(operation, rect, src_rows, dst_rows);
        return KLEIDICV_OK;
      }
    }
    BiasAndExtractFromFloat<OutputType> conversion{};
    ConvertRowFromFloat<OutputType, decltype(conversion)> operation{conversion};
    zip_rows(operation, rect, src_rows, dst_rows);
    return KLEIDICV_OK;
  } else {
    ConvertToFloat<InputType> operation{};
    zip_rows(operation, rect, src_rows, dst_rows);
    return KLEIDICV_OK;
  }
}

}  // namespace KLEIDICV_TARGET_NAMESPACE

#endif  // KLEIDICV_FLOAT_CONV_SC_H
