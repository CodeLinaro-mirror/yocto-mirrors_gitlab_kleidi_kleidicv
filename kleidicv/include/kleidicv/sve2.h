// SPDX-FileCopyrightText: 2023 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_SVE2_H
#define KLEIDICV_SVE2_H

#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#endif
#include <arm_sve.h>

#include <utility>

#include "kleidicv/operations.h"
#include "kleidicv/utils.h"

// It is used by SVE2 and SME, the actual namespace will reflect it.
namespace KLEIDICV_TARGET_NAMESPACE {

// Context associated with SVE operations.
class Context {
 public:
  explicit Context(svbool_t &pg) KLEIDICV_STREAMING : pg_{pg} {}

  // Sets the predicate associated with the context to a given predicate.
  void set_predicate(svbool_t pg) KLEIDICV_STREAMING { pg_ = pg; }

  // Returns predicate associated with the context.
  svbool_t predicate() const KLEIDICV_STREAMING { return pg_; }

 protected:
  // Hold a reference to an svbool_t because a sizeless type cannot be a member.
  svbool_t &pg_;
};  // end of class Context

// Primary template to describe logically grouped properties of vectors.
template <typename ScalarType>
class VectorTypes;

template <>
class VectorTypes<int8_t> {
 public:
  using ScalarType = int8_t;
  using VectorType = svint8_t;
  using Vector2Type = svint8x2_t;
  using Vector3Type = svint8x3_t;
  using Vector4Type = svint8x4_t;
};  // end of class VectorTypes<int8_t>

template <>
class VectorTypes<uint8_t> {
 public:
  using ScalarType = uint8_t;
  using VectorType = svuint8_t;
  using Vector2Type = svuint8x2_t;
  using Vector3Type = svuint8x3_t;
  using Vector4Type = svuint8x4_t;
};  // end of class VectorTypes<uint8_t>

template <>
class VectorTypes<int16_t> {
 public:
  using ScalarType = int16_t;
  using VectorType = svint16_t;
  using Vector2Type = svint16x2_t;
  using Vector3Type = svint16x3_t;
  using Vector4Type = svint16x4_t;
};  // end of class VectorTypes<int16_t>

template <>
class VectorTypes<uint16_t> {
 public:
  using ScalarType = uint16_t;
  using VectorType = svuint16_t;
  using Vector2Type = svuint16x2_t;
  using Vector3Type = svuint16x3_t;
  using Vector4Type = svuint16x4_t;
};  // end of class VectorTypes<uint16_t>

template <>
class VectorTypes<int32_t> {
 public:
  using ScalarType = int32_t;
  using VectorType = svint32_t;
  using Vector2Type = svint32x2_t;
  using Vector3Type = svint32x3_t;
  using Vector4Type = svint32x4_t;
};  // end of class VectorTypes<int32_t>

template <>
class VectorTypes<uint32_t> {
 public:
  using ScalarType = uint32_t;
  using VectorType = svuint32_t;
  using Vector2Type = svuint32x2_t;
  using Vector3Type = svuint32x3_t;
  using Vector4Type = svuint32x4_t;
};  // end of class VectorTypes<uint32_t>

template <>
class VectorTypes<int64_t> {
 public:
  using ScalarType = int64_t;
  using VectorType = svint64_t;
  using Vector2Type = svint64x2_t;
  using Vector3Type = svint64x3_t;
  using Vector4Type = svint64x4_t;
};  // end of class VectorTypes<int64_t>

template <>
class VectorTypes<uint64_t> {
 public:
  using ScalarType = uint64_t;
  using VectorType = svuint64_t;
  using Vector2Type = svuint64x2_t;
  using Vector3Type = svuint64x3_t;
  using Vector4Type = svuint64x4_t;
};  // end of class VectorTypes<uint64_t>

template <>
class VectorTypes<float> {
 public:
  using ScalarType = float;
  using VectorType = svfloat32_t;
  using Vector2Type = svfloat32x2_t;
  using Vector3Type = svfloat32x3_t;
  using Vector4Type = svfloat32x4_t;
};  // end of class VectorTypes<float>

template <>
class VectorTypes<double> {
 public:
  using ScalarType = double;
  using VectorType = svfloat64_t;
  using Vector2Type = svfloat64x2_t;
  using Vector3Type = svfloat64x3_t;
  using Vector4Type = svfloat64x4_t;
};  // end of class VectorTypes<double>

template <>
class VectorTypes<float16_t> {
 public:
  using ScalarType = float16_t;
  using VectorType = svfloat16_t;
  using Vector2Type = svfloat16x2_t;
  using Vector3Type = svfloat16x3_t;
  using Vector4Type = svfloat16x4_t;
};  // end of class VectorTypes<float16_t>

// Base class for all SVE vector traits.
template <typename ScalarType>
class VecTraitsBase : public VectorTypes<ScalarType> {
 public:
  using typename VectorTypes<ScalarType>::VectorType;
  using typename VectorTypes<ScalarType>::Vector2Type;
  using typename VectorTypes<ScalarType>::Vector4Type;

  // Number of lanes in a vector.
  static inline size_t num_lanes() KLEIDICV_STREAMING {
    return static_cast<size_t>(svcnt());
  }

  // Maximum number of lanes in a vector.
  static constexpr size_t max_num_lanes() KLEIDICV_STREAMING {
    return 256 / sizeof(ScalarType);
  }

  // Loads a single vector from 'src'.
  static inline void load(Context ctx, const ScalarType *src,
                          VectorType &vec) KLEIDICV_STREAMING {
    vec = svld1(ctx.predicate(), &src[0]);
  }

  // Loads two consecutive vectors from 'src'.
  static inline void load_consecutive(Context ctx, const ScalarType *src,
                                      VectorType &vec_0,
                                      VectorType &vec_1) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    // Assuming that ctx contains a full predicate.
    (void)ctx;
    svcount_t p_counter = svptrue_c();
    Vector2Type v = svld1_x2(p_counter, &src[0]);
    vec_0 = svget2(v, 0);
    vec_1 = svget2(v, 1);
#else
    vec_0 = svld1(ctx.predicate(), &src[0]);
    vec_1 = svld1_vnum(ctx.predicate(), &src[0], 1);
#endif
  }

  // Loads four consecutive vectors from 'src'.
  static inline void load_consecutive(Context ctx, const ScalarType *src,
                                      VectorType &vec_0, VectorType &vec_1,
                                      VectorType &vec_2,
                                      VectorType &vec_3) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    // Assuming that ctx contains a full predicate.
    (void)ctx;
    svcount_t p_counter = svptrue_c();
    Vector4Type v = svld1_x4(p_counter, &src[0]);
    vec_0 = svget4(v, 0);
    vec_1 = svget4(v, 1);
    vec_2 = svget4(v, 2);
    vec_3 = svget4(v, 3);
#else
    vec_0 = svld1(ctx.predicate(), &src[0]);
    vec_1 = svld1_vnum(ctx.predicate(), &src[0], 1);
    vec_2 = svld1_vnum(ctx.predicate(), &src[0], 2);
    vec_3 = svld1_vnum(ctx.predicate(), &src[0], 3);
#endif
  }

  // Stores a single vector to 'dst'.
  static inline void store(Context ctx, VectorType vec,
                           ScalarType *dst) KLEIDICV_STREAMING {
    svst1(ctx.predicate(), &dst[0], vec);
  }

  // Stores two consecutive vectors to 'dst'.
  static inline void store_consecutive(Context ctx, VectorType vec_0,
                                       VectorType vec_1,
                                       ScalarType *dst) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    // Assuming that ctx contains a full predicate.
    (void)ctx;
    svcount_t p_counter = svptrue_c();
    Vector2Type v = svcreate2(vec_0, vec_1);
    svst1(p_counter, &dst[0], v);
#else
    svst1(ctx.predicate(), &dst[0], vec_0);
    svst1_vnum(ctx.predicate(), &dst[0], 1, vec_1);
#endif
  }

  // Stores four consecutive vectors to 'dst'.
  static inline void store_consecutive(Context ctx, VectorType vec_0,
                                       VectorType vec_1, VectorType vec_2,
                                       VectorType vec_3,
                                       ScalarType *dst) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
    // Assuming that ctx contains a full predicate.
    (void)ctx;
    svcount_t p_counter = svptrue_c();
    Vector4Type v = svcreate4(vec_0, vec_1, vec_2, vec_3);
    svst1(p_counter, &dst[0], v);
#else
    svst1(ctx.predicate(), &dst[0], vec_0);
    svst1_vnum(ctx.predicate(), &dst[0], 1, vec_1);
    svst1_vnum(ctx.predicate(), &dst[0], 2, vec_2);
    svst1_vnum(ctx.predicate(), &dst[0], 3, vec_3);
#endif
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int8_t), uint64_t> svcnt()
      KLEIDICV_STREAMING {
    return svcntb();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int16_t), uint64_t> svcnt()
      KLEIDICV_STREAMING {
    return svcnth();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int32_t), uint64_t> svcnt()
      KLEIDICV_STREAMING {
    return svcntw();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int64_t), uint64_t> svcnt()
      KLEIDICV_STREAMING {
    return svcntd();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int8_t), uint64_t> svcntp(
      svbool_t pg) KLEIDICV_STREAMING {
    return svcntp_b8(pg, pg);
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int16_t), uint64_t> svcntp(
      svbool_t pg) KLEIDICV_STREAMING {
    return svcntp_b16(pg, pg);
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int32_t), uint64_t> svcntp(
      svbool_t pg) KLEIDICV_STREAMING {
    return svcntp_b32(pg, pg);
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int64_t), uint64_t> svcntp(
      svbool_t pg) KLEIDICV_STREAMING {
    return svcntp_b64(pg, pg);
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int8_t), svbool_t> svptrue()
      KLEIDICV_STREAMING {
    return svptrue_b8();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int16_t), svbool_t> svptrue()
      KLEIDICV_STREAMING {
    return svptrue_b16();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int32_t), svbool_t> svptrue()
      KLEIDICV_STREAMING {
    return svptrue_b32();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int64_t), svbool_t> svptrue()
      KLEIDICV_STREAMING {
    return svptrue_b64();
  }

#if KLEIDICV_TARGET_SME2
  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int8_t), svcount_t> svptrue_c()
      KLEIDICV_STREAMING {
    return svptrue_c8();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int16_t), svcount_t> svptrue_c()
      KLEIDICV_STREAMING {
    return svptrue_c16();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int32_t), svcount_t> svptrue_c()
      KLEIDICV_STREAMING {
    return svptrue_c32();
  }

  template <typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int64_t), svcount_t> svptrue_c()
      KLEIDICV_STREAMING {
    return svptrue_c64();
  }
#endif  // KLEIDICV_TARGET_SME2

  template <enum svpattern pat, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int8_t), svbool_t> svptrue_pat()
      KLEIDICV_STREAMING {
    return svptrue_pat_b8(pat);
  }

  template <enum svpattern pat, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int16_t), svbool_t> svptrue_pat()
      KLEIDICV_STREAMING {
    return svptrue_pat_b16(pat);
  }

  template <enum svpattern pat, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int32_t), svbool_t> svptrue_pat()
      KLEIDICV_STREAMING {
    return svptrue_pat_b32(pat);
  }

  template <enum svpattern pat, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int64_t), svbool_t> svptrue_pat()
      KLEIDICV_STREAMING {
    return svptrue_pat_b64(pat);
  }

  template <typename IndexType, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int8_t), svbool_t> svwhilelt(
      IndexType index, IndexType max_index) KLEIDICV_STREAMING {
    if constexpr (std::is_same_v<IndexType, size_t>) {
      return svwhilelt_b8_u64(index, max_index);
    } else if constexpr (std::is_same_v<IndexType, ptrdiff_t>) {
      return svwhilelt_b8_s64(index, max_index);
    } else {
      return svwhilelt_b8(index, max_index);
    }
  }

  template <typename IndexType, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int16_t), svbool_t> svwhilelt(
      IndexType index, IndexType max_index) KLEIDICV_STREAMING {
    if constexpr (std::is_same_v<IndexType, size_t>) {
      return svwhilelt_b16_u64(index, max_index);
    } else if constexpr (std::is_same_v<IndexType, ptrdiff_t>) {
      return svwhilelt_b16_s64(index, max_index);
    } else {
      return svwhilelt_b16(index, max_index);
    }
  }

  template <typename IndexType, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int32_t), svbool_t> svwhilelt(
      IndexType index, IndexType max_index) KLEIDICV_STREAMING {
    if constexpr (std::is_same_v<IndexType, size_t>) {
      return svwhilelt_b32_u64(index, max_index);
    } else if constexpr (std::is_same_v<IndexType, ptrdiff_t>) {
      return svwhilelt_b32_s64(index, max_index);
    } else {
      return svwhilelt_b32(index, max_index);
    }
  }

  template <typename IndexType, typename T = ScalarType>
  static std::enable_if_t<sizeof(T) == sizeof(int64_t), svbool_t> svwhilelt(
      IndexType index, IndexType max_index) KLEIDICV_STREAMING {
    if constexpr (std::is_same_v<IndexType, size_t>) {
      return svwhilelt_b64_u64(index, max_index);
    } else if constexpr (std::is_same_v<IndexType, ptrdiff_t>) {
      return svwhilelt_b64_s64(index, max_index);
    } else {
      return svwhilelt_b64(index, max_index);
    }
  }

  // Expands a single predicate into multiple predicates for use in consecutive
  // operations. The input predicate must contain consecutive active lanes
  // starting from the lowest index. The resulting predicates collectively span
  // N times the number of lanes in the input predicate, where N is the number
  // of generated predicates.
  template <typename... Predicates>
  static void make_consecutive_predicates(
      svbool_t pg_single, Predicates &...pg_multi) KLEIDICV_STREAMING {
    static_assert((std::is_same_v<Predicates, svbool_t> && ...));
    int64_t length =
        static_cast<int64_t>(sizeof...(pg_multi)) * svcntp(pg_single);

    auto assign = [&](svbool_t &out) KLEIDICV_STREAMING {
      out = svwhilelt(int64_t{0}, length);
      length -= static_cast<int64_t>(num_lanes());
    };

    (assign(pg_multi), ...);
  }
};  // end of class VecTraitsBase<ScalarType>

// Primary template for SVE vector traits.
template <typename ScalarType>
class VecTraits : public VecTraitsBase<ScalarType> {};

template <>
class VecTraits<int8_t> : public VecTraitsBase<int8_t> {
 public:
  static inline svint8_t svdup(int8_t v) KLEIDICV_STREAMING {
    return svdup_s8(v);
  }
  static inline svint8_t svindex(int8_t base, int8_t step) KLEIDICV_STREAMING {
    return svindex_s8(base, step);
  }
  static inline svint8_t svreinterpret(svuint8_t v) KLEIDICV_STREAMING {
    return svreinterpret_s8(v);
  }
  static inline svint8_t svasr_n(svbool_t pg, svint8_t v,
                                 uint8_t s) KLEIDICV_STREAMING {
    return svasr_n_s8_x(pg, v, s);
  }
};  // end of class VecTraits<int8_t>

template <>
class VecTraits<uint8_t> : public VecTraitsBase<uint8_t> {
 public:
  static inline svuint8_t svdup(uint8_t v) KLEIDICV_STREAMING {
    return svdup_u8(v);
  }
  static inline svuint8_t svindex(uint8_t base,
                                  uint8_t step) KLEIDICV_STREAMING {
    return svindex_u8(base, step);
  }
  static inline svuint8_t svreinterpret(svint8_t v) KLEIDICV_STREAMING {
    return svreinterpret_u8(v);
  }
  static inline svuint8_t svsub(svbool_t pg, svuint8_t v,
                                svuint8_t u) KLEIDICV_STREAMING {
    return svsub_u8_x(pg, v, u);
  }
  static inline svuint8_t svhsub(svbool_t pg, svuint8_t v,
                                 svuint8_t u) KLEIDICV_STREAMING {
    return svhsub_u8_x(pg, v, u);
  }
};  // end of class VecTraits<uint8_t>

template <>
class VecTraits<int16_t> : public VecTraitsBase<int16_t> {
 public:
  static inline svint16_t svdup(int16_t v) KLEIDICV_STREAMING {
    return svdup_s16(v);
  }
  static inline svint16_t svindex(int16_t base,
                                  int16_t step) KLEIDICV_STREAMING {
    return svindex_s16(base, step);
  }
  static inline svint16_t svreinterpret(svuint16_t v) KLEIDICV_STREAMING {
    return svreinterpret_s16(v);
  }
};  // end of class VecTraits<int16_t>

template <>
class VecTraits<uint16_t> : public VecTraitsBase<uint16_t> {
 public:
  static inline svuint16_t svdup(uint16_t v) KLEIDICV_STREAMING {
    return svdup_u16(v);
  }
  static inline svuint16_t svindex(uint16_t base,
                                   uint16_t step) KLEIDICV_STREAMING {
    return svindex_u16(base, step);
  }
  static inline svuint16_t svreinterpret(svint16_t v) KLEIDICV_STREAMING {
    return svreinterpret_u16(v);
  }
};  // end of class VecTraits<uint16_t>

template <>
class VecTraits<int32_t> : public VecTraitsBase<int32_t> {
 public:
  static inline svint32_t svdup(int32_t v) KLEIDICV_STREAMING {
    return svdup_s32(v);
  }
  static inline svint32_t svindex(int32_t base,
                                  int32_t step) KLEIDICV_STREAMING {
    return svindex_s32(base, step);
  }
  static inline svint32_t svreinterpret(svuint32_t v) KLEIDICV_STREAMING {
    return svreinterpret_s32(v);
  }
};  // end of class VecTraits<int32_t>

template <>
class VecTraits<uint32_t> : public VecTraitsBase<uint32_t> {
 public:
  static inline svuint32_t svdup(uint32_t v) KLEIDICV_STREAMING {
    return svdup_u32(v);
  }
  static inline svuint32_t svindex(uint32_t base,
                                   uint32_t step) KLEIDICV_STREAMING {
    return svindex_u32(base, step);
  }
  static inline svuint32_t svreinterpret(svint32_t v) KLEIDICV_STREAMING {
    return svreinterpret_u32(v);
  }
};  // end of class VecTraits<uint32_t>

template <>
class VecTraits<int64_t> : public VecTraitsBase<int64_t> {
 public:
  static inline svint64_t svdup(int64_t v) KLEIDICV_STREAMING {
    return svdup_s64(v);
  }
  static inline svint64_t svindex(int64_t base,
                                  int64_t step) KLEIDICV_STREAMING {
    return svindex_s64(base, step);
  }
  static inline svint64_t svreinterpret(svuint64_t v) KLEIDICV_STREAMING {
    return svreinterpret_s64(v);
  }
};  // end of class VecTraits<int64_t>

template <>
class VecTraits<uint64_t> : public VecTraitsBase<uint64_t> {
 public:
  static inline svuint64_t svdup(uint64_t v) KLEIDICV_STREAMING {
    return svdup_u64(v);
  }
  static inline svuint64_t svindex(uint64_t base,
                                   uint64_t step) KLEIDICV_STREAMING {
    return svindex_u64(base, step);
  }
  static inline svuint64_t svreinterpret(svint64_t v) KLEIDICV_STREAMING {
    return svreinterpret_u64(v);
  }
};  // end of class VecTraits<uint64_t>

template <>
class VecTraits<float> : public VecTraitsBase<float> {
 public:
  static inline svfloat32_t svdup(float v) KLEIDICV_STREAMING {
    return svdup_f32(v);
  }
  static inline svfloat32_t svsub(svbool_t pg, svfloat32_t v,
                                  svfloat32_t u) KLEIDICV_STREAMING {
    return svsub_f32_x(pg, v, u);
  }
};  // end of class VecTraits<float>

template <>
class VecTraits<double> : public VecTraitsBase<double> {
 public:
  static inline svfloat64_t svdup(double v) KLEIDICV_STREAMING {
    return svdup_f64(v);
  }
};  // end of class VecTraits<double>

template <>
class VecTraits<float16_t> : public VecTraitsBase<float16_t> {
 public:
  static inline svfloat16_t svdup(float16_t v) KLEIDICV_STREAMING {
    return svdup_f16(v);
  }
};  // end of class VecTraits<float16_t>

// Adapter which adds context and forwards arguments.
template <typename OperationType>
class OperationContextAdapter : public OperationBase<OperationType> {
  // Shorten rows: no need to write 'this->'.
  using OperationBase<OperationType>::operation;
  using OperationBase<OperationType>::num_lanes;

 public:
  using ContextType = Context;
  using VecTraits = typename OperationBase<OperationType>::VecTraits;

  explicit OperationContextAdapter(OperationType &operation) KLEIDICV_STREAMING
      : OperationBase<OperationType>(operation) {}

  // Forwards vector_path_2x() calls to the inner operation.
  template <typename... ArgTypes>
  void vector_path_2x(ArgTypes &&...args) KLEIDICV_STREAMING {
    svbool_t ctx_pg;
    ContextType ctx{ctx_pg};
    ctx.set_predicate(VecTraits::svptrue());
    operation().vector_path_2x(ctx, std::forward<ArgTypes>(args)...);
  }

  // Forwards vector_path() calls to the inner operation.
  template <typename... ArgTypes>
  void vector_path(ArgTypes &&...args) KLEIDICV_STREAMING {
    svbool_t ctx_pg;
    ContextType ctx{ctx_pg};
    ctx.set_predicate(VecTraits::svptrue());
    operation().vector_path(ctx, std::forward<ArgTypes>(args)...);
  }

  // Forwards remaining_path() calls to the inner operation if the concrete
  // operation is unrolled once.
  template <typename... ColumnTypes, typename T = OperationType>
  std::enable_if_t<T::is_unrolled_once()> remaining_path(
      size_t length, ColumnTypes &&...columns) KLEIDICV_STREAMING {
    svbool_t ctx_pg;
    ContextType ctx{ctx_pg};
    ctx.set_predicate(VecTraits::svwhilelt(size_t{0}, length));
    operation().remaining_path(ctx, std::forward<ColumnTypes>(columns)...);
  }

  // Forwards remaining_path() calls to the inner operation if the concrete
  // operation is not unrolled once.
  template <typename... ColumnTypes, typename T = OperationType>
  std::enable_if_t<!T::is_unrolled_once()> remaining_path(
      size_t length, ColumnTypes... columns) KLEIDICV_STREAMING {
    svbool_t ctx_pg;
    ContextType ctx{ctx_pg};

    size_t index = 0;
    ctx.set_predicate(VecTraits::svwhilelt(index, length));
    while (svptest_first(VecTraits::svptrue(), ctx.predicate())) {
      operation().remaining_path(ctx, columns.at(index)...);
      // Update loop counter and calculate the next governing predicate.
      index += num_lanes();
      ctx.set_predicate(VecTraits::svwhilelt(index, length));
    }
  }
};  // end of class OperationContextAdapter<OperationType>

// Adapter which implements remaining_path() for general SVE2 operations.
template <typename OperationType>
class RemainingPathAdapter : public OperationBase<OperationType> {
 public:
  using ContextType = Context;

  explicit RemainingPathAdapter(OperationType &operation) KLEIDICV_STREAMING
      : OperationBase<OperationType>(operation) {}

  // Forwards remaining_path() to either vector_path() or tail_path() of the
  // inner operation depending on what is requested by the innermost operation.
  template <typename... ArgTypes>
  void remaining_path(ArgTypes... args) KLEIDICV_STREAMING {
    if constexpr (OperationType::uses_tail_path()) {
      this->operation().tail_path(std::forward<ArgTypes>(args)...);
    } else {
      this->operation().vector_path(std::forward<ArgTypes>(args)...);
    }
  }
};  // end of class RemainingPathAdapter<OperationType>

// Shorthand for applying a generic unrolled SVE2 operation.
template <typename OperationType, typename... ArgTypes>
void apply_operation_by_rows(OperationType &operation,
                             ArgTypes &&...args) KLEIDICV_STREAMING {
  ForwardingOperation forwarding_operation{operation};
  OperationAdapter operation_adapter{forwarding_operation};
  RemainingPathAdapter remaining_path_adapter{operation_adapter};
  OperationContextAdapter context_adapter{remaining_path_adapter};
  RowBasedOperation row_based_operation{context_adapter};
  zip_rows(row_based_operation, std::forward<ArgTypes>(args)...);
}

// Swap two variables, since some C++ Standard Library implementations do not
// allow using std::swap for SVE vectors.
template <typename T>
static inline void swap_scalable(T &a, T &b) KLEIDICV_STREAMING {
  T tmp = a;
  a = b;
  b = tmp;
}

// The following wrapper is used as a workaround to treat SVE variables as a 2D
// array.
template <typename VectorType, size_t Rows, size_t Cols>
class ScalableVectorArray2D {
 public:
  std::reference_wrapper<VectorType> window[Rows][Cols];
  VectorType &operator()(int row, int col) KLEIDICV_STREAMING {
    return window[row][col].get();
  }
};

template <typename VectorType, size_t element_size>
class ScalableVectorArray1D {
 public:
  std::reference_wrapper<VectorType> window[element_size];
  VectorType &operator()(int index) KLEIDICV_STREAMING {
    return window[index].get();
  }
};

#if KLEIDICV_TARGET_SME2

// To provide svqvct_[u8|s8|...] functionality for any scalable SIMD backend.
class SvqvctWrapper {
 public:
  explicit SvqvctWrapper(svuint8_t &) KLEIDICV_STREAMING {}

  svuint8_t operator()(svuint32x4_t input) const KLEIDICV_STREAMING {
    return svqcvt_u8(input);
  }

  svint8_t operator()(svint32x4_t input) const KLEIDICV_STREAMING {
    return svqcvt_s8(input);
  }
};

#else  // KLEIDICV_TARGET_SME2

// To provide svqvct_[u8|s8|...] functionality for any scalable SIMD backend.
class SvqvctWrapper {
 public:
  explicit SvqvctWrapper(svuint8_t &index) KLEIDICV_STREAMING : index_(index) {
    // Index generation to reorder converted values by tbl instruction
    auto index0 = svindex_u8(0, 4);
    auto index1 = svindex_u8(1, 4);
    auto index2 = svindex_u8(2, 4);
    auto index3 = svindex_u8(3, 4);

    svbool_t pg = svwhilelt_b8(uint64_t(0), svcntb() / 4);

    index_ = svsplice(pg, index3, svdup_u8(0));
    index_ = svsplice(pg, index2, index_);
    index_ = svsplice(pg, index1, index_);
    index_ = svsplice(pg, index0, index_);
  }

  template <typename T>
  auto operator()(T input) const KLEIDICV_STREAMING {
    auto half_width_res0 = svqxtnb(svget4(input, 0));
    half_width_res0 = svqxtnt(half_width_res0, svget4(input, 2));

    auto half_width_res1 = svqxtnb(svget4(input, 1));
    half_width_res1 = svqxtnt(half_width_res1, svget4(input, 3));

    auto quarter_width_res = svqxtnb(half_width_res0);
    quarter_width_res = svqxtnt(quarter_width_res, half_width_res1);

    return svtbl(quarter_width_res, index_);
  }

 private:
  // This mimics treating `index_` as a member variable, but scalable types
  // cannot be declared that way, so the caller owns the storage.
  svuint8_t &index_;
};

#endif  // KLEIDICV_TARGET_SME2

// Provides four-vector byte deinterleaving for every scalable SIMD backend.
KLEIDICV_FORCE_INLINE svuint8x4_t svuzp_wrapper(svuint8x4_t input)
    KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
  return svuzp_u8_x4(input);
#else
  svuint16_t even01 = svuzp1_u16(svreinterpret_u16(svget4(input, 0)),
                                 svreinterpret_u16(svget4(input, 1)));
  svuint16_t even23 = svuzp1_u16(svreinterpret_u16(svget4(input, 2)),
                                 svreinterpret_u16(svget4(input, 3)));
  svuint16_t odd01 = svuzp2_u16(svreinterpret_u16(svget4(input, 0)),
                                svreinterpret_u16(svget4(input, 1)));
  svuint16_t odd23 = svuzp2_u16(svreinterpret_u16(svget4(input, 2)),
                                svreinterpret_u16(svget4(input, 3)));

  svuint8_t res0 =
      svuzp1_u8(svreinterpret_u8(even01), svreinterpret_u8(even23));
  svuint8_t res1 =
      svuzp2_u8(svreinterpret_u8(even01), svreinterpret_u8(even23));
  svuint8_t res2 = svuzp1_u8(svreinterpret_u8(odd01), svreinterpret_u8(odd23));
  svuint8_t res3 = svuzp2_u8(svreinterpret_u8(odd01), svreinterpret_u8(odd23));
  return svcreate4(res0, res1, res2, res3);
#endif  // KLEIDICV_TARGET_SME2
}

// Provides float32 clamping for every scalable SIMD backend.
KLEIDICV_FORCE_INLINE svfloat32_t
svclamp_wrapper(svfloat32_t input, svfloat32_t lower,
                svfloat32_t upper) KLEIDICV_STREAMING {
#if KLEIDICV_TARGET_SME2
  return svclamp_f32(input, lower, upper);
#else
  svbool_t pg = svptrue_b32();
  input = svmaxnm_f32_x(pg, input, lower);
  return svminnm_f32_x(pg, input, upper);
#endif  // KLEIDICV_TARGET_SME2
}

#if KLEIDICV_TARGET_SME || KLEIDICV_TARGET_SME2
// Provides multi-vector svzip functionality for both SME backends.
#if KLEIDICV_TARGET_SME2
template <typename T>
KLEIDICV_FORCE_INLINE auto svzip_wrapper(T input)
    KLEIDICV_STREAMING KLEIDICV_PRESERVES_ZA {
  return svzip(input);
}
#else
KLEIDICV_FORCE_INLINE svuint8x4_t svzip_wrapper(svuint8x4_t input)
    KLEIDICV_STREAMING KLEIDICV_PRESERVES_ZA {
  svuint8_t tmp0 = svzip1(svget4(input, 0), svget4(input, 1));
  svuint8_t tmp1 = svzip1(svget4(input, 2), svget4(input, 3));
  svuint8_t tmp2 = svzip2(svget4(input, 0), svget4(input, 1));
  svuint8_t tmp3 = svzip2(svget4(input, 2), svget4(input, 3));

  svuint16_t wide_tmp0 =
      svzip1(svreinterpret_u16(tmp0), svreinterpret_u16(tmp1));
  svuint16_t wide_tmp1 =
      svzip2(svreinterpret_u16(tmp0), svreinterpret_u16(tmp1));
  svuint16_t wide_tmp2 =
      svzip1(svreinterpret_u16(tmp2), svreinterpret_u16(tmp3));
  svuint16_t wide_tmp3 =
      svzip2(svreinterpret_u16(tmp2), svreinterpret_u16(tmp3));

  return svcreate4(svreinterpret_u8(wide_tmp0), svreinterpret_u8(wide_tmp1),
                   svreinterpret_u8(wide_tmp2), svreinterpret_u8(wide_tmp3));
}

KLEIDICV_FORCE_INLINE svuint32x2_t svzip_wrapper(svuint32x2_t input)
    KLEIDICV_STREAMING KLEIDICV_PRESERVES_ZA {
  return svcreate2(svzip1(svget2(input, 0), svget2(input, 1)),
                   svzip2(svget2(input, 0), svget2(input, 1)));
}

KLEIDICV_FORCE_INLINE svuint32x4_t svzip_wrapper(svuint32x4_t input)
    KLEIDICV_STREAMING KLEIDICV_PRESERVES_ZA {
  svuint32_t tmp0 = svzip1(svget4(input, 0), svget4(input, 1));
  svuint32_t tmp1 = svzip1(svget4(input, 2), svget4(input, 3));
  svuint32_t tmp2 = svzip2(svget4(input, 0), svget4(input, 1));
  svuint32_t tmp3 = svzip2(svget4(input, 2), svget4(input, 3));

  svuint64_t wide_tmp0 =
      svzip1(svreinterpret_u64(tmp0), svreinterpret_u64(tmp1));
  svuint64_t wide_tmp1 =
      svzip2(svreinterpret_u64(tmp0), svreinterpret_u64(tmp1));
  svuint64_t wide_tmp2 =
      svzip1(svreinterpret_u64(tmp2), svreinterpret_u64(tmp3));
  svuint64_t wide_tmp3 =
      svzip2(svreinterpret_u64(tmp2), svreinterpret_u64(tmp3));

  return svcreate4(svreinterpret_u32(wide_tmp0), svreinterpret_u32(wide_tmp1),
                   svreinterpret_u32(wide_tmp2), svreinterpret_u32(wide_tmp3));
}
#endif  // KLEIDICV_TARGET_SME2

// Provides multi-vector saturating rounding shift-right-and-narrow
// functionality for both SME backends.
class SvqrshrWrapper {
 public:
#if KLEIDICV_TARGET_SME2
  explicit SvqrshrWrapper(svuint8_t &) KLEIDICV_STREAMING {}
#else
  explicit SvqrshrWrapper(svuint8_t &index) KLEIDICV_STREAMING : index_(index) {
    const svuint8_t index0 = svindex_u8(0, 4);
    const svuint8_t index1 = svindex_u8(1, 4);
    const svuint8_t index2 = svindex_u8(2, 4);
    const svuint8_t index3 = svindex_u8(3, 4);
    const svbool_t pg = svwhilelt_b8(uint64_t(0), svcntb() / 4);

    index_ = svsplice(pg, index3, svdup_u8(0));
    index_ = svsplice(pg, index2, index_);
    index_ = svsplice(pg, index1, index_);
    index_ = svsplice(pg, index0, index_);
  }
#endif  // KLEIDICV_TARGET_SME2

  template <uint64_t Shift>
  KLEIDICV_FORCE_INLINE svuint8_t operator()(svuint32x4_t input) const
      KLEIDICV_STREAMING KLEIDICV_PRESERVES_ZA {
#if KLEIDICV_TARGET_SME2
    return svqrshr_n_u8_u32_x4(input, Shift);
#else
    svuint16_t half_width_res0 = svqrshrnb_n_u32(svget4(input, 0), Shift);
    half_width_res0 = svqrshrnt_n_u32(half_width_res0, svget4(input, 2), Shift);

    svuint16_t half_width_res1 = svqrshrnb_n_u32(svget4(input, 1), Shift);
    half_width_res1 = svqrshrnt_n_u32(half_width_res1, svget4(input, 3), Shift);

    svuint8_t quarter_width_res = svqxtnb(half_width_res0);
    quarter_width_res = svqxtnt(quarter_width_res, half_width_res1);
    return svtbl(quarter_width_res, index_);
#endif  // KLEIDICV_TARGET_SME2
  }

 private:
#if !KLEIDICV_TARGET_SME2
  // The caller owns the index because scalable vectors cannot be class members.
  svuint8_t &index_;
#endif  // !KLEIDICV_TARGET_SME2
};

// Loads four consecutive vectors for both SME backends.
KLEIDICV_FORCE_INLINE svuint8x4_t svld1_u8_x4_wrapper(const uint8_t *src)
    KLEIDICV_STREAMING KLEIDICV_PRESERVES_ZA {
#if KLEIDICV_TARGET_SME2
  return svld1_u8_x4(svptrue_c8(), src);
#else
  const svbool_t pg = svptrue_b8();
  return svcreate4(svld1_vnum_u8(pg, src, 0), svld1_vnum_u8(pg, src, 1),
                   svld1_vnum_u8(pg, src, 2), svld1_vnum_u8(pg, src, 3));
#endif  // KLEIDICV_TARGET_SME2
}

// Reads four consecutive vertical ZA32 slices for every SME backend.
template <uint64_t TileIndex>
KLEIDICV_FORCE_INLINE svuint32x4_t svread_ver_za32_u32_vg4_wrapper(
    uint32_t slice) KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
#if KLEIDICV_TARGET_SME2
  return svread_ver_za32_u32_vg4(TileIndex, slice);
#else
  const svbool_t pg = svptrue_b32();
  const svuint32_t zero = svdup_u32(0);
  return svcreate4(svread_ver_za32_u32_m(zero, pg, TileIndex, slice),
                   svread_ver_za32_u32_m(zero, pg, TileIndex, slice + 1),
                   svread_ver_za32_u32_m(zero, pg, TileIndex, slice + 2),
                   svread_ver_za32_u32_m(zero, pg, TileIndex, slice + 3));
#endif  // KLEIDICV_TARGET_SME2
}

// Reads the same logical ZA32 row from tiles 0-3 for every SME backend.
KLEIDICV_FORCE_INLINE svuint32x4_t svread_hor_za32_u32_x4_wrapper(uint32_t row)
    KLEIDICV_STREAMING KLEIDICV_INOUT_ZA {
#if KLEIDICV_TARGET_SME2
  return svreinterpret_u32_u8_x4(
      svread_hor_za8_u8_vg4(0, row * sizeof(uint32_t)));
#else
  const svbool_t pg = svptrue_b32();
  const svuint32_t zero = svdup_u32(0);
  return svcreate4(svread_hor_za32_u32_m(zero, pg, 0, row),
                   svread_hor_za32_u32_m(zero, pg, 1, row),
                   svread_hor_za32_u32_m(zero, pg, 2, row),
                   svread_hor_za32_u32_m(zero, pg, 3, row));
#endif  // KLEIDICV_TARGET_SME2
}
#endif  // KLEIDICV_TARGET_SME || KLEIDICV_TARGET_SME2

}  // namespace KLEIDICV_TARGET_NAMESPACE

#endif  // KLEIDICV_SVE2_H
