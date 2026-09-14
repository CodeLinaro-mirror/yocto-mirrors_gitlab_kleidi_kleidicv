// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_TRANSFORM_ROTATE_H
#define KLEIDICV_TRANSFORM_ROTATE_H

#include <cstddef>
#include <cstdint>

#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

extern "C" {
// For internal use only. See instead kleidicv_rotate.
// Handles 90-degree clockwise and counterclockwise rotations.
//
// Public API arguments must be validated before calling this function.
KLEIDICV_API_DECLARATION(kleidicv_rotate_90, const void *src, size_t src_stride,
                         size_t width, size_t height, void *dst,
                         size_t dst_stride, kleidicv_rotate_mode_t rotate_mode,
                         size_t pixel_size);
KLEIDICV_API_DECLARATION(kleidicv_rotate_90_sme, const void *src,
                         size_t src_stride, size_t width, size_t height,
                         void *dst, size_t dst_stride,
                         kleidicv_rotate_mode_t rotate_mode, size_t pixel_size);
}  // extern "C"

namespace kleidicv {

// Check both pointer alignments before pointers, strides, and image size.
template <typename ScalarType>
static inline kleidicv_error_t rotate_validate(const void *src_void,
                                               size_t src_stride, size_t width,
                                               size_t height, void *dst_void,
                                               size_t dst_stride) {
  MAKE_POINTER_CHECK_ALIGNMENT(const ScalarType, src, src_void);
  MAKE_POINTER_CHECK_ALIGNMENT(ScalarType, dst, dst_void);
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, width);
  CHECK_IMAGE_SIZE(width, height);

  return KLEIDICV_OK;
}

static inline kleidicv_error_t rotate_validate(
    const void *src, size_t src_stride, size_t width, size_t height, void *dst,
    size_t dst_stride, kleidicv_rotate_mode_t rotate_mode, size_t pixel_size) {
  if ((rotate_mode != KLEIDICV_ROTATE_90_CLOCKWISE &&
       rotate_mode != KLEIDICV_ROTATE_90_COUNTERCLOCKWISE) ||
      (src != nullptr && src == dst)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  switch (pixel_size) {
    case sizeof(uint8_t):
    case sizeof(uint8_t) * 3:
      return rotate_validate<uint8_t>(src, src_stride, width, height, dst,
                                      dst_stride);
    case sizeof(uint16_t):
    case sizeof(uint16_t) * 3:
      return rotate_validate<uint16_t>(src, src_stride, width, height, dst,
                                       dst_stride);
    case sizeof(uint32_t):
      return rotate_validate<uint32_t>(src, src_stride, width, height, dst,
                                       dst_stride);
    case sizeof(uint64_t):
      return rotate_validate<uint64_t>(src, src_stride, width, height, dst,
                                       dst_stride);
    default:
      return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
}

namespace neon {
kleidicv_error_t rotate(const void *src, size_t src_stride, size_t width,
                        size_t height, void *dst, size_t dst_stride,
                        kleidicv_rotate_mode_t rotate_mode, size_t pixel_size);
}  // namespace neon

namespace sme {
kleidicv_error_t rotate(const void *src, size_t src_stride, size_t width,
                        size_t height, void *dst, size_t dst_stride,
                        kleidicv_rotate_mode_t rotate_mode, size_t pixel_size);
}  // namespace sme

}  // namespace kleidicv

#endif  // KLEIDICV_TRANSFORM_ROTATE_H
