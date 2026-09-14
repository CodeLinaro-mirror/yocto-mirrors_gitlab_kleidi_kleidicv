// SPDX-FileCopyrightText: 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <arm_sme.h>

#include <cassert>

#include "kleidicv/transform/rotate.h"
#include "kleidicv/utils.h"
#include "rotate_transpose_common_sme.h"

namespace kleidicv::sme {

template <size_t kPixelSize>
static inline kleidicv_error_t rotate_by_mode(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t src_width, size_t src_height,
    kleidicv_rotate_mode_t rotate_mode) KLEIDICV_STREAMING {
  if (rotate_mode == KLEIDICV_ROTATE_90_CLOCKWISE) {
    return rotate_cw<kPixelSize>(src, src_stride, dst, dst_stride, src_width,
                                 src_height);
  }
  return rotate_ccw<kPixelSize>(src, src_stride, dst, dst_stride, src_width,
                                src_height);
}

KLEIDICV_LOCALLY_STREAMING KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t
rotate(const void *src_void, size_t src_stride, size_t src_width,
       size_t src_height, void *dst_void, size_t dst_stride,
       kleidicv_rotate_mode_t rotate_mode, size_t pixel_size) {
  const uint8_t *src = reinterpret_cast<const uint8_t *>(src_void);
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_void);

  switch (pixel_size) {
    case 1:
      return rotate_by_mode<1>(src, src_stride, dst, dst_stride, src_width,
                               src_height, rotate_mode);
    case 2:
      return rotate_by_mode<2>(src, src_stride, dst, dst_stride, src_width,
                               src_height, rotate_mode);
    case 3:
      return rotate_by_mode<3>(src, src_stride, dst, dst_stride, src_width,
                               src_height, rotate_mode);
    case 4:
      return rotate_by_mode<4>(src, src_stride, dst, dst_stride, src_width,
                               src_height, rotate_mode);
    case 6:
      return rotate_by_mode<6>(src, src_stride, dst, dst_stride, src_width,
                               src_height, rotate_mode);
    case 8:
    default:  // rotate_validate rejects invalid pixel sizes
      assert(pixel_size == 8);
      return rotate_by_mode<8>(src, src_stride, dst, dst_stride, src_width,
                               src_height, rotate_mode);
  }
}

}  // namespace kleidicv::sme
