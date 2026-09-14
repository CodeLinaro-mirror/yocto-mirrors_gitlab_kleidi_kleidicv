// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/dispatch.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/transform/rotate.h"

// Internal quarter-turn dispatch, shared by the public API wrappers below.
KLEIDICV_MULTIVERSION_C_API_WITH_SME(kleidicv_rotate_90,
                                     &kleidicv::neon::rotate, nullptr,
                                     &kleidicv::sme::rotate, nullptr);

namespace {

template <auto &Rotate90Function, auto FlipFunction>
kleidicv_error_t rotate(const void *src, size_t src_stride, size_t width,
                        size_t height, void *dst, size_t dst_stride,
                        kleidicv_rotate_mode_t rotate_mode, size_t pixel_size) {
  if (rotate_mode == KLEIDICV_ROTATE_180) {
    return FlipFunction(src, src_stride, width, height, dst, dst_stride,
                        KLEIDICV_FLIP_BOTH, pixel_size);
  }

  kleidicv_error_t error = kleidicv::rotate_validate(
      src, src_stride, width, height, dst, dst_stride, rotate_mode, pixel_size);
  if (error != KLEIDICV_OK) {
    return error;
  }
  return Rotate90Function(src, src_stride, width, height, dst, dst_stride,
                          rotate_mode, pixel_size);
}

}  // namespace

extern "C" {

kleidicv_error_t kleidicv_rotate(const void *src, size_t src_stride,
                                 size_t width, size_t height, void *dst,
                                 size_t dst_stride,
                                 kleidicv_rotate_mode_t rotate_mode,
                                 size_t pixel_size) {
  return rotate<kleidicv_rotate_90, &kleidicv_flip>(
      src, src_stride, width, height, dst, dst_stride, rotate_mode, pixel_size);
}

kleidicv_error_t kleidicv_rotate_sme(const void *src, size_t src_stride,
                                     size_t width, size_t height, void *dst,
                                     size_t dst_stride,
                                     kleidicv_rotate_mode_t rotate_mode,
                                     size_t pixel_size) {
  return rotate<kleidicv_rotate_90_sme, &kleidicv_flip_sme>(
      src, src_stride, width, height, dst, dst_stride, rotate_mode, pixel_size);
}

}  // extern "C"
