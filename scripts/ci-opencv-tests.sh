#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# SPDX-License-Identifier: Apache-2.0

# OpenCV unit tests (imgproc/core/video) without conformity checks.

set -exu

SCRIPT_PATH="$(realpath "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)")"

# Ensure we're at the root of the repo.
cd "${SCRIPT_PATH}/.."

if [[ $(dpkg --print-architecture) = arm64 ]]; then
  : "${OPENCV_VERSION:=4.14.0}"
  : "${OPENCV_URL:=/opt/opencv-${OPENCV_VERSION}.tar.gz}"

  work_dir="$(pwd)/build/ci/opencv-${OPENCV_VERSION}"
  source_dir="${work_dir}/unpatched-opencv-src"
  test_build="${work_dir}/conformity/opencv_kleidicv"

  # Try to build unpatched OpenCV with KleidiCV. Some OpenCV warnings need to be suppressed.
  rm -rf "${work_dir}/unpatched-opencv" "${source_dir}"
  mkdir -p "${source_dir}"
  tar -xzf "${OPENCV_URL}" -C "${source_dir}"
  BUILD_PATH="${work_dir}/unpatched-opencv" \
  OPENCV_PATH="${source_dir}/opencv-${OPENCV_VERSION}" \
  CMAKE_EXE_LINKER_FLAGS="--rtlib=compiler-rt -fuse-ld=lld" \
  EXTRA_CMAKE_ARGS="\
    -DBUILD_SHARED_LIBS=OFF \
    -DWITH_KLEIDICV=ON \
    -DKLEIDICV_SOURCE_PATH=$(pwd) \
    -DKLEIDICV_ENABLE_SME=ON \
    -DBUILD_ANDROID_EXAMPLES=OFF \
    -DBUILD_ANDROID_PROJECTS=OFF \
    -DCV_TRACE=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF \
    -DBUILD_opencv_dnn=OFF \
    -DBUILD_JAVA=OFF \
    -DWITH_QT=OFF \
    -DBUILD_OPENCV_PYTHON=NO \
    -DBUILD_OPENCV_PYTHON2=NO \
    -DBUILD_OPENCV_PYTHON3=NO \
    -DWITH_VTK=OFF \
    -DWITH_JASPER=OFF \
    -DWITH_OPENJPEG=OFF \
    -DWITH_OPENEXR=OFF \
    -DWITH_JPEG=OFF \
    -DWITH_WEBP=OFF \
    -DWITH_TIFF=OFF \
    -DWITH_V4L=OFF \
    -DWITH_OPENCL=OFF \
    -DWITH_FLATBUFFERS=OFF \
    -DWITH_PROTOBUF=OFF \
    -DWITH_IMGCODEC_HDR=OFF \
    -DWITH_IMGCODEC_SUNRASTER=OFF \
    -DWITH_IMGCODEC_PXM=OFF \
    -DWITH_IMGCODEC_PFM=OFF \
    -DWITH_ADE=OFF \
    -DWITH_LAPACK=OFF \
    -DOPENCV_PYTHON_SKIP_DETECTION=ON \
    -DOPENCV_ALGO_HINT_DEFAULT=ALGO_HINT_APPROX \
    -DCMAKE_CXX_FLAGS_RELEASE_INIT=-Wno-unused-template \
    -DCMAKE_COMPILE_WARNING_AS_ERROR=ON" \
  ./scripts/build-opencv.sh

  OPENCV_VERSION="${OPENCV_VERSION}" \
  OPENCV_URL="${OPENCV_URL}" \
  BUILD_PATH="${work_dir}/conformity" \
  CLEAN="ON" \
    ./scripts/opencv-conformity-build.sh

  ninja -C "${test_build}" \
    opencv_test_imgproc \
    opencv_test_core \
    opencv_test_video

  extra_dir="${work_dir}/opencv_extra-${OPENCV_VERSION}"
  rm -rf "${extra_dir}"
  tar xf "/opt/opencv-extra-${OPENCV_VERSION}.tar.gz" -C "${work_dir}"
  export OPENCV_TEST_DATA_PATH="${extra_dir}/testdata"
  pushd "${OPENCV_TEST_DATA_PATH}/cv"

  join_strings_with_colon() {
    local IFS=:
    echo "$*"
  }

  IMGPROC_TEST_PATTERNS=(
    '*Imgproc_ColorGray*'
    '*Imgproc_ColorRGB*'
    '*ImgProc_BGR2RGBA.*'
    '*Imgproc_ColorYUV*'
    '*ImgProc_cvtColorTwoPlane*'
    '*ImgProc_RGB2YUV*'
    '*ImgProc_cvtColor_InvalidNumOfChannels*'
    '*cvtColorUYVY*'
    '*Imgproc_cvtColor_BE*'
    '*Imgproc_Threshold*'
    # Morphology.iterated exercises both erode and dilate on 4.x and 5.x.
    '*Imgproc_Morphology*'
    '*Imgproc_Dilate*'
    '*Imgproc_Erode*'
    '*Imgproc_GaussianBlur*'
    '*GaussianBlur_Bitexact.*'
    '*GaussianBlurVsBitexact.approx/*'
    '*Imgproc_Sobel*'
    '*Imgproc_FilterSupportedFormats.normal/*'
    '*Imgproc_sepFilter2D*'
    '*Imgproc_Resize*'
    '*Resize.*'
    '*Resize_Bitexact*'
    '*Imgproc_PyramidDown*'
    '*Imgproc_Pyrdown.issue_12961'
    '*Imgproc_Remap*'
    '*Imgproc_MedianBlur*'
    '*Imgproc_Warp*'
  )
  IMGPROC_TEST_PATTERNS_STR="$(join_strings_with_colon "${IMGPROC_TEST_PATTERNS[@]}")"
  "${test_build}"/bin/opencv_test_imgproc \
    --gtest_filter="${IMGPROC_TEST_PATTERNS_STR}"

  CORE_TEST_PATTERNS=(
    '*Core_AbsDiff/*'
    '*Core_Add/*'
    '*Core_And/*'
    '*Core_Mul/*'
    '*Core_Sub/*'
    '*Core_Flip/*'
    '*Core_FlipInplace/*'
    '*Core_Rotate/*'
    '*Core_Transpose/*'
    '*Core_Transpose_C3.accuracy/*'
    '*MinMaxLoc*'
    '*Core_ConvertScale/*'
    '*Core_ConvertScaleFp16/*'
    '*Core_ConvertTo.*'
    '*Core_Exp/*'
    '*Core_Sum/*'
    '*Core_Split.*'
    '*Core_Merge.*'
    '*Core_MinMaxIdx*'
    '*Core_minMaxIdx*'
    '*Core_Array*'
    'Compare*'
    '*Core_Cmp/*'
    '*Core_CmpS/*'
    '*Core_InRange/*'
    '*Core_InRangeS/*'
    '*Core_CopyMakeBorder.empty_src_and_overflow'
    '*Core_Mat.copyMakeBoderUndefinedBehavior*'
  )
  CORE_TEST_PATTERNS_STR="$(join_strings_with_colon "${CORE_TEST_PATTERNS[@]}")"
  "${test_build}"/bin/opencv_test_core \
    --gtest_filter="${CORE_TEST_PATTERNS_STR}"

  VIDEO_TEST_PATTERNS=(
    'Video_OpticalFlowPyrLK.*'
  )
  VIDEO_TEST_PATTERNS_STR="$(join_strings_with_colon "${VIDEO_TEST_PATTERNS[@]}")"
  "${test_build}"/bin/opencv_test_video \
    --gtest_filter="${VIDEO_TEST_PATTERNS_STR}"

  popd
else
  echo "Skipping OpenCV tests on non-arm64 runner."
fi
