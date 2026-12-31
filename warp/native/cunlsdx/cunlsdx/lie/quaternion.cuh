/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file quaternion.cuh
 * @brief Quaternions (x, y, z, w) to rotation matrices.
 * Device code only: compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {
namespace lie {

/**
 * @brief The rotation matrix of a quaternion (x, y, z, w), w the scalar part (Hamilton
 * convention).
 *
 * Converts a stored orientation into the row-major 3 x 3 rotation the Lie functions take. One
 * thread per quaternion. The quaternion is read before anything is written, so the two arrays may
 * overlap.
 *
 * @tparam kNormalize true: divide the quaternion by its norm first, so any nonzero quaternion is
 *         accepted (a zero quaternion gives non-finite output). false: the quaternion must already
 *         have unit length (otherwise the result is not a rotation).
 * @param quaternion [in] 4 floats (x, y, z, w).
 * @param rotation [out] 9 floats: the row-major 3 x 3 rotation matrix.
 */
template <bool kNormalize>
__device__ __forceinline__ void QuaternionToRotation(const float *quaternion, float *rotation) {
  float x = quaternion[0], y = quaternion[1], z = quaternion[2], w = quaternion[3];
  if constexpr (kNormalize) {
    const float n = rsqrtf(x * x + y * y + z * z + w * w);
    x *= n;
    y *= n;
    z *= n;
    w *= n;
  }
  rotation[0] = 1.f - 2.f * (y * y + z * z);
  rotation[1] = 2.f * (x * y - z * w);
  rotation[2] = 2.f * (x * z + y * w);
  rotation[3] = 2.f * (x * y + z * w);
  rotation[4] = 1.f - 2.f * (x * x + z * z);
  rotation[5] = 2.f * (y * z - x * w);
  rotation[6] = 2.f * (x * z - y * w);
  rotation[7] = 2.f * (y * z + x * w);
  rotation[8] = 1.f - 2.f * (x * x + y * y);
}

}  // namespace lie
}  // namespace cunlsdx
