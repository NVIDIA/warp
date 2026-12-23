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
 * @file lie.cuh
 * @brief The Lie-group module: SO(3), SE(2), SE(3), Sim(2/3), SL(4), quaternions and the
 * rigid-body step defects, per element (a thread or a warp lane). SO(2) is closed form in its
 * users. Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/lie/quaternion.cuh"
#include "cunlsdx/lie/se2.cuh"
#include "cunlsdx/lie/se3.cuh"
#include "cunlsdx/lie/sim.cuh"
#include "cunlsdx/lie/sl4.cuh"
#include "cunlsdx/lie/so3.cuh"
#include "cunlsdx/lie/step_defect.cuh"
