# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path

import numpy as np

from warp.render import UsdRenderer
from warp.tests.unittest_utils import USD_AVAILABLE


@unittest.skipUnless(USD_AVAILABLE, "Requires usd-core")
class TestUsdRenderer(unittest.TestCase):
    def test_sphere_instances_follow_point_count(self):
        """Check that the USD stage has one sphere transform per point at each frame."""
        from pxr import Usd, UsdGeom  # noqa: PLC0415

        points = np.array(((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=np.float32)
        counts = (2, 3, 1, 0)

        with tempfile.TemporaryDirectory() as directory:
            stage_path = str(Path(directory) / "points.usda")
            renderer = UsdRenderer(stage_path, fps=1)
            for frame, count in enumerate(counts):
                renderer.begin_frame(frame)
                prim_path = renderer.render_points("points", points[:count], radius=0.5)
                renderer.end_frame()
            self.assertTrue(renderer.save())

            stage = Usd.Stage.Open(stage_path)
            instancer = UsdGeom.PointInstancer.Get(stage, prim_path)
            for frame, count in enumerate(counts):
                with self.subTest(frame=frame):
                    time = Usd.TimeCode(frame)
                    transforms = instancer.ComputeInstanceTransformsAtTime(time, time)
                    self.assertEqual(len(transforms), count)
                    self.assertEqual(list(instancer.GetProtoIndicesAttr().Get(time)), [0] * count)
                    for transform, point in zip(transforms, points[:count], strict=True):
                        np.testing.assert_array_equal(transform.ExtractTranslation(), point)


if __name__ == "__main__":
    unittest.main()
