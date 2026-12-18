# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Warp-captured JAX graph replay across a collective with asymmetric work on two GPUs.

Run with CUDA_SCALE_LAUNCH_QUEUES=0.25x to reach CUDA queue backpressure with fewer launches.
"""

from __future__ import annotations

import faulthandler
import functools
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import warp as wp


@wp.kernel
def increment(values: wp.array1d[wp.float32], output: wp.array1d[wp.float32]) -> None:
    index = wp.tid()
    output[index] = values[index] + 1.0


def launch_increment(values: wp.array1d[wp.float32], output: wp.array1d[wp.float32]) -> None:
    wp.launch(increment, dim=values.size, inputs=[values], outputs=[output])


class StagedCollectiveTest(unittest.TestCase):
    def test_peer_can_enter_callback_during_replay(self) -> None:
        devices = jax.local_devices(backend="gpu")[:2]
        self.assertEqual(len(devices), 2)
        width = 1 << 20
        before_mean = 1 << 10
        after_mean = 1 << 13

        expected_timing_filters = {
            wp.JaxCallableGraphMode.WARP: [wp.TIMING_GRAPH],
            wp.JaxCallableGraphMode.WARP_STAGED: [wp.TIMING_GRAPH],
            wp.JaxCallableGraphMode.WARP_STAGED_EX: [wp.TIMING_GRAPH, wp.TIMING_MEMCPY, wp.TIMING_MEMCPY],
        }

        for graph_mode, timing_filters in expected_timing_filters.items():
            with self.subTest(graph_mode=graph_mode):
                callback = wp.jax_callable(
                    launch_increment,
                    num_outputs=1,
                    output_dims={"output": (width,)},
                    graph_mode=graph_mode,
                )

                def replay(_: jax.Array, values: jax.Array, callback=callback) -> jax.Array:
                    return callback(values)[0]

                @functools.partial(jax.pmap, axis_name="gpu", devices=devices)
                def run(values: jax.Array) -> jax.Array:
                    # One GPU can queue replays behind the mean while its peer still
                    # needs the callback lock to finish the work preceding the mean.
                    values = jax.lax.cond(
                        jax.lax.axis_index("gpu") == 1,
                        lambda x: jax.lax.fori_loop(0, before_mean, replay, x),
                        lambda x: x,
                        values,
                    )
                    return jax.lax.fori_loop(0, after_mean, replay, jax.lax.pmean(values, "gpu"))

                values = jnp.zeros((2, width), dtype=jnp.float32)
                for iteration in range(1, 9):
                    faulthandler.dump_traceback_later(60, exit=True)
                    try:
                        values = run(values)
                        values.block_until_ready()
                    finally:
                        faulthandler.cancel_dump_traceback_later()
                    expected = iteration * (before_mean // 2 + after_mean)
                    np.testing.assert_array_equal(np.asarray(values), expected)

                # Exercise concurrent timing writes with one replay per device.
                single_replay = jax.pmap(lambda x, callback=callback: callback(x)[0], devices=devices)
                single_replay(values).block_until_ready()
                wp.timing_begin(wp.TIMING_GRAPH | wp.TIMING_MEMCPY)
                try:
                    single_replay(values).block_until_ready()
                finally:
                    timings = wp.timing_end()
                for device in devices:
                    recorded = [r.filter for r in timings if r.device == wp.device_from_jax(device)]
                    self.assertCountEqual(recorded, timing_filters)

    def test_warp_cache_eviction_across_collective(self) -> None:
        """Evicting an in-flight WARP graph behind a collective must not block a peer device."""
        devices = jax.local_devices(backend="gpu")[:2]
        self.assertEqual(len(devices), 2)
        width = 1 << 20
        before_evictions = 32
        after_evictions = 32

        first_device = wp.device_from_jax(devices[0])
        scratch = []

        def capture_increment(values: wp.array1d[wp.float32], output: wp.array1d[wp.float32]):
            if values.device == first_device:
                scratch.clear()
            launch_increment(values, output)

        callback = wp.jax_callable(
            capture_increment,
            num_outputs=1,
            output_dims={"output": (width,)},
            graph_mode=wp.JaxCallableGraphMode.WARP,
            graph_cache_max=1,
        )
        wp.clear_jax_callable_graph_cache(callback)

        def alternating_step(_: jax.Array, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            first, second = state
            # Distinct live buffers force cache misses and LRU eviction when graph_cache_max=1.
            first = callback(first)[0]
            second = callback(second)[0]
            return first, second

        @functools.partial(jax.pmap, axis_name="gpu", devices=devices)
        def run(first: jax.Array, second: jax.Array) -> tuple[jax.Array, jax.Array]:
            first, second = jax.lax.cond(
                jax.lax.axis_index("gpu") == 1,
                lambda state: jax.lax.fori_loop(0, before_evictions, alternating_step, state),
                lambda state: state,
                (first, second),
            )
            first = jax.lax.pmean(first, "gpu")
            second = jax.lax.pmean(second, "gpu")
            return jax.lax.fori_loop(0, after_evictions, alternating_step, (first, second))

        first = jnp.zeros((2, width), dtype=jnp.float32)
        second = jnp.zeros((2, width), dtype=jnp.float32)
        for iteration in range(1, 9):
            # After warmup, GPU 0 can start capture behind the mean before GPU 1
            # reaches it. The deferred cudaFree must run outside the callback lock.
            if iteration == 2:
                with wp.ScopedMempool(first_device, enable=False):
                    scratch.append(wp.empty(1024, device=first_device))
            faulthandler.dump_traceback_later(60, exit=True)
            try:
                first, second = run(first, second)
                first.block_until_ready()
                second.block_until_ready()
            finally:
                faulthandler.cancel_dump_traceback_later()
            self.assertFalse(scratch)
            expected = iteration * (before_evictions // 2 + after_evictions)
            np.testing.assert_array_equal(np.asarray(first), expected)
            np.testing.assert_array_equal(np.asarray(second), expected)

        # graph_cache_max=1 applies per device, retaining one graph on each of the two GPUs.
        self.assertEqual(callback.graph_cache_size, 2)
        wp.clear_jax_callable_graph_cache(callback)
        self.assertEqual(callback.graph_cache_size, 0)


if __name__ == "__main__":
    unittest.main()
