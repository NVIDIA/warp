# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import itertools
import subprocess

import numpy as np

import warp as wp
import warp.examples
from warp.tests.unittest_utils import *

# ============================================================================
# Graph Coloring Utilities
# ============================================================================


def validate_graph_coloring(edge_indices_np, colors_np):
    """Validate that graph coloring is correct - no adjacent nodes have the same color.

    Args:
        edge_indices_np: numpy array of shape (num_edges, 2) with edge pairs
        colors_np: numpy array of node colors

    Returns:
        Number of invalid edges (0 means valid coloring)
    """
    v1 = edge_indices_np[:, 0]
    v2 = edge_indices_np[:, 1]
    invalid_edges = np.sum(colors_np[v1] == colors_np[v2])
    return invalid_edges


@wp.kernel
def construct_trimesh_graph_edges_kernel(
    trimesh_edge_indices: wp.array2d[int],
    add_bending: bool,
    graph_edge_indices: wp.array2d[int],
    graph_num_edges: wp.array[int],
):
    """Build graph edges from trimesh edges, optionally including bending edges."""
    num_diagonal_edges = wp.int32(0)
    num_non_diagonal_edges = trimesh_edge_indices.shape[0]
    for e_idx in range(trimesh_edge_indices.shape[0]):
        v1 = trimesh_edge_indices[e_idx, 2]
        v2 = trimesh_edge_indices[e_idx, 3]

        graph_edge_indices[e_idx, 0] = v1
        graph_edge_indices[e_idx, 1] = v2

        o1 = trimesh_edge_indices[e_idx, 0]
        o2 = trimesh_edge_indices[e_idx, 1]

        if o1 != -1 and o2 != -1 and add_bending:
            graph_edge_indices[num_non_diagonal_edges + num_diagonal_edges, 0] = o1
            graph_edge_indices[num_non_diagonal_edges + num_diagonal_edges, 1] = o2

            num_diagonal_edges = num_diagonal_edges + 1

    graph_num_edges[0] = num_diagonal_edges + num_non_diagonal_edges


def construct_trimesh_graph_edges(trimesh_edge_indices, return_wp_array=False):
    """Construct graph edges from trimesh edges with bending."""
    if isinstance(trimesh_edge_indices, np.ndarray):
        trimesh_edge_indices = wp.array(trimesh_edge_indices, dtype=int, device="cpu")

    # preallocate maximum amount of memory, which is model.edge_count * 2
    graph_edge_indices = wp.empty((trimesh_edge_indices.shape[0] * 2, 2), dtype=int, device="cpu")
    graph_num_edges = wp.zeros((1,), dtype=int, device="cpu")

    wp.launch(
        construct_trimesh_graph_edges_kernel,
        dim=(1,),
        inputs=[trimesh_edge_indices.to("cpu"), True],
        outputs=[graph_edge_indices, graph_num_edges],
        device="cpu",
    )

    num_edges = graph_num_edges.numpy()[0]
    graph_edge_indices_true_size = graph_edge_indices.numpy()[:num_edges, :]

    if return_wp_array:
        graph_edge_indices_true_size = wp.array(graph_edge_indices_true_size, dtype=int, device="cpu")

    return graph_edge_indices_true_size


# ============================================================================
# Mesh-to-Edge Helper Functions
# ============================================================================


def build_trimesh_edges_from_faces(faces):
    """Build trimesh edge list from triangle faces.

    Args:
        faces: Flat array of face vertex indices [v0, v1, v2, v0, v1, v2, ...]

    Returns:
        np.array of shape (num_edges, 4) with format [o1, o2, v1, v2] where:
        - v1, v2: the two vertices forming the edge
        - o1, o2: opposite vertices in adjacent triangles (-1 if boundary edge)
    """
    faces = np.array(faces, dtype=int)
    num_tris = len(faces) // 3

    # Dictionary to track edges: (v1, v2) -> [tri_idx, opposite_vertex]
    edge_dict = {}

    for tri_idx in range(num_tris):
        base = tri_idx * 3
        v0, v1, v2 = faces[base], faces[base + 1], faces[base + 2]

        # Three edges of the triangle
        edges = [
            (min(v0, v1), max(v0, v1), v2),  # edge (v0,v1), opposite v2
            (min(v1, v2), max(v1, v2), v0),  # edge (v1,v2), opposite v0
            (min(v2, v0), max(v2, v0), v1),  # edge (v2,v0), opposite v1
        ]

        for v_min, v_max, opposite in edges:
            edge_key = (v_min, v_max)
            if edge_key not in edge_dict:
                edge_dict[edge_key] = []
            edge_dict[edge_key].append((tri_idx, opposite))

    # Build edge list in format [o1, o2, v1, v2]
    edge_list = []
    for (v1, v2), tri_info in edge_dict.items():
        o1 = tri_info[0][1]  # opposite vertex in first triangle
        o2 = tri_info[1][1] if len(tri_info) > 1 else -1  # opposite in second triangle, or -1 if boundary
        edge_list.append([o1, o2, v1, v2])

    return np.array(edge_list, dtype=int)


# ============================================================================
# Test Helper Functions
# ============================================================================


def create_lattice_grid(N):
    """Create a lattice grid mesh for testing."""
    size = 10
    position = (0, 0)

    X = np.linspace(-0.5 * size + position[0], 0.5 * size + position[0], N)
    Y = np.linspace(-0.5 * size + position[1], 0.5 * size + position[1], N)

    X, Y = np.meshgrid(X, Y)

    Z = []
    for _i in range(N):
        Z.append(np.linspace(0, size, N))

    Z = np.array(Z)

    vs = []
    for i, j in itertools.product(range(N), range(N)):
        vs.append(wp.vec3((X[i, j], Y[i, j], Z[i, j])))

    fs = []
    for i, j in itertools.product(range(0, N - 1), range(0, N - 1)):
        vId = j + i * N

        if (j + i) % 2:
            fs.extend([vId, vId + N + 1, vId + 1])
            fs.extend([vId, vId + N, vId + N + 1])
        else:
            fs.extend([vId, vId + N, vId + 1])
            fs.extend([vId + N, vId + N + 1, vId + 1])

    return vs, fs


def _check_coloring_balance_equal_ratio_cycle():
    """Run the equal-ratio cycle regression in an isolated process."""
    edges = wp.array(
        [
            [0, 5],
            [1, 5],
            [2, 5],
            [4, 5],
            [0, 6],
            [1, 6],
            [2, 6],
            [4, 6],
            [5, 6],
        ],
        dtype=wp.int32,
        device="cpu",
    )
    initial_colors = np.array([0, 0, 0, 1, 0, 2, 1], dtype=np.int32)
    node_colors = wp.array(initial_colors, dtype=wp.int32, device="cpu")

    max_min_ratio = wp.utils.graph_coloring_balance(
        edges,
        node_colors,
        color_count=3,
        target_max_min_ratio=1.1,
    )

    balanced_colors = node_colors.numpy()
    invalid_edge_count = validate_graph_coloring(edges.numpy(), balanced_colors)
    np.testing.assert_equal(invalid_edge_count, 0)
    np.testing.assert_array_equal(np.sort(np.bincount(balanced_colors, minlength=3)), [1, 2, 4])
    np.testing.assert_allclose(max_min_ratio, 4.0)


def _check_coloring_balance_rejects_negative_num_nodes():
    """Run negative native node-count validation in an isolated process."""
    wp.init()
    runtime = wp._src.context.runtime
    edges = wp.empty((0, 2), dtype=wp.int32, device="cpu")
    node_colors = wp.empty(0, dtype=wp.int32, device="cpu")

    with suppress_native_error_output():
        max_min_ratio = runtime.core.wp_balance_coloring(
            -1,
            edges.__ctype__(),
            0,
            1.1,
            0,
            node_colors.__ctype__(),
            None,
        )

    if max_min_ratio != -1.0:
        raise AssertionError(f"Expected -1.0, got {max_min_ratio}")
    if runtime.get_error_string() != "The num_nodes value must be non-negative, got -1!":
        raise AssertionError(f"Unexpected error: {runtime.get_error_string()}")


class TestColoring(unittest.TestCase):
    def test_coloring_balance_terminates_equal_ratio_cycle(self):
        """Verify balancing terminates when valid colorings form an equal-ratio cycle."""
        try:
            result = run_python_subprocess(
                "from warp.tests.test_coloring import _check_coloring_balance_equal_ratio_cycle; "
                "_check_coloring_balance_equal_ratio_cycle()",
                timeout=30,
                hide_gpu=True,
            )
        except subprocess.TimeoutExpired:
            self.fail("Graph coloring balance did not terminate within 30 seconds")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_coloring_balance_zero_iterations_preserves_coloring(self):
        """Verify a zero iteration limit leaves the input coloring unchanged."""
        edges = wp.array(
            [(0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (1, 6), (2, 5), (4, 6)],
            dtype=wp.int32,
            device="cpu",
        )
        initial_colors = np.array([0, 1, 1, 1, 1, 2, 2], dtype=np.int32)
        node_colors = wp.array(initial_colors, dtype=wp.int32, device="cpu")

        with contextlib.redirect_stderr(io.StringIO()) as warning_output:
            max_min_ratio = wp.utils.graph_coloring_balance(
                edges,
                node_colors,
                color_count=3,
                target_max_min_ratio=1.1,
                max_iterations=0,
            )

        self.assertEqual(
            warning_output.getvalue(),
            "Warp UserWarning: Graph coloring stopped because it reached the 0-iteration limit "
            "(achieved ratio 4, target 1.1).\n",
        )
        np.testing.assert_array_equal(node_colors.numpy(), initial_colors)
        np.testing.assert_allclose(max_min_ratio, 4.0)

    def test_coloring_balance_restores_best_coloring_after_regression(self):
        """Verify a worsening recoloring is not returned to the caller."""
        edges = wp.array(
            [(0, 2), (1, 2), (1, 4), (2, 3), (2, 5), (3, 4), (4, 5)],
            dtype=wp.int32,
            device="cpu",
        )
        initial_colors = np.array([1, 1, 0, 1, 2, 1], dtype=np.int32)
        node_colors = wp.array(initial_colors, dtype=wp.int32, device="cpu")

        max_min_ratio = wp.utils.graph_coloring_balance(
            edges,
            node_colors,
            color_count=3,
            target_max_min_ratio=1.1,
        )

        np.testing.assert_array_equal(node_colors.numpy(), initial_colors)
        np.testing.assert_allclose(max_min_ratio, 4.0)

    def test_coloring_balance_evaluates_final_iteration(self):
        """Verify the final permitted recoloring can become the best coloring."""
        edges = wp.array(
            [(0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (1, 6), (2, 5), (4, 6)],
            dtype=wp.int32,
            device="cpu",
        )
        node_colors = wp.array([0, 1, 1, 1, 1, 2, 2], dtype=wp.int32, device="cpu")

        max_min_ratio = wp.utils.graph_coloring_balance(
            edges,
            node_colors,
            color_count=3,
            target_max_min_ratio=1.1,
            max_iterations=2,
        )

        np.testing.assert_array_equal(node_colors.numpy(), [0, 1, 2, 1, 1, 0, 2])
        np.testing.assert_allclose(max_min_ratio, 1.5)

    def test_coloring_balance_final_iteration_reaches_target_without_warning(self):
        """Verify reaching the target on the final permitted recoloring does not warn."""
        edges = wp.empty((0, 2), dtype=wp.int32, device="cpu")
        node_colors = wp.array([0, 0, 0, 0, 0, 1], dtype=wp.int32, device="cpu")

        with contextlib.redirect_stderr(io.StringIO()) as warning_output:
            max_min_ratio = wp.utils.graph_coloring_balance(
                edges,
                node_colors,
                color_count=2,
                target_max_min_ratio=2.0,
                max_iterations=1,
            )

        self.assertEqual(warning_output.getvalue(), "")
        np.testing.assert_array_equal(node_colors.numpy(), [1, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(max_min_ratio, 2.0)

    def test_coloring_balance_final_iteration_exhausts_available_moves_without_warning(self):
        """Verify exhausting legal moves on the final permitted recoloring does not warn."""
        edges = wp.array([(1, 5), (2, 5), (3, 5), (4, 5), (5, 6)], dtype=wp.int32, device="cpu")
        node_colors = wp.array([1, 1, 1, 1, 1, 0, 1], dtype=wp.int32, device="cpu")

        with contextlib.redirect_stderr(io.StringIO()) as warning_output:
            max_min_ratio = wp.utils.graph_coloring_balance(
                edges,
                node_colors,
                color_count=2,
                target_max_min_ratio=1.01,
                max_iterations=1,
            )

        self.assertEqual(warning_output.getvalue(), "")
        np.testing.assert_array_equal(node_colors.numpy(), [0, 1, 1, 1, 1, 0, 1])
        np.testing.assert_allclose(max_min_ratio, 2.5)

    def test_coloring_balance_rejects_invalid_max_iterations(self):
        """Verify iteration limits are non-negative integers or None."""
        edges = wp.array([[0, 1]], dtype=wp.int32, device="cpu")
        node_colors = wp.array([0, 1], dtype=wp.int32, device="cpu")

        with self.assertRaises(ValueError):
            wp.utils.graph_coloring_balance(edges, node_colors, 2, 1.1, max_iterations=-1)
        with self.assertRaises(ValueError):
            wp.utils.graph_coloring_balance(edges, node_colors, 2, 1.1, max_iterations=2**31)

        for max_iterations in (True, 1.5, "1"):
            with self.subTest(max_iterations=max_iterations):
                with self.assertRaises(TypeError):
                    wp.utils.graph_coloring_balance(
                        edges,
                        node_colors,
                        2,
                        1.1,
                        max_iterations=max_iterations,
                    )

    def test_coloring_balance_native_rejects_negative_max_iterations(self):
        """Verify the bounded native entry point rejects negative iteration limits."""
        wp.init()
        runtime = wp._src.context.runtime
        edges = wp.array([[0, 1]], dtype=wp.int32, device="cpu")
        node_colors = wp.array([0, 1], dtype=wp.int32, device="cpu")

        with suppress_native_error_output():
            max_min_ratio = runtime.core.wp_balance_coloring(
                2,
                edges.__ctype__(),
                2,
                1.1,
                -1,
                node_colors.__ctype__(),
                None,
            )

        self.assertEqual(max_min_ratio, -1.0)
        self.assertEqual(
            runtime.get_error_string(),
            "The max_iterations value must be non-negative, got -1!",
        )

    def test_coloring_balance_native_rejects_negative_num_nodes(self):
        """Verify a negative native node count returns an error without terminating."""
        result = run_python_subprocess(
            "from warp.tests.test_coloring import _check_coloring_balance_rejects_negative_num_nodes; "
            "_check_coloring_balance_rejects_negative_num_nodes()",
            timeout=30,
            hide_gpu=True,
        )

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_coloring_balance_stops_at_exact_target_ratio(self):
        """Verify balancing does not recolor after reaching the exact target ratio."""
        edges = wp.empty((0, 2), dtype=wp.int32, device="cpu")
        initial_colors = np.array([0, 0, 0, 0, 1], dtype=np.int32)
        node_colors = wp.array(initial_colors, dtype=wp.int32, device="cpu")

        max_min_ratio = wp.utils.graph_coloring_balance(
            edges,
            node_colors,
            color_count=2,
            target_max_min_ratio=4.0,
            max_iterations=1,
        )

        np.testing.assert_array_equal(node_colors.numpy(), initial_colors)
        np.testing.assert_allclose(max_min_ratio, 4.0)

    def test_coloring_native_rejects_invalid_edge_shapes(self):
        """Verify native graph coloring rejects malformed edge array shapes."""
        # Direct runtime binding access requires explicitly initializing Warp.
        wp.init()
        runtime = wp._src.context.runtime
        core = runtime.core

        edge_shapes = (
            (0,),  # 1D, empty
            (3,),  # 1D, non-empty
            (0, 1),  # 2D, single column, empty
            (1, 0),  # 2D, zero columns, one row
            (1, 1),  # 2D, single column, one row
            (2, 1),  # 2D, single column, several rows
            (1, 2, 2),  # 3D
        )

        with suppress_native_error_output():
            for edge_shape in edge_shapes:
                with self.subTest(edge_shape=edge_shape):
                    edges = wp.empty(edge_shape, dtype=wp.int32, device="cpu")
                    node_colors = wp.empty(2, dtype=wp.int32, device="cpu")

                    color_count = core.wp_graph_coloring(
                        2,
                        edges.__ctype__(),
                        int(wp.utils.GraphColoringAlgorithm.MCS),
                        node_colors.__ctype__(),
                    )
                    self.assertEqual(color_count, -1)
                    if len(edge_shape) == 2:
                        self.assertEqual(runtime.get_error_string(), "The edges array must have shape (edge_count, 2)!")
                    else:
                        self.assertEqual(runtime.get_error_string(), "The edges array must have 2 dimensions!")

                    node_colors = wp.array([0, 1], dtype=wp.int32, device="cpu")
                    max_min_ratio = core.wp_balance_coloring(
                        2,
                        edges.__ctype__(),
                        2,
                        1.1,
                        2,
                        node_colors.__ctype__(),
                        None,
                    )
                    self.assertEqual(max_min_ratio, -1.0)
                    self.assertEqual(runtime.get_error_string(), "The edges array must have shape (edge_count, 2)!")

    def test_coloring_native_failures_replace_error_string(self):
        """Verify every native coloring failure sentinel records its own diagnostic."""
        wp.init()
        runtime = wp._src.context.runtime
        core = runtime.core

        valid_edges = wp.array([[0, 1]], dtype=wp.int32, device="cpu")
        node_colors = wp.empty(2, dtype=wp.int32, device="cpu")

        with suppress_native_error_output():
            self.assertNotEqual(core.wp_init(b"stale-version"), 0)
            self.assertIn("Version mismatch detected", runtime.get_error_string())

            invalid_node_colors = wp.empty(3, dtype=wp.int32, device="cpu")
            color_count = core.wp_graph_coloring(
                2,
                valid_edges.__ctype__(),
                int(wp.utils.GraphColoringAlgorithm.MCS),
                invalid_node_colors.__ctype__(),
            )
            self.assertEqual(color_count, -1)
            self.assertEqual(
                runtime.get_error_string(),
                "The node_colors array must have the preallocated shape of (num_nodes,)!",
            )

            invalid_edges = wp.empty(2, dtype=wp.int32, device="cpu")
            color_count = core.wp_graph_coloring(
                2,
                invalid_edges.__ctype__(),
                int(wp.utils.GraphColoringAlgorithm.MCS),
                node_colors.__ctype__(),
            )
            self.assertEqual(color_count, -1)
            self.assertEqual(runtime.get_error_string(), "The edges array must have 2 dimensions!")

            empty_edges = wp.empty((0, 2), dtype=wp.int32, device="cpu")
            empty_node_colors = wp.empty(0, dtype=wp.int32, device="cpu")
            color_count = core.wp_graph_coloring(
                0,
                empty_edges.__ctype__(),
                int(wp.utils.GraphColoringAlgorithm.MCS),
                empty_node_colors.__ctype__(),
            )
            self.assertEqual(color_count, -1)
            self.assertEqual(runtime.get_error_string(), "Empty graph!")

            color_count = core.wp_graph_coloring(
                2,
                valid_edges.__ctype__(),
                99,
                node_colors.__ctype__(),
            )
            self.assertEqual(color_count, -1)
            self.assertEqual(runtime.get_error_string(), "Unrecognized coloring algorithm number: 99!")

    def test_coloring_rejects_invalid_edge_indices(self):
        """Verify graph coloring rejects edges with invalid node indices."""
        node_colors = wp.empty(2, dtype=wp.int32, device="cpu")

        with suppress_native_error_output():
            for invalid_edge in ((-1, 0), (0, -1), (2, 0), (0, 2)):
                with self.subTest(invalid_edge=invalid_edge):
                    edges = wp.array([invalid_edge], dtype=wp.int32, device="cpu")

                    with self.assertRaises(RuntimeError) as exception_context:
                        wp.utils.graph_coloring_assign(edges, node_colors)

                    self.assertEqual(
                        str(exception_context.exception),
                        "Graph coloring failed: "
                        f"Graph edge 0 has endpoints {invalid_edge}, but valid node indices are in the range [0, 2).",
                    )

    def test_coloring_balance_rejects_invalid_edge_indices(self):
        """Verify graph coloring balance rejects edges with invalid node indices."""
        node_colors = wp.array([0, 1], dtype=wp.int32, device="cpu")

        with suppress_native_error_output():
            for invalid_edge in ((-1, 0), (0, -1), (2, 0), (0, 2)):
                with self.subTest(invalid_edge=invalid_edge):
                    edges = wp.array([invalid_edge], dtype=wp.int32, device="cpu")

                    with self.assertRaises(RuntimeError) as exception_context:
                        wp.utils.graph_coloring_balance(edges, node_colors, color_count=2, target_max_min_ratio=1.1)

                    self.assertEqual(
                        str(exception_context.exception),
                        "Graph coloring balance failed: "
                        f"Graph edge 0 has endpoints {invalid_edge}, but valid node indices are in the range [0, 2).",
                    )

    def test_coloring_balance_rejects_invalid_node_colors(self):
        """Verify graph coloring balance rejects node colors outside the color range."""
        edges = wp.array([[0, 1]], dtype=wp.int32, device="cpu")

        with suppress_native_error_output():
            for invalid_color in (-(2**31), -1, 2, 2**31 - 1):
                with self.subTest(invalid_color=invalid_color):
                    node_colors = wp.array([0, invalid_color], dtype=wp.int32, device="cpu")

                    with self.assertRaises(RuntimeError) as exception_context:
                        wp.utils.graph_coloring_balance(edges, node_colors, color_count=2, target_max_min_ratio=1.1)

                    self.assertEqual(
                        str(exception_context.exception),
                        "Graph coloring balance failed: "
                        f"Node 1 has color {invalid_color}, but valid colors are in the range [0, 2).",
                    )
                    np.testing.assert_array_equal(node_colors.numpy(), [0, invalid_color])

    def test_coloring_corner_case(self):
        """Test corner cases: empty graph and simple 2-node graph."""
        # Test 1: Simple 2-node graph with one edge connecting the nodes
        num_nodes = 2

        # Single edge connecting nodes 0 and 1
        edge_indices = wp.array([[0, 1]], dtype=wp.int32, device="cpu")
        particle_colors = wp.empty((num_nodes,), dtype=wp.int32, device="cpu")

        num_colors = wp.utils.graph_coloring_assign(
            edge_indices, particle_colors, algorithm=wp.utils.GraphColoringAlgorithm.GREEDY
        )

        # Two connected nodes should have different colors
        self.assertEqual(num_colors, 2)
        colors_np = particle_colors.numpy()
        self.assertNotEqual(colors_np[0], colors_np[1])

        # SANITY CHECK: Verify that our validation actually works by testing an invalid coloring
        # Intentionally create an INVALID coloring where adjacent nodes have the same color
        invalid_colors_np = np.array([0, 0], dtype=int)
        edge_indices_np = edge_indices.numpy()

        # Should detect exactly 1 invalid edge (the edge connecting nodes 0 and 1)
        invalid_count = validate_graph_coloring(edge_indices_np, invalid_colors_np)
        self.assertEqual(invalid_count, 1, "Sanity check failed: validation should detect the invalid coloring")

        # Now verify the actual valid coloring has no invalid edges
        colors_np = particle_colors.numpy()
        invalid_count = validate_graph_coloring(edge_indices_np, colors_np)
        self.assertEqual(invalid_count, 0, "Valid coloring should have no invalid edges")

    def test_coloring_mcs_many_isolated_nodes(self):
        """Test MCS coloring of a graph with isolated nodes before, between and after connected components."""
        num_nodes = 20000
        path_nodes = np.arange(5000, 5100)
        ring_nodes = np.arange(10000, 10003)
        edges = np.concatenate(
            (
                np.stack((path_nodes[:-1], path_nodes[1:]), axis=1),
                np.stack((ring_nodes, np.roll(ring_nodes, -1)), axis=1),
                # An edge whose endpoints have isolated nodes between them.
                [[100, 15000]],
            )
        )
        edge_indices = wp.array(edges, dtype=wp.int32, device="cpu")
        node_colors = wp.empty(shape=(num_nodes,), dtype=wp.int32, device="cpu")

        num_colors = wp.utils.graph_coloring_assign(edge_indices, node_colors, wp.utils.GraphColoringAlgorithm.MCS)

        colors_np = node_colors.numpy()
        self.assertEqual(num_colors, 3)
        self.assertEqual(validate_graph_coloring(edges, colors_np), 0)

        isolated = np.ones(num_nodes, dtype=bool)
        isolated[path_nodes] = False
        isolated[ring_nodes] = False
        isolated[[100, 15000]] = False
        np.testing.assert_array_equal(colors_np[isolated], 0)

    @unittest.skipUnless(USD_AVAILABLE, "Requires usd-core")
    def test_coloring_trimesh(self):
        """Test graph coloring on a trimesh (bunny mesh)."""
        from pxr import Usd, UsdGeom  # noqa: PLC0415

        # Load bunny mesh from USD
        usd_stage = Usd.Stage.Open(os.path.join(warp.examples.get_asset_directory(), "bunny.usd"))
        usd_geom = UsdGeom.Mesh(usd_stage.GetPrimAtPath("/root/bunny"))

        vertices = np.array(usd_geom.GetPointsAttr().Get())
        faces = np.array(usd_geom.GetFaceVertexIndicesAttr().Get())

        num_vertices = len(vertices)

        # SANITY CHECK: Verify mesh has reasonable size
        self.assertGreater(num_vertices, 100, "Bunny mesh should have at least 100 vertices")
        self.assertGreater(len(faces), 300, "Bunny mesh should have at least 100 triangles (300 face indices)")

        # Build trimesh edges from faces
        trimesh_edge_indices = build_trimesh_edges_from_faces(faces)

        # SANITY CHECK: Verify we got a non-empty edge list
        self.assertGreater(len(trimesh_edge_indices), 0, "Edge list should not be empty")
        self.assertEqual(trimesh_edge_indices.shape[1], 4, "Edge list should have 4 columns [o1, o2, v1, v2]")

        # Test 1: Coloring without bending - use simple edge list (v1, v2 pairs)
        edge_indices_cpu = wp.array(trimesh_edge_indices[:, 2:], dtype=wp.int32, device="cpu")
        particle_colors = wp.empty(shape=(num_vertices,), dtype=wp.int32, device="cpu")

        # Test GREEDY algorithm
        num_colors_greedy = wp.utils.graph_coloring_assign(
            edge_indices_cpu, particle_colors, wp.utils.GraphColoringAlgorithm.GREEDY
        )

        # SANITY CHECK: Number of colors should be reasonable
        self.assertGreater(num_colors_greedy, 0, "Should produce at least 1 color")
        self.assertLess(num_colors_greedy, num_vertices, "Should not need more colors than vertices")
        self.assertLessEqual(num_colors_greedy, 10, "Bunny mesh should need at most ~10 colors")

        # Validate coloring
        edge_indices_np = edge_indices_cpu.numpy()
        colors_np = particle_colors.numpy()
        invalid_edges = validate_graph_coloring(edge_indices_np, colors_np)
        self.assertEqual(invalid_edges, 0, f"GREEDY coloring has {invalid_edges} invalid edges")

        # Test MCS algorithm
        num_colors_mcs = wp.utils.graph_coloring_assign(
            edge_indices_cpu, particle_colors, wp.utils.GraphColoringAlgorithm.MCS
        )

        # SANITY CHECK: MCS should produce fewer or equal colors than GREEDY
        self.assertLessEqual(
            num_colors_mcs, num_colors_greedy, "MCS algorithm should use fewer or equal colors than GREEDY"
        )

        # Validate coloring
        colors_np = particle_colors.numpy()
        invalid_edges = validate_graph_coloring(edge_indices_np, colors_np)
        self.assertEqual(invalid_edges, 0, f"MCS coloring has {invalid_edges} invalid edges")

        # Test 2: Coloring with bending - add diagonal edges
        edge_indices_cpu_with_bending = construct_trimesh_graph_edges(trimesh_edge_indices, return_wp_array=True)

        # SANITY CHECK: Bending edges should add more edges than without bending
        self.assertGreater(
            edge_indices_cpu_with_bending.shape[0],
            edge_indices_cpu.shape[0],
            "Graph with bending should have more edges than without",
        )

        num_colors_greedy_bending = wp.utils.graph_coloring_assign(
            edge_indices_cpu_with_bending, particle_colors, wp.utils.GraphColoringAlgorithm.GREEDY
        )
        wp.utils.graph_coloring_balance(edge_indices_cpu_with_bending, particle_colors, num_colors_greedy_bending, 1.1)
        # Validate coloring with bending
        edge_indices_bending_np = edge_indices_cpu_with_bending.numpy()
        colors_np = particle_colors.numpy()
        invalid_edges = validate_graph_coloring(edge_indices_bending_np, colors_np)
        self.assertEqual(invalid_edges, 0, f"GREEDY+bending coloring has {invalid_edges} invalid edges")

        num_colors_mcs_bending = wp.utils.graph_coloring_assign(
            edge_indices_cpu_with_bending, particle_colors, wp.utils.GraphColoringAlgorithm.MCS
        )

        # Get color distribution before balancing
        color_groups_before = wp.utils.graph_coloring_get_groups(particle_colors, num_colors_mcs_bending)
        sizes_before = np.array([len(g) for g in color_groups_before], dtype=np.float32)
        ratio_before = np.max(sizes_before) / np.min(sizes_before) if len(sizes_before) > 0 else 1.0

        max_min_ratio = wp.utils.graph_coloring_balance(
            edge_indices_cpu_with_bending, particle_colors, num_colors_mcs_bending, 1.1
        )
        # Validate coloring with bending and balancing
        colors_np = particle_colors.numpy()
        invalid_edges = validate_graph_coloring(edge_indices_bending_np, colors_np)
        self.assertEqual(invalid_edges, 0, f"MCS+bending+balancing coloring has {invalid_edges} invalid edges")

        # Verify color balance
        color_categories_balanced = wp.utils.graph_coloring_get_groups(particle_colors, num_colors_mcs_bending)

        color_sizes = np.array([c.shape[0] for c in color_categories_balanced], dtype=np.float32)
        ratio_after = np.max(color_sizes) / np.min(color_sizes)

        # SANITY CHECK: Color balancing should improve or maintain the ratio
        self.assertLessEqual(
            ratio_after,
            ratio_before + 0.01,  # Allow tiny numerical error
            "Color balancing should improve or maintain the balance",
        )
        self.assertLessEqual(ratio_after, max_min_ratio, "Balanced ratio should be within the returned max_min_ratio")

        # Test on a lattice grid with bending
        vs, fs = create_lattice_grid(100)
        trimesh_edge_indices_grid = build_trimesh_edges_from_faces(fs)
        edge_indices_grid_with_bending = construct_trimesh_graph_edges(trimesh_edge_indices_grid, return_wp_array=True)

        num_grid_vertices = len(vs)
        particle_colors_grid = wp.empty(shape=(num_grid_vertices,), dtype=wp.int32, device="cpu")

        num_colors_grid = wp.utils.graph_coloring_assign(
            edge_indices_grid_with_bending, particle_colors_grid, wp.utils.GraphColoringAlgorithm.MCS
        )

        # Validate the coloring
        edge_indices_grid_np = edge_indices_grid_with_bending.numpy()
        colors_grid_np = particle_colors_grid.numpy()
        invalid_edges = validate_graph_coloring(edge_indices_grid_np, colors_grid_np)
        self.assertEqual(invalid_edges, 0, f"Lattice grid coloring has {invalid_edges} invalid edges")

    def test_combine_coloring(self):
        """Test combining colorings from two independent graphs."""
        # Create two simple independent graphs

        # Graph 1: A triangle (3 nodes, 3 edges)
        num_nodes_1 = 3
        edge_indices_1 = wp.array([[0, 1], [1, 2], [2, 0]], dtype=wp.int32, device="cpu")
        particle_colors_1 = wp.empty(shape=(num_nodes_1,), dtype=wp.int32, device="cpu")

        num_colors_1 = wp.utils.graph_coloring_assign(
            edge_indices_1, particle_colors_1, wp.utils.GraphColoringAlgorithm.MCS
        )

        color_groups_1 = wp.utils.graph_coloring_get_groups(particle_colors_1, num_colors_1)

        # Graph 2: A square (4 nodes, 4 edges)
        num_nodes_2 = 4
        edge_indices_2 = wp.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=wp.int32, device="cpu")
        particle_colors_2 = wp.empty(shape=(num_nodes_2,), dtype=wp.int32, device="cpu")

        num_colors_2 = wp.utils.graph_coloring_assign(
            edge_indices_2, particle_colors_2, wp.utils.GraphColoringAlgorithm.MCS
        )

        color_groups_2 = wp.utils.graph_coloring_get_groups(particle_colors_2, num_colors_2)

        # Verify each graph is colored correctly
        edge_indices_1_np = edge_indices_1.numpy()
        colors_1_np = particle_colors_1.numpy()
        invalid_edges_1 = validate_graph_coloring(edge_indices_1_np, colors_1_np)
        self.assertEqual(invalid_edges_1, 0, f"Triangle coloring has {invalid_edges_1} invalid edges")

        edge_indices_2_np = edge_indices_2.numpy()
        colors_2_np = particle_colors_2.numpy()
        invalid_edges_2 = validate_graph_coloring(edge_indices_2_np, colors_2_np)
        self.assertEqual(invalid_edges_2, 0, f"Square coloring has {invalid_edges_2} invalid edges")

        # Verify that all nodes are colored
        self.assertEqual(len(color_groups_1), num_colors_1)
        self.assertEqual(len(color_groups_2), num_colors_2)

        total_nodes_1 = sum(len(group) for group in color_groups_1)
        total_nodes_2 = sum(len(group) for group in color_groups_2)

        self.assertEqual(total_nodes_1, num_nodes_1)
        self.assertEqual(total_nodes_2, num_nodes_2)

        # SANITY CHECK: Triangle (cycle of 3) needs exactly 3 colors
        self.assertEqual(num_colors_1, 3, "Triangle graph should require exactly 3 colors")

        # SANITY CHECK: Square (cycle of 4) needs exactly 2 colors (it's bipartite)
        self.assertEqual(num_colors_2, 2, "Square graph should require exactly 2 colors (bipartite)")

        # SANITY CHECK: Verify each color group has at least one node
        for i, group in enumerate(color_groups_1):
            self.assertGreater(len(group), 0, f"Color group {i} in graph 1 should not be empty")
        for i, group in enumerate(color_groups_2):
            self.assertGreater(len(group), 0, f"Color group {i} in graph 2 should not be empty")


if __name__ == "__main__":
    unittest.main(verbosity=2)
