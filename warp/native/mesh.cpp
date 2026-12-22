// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "warp.h"

#include "apic.h"
#include "apic_internal.h"
#include "bvh.h"
#include "cuda_util.h"
#include "error.h"
#include "mesh.h"

#include <new>

using namespace wp;

#include <map>
#include <mutex>
#include <set>

namespace {
// host-side copy of mesh descriptors, maps GPU mesh address (id) to a CPU desc
std::map<uint64_t, Mesh> g_mesh_descriptors;
std::set<uint64_t> g_host_meshes;
std::mutex g_host_meshes_mutex;

}  // anonymous namespace


namespace wp {

bool mesh_get_descriptor_host(uint64_t id, Mesh& mesh)
{
    std::lock_guard<std::mutex> lock(g_host_meshes_mutex);
    if (g_host_meshes.find(id) == g_host_meshes.end())
        return false;
    // Read the current descriptor: refit and set_points/set_velocities can
    // update it after creation.
    mesh = *reinterpret_cast<const Mesh*>(id);
    return true;
}

bool mesh_get_descriptor(uint64_t id, Mesh& mesh)
{
    const auto& iter = g_mesh_descriptors.find(id);
    if (iter == g_mesh_descriptors.end())
        return false;
    else
        mesh = iter->second;
    return true;
}

bool mesh_set_descriptor(uint64_t id, const Mesh& mesh)
{
    const auto& iter = g_mesh_descriptors.find(id);
    if (iter == g_mesh_descriptors.end())
        return false;
    else
        iter->second = mesh;
    return true;
}

void mesh_add_descriptor(uint64_t id, const Mesh& mesh) { g_mesh_descriptors[id] = mesh; }

void mesh_rem_descriptor(uint64_t id) { g_mesh_descriptors.erase(id); }

}  // namespace wp

void bvh_refit_with_solid_angle_recursive_host(BVH& bvh, int index, Mesh& mesh)
{
    BVHPackedNodeHalf& lower = bvh.node_lowers[index];
    BVHPackedNodeHalf& upper = bvh.node_uppers[index];

    if (lower.b) {
        // Leaf, compute properties
        const int start = lower.i;
        const int end = upper.i;
        // loops through primitives in the leaf
        for (int primitive_counter = start; primitive_counter < end; primitive_counter++) {
            int primitive_index = mesh.bvh.primitive_indices[primitive_counter];
            if (primitive_counter == start) {
                precompute_triangle_solid_angle_props(
                    mesh.points[mesh.indices[primitive_index * 3 + 0]],
                    mesh.points[mesh.indices[primitive_index * 3 + 1]],
                    mesh.points[mesh.indices[primitive_index * 3 + 2]], mesh.solid_angle_props[index]
                );
            } else {
                SolidAngleProps triangle_solid_angle_props;
                precompute_triangle_solid_angle_props(
                    mesh.points[mesh.indices[primitive_index * 3 + 0]],
                    mesh.points[mesh.indices[primitive_index * 3 + 1]],
                    mesh.points[mesh.indices[primitive_index * 3 + 2]], triangle_solid_angle_props
                );
                mesh.solid_angle_props[index] = combine_precomputed_solid_angle_props(
                    &mesh.solid_angle_props[index], &triangle_solid_angle_props
                );
            }
        }

        reinterpret_cast<vec3&>(lower) = mesh.solid_angle_props[index].box.lower;
        reinterpret_cast<vec3&>(upper) = mesh.solid_angle_props[index].box.upper;
    } else {
        int left_index = lower.i;
        int right_index = upper.i;

        bvh_refit_with_solid_angle_recursive_host(bvh, left_index, mesh);
        bvh_refit_with_solid_angle_recursive_host(bvh, right_index, mesh);

        // combine
        SolidAngleProps* left_child_data = &mesh.solid_angle_props[left_index];
        SolidAngleProps* right_child_data
            = (left_index != right_index) ? &mesh.solid_angle_props[right_index] : nullptr;

        combine_precomputed_solid_angle_props(mesh.solid_angle_props[index], left_child_data, right_child_data);

        // compute union of children
        const vec3& left_lower = reinterpret_cast<const vec3&>(bvh.node_lowers[left_index]);
        const vec3& left_upper = reinterpret_cast<const vec3&>(bvh.node_uppers[left_index]);

        const vec3& right_lower = reinterpret_cast<const vec3&>(bvh.node_lowers[right_index]);
        const vec3& right_upper = reinterpret_cast<const vec3&>(bvh.node_uppers[right_index]);

        // union of child bounds
        vec3 new_lower = std_min(left_lower, right_lower);
        vec3 new_upper = std_max(left_upper, right_upper);

        // write new BVH nodes
        reinterpret_cast<vec3&>(lower) = new_lower;
        reinterpret_cast<vec3&>(upper) = new_upper;
    }
}

void bvh_refit_with_solid_angle_host(BVH& bvh, Mesh& mesh)
{
    bvh_refit_with_solid_angle_recursive_host(bvh, *bvh.root, mesh);
}

// Check that a triangle index addresses one of the mesh points, so that
// computing triangle bounds never reads outside the points array.
static inline bool mesh_check_index_host(int index, int position, int num_points)
{
    if (index < 0 || index >= num_points) {
        wp::set_error_string(
            "Warp error: mesh triangle index %d at position %d is out of range [0, %d)", index, position, num_points
        );
        return false;
    }
    return true;
}

static bool mesh_validate_indices_host(const int* indices, int num_indices, int num_points)
{
    // Scan without branching first, so that the compiler can vectorize the
    // loop, and look for the bad index only when there is one. As unsigned
    // values, negative indices compare above every valid one.
    const unsigned int end = (unsigned int)num_points;
    int invalid = 0;
    for (int i = 0; i < num_indices; ++i)
        invalid |= (unsigned int)indices[i] >= end;
    if (!invalid)
        return true;

    for (int i = 0; i < num_indices; ++i) {
        if (!mesh_check_index_host(indices[i], i, num_points))
            return false;
    }
    return true;
}

uint64_t wp_mesh_create_host(
    array_t<wp::vec3> points,
    array_t<wp::vec3> velocities,
    array_t<int> indices,
    int num_points,
    int num_tris,
    int support_winding_number,
    int constructor_type,
    int* groups,
    int bvh_leaf_size,
    wp::array_t<int> triangle_neighbors
)
{
    if (!mesh_validate_indices_host(indices.data, num_tris * 3, num_points))
        return 0;

    Mesh* m
        = new (wp_alloc_host(sizeof(Mesh), "(native:mesh)")) Mesh(points, velocities, indices, num_points, num_tris);
    m->triangle_neighbors = triangle_neighbors;
    const bool use_cubql = (constructor_type == BVH_CONSTRUCTOR_CUBQL);

    m->lowers = static_cast<vec3*>(wp_alloc_host(sizeof(vec3) * num_tris, "(native:mesh)"));
    m->uppers = static_cast<vec3*>(wp_alloc_host(sizeof(vec3) * num_tris, "(native:mesh)"));

    float sum = 0.0;
    for (int i = 0; i < num_tris; ++i) {
        wp::vec3& p0 = points[indices[i * 3 + 0]];
        wp::vec3& p1 = points[indices[i * 3 + 1]];
        wp::vec3& p2 = points[indices[i * 3 + 2]];

        // compute triangle bounds
        bounds3 b;
        b.add_point(p0);
        b.add_point(p1);
        b.add_point(p2);

        m->lowers[i] = b.lower;
        m->uppers[i] = b.upper;

        // compute edge lengths
        sum += length(p0 - p1) + length(p0 - p2) + length(p2 - p1);
    }
    m->average_edge_length = num_tris > 0 ? sum / (num_tris * 3) : 0.0f;

#ifndef WP_DISABLE_CUBQL
    if (use_cubql) {
        wp::cubql_bvh_create_host(m->lowers, m->uppers, num_tris, bvh_leaf_size, m->bvh);
    } else
#else
    if (use_cubql) {
        wp::set_error_string("Warp error: cuBQL support disabled (WP_DISABLE_CUBQL)");
        wp_free_host(m->lowers);
        wp_free_host(m->uppers);
        m->~Mesh();
        wp_free_host(m);
        return 0;
    }
#endif
    {
        wp::bvh_create_host(m->lowers, m->uppers, num_tris, constructor_type, groups, bvh_leaf_size, m->bvh);
    }

    if (!m->bvh.node_lowers && num_tris > 0) {
        wp_free_host(m->lowers);
        wp_free_host(m->uppers);
        m->~Mesh();
        wp_free_host(m);
        return 0;
    }

    if (support_winding_number) {
        int num_bvh_nodes = 2 * num_tris - 1;
        m->solid_angle_props
            = static_cast<SolidAngleProps*>(wp_alloc_host(sizeof(SolidAngleProps) * num_bvh_nodes, "(native:mesh)"));
        bvh_refit_with_solid_angle_host(m->bvh, *m);
    }

    {
        std::lock_guard<std::mutex> lock(g_host_meshes_mutex);
        g_host_meshes.insert(reinterpret_cast<uint64_t>(m));
    }
    return (uint64_t)m;
}


void wp_mesh_destroy_host(uint64_t id)
{
    {
        std::lock_guard<std::mutex> lock(g_host_meshes_mutex);
        g_host_meshes.erase(id);
    }
    Mesh* m = (Mesh*)(id);

    wp_free_host(m->lowers);
    wp_free_host(m->uppers);

    if (m->solid_angle_props) {
        wp_free_host(m->solid_angle_props);
    }
    wp::bvh_destroy_host(m->bvh);

    m->~Mesh();
    wp_free_host(m);
}

// Record a host mesh update into the active APIC byte stream (CPU graph
// capture); returns true if it was recorded (and therefore should NOT execute
// eagerly). CPU capture is record-only, so executing the update now would read
// capture-time data and never re-run on replay. Same rationale as the BVH
// update hooks in bvh.cpp.
static bool apic_capture_mesh_refit_host(uint64_t id)
{
    APICState* state = wp_apic_get_recording_state();
    if (!state)
        return false;
    apic_record_mesh_refit(state, id);
    return true;
}

static bool apic_capture_mesh_set_array_host(APICOpType op_type, uint64_t id, const wp::array_t<wp::vec3>& array)
{
    APICState* state = wp_apic_get_recording_state();
    if (!state)
        return false;
    apic_record_mesh_set_array(
        state, op_type, id, array.data, array.grad, array.shape[0], array.strides[0], array.flags
    );
    return true;
}

// Refit without the capture hook.
static int mesh_refit_host(Mesh* m)
{
    const int* indices = m->indices.data;
    const int num_points = m->num_points;

    // Check each index as the bounds loop reads it, instead of in a separate
    // pass over the indices. A failure leaves the bounds of the triangles
    // before the bad one overwritten, but it returns before touching the BVH
    // or the average edge length, and the next successful refit recomputes
    // every bound.
    float sum = 0.0;
    for (int i = 0; i < m->num_tris; ++i) {
        const int i0 = indices[i * 3 + 0];
        const int i1 = indices[i * 3 + 1];
        const int i2 = indices[i * 3 + 2];
        if (!mesh_check_index_host(i0, i * 3 + 0, num_points) || !mesh_check_index_host(i1, i * 3 + 1, num_points)
            || !mesh_check_index_host(i2, i * 3 + 2, num_points)) {
            return 0;
        }

        wp::vec3 p0 = m->points.data[i0];
        wp::vec3 p1 = m->points.data[i1];
        wp::vec3 p2 = m->points.data[i2];

        // compute triangle bounds
        bounds3 b;
        b.add_point(p0);
        b.add_point(p1);
        b.add_point(p2);

        m->lowers[i] = b.lower;
        m->uppers[i] = b.upper;

        sum += length(p0 - p1) + length(p0 - p2) + length(p2 - p1);
    }
    m->average_edge_length = m->num_tris > 0 ? sum / (m->num_tris * 3) : 0.0f;

    if (m->solid_angle_props) {
        // If solid angle were used, use refit solid angle
        bvh_refit_with_solid_angle_host(m->bvh, *m);
    } else {
        wp::bvh_refit_host(m->bvh);
    }

    return 1;
}

int wp_mesh_refit_host(uint64_t id)
{
    if (apic_capture_mesh_refit_host(id))
        return 1;

    return mesh_refit_host((Mesh*)(id));
}

int wp_mesh_set_points_host(uint64_t id, wp::array_t<wp::vec3> points)
{
    Mesh* m = (Mesh*)(id);
    if (points.ndim != 1 || points.shape[0] != m->points.shape[0]) {
        wp::set_error_string(
            "Warp error: new points input for wp_mesh_set_points_host does not match the original points shape"
        );
        return 0;
    }

    if (apic_capture_mesh_set_array_host(APIC_OP_MESH_SET_POINTS, id, points))
        return 1;

    // Check every index before the refit changes anything, so that a rejected
    // assignment leaves the points and the triangle bounds as they were.
    if (!mesh_validate_indices_host(m->indices.data, m->num_tris * 3, m->num_points))
        return 0;

    m->points = points;
    return mesh_refit_host(m);
}

void wp_mesh_set_velocities_host(uint64_t id, wp::array_t<wp::vec3> velocities)
{
    Mesh* m = (Mesh*)(id);
    if (velocities.ndim != 1 || velocities.shape[0] != m->velocities.shape[0]) {
        fprintf(
            stderr,
            "The new velocities input for wp_mesh_set_velocities_host does not match the shape of the original "
            "velocities!\n"
        );
        return;
    }

    if (apic_capture_mesh_set_array_host(APIC_OP_MESH_SET_VELOCITIES, id, velocities))
        return;

    m->velocities = velocities;
}

uint64_t wp_mesh_get_points_ptr_host(uint64_t id)
{
    const Mesh* m = (const Mesh*)(id);
    return (uint64_t)m->points.data;
}

uint64_t wp_mesh_get_velocities_ptr_host(uint64_t id)
{
    const Mesh* m = (const Mesh*)(id);
    return (uint64_t)m->velocities.data;
}

// stubs for non-CUDA platforms
#if !WP_ENABLE_CUDA


WP_API uint64_t wp_mesh_create_device(
    void* context,
    wp::array_t<wp::vec3> points,
    wp::array_t<wp::vec3> velocities,
    wp::array_t<int> tris,
    int num_points,
    int num_tris,
    int support_winding_number,
    int constructor_type,
    int* groups,
    int bvh_leaf_size,
    wp::array_t<int> triangle_neighbors
)
{
    return 0;
}
WP_API int wp_mesh_check_indices_device(void* context, wp::array_t<int> indices, int num_points) { return 0; }
WP_API void wp_mesh_destroy_device(uint64_t id) { }
WP_API int wp_mesh_refit_device(uint64_t id) { return 0; }
WP_API int wp_mesh_set_points_device(uint64_t id, wp::array_t<wp::vec3> points) { return 0; };
WP_API void wp_mesh_set_velocities_device(uint64_t id, wp::array_t<wp::vec3> points) { };


#endif  // !WP_ENABLE_CUDA
