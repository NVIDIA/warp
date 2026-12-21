// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// DOT export of CPU graphs. Walks a finished APIC operation stream the way CPU
// replay does, and writes it in the layout of cudaGraphDebugDotPrint(): one
// cluster per graph, the graph's operations as a chain of nodes, and
// conditional and child-graph nodes that name the graphs they run.
//
// Labels hold fixed text, numbers, and the kernel keys and module hashes of
// launch records. A loaded graph's records come from its file, so those two
// strings may hold any bytes, and they're escaped.

#include "apic.h"
#include "apic_internal.h"
#include "error.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace {

// Bit 0 of the flags, as cudaGraphDebugDotFlagsVerbose.
constexpr uint32_t APIC_DOT_FLAG_VERBOSE = 1u;

// A graph whose cluster is still to be written. Its owner holds the child-graph
// table that its child records index, as in replay.
template <typename Owner> struct APICDotGraph {
    uint32_t id;
    const Owner* owner;
    const uint8_t* stream;
    uint32_t op_count;
};

// Return the APIC_OP_* name of an operation, without its prefix. The switch has
// no default, so compilers that warn on unhandled enumerators flag a new opcode.
const char* apic_dot_get_op_name(APICOpType op_type)
{
    switch (op_type) {
    case APIC_OP_KERNEL_LAUNCH:
        return "KERNEL_LAUNCH";
    case APIC_OP_MEMCPY_H2D:
        return "MEMCPY_H2D";
    case APIC_OP_MEMCPY_D2H:
        return "MEMCPY_D2H";
    case APIC_OP_MEMCPY_D2D:
        return "MEMCPY_D2D";
    case APIC_OP_MEMSET:
        return "MEMSET";
    case APIC_OP_ALLOC:
        return "ALLOC";
    case APIC_OP_IF:
        return "IF";
    case APIC_OP_WHILE:
        return "WHILE";
    case APIC_OP_SCAN:
        return "SCAN";
    case APIC_OP_MEMTILE:
        return "MEMTILE";
    case APIC_OP_SEGMENTED_SORT:
        return "SEGMENTED_SORT";
    case APIC_OP_RADIX_SORT:
        return "RADIX_SORT";
    case APIC_OP_RUNLENGTH_ENCODE:
        return "RUNLENGTH_ENCODE";
    case APIC_OP_BSR_FROM_TRIPLETS:
        return "BSR_FROM_TRIPLETS";
    case APIC_OP_BSR_TRANSPOSE:
        return "BSR_TRANSPOSE";
    case APIC_OP_REDUCTION:
        return "REDUCTION";
    case APIC_OP_BVH_REFIT:
        return "BVH_REFIT";
    case APIC_OP_BVH_REBUILD:
        return "BVH_REBUILD";
    case APIC_OP_HASH_GRID_UPDATE:
        return "HASH_GRID_UPDATE";
    case APIC_OP_BSR_COMPRESS:
        return "BSR_COMPRESS";
    case APIC_OP_CHILD_GRAPH:
        return "CHILD_GRAPH";
    case APIC_OP_ARRAY_FILL:
        return "ARRAY_FILL";
    case APIC_OP_MESH_REFIT:
        return "MESH_REFIT";
    case APIC_OP_MESH_SET_POINTS:
        return "MESH_SET_POINTS";
    case APIC_OP_MESH_SET_VELOCITIES:
        return "MESH_SET_VELOCITIES";
    case APIC_OP_VOLUME_REBUILD:
        return "VOLUME_REBUILD";
    case APIC_OP_VOLUME_GET_TILES:
        return "VOLUME_GET_TILES";
    case APIC_OP_VOLUME_GET_VOXELS:
        return "VOLUME_GET_VOXELS";
    case APIC_OP_ARRAY_COPY:
        return "ARRAY_COPY";
    }
    return "UNKNOWN";
}

// Format an extent as "(d0, d1, ...)". dim(d) reads dimension d by value,
// since the records are packed and their arrays can't be passed by pointer.
template <typename DimFn> std::string apic_dot_format_shape(int ndim, DimFn dim)
{
    std::string text = "(";
    for (int d = 0; d < ndim; ++d) {
        if (d > 0)
            text += ", ";
        text += std::to_string(dim(d));
    }
    return text + ")";
}

// Escape bytes from a record for a DOT label. Quotes and backslashes are
// escaped in any label, and braces, bars, and angle brackets too in a record
// label, where they're structure. Control characters have no escape, so they
// become '?'.
std::string apic_dot_escape_text(const char* data, size_t size, bool record)
{
    std::string text;
    text.reserve(size);
    for (size_t i = 0; i < size; ++i) {
        const char c = data[i];
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) {
            text += '?';
            continue;
        }
        switch (c) {
        case '"':
        case '\\':
            text += '\\';
            break;
        case '{':
        case '}':
        case '|':
        case '<':
        case '>':
            if (record)
                text += '\\';
            break;
        default:
            break;
        }
        text += c;
    }
    return text;
}

// Append a node. node_prefix is the opening quote and name of its graph's
// nodes, up to their index.
void apic_dot_append_node(
    std::string& text,
    const std::string& node_prefix,
    const std::string& id,
    const char* style,
    const char* shape,
    const std::string& label
)
{
    text += node_prefix;
    text += id;
    text += "\"[style=\"";
    text += style;
    text += "\" shape=\"";
    text += shape;
    text += "\" label=\"";
    text += label;
    text += "\"];\n";
}

// Append the DOT text of a validated root graph and of every graph it runs.
// get_child(owner, child_index) returns the target of one of owner's
// APIC_OP_CHILD_GRAPH records; only live captures record that op.
template <typename Owner, typename GetChildFn>
void apic_dot_append_graphs(std::string& text, const Owner* root, bool verbose, GetChildFn get_child)
{
    uint32_t next_graph_id = 1;
    std::deque<APICDotGraph<Owner>> pending;
    pending.push_back({ next_graph_id++, root, root->operation_stream.data(), root->operation_count });

    // A graph takes its number when the node that runs it is written, and the
    // clusters follow in number order.
    auto enqueue = [&](const Owner* owner, const uint8_t* stream, uint32_t op_count) {
        pending.push_back({ next_graph_id, owner, stream, op_count });
        return "graph_" + std::to_string(next_graph_id++);
    };

    text += "digraph dot {\n";

    while (!pending.empty()) {
        const APICDotGraph<Owner> graph = pending.front();
        pending.pop_front();

        text += "subgraph cluster_" + std::to_string(graph.id) + " {\n";
        text += "label=\"graph_" + std::to_string(graph.id) + "\" graph[style=\"dashed\"];\n";
        const std::string node_prefix = "\"graph_" + std::to_string(graph.id) + "_node_";

        const uint8_t* ptr = graph.stream;
        for (uint32_t i = 0; i < graph.op_count; ++i) {
            const APICOpHeader* header = reinterpret_cast<const APICOpHeader*>(ptr);
            const std::string id = std::to_string(i);

            switch (header->op_type) {
            case APIC_OP_KERNEL_LAUNCH: {
                const APICLaunchRecord* rec = reinterpret_cast<const APICLaunchRecord*>(ptr);
                const char* var_data = reinterpret_cast<const char*>(ptr + sizeof(APICLaunchRecord));
                const std::string key = apic_dot_escape_text(var_data, rec->kernel_key_len, verbose);
                if (verbose) {
                    const std::string module_hash
                        = apic_dot_escape_text(var_data + rec->kernel_key_len, rec->module_hash_len, true);
                    // Clamp as replay does: validation accepts any ndim in current formats.
                    int ndim = rec->ndim;
                    if (ndim < 1)
                        ndim = 1;
                    if (ndim > APIC_LAUNCH_MAX_DIMS)
                        ndim = APIC_LAUNCH_MAX_DIMS;
                    apic_dot_append_node(
                        text, node_prefix, id, "bold", "record",
                        "{KERNEL | {ID | " + id + " | " + key + "} | {direction | "
                            + (rec->is_forward ? "forward" : "backward") + "} | {bounds | "
                            + apic_dot_format_shape(ndim, [rec](int d) { return rec->shape[d]; }) + "} | {threads | "
                            + std::to_string(rec->size) + "} | {module | " + module_hash + "} | {params | "
                            + std::to_string(rec->num_params) + "}}"
                    );
                } else {
                    apic_dot_append_node(
                        text, node_prefix, id, "bold", "octagon",
                        id + "\\n" + key + (rec->is_forward ? "" : " (backward)")
                    );
                }
                break;
            }

            case APIC_OP_MEMSET: {
                const APICMemsetRecord* rec = reinterpret_cast<const APICMemsetRecord*>(ptr);
                if (verbose) {
                    apic_dot_append_node(
                        text, node_prefix, id, "solid", "record",
                        "{MEMSET | {{ID | region | offset | size | value} | {" + id + " | "
                            + std::to_string(rec->region_id) + " | " + std::to_string(rec->offset) + " | "
                            + std::to_string(rec->size) + " | " + std::to_string(rec->value) + "}}}"
                    );
                } else {
                    apic_dot_append_node(
                        text, node_prefix, id, "solid", "invtrapezium",
                        id + "\\nMEMSET\\n(" + std::to_string(rec->value) + "," + std::to_string(rec->size) + ")"
                    );
                }
                break;
            }

            case APIC_OP_MEMCPY_D2D: {
                const APICMemcpyD2DRecord* rec = reinterpret_cast<const APICMemcpyD2DRecord*>(ptr);
                if (verbose) {
                    apic_dot_append_node(
                        text, node_prefix, id, "solid", "record",
                        "{MEMCPY | {{ID | dst region | dst offset | src region | src offset | size} | {" + id + " | "
                            + std::to_string(rec->dst_region_id) + " | " + std::to_string(rec->dst_offset) + " | "
                            + std::to_string(rec->src_region_id) + " | " + std::to_string(rec->src_offset) + " | "
                            + std::to_string(rec->size) + "}}}"
                    );
                } else {
                    apic_dot_append_node(
                        text, node_prefix, id, "solid", "trapezium",
                        id + "\\nMEMCPY\\n(HtoH," + std::to_string(rec->size) + ")"
                    );
                }
                break;
            }

            case APIC_OP_MEMTILE: {
                const APICMemtileRecord* rec = reinterpret_cast<const APICMemtileRecord*>(ptr);
                if (verbose) {
                    apic_dot_append_node(
                        text, node_prefix, id, "solid", "record",
                        "{MEMTILE | {{ID | region | offset | count | element size} | {" + id + " | "
                            + std::to_string(rec->region_id) + " | " + std::to_string(rec->offset) + " | "
                            + std::to_string(rec->count) + " | " + std::to_string(rec->srcsize) + "}}}"
                    );
                } else {
                    apic_dot_append_node(text, node_prefix, id, "solid", "box", id + "\\nMEMTILE");
                }
                break;
            }

            case APIC_OP_ARRAY_FILL: {
                const APICArrayFillRecord* rec = reinterpret_cast<const APICArrayFillRecord*>(ptr);
                if (verbose) {
                    apic_dot_append_node(
                        text, node_prefix, id, "solid", "record",
                        "{ARRAY_FILL | {{ID | region | offset | shape | element size} | {" + id + " | "
                            + std::to_string(rec->data_region_id) + " | " + std::to_string(rec->data_offset) + " | "
                            + apic_dot_format_shape(rec->ndim, [rec](int d) { return rec->shape[d]; }) + " | "
                            + std::to_string(rec->value_size) + "}}}"
                    );
                } else {
                    apic_dot_append_node(text, node_prefix, id, "solid", "box", id + "\\nARRAY_FILL");
                }
                break;
            }

            case APIC_OP_ARRAY_COPY: {
                const APICArrayCopyRecord* rec = reinterpret_cast<const APICArrayCopyRecord*>(ptr);
                if (verbose) {
                    // Both operands select the same shape.
                    apic_dot_append_node(
                        text, node_prefix, id, "solid", "record",
                        "{ARRAY_COPY | {{ID | dst region | dst offset | src region | src offset | shape | element "
                        "size} | {"
                            + id + " | " + std::to_string(rec->dst.data_region_id) + " | "
                            + std::to_string(rec->dst.data_offset) + " | " + std::to_string(rec->src.data_region_id)
                            + " | " + std::to_string(rec->src.data_offset) + " | "
                            + apic_dot_format_shape(rec->dst.ndim, [rec](int d) { return rec->dst.shape[d]; }) + " | "
                            + std::to_string(rec->elem_size) + "}}}"
                    );
                } else {
                    apic_dot_append_node(text, node_prefix, id, "solid", "box", id + "\\nARRAY_COPY");
                }
                break;
            }

            case APIC_OP_IF:
            case APIC_OP_WHILE: {
                const APICCondRecord* rec = reinterpret_cast<const APICCondRecord*>(ptr);
                const uint8_t* branch_a = ptr + sizeof(APICCondRecord);
                const uint8_t* branch_b = branch_a + rec->branch_a_size;
                std::string label = "{CONDITIONAL | {ID | " + id + "} | {Conditional Type | "
                    + apic_dot_get_op_name(header->op_type) + "}";
                if (rec->branch_a_op_count > 0)
                    label += " | {True | " + enqueue(graph.owner, branch_a, rec->branch_a_op_count) + "}";
                if (rec->branch_b_op_count > 0)
                    label += " | {False | " + enqueue(graph.owner, branch_b, rec->branch_b_op_count) + "}";
                if (verbose)
                    label += " | {condition | region " + std::to_string(rec->cond_region_id) + ", offset "
                        + std::to_string(rec->cond_offset) + "}";
                apic_dot_append_node(text, node_prefix, id, "bold", "record", label + "}");
                break;
            }

            case APIC_OP_CHILD_GRAPH: {
                const APICChildGraphRecord* rec = reinterpret_cast<const APICChildGraphRecord*>(ptr);
                const Owner* child = get_child(graph.owner, rec->child_index);
                apic_dot_append_node(
                    text, node_prefix, id, "solid", "rectangle",
                    id + "\\n" + enqueue(child, child->operation_stream.data(), child->operation_count)
                );
                break;
            }

            default:
                apic_dot_append_node(
                    text, node_prefix, id, "solid", "box", id + "\\n" + apic_dot_get_op_name(header->op_type)
                );
                break;
            }

            ptr += header->total_size;
        }

        for (uint32_t i = 1; i < graph.op_count; ++i) {
            text += node_prefix;
            text += std::to_string(i - 1);
            text += "\" -> ";
            text += node_prefix;
            text += std::to_string(i);
            text += "\";\n";
        }

        text += "}\n";
    }

    text += "}\n";
}

// Like cudaGraphDebugDotPrint(), a failed write leaves the path in place rather
// than delete whatever it names.
bool apic_dot_write_file(const char* path, const std::string& text)
{
#if defined(_WIN32)
    // The path is UTF-8, which fopen() would read in the process's code page.
    FILE* f = nullptr;
    int wide_length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
    if (wide_length > 0) {
        std::wstring wide_path(wide_length, L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, &wide_path[0], wide_length);
        f = _wfopen(wide_path.c_str(), L"wb");
    } else {
        errno = EILSEQ;
    }
#else
    FILE* f = fopen(path, "wb");
#endif
    if (!f) {
        wp::set_error_string("Warp APIC error: cannot write DOT file '%s': %s", path, strerror(errno));
        return false;
    }
    int error = 0;
    if (fwrite(text.data(), 1, text.size(), f) != text.size())
        error = errno;
    if (fclose(f) != 0 && error == 0)
        error = errno;
    if (error != 0) {
        wp::set_error_string("Warp APIC error: cannot write DOT file '%s': %s", path, strerror(error));
        return false;
    }
    return true;
}

}  // namespace

bool wp_apic_debug_dot_print_state(APICState* state, const char* path, uint32_t flags)
{
    if (!state || !path) {
        wp::set_error_string("Warp APIC error: Null state or path passed to wp_apic_debug_dot_print_state");
        return false;
    }
    if (state->recording) {
        wp::set_error_string("Warp APIC error: cannot export a CPU graph that is still being captured");
        return false;
    }
    if (!state->operations_validated) {
        wp::set_error_string("Warp APIC error: cannot export a CPU graph whose operations failed validation");
        return false;
    }

    // A child is a finished capture, validated against its own child_states,
    // which bound the indices of its own child records.
    std::string text;
    apic_dot_append_graphs(
        text, static_cast<const APICState*>(state), (flags & APIC_DOT_FLAG_VERBOSE) != 0,
        [](const APICState* owner, uint32_t child_index) -> const APICState* {
            return owner->child_states[child_index];
        }
    );
    return apic_dot_write_file(path, text);
}

bool wp_apic_debug_dot_print_graph(APICGraph* graph, const char* path, uint32_t flags)
{
    if (!graph || !path) {
        wp::set_error_string("Warp APIC error: Null graph or path passed to wp_apic_debug_dot_print_graph");
        return false;
    }

    // The shared graph loader validates the stream and rejects APIC_OP_CHILD_GRAPH,
    // so get_child is never called.
    std::string text;
    apic_dot_append_graphs(
        text, static_cast<const APICGraph*>(graph), (flags & APIC_DOT_FLAG_VERBOSE) != 0,
        [](const APICGraph*, uint32_t) -> const APICGraph* { return nullptr; }
    );
    return apic_dot_write_file(path, text);
}
