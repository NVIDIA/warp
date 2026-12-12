# Deterministic Execution Mode

**Status**: Implemented

## Motivation

GPU atomic operations on floating-point arrays are inherently non-deterministic:
threads execute in unpredictable order, and since float addition is
non-associative, different execution orderings produce different rounding,
yielding different results each run. This also applies to counter/slot-allocation
patterns (``slot = wp.atomic_add(counter, index, 1)``) where the thread-to-slot
assignment varies across runs, causing downstream writes to differ.

Customers need bit-exact reproducibility for debugging, regression testing, and
certification workflows. The manual workaround --- rewriting algorithms to use
two-pass count-scan-write patterns or sorted reductions --- is painful and
error-prone. Users want a simple toggle that makes their existing code
deterministic without algorithm rewrites.

## Requirements

| ID  | Requirement | Priority | Notes |
| --- | --- | --- | --- |
| R1  | ``wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN`` makes float atomic accumulations bit-exact reproducible across runs | Must | Core value proposition |
| R2  | Counter/allocator pattern (``slot = wp.atomic_add(counter, index, 1)``) produces deterministic slot assignments | Must | Common in compaction, particle emission |
| R3  | Both patterns work in the same kernel simultaneously | Must | Real workloads mix accumulation and allocation |
| R4  | Integer atomics with unused return values incur no overhead | Must | Already associative+commutative |
| R5  | CPU execution unaffected (already sequential/deterministic) | Must | Zero overhead on CPU |
| R6  | Per-module granularity via ``module_options`` / unique kernels | Should | Allows selective opt-in |
| R7  | Generated backward pass (autodiff) gradient accumulation is also deterministic where it uses supported atomics | Should | Includes generated array-read adjoints and supported ``wp.adjoint[...]`` custom-adjoint atomics |
| R8  | Multiple target arrays in one kernel each get independent buffers | Must | Real kernels write to N arrays |

**Non-goals**:
- ``atomic_cas``/``atomic_exch`` determinism (inherently order-dependent).
- Tile-level atomic operations (``tile_atomic_add``).
- Kernels where counter contributions depend on ordinary global array writes
  earlier in the same kernel. Phase 0 suppresses normal global output stores,
  but it preserves local/scratch stores and stores to known counter targets.

## User Configuration

Deterministic mode can be enabled through module-level options:

- **Global**: set ``wp.config.deterministic`` to one of:
  - ``wp.DeterministicMode.NOT_GUARANTEED``: default behavior, no deterministic transform.
  - ``wp.DeterministicMode.RUN_TO_RUN``: bit-exact reproducibility across repeated runs on the
    same GPU architecture.
  - ``wp.DeterministicMode.GPU_TO_GPU``: stronger reduction path intended to preserve identical
    results across GPU architectures as well.
  - ``wp.DeterministicMode.EXACT_ACCUM``: exact single-rounded IEEE 754 accumulation on CUDA
    for ``float32``, ``float16``, and ``bfloat16`` additions/subtractions, with ``GPU_TO_GPU``
    fallback for other operations.
- **Global diagnostics**: set ``wp.config.deterministic_debug = True`` to emit
  debug diagnostics for deterministic scatter overflow.
- **Per shared module**: call ``wp.set_module_options({"deterministic": wp.DeterministicMode.RUN_TO_RUN})``
  in the Python module that defines the kernels, just like other module-level
  options such as ``enable_backward``.
- **Unique module**: use ``@wp.kernel(module="unique", module_options={...})``
  to apply deterministic mode, and optionally ``deterministic_max_records``, to
  the unique module created for one kernel.

Like other module options, the setting participates in module compilation and
hashing. This matters because deterministic lowering affects both kernels and
any reachable ``@wp.func`` call graph compiled into the same module.

## Supported Operators

Deterministic mode currently handles these atomic built-ins:

- ``atomic_add``
- ``atomic_sub``
- ``atomic_min``
- ``atomic_max``

Handling depends on how the atomic is used:

- **Pattern A: accumulation, return value unused**
  Examples: ``wp.atomic_add(arr, i, value)``, ``arr[i] += value``.
  Floating-point ``add/sub/min/max`` on scalar and composite leaf types are
  redirected through scatter-sort-reduce. This includes vectors, matrices,
  quaternions, and transforms with floating-point components.
  Integer ``add/sub/min/max`` with unused return values are left on the normal
  atomic path because the final value is already deterministic.
- **Pattern B: counter / allocator, return value consumed**
  Example: ``slot = wp.atomic_add(counter, index, 1)``.
  This is handled with the two-pass record-sort-scan-execute path.

Operators that are not supported by deterministic mode:

- ``atomic_cas``
- ``atomic_exch``
- Tile atomics such as ``tile_atomic_add``

Bitwise integer atomics (``atomic_and``, ``atomic_or``, ``atomic_xor``) are
supported only as bare statements (discarded return). Consuming the return
value inside a two-pass body (counter kernel or any ``@wp.func`` reachable
from one) is rejected at compile time.

## Design

### Approach

Two distinct atomic usage patterns require two strategies, both transparent to
the user:

**Pattern A --- Scatter-Sort-Reduce** (accumulation, return value unused):

Instead of performing ``atomic_add`` in-place during kernel execution, each
thread writes a ``(sort_key, value)`` record to a temporary scatter buffer. The
sort key packs ``(dest_index << 32 | thread_id)``. After the kernel completes,
Warp reads the emitted record count outside CUDA graph capture and a CUB radix
sort orders the valid scatter record prefix by key and record index. The
post-sort reduction depends on the selected determinism guarantee:

- ``wp.DeterministicMode.RUN_TO_RUN``: scalar reductions use CUB ``DeviceReduce::ReduceByKey`` on
  destination indices for better performance.
- ``wp.DeterministicMode.GPU_TO_GPU``: reductions use the simple sequential segmented kernel so
  the left-to-right accumulation order is explicit in Warp's own code.
- Composite leaf types always use the segmented kernel.

During CUDA graph capture, host-side scatter count readbacks are not allowed.
Captured launches therefore still initialize unused buffer slots with the
invalid sentinel key ``-1`` and sort the full fixed-capacity buffer. The
emitted record count is only known on the device after the scatter kernel runs,
while CUB sort/reduce calls take the item count as a host-side launch
parameter when the graph is captured. Using the exact count during replay would
therefore require a host readback, graph rebuild, or a custom device-driven
sort/reduce path. CUB sorts the signed sentinel key before valid non-negative
destination keys; the reducer paths ignore records with invalid destinations,
so sentinel records do not affect outputs.

Scatter buffers use a minimum capacity of 1024 records per target. This can
over-allocate for tiny launches, but it avoids a separate small-allocation path
and keeps graph-capture workspace sizing stable.

Because the sort key stores the linear thread index in a signed 32-bit
record slot, deterministic scatter launches are limited to at most
``2**31 - 1`` records.

**Pattern A (``EXACT_ACCUM``) --- Scale-Free Multi-Limb Integer Superaccumulator**:

When ``wp.DeterministicMode.EXACT_ACCUM`` is selected, CUDA ``atomic_add`` and
``atomic_sub`` targets whose scalar type is ``float32``, ``float16``, or
``bfloat16`` (including ``vec_t``, ``mat_t``, ``quat_t``, and ``transform_t``
composites) bypass scatter-sort-reduce and accumulate directly into a per-scalar
scale-free multi-limb ``int64`` superaccumulator (``wp::det_accum_buf_t``):

- **Storage layout and footprint**: limbs are stored in contiguous Structure-of-Arrays
  (SoA) order, allocated in 2D shape ``(num_limbs, num_scalars)`` (``uint64``)
  alongside a ``(num_scalars,)`` ``uint32`` flag array so ``num_scalars`` can
  reach ``2**31 - 1`` within Warp's per-dimension ``int32`` shape limit.
  - ``float32`` / ``bfloat16``: 9 limbs (anchored at ``2**-149``) + 4-byte flags
    = **76 B per scalar** (19x ``float32`` or 38x ``bfloat16`` output).
    ``bfloat16`` values are shifted left by 16 bits into binary32 bit layout and
    rounded directly to 7 mantissa bits on finalize without double rounding.
  - ``float16``: 2 limbs (anchored at ``2**-24``) + 4-byte flags = **20 B per
    scalar** (10x output).
  - For strided views, every output stride must be non-negative and at most
    ``2**31 - 1`` bytes, the largest stride the kernel array descriptor can
    represent (both enforced before scratch sizing), and a multiple of
    ``sizeof(scalar)`` (enforced by
    ``_det_dest_size_scalars``). ``num_scalars`` is sized in scalar units by the
    reachable byte span from ``arr.ptr``
    (``max_offset_bytes // sizeof(scalar) + components``), and device indexing
    divides the widened 64-bit byte offset by ``sizeof(scalar)`` so sparse
    views allocate proportionally to their span while padded composite views
    (such as 16-byte-strided ``vec3``) address exact scalar slots and leave
    padding slots untouched (``flags[tid] == 0``).
- **Device-side accumulation** (``accum_add_f32_bits`` / ``accum_add_f16_bits``):
  - Zero updates (``+0.0`` / ``-0.0``) return immediately without touching limbs
    or flags (so an element initialized to ``-0.0`` receiving only ``+0.0``
    updates remains ``-0.0``).
  - Non-finite inputs set ``ACCUM_FLAG_POS_INF`` (bit 0), ``ACCUM_FLAG_NEG_INF``
    (bit 1), or ``ACCUM_FLAG_NAN`` (bit 2).
  - Finite non-zero inputs (including subnormals, which unpack at ``bit_pos = 0``,
    limb ``k = 0``) decompose into 1 or 2 lock-free 64-bit ``atomicAdd`` updates
    on two's-complement limbs and set dirty limb bits ``[ACCUM_FLAG_LIMB_BASE..]``
    (bits 4..12 for ``float32``/``bfloat16``, bits 4..5 for ``float16``) via
    monotonic ``accum_mark_flags``.
  - **Limb overflow guard**: every step changes a limb by ``< 2**32``. Each
    ``atomicAdd`` inspects ``nv = static_cast<int64_t>(old + addend)``; if
    ``nv >= (1LL << 62) || nv < -(1LL << 62)``, ``ACCUM_FLAG_OVERFLOW`` (bit 3)
    is set with zero false negatives before any ``int64`` wrap can occur.
    Exact as long as each output scalar receives at most ``2**30`` updates of
    either sign in a single launch (``2**30`` worst-case alignment updates to
    one limb); beyond that threshold, ``ACCUM_FLAG_OVERFLOW`` may write
    canonical ``NaN``, and with mixed signs exceeding ``2**30`` updates per
    sign the trigger can depend on atomic execution order.
- **Post-kernel finalization** (``deterministic_accum_finalize_kernel<T>``):
  - Threads with ``flags[tid] == 0`` return immediately; touched threads clear
    ``flags[tid] = 0`` in place.
  - Non-finite flags (``ACCUM_FLAG_NAN``, ``ACCUM_FLAG_POS_INF``,
    ``ACCUM_FLAG_NEG_INF``) or non-finite initial destination values are
    checked before ``ACCUM_FLAG_OVERFLOW`` so IEEE 754 ``±Inf``/``NaN``
    semantics take priority; dirty limbs are cleared and the IEEE 754 special
    result is written.
  - Otherwise, if ``ACCUM_FLAG_OVERFLOW`` is set, all dirty limbs are cleared
    and canonical quiet ``NaN`` (``Traits::QNAN_BITS``) is written instead of
    wrapped garbage.
  - Finite values unpack the initial destination element (``ACCUM_NO_INIT_LIMB = -2``
    is used exclusively for zero initial values ``±0.0``; subnormal initial
    values unpack at ``init_k = 0``), carry-propagate with wrap-safe unsigned
    ``uint64_t`` addition (``lk + static_cast<uint64_t>(carry)``) while zeroing
    each dirty limb in place, and perform a single IEEE 754 ties-to-even round.
- **Stream pooling, exception safety, and graph capture**:
  - Eager launches pop the smallest fitting ``(limbs, flags)`` pair from
    ``stream._det_accum_pool`` before kernel launch under a re-entrant lock
    (``_det_accum_pool_lock``) and return clean entries only after enqueuing
    finalization (with ``wp_deterministic_accum_finalize_device`` receiving the
    explicit CUDA stream handle and returning a launch status ``bool``) while
    retained bytes stay within ``_DET_ACCUM_POOL_MAX_BYTES``. Returning entries
    to the pool also records a lightweight reusable non-timing CUDA event on
    ``stream`` (``stream._det_accum_ready_event``). The 256 MiB retention cap
    is per ``Stream`` object and counts retained pooled bytes only: buffers
    exceeding the cap, partial pool-miss allocations whose initialization or
    flags allocation fails, buffers dirtied by an interrupted launch, or
    buffers retained when the owning ``Stream`` wrapper is destroyed
    (``Stream.__del__`` drains ``_det_accum_pool`` before destroying or
    unregistering the CUDA stream handle) are freed stream-ordered via
    ``wp_free_device_on_stream`` (returning ``bool``) for
    ``CudaMempoolAllocator`` arrays, or event-ordered via
    ``wp_free_device_after_events`` on the context's non-blocking allocation
    stream when ``stream`` has since entered CUDA graph capture, without
    relying on ordering with the legacy default stream. If native free is
    rejected, the array pointer and deleter are preserved (and deferred for
    retry if synchronization is unsafe during capture) rather than silently
    leaked; non-mempool allocators synchronize the launch stream or completion
    events before releasing. Deferred frees are retried by later deterministic
    launches and by ``wp.capture_end()``, ``wp.synchronize_stream()``,
    ``wp.synchronize_device()``, and ``wp.synchronize()``; a successful device
    synchronization releases every deferred buffer on that device, including
    buffers without a completion event. There is no eviction policy or manual
    release API.
    While pool acquisition and release are lock-guarded, concurrent host
    launches on the same device can still race during pool-miss buffer
    allocation and zero-initialization—even when each thread uses a distinct
    explicit ``Stream`` object—because Warp's ``ScopedStream`` updates
    process-global current-stream state on the device; this caveat remains
    until the allocation path no longer relies on shared current-stream state.
    Any ``BaseException`` before launching a kernel that writes to the
    superaccumulator returns completed pairs to the pool (and discards any
    partial allocation on the allocation stream); any ``BaseException``
    (including ``KeyboardInterrupt`` or a finalization launch error) once the
    accumulation kernel has launched discards acquired entries stream-ordered
    so dirty buffers are never reused.
  - Tracked CUDA graph captures allocate dedicated pre-zeroed buffers once
    outside the graph via ``det_buffer_allocation_scope`` and retain them on
    ``capture_graph._deterministic_buffer_refs`` immediately before recording
    any reset or kernel node; in-place clearing removes the need for per-replay
    memsets. ``wp.capture_launch()`` records each replay stream (including the
    CUDA legacy default stream, ``device.null_stream``) and completion event on
    ``Graph`` when ``_deterministic_buffer_refs`` is non-empty, and
    ``Graph.__del__`` releases retained deterministic scratch buffers ordered
    after those replays via ``wp_free_device_on_stream`` /
    ``wp_free_device_after_events`` (or event synchronization for non-mempool
    allocators) rather than freeing on the legacy default stream. Every replay
    stream needs its own recorded completion event: if one cannot be created
    or recorded, teardown synchronizes the device before releasing the
    buffers, or defers the release until the device is next synchronized when
    a graph capture is active. If a launch
    fails or is interrupted after recording captured work before post-kernel
    finalization is recorded:
    - For tracked captures that Warp ends natively, ``capture_end()`` destroys
      the partial native graph, clears ``_deterministic_buffer_refs``, and
      raises ``WarpDeterminismError``.
    - For ``external=True`` captures, ``capture_end()`` raises
      ``WarpDeterminismError`` without ending or destroying the external
      capture (and without clearing ``_deterministic_buffer_refs`` on the
      ``Graph`` object); the owning framework must end and discard that
      capture and must not replay it.
    Untracked external CUDA graph captures raise ``WarpDeterminismError`` when
    the launch has active deterministic targets (plain kernels without active
    deterministic targets still capture as before), instructing callers to wrap
    with ``wp.capture_begin(external=True)`` and retain the returned
    ``wp.Graph`` handle until the final replay of the external executable
    graph has completed on the device. Conditional body graph capture
    (``wp.capture_while`` / ``wp.capture_if``) is not yet supported or tested
    for ``EXACT_ACCUM``.
- **Fallbacks and scope**:
  - Unsupported targets in the same ``EXACT_ACCUM`` kernel (``float64``,
    ``atomic_min`` / ``atomic_max``) fall back to ``GPU_TO_GPU`` segmented
    reduction so mixed kernels preserve cross-GPU determinism; Pattern 2
    counters use the standard two-pass path.
  - CPU execution remains sequential (direct fallback) without exact
    accumulation. In backward passes with aliased gradient arguments, each alias
    slot finalizes and rounds once in order of first use in the kernel body.

**Pattern B --- Two-Pass Execution** (counter/allocator, return value used):

The kernel runs twice:
1. *Phase 0 (recording/counting)*: The kernel executes with selective side
   effects. Consumed-return counter atomics record each reservation as
   ``(counter_flat_index, deterministic_record_order, value)`` instead of
   performing the actual atomic. Ordinary global output stores are suppressed,
   but local/scratch stores and stores into known counter target arrays are
   preserved so control flow and in-kernel counter resets match normal
   execution.
2. *Counter base snapshot, sort, and segmented prefix scan*: after Phase 0,
   Warp snapshots the reachable spans of the counter arrays, sorts
   reservations by counter element and deterministic record order, and computes
   both the value each consumed-return atomic should receive and the final
   counter totals.
3. *Phase 1 (execution)*: The kernel re-executes. Counter atomics return the
   deterministic offset from the prefix scan. Normal global stores execute, and
   Pattern A scatters are enabled.
4. *Counter total writeback*: after Phase 1, Warp publishes the final totals
   back to the user's counter arrays.

This mirrors the well-established count-scan-write pattern already used by
``warp/_src/geometry/marching_cubes.py`` and the FEM geometry code, but applied
automatically.

### Alternatives Considered

| Alternative | Why rejected |
| --- | --- |
| Fixed-point integer accumulation | Loses precision/range; not general for all float types |
| Per-thread output arrays | ``O(threads * output_size)`` memory; doesn't scale |
| Serialized atomics (mutex) | Prohibitively slow on GPU |
| Kahan compensated summation | Reduces error but does not guarantee determinism |
| Full taint-based side-effect analysis for Phase 0 | Significant codegen complexity. Warp instead uses a simpler address-space and counter-target store guard. |

### Key Implementation Details

**Atomic classification** happens in ``Adjoint._emit_deterministic_atomic()``
during the codegen build phase. The ``_det_atomic_return_discarded`` flag on
the ``Adjoint`` distinguishes Pattern A (return discarded, as in ``arr[i] +=
val`` or a bare ``wp.atomic_add(...)`` statement) from Pattern B (return
consumed in any other context: assignment, ``if`` condition, function
argument, ``return``, nested atomic, ...). The flag is set on the AST node
by ``emit_Expr`` for bare-statement atomics and directly on the ``Adjoint``
by ``emit_AugAssign`` for ``+=``/``-=`` lowering; ``emit_Call`` reads the
node tag and save/restores the ``Adjoint`` flag so nested calls evaluate
their arguments under the parent's context. Only ``atomic_add``,
``atomic_sub``, ``atomic_min``, and ``atomic_max`` are intercepted. Integer
atomics with unused return values are skipped entirely (already
deterministic).

**CPU/CUDA dual compilation** is handled inside deterministic atomic lowering.
On CUDA, generated code uses the deterministic scatter or two-pass path. On
CPU, generated code falls back to the normal Warp atomics so the CPU path
remains unchanged and sequentially deterministic.

**Hidden deterministic ABI** now has two layers:

- **Raw kernel-entry parameters**: CUDA kernels still receive raw launch-time
  pointers and scalars appended after the user arguments. These include shared
  execution state (phase, debug flag, one overflow flag), counter-target
  descriptors used by the Phase 0 store guard, plus the raw storage for each
  deterministic target.
- **Structured helper objects**: immediately inside the generated kernel body,
  Warp constructs small helper objects with readable names:
  - ``det_ctx`` for shared execution state
  - ``det_<array>`` for each scatter target as ``wp::det_scatter_buf<T>``
  - ``det_<array>`` for each counter target as ``wp::det_counter_buf``

This keeps kernel launches compatible with ctypes/raw parameter packing while
making generated function calls much easier to read and propagate.

**Phase 0 store handling** is implemented by lowering array stores in kernels
with a consumed-return counter atomic through ``WP_DET_STORE_IF_ACTIVE``. In
Phase 1 this helper always performs the store. In Phase 0 it performs the
store only when the destination is not CUDA global memory (for example local
scratch storage) or when the destination pointer is reachable through one of
the known counter target array descriptors. Ordinary global output stores are
skipped during Phase 0 so the recording pass does not write user-visible
outputs twice.

**Deterministic ``@wp.func`` support** is implemented by threading the helper
objects through the generated function signature, similar in spirit to how Warp
threads hidden ``adj_*`` parameters for reverse-mode codegen. Only functions
that directly or transitively need deterministic lowering receive the extra
hidden arguments. A function containing no deterministic atomics keeps its
normal signature.

When a deterministic ``@wp.func`` is called, helper arguments are remapped from
the callee's formal parameter names to the caller's actual array arguments. For
example, a callee written as ``foo(arr, ...)`` may receive ``det_output`` or
``det_force`` at a particular call site depending on which array is bound to
``arr``. This avoids relying on anonymous ``_0`` / ``_1`` numbering and is the
mechanism that makes nested deterministic ``@wp.func`` calls work.

**Multiple reduction buffers**: within one function or kernel, each distinct
target array gets at most one normalized deterministic family:
``add`` (shared by ``atomic_add`` and ``atomic_sub``), ``min``, ``max``, or
``counter``. Multiple call sites with the same target array and normalized
family share one helper object and one postpass buffer set. The
``DeterministicMeta`` dataclass on each ``Adjoint`` tracks the scatter and
counter targets required by that function or kernel, and callers include the
transitive requirements of any deterministic callees.

**Tape/backward support** uses the same raw deterministic kernel ABI for
generated reverse kernels. The reverse signature receives the raw deterministic
parameters after the primal and adjoint user arguments, and ``wp.launch(...,
adjoint=True)`` routes CUDA launches through ``_launch_deterministic()`` just
like forward launches. Deterministic targets record whether they are used by
the forward pass, the backward pass, or both. Backward-only targets still appear
in the hidden ABI so the compiled signatures are stable, but forward launches
receive null helper buffers for them and skip the sort/reduce postpass.

Consumed-return counter atomics need extra care under autodiff because the
generated backward kernel replays the forward control flow before executing the
reverse statements. Recomputing counter slots from the user's counter array
during backward is incorrect: the forward pass has already mutated the counter,
and later forward launches may have appended more records. When a deterministic
counter target is reachable from generated backward replay, Warp raises before
launching the adjoint instead of guessing slot numbers. Users who need
gradients through the slot value must store the forward slot mapping explicitly
and provide a ``@wp.func_replay`` implementation that returns the saved slot
without running the counter atomic again. Consumed-return counter atomics inside
custom adjoint/backward code are also rejected because the reverse pass would
require a separate side-effect-suppressed counter phase.

Generated array-read adjoints such as ``values[index]`` normally accumulate
into ``values.grad[index]`` through native floating-point atomics during
``Tape.backward()``. Deterministic mode lowers those reverse accumulations into
adjoint scatter targets and reduces them in the same fixed order as Pattern A.
User-authored custom adjoints that express gradient accumulation in Warp code,
for example ``wp.adjoint[values][index] += adj_ret``, are lowered the same way.
When a manual adjoint launch does not pass an explicit adjoint array, the
deterministic launcher resolves the destination through the primal array's
``grad`` pointer, matching the native adjoint fallback. If an array read has no
adjoint destination because the primal array does not require gradients, the
launcher passes an inert helper and skips the postpass for that target; this
matches the native no-op adjoint path and avoids sorting records that cannot be
written anywhere.

**Scatter sizing**: each scatter target uses a fixed-capacity buffer sized from
a code-generated lower bound (static records-per-thread analysis). The optional
``deterministic_max_records`` setting overrides the per-thread record count when
users know a thread may revisit the same atomic site multiple times, for
example inside a dynamic loop. Warp uses
``max(codegen_lower_bound, deterministic_max_records)`` records per thread for
each target. On overflow, new records are truncated, one shared device-side
overflow flag is set, and optional diagnostics may be emitted when
``wp.config.deterministic_debug`` is enabled. Outside CUDA graph capture, Warp
reads each target's emitted-record counter before the postpass so sort/reduce
work is proportional to actual records rather than static capacity, and checks
the overflow flag after the deterministic launch. During CUDA graph capture
and replay, Warp deliberately skips host-side count readbacks and overflow
checks because reading device flags would synchronize every graph launch and
defeat the asynchronous graph replay path.

**CUDA graph capture support**: deterministic launch orchestration allocates
scatter buffers, counter buffers, and CUB workspaces from Python. During
ordinary CUDA graph capture, Warp retains those arrays on the captured graph
object so replay can safely reuse the device memory after the original launch
call returns. The native sort/reduce and counter-scan entry points receive
explicit workspace pointers and sizes; they do not allocate temporary CUB
scratch storage inside the captured native calls.

**Counter base snapshot and total writeback**: Phase 0 may execute stores into
known counter arrays, such as ``counter[0] = 0`` before an append loop. After
Phase 0, the launcher snapshots the reachable counter spans into
``counter_bases``. The segmented scan reads those bases and writes final totals
into ``counter_totals``; it does not publish them to the user's counter array
yet because Phase 1 may execute the same counter stores again. After Phase 1,
``run_counter_writeback()`` writes ``counter_totals`` back to the actual
counter arrays. This preserves both pre-existing nonzero counter values and
in-kernel counter resets.

**Files added/modified**:

| File | Role |
| --- | --- |
| ``warp/config.py`` | ``DeterministicMode`` enum (including ``EXACT_ACCUM``) and ``deterministic`` global flag |
| ``warp/_src/deterministic.py`` | Dataclasses, deterministic buffer/workspace allocation, per-stream superaccumulator pool, counter base snapshots, sort-reduce and finalize orchestration |
| ``warp/_src/codegen.py`` | Atomic classification, scatter/phase codegen, Phase 0 store guards, hidden forward/backward kernel params |
| ``warp/_src/context.py`` | Module option, ``det_accum_buf_t``/``det_scatter_buf_t``/``det_counter_buf_t`` ctypes layouts, native bindings |
| ``warp/native/deterministic.h`` | ``wp::det_ctx``, ``wp::det_scatter_buf_t<T>``, ``wp::det_accum_buf_t``, ``wp::det_counter_buf_t``, Phase 0 store guard helpers, device-side ``scatter()`` and ``accum_add()`` with ``int64`` limb overflow detection |
| ``warp/native/deterministic.cu`` | CUB workspace size queries, radix sort + ``ReduceByKey`` / segmented reduce kernels, counter prefix scan/writeback kernels, and ``deterministic_accum_finalize_kernel<T>`` |
| ``warp/native/deterministic.cpp`` | CPU stubs (linker satisfaction when CUDA unavailable) |

## Current Limitations

- Deterministic lowering is a module compilation mode. It is supported on
  shared modules via ``wp.set_module_options(...)`` and for targeted kernels via
  unique modules, but mixed deterministic/non-deterministic call graphs inside
  one shared compiled module are not the intended path.
- Within one function or kernel, a given array may participate in only one
  normalized deterministic family. ``atomic_add`` and ``atomic_sub`` share the
  same family; ``min`` and ``max`` are separate. Mixing families such as
  ``atomic_add(out, ...)`` and ``atomic_max(out, ...)`` on the same array in
  deterministic mode is a compile-time error.
- Phase 0 of the counter path suppresses ordinary global output stores while
  preserving local/scratch stores and stores to known counter target arrays.
  Kernels whose counter reservations depend on ordinary global array writes
  earlier in the same kernel remain outside the supported model. This
  suppression is applied conservatively when the kernel's statically reachable
  ``@wp.func`` call graph contains a consumed counter atomic.
- The consumed-return counter path currently supports only ``atomic_add`` on
  ``int32`` counter arrays. Counter indices may be constant, data-dependent, or
  supplied through sliced counter views.
- Consumed-return counter atomics are rejected in generated backward replay.
  The replay phase cannot safely recompute slots from a counter array that the
  forward pass already mutated. Users who need gradients through the slot value
  must store the forward slot mapping explicitly and provide a
  ``@wp.func_replay`` implementation. Consumed-return counter atomics inside
  custom adjoint/backward code are also rejected because the reverse pass would
  require a separate side-effect-suppressed counter phase.
- User-authored custom adjoints are deterministic when their contended gradient
  accumulation is expressed in Warp code with supported atomic patterns, such
  as ``wp.adjoint[arr][i] += value``. Native C++ adjoint helpers or unsupported
  atomics remain outside the automatic rewrite.
- The consumed-return counter path is limited to launches of at most
  ``2**31 - 1`` threads because the per-thread contribution and prefix buffers
  store ``int32`` values.
- Scatter buffers are fixed-capacity and rely on a static lower bound plus the
  optional ``deterministic_max_records`` override. Dynamic loops that exceed
  that bound will truncate records.
- During CUDA graph capture, Pattern A sorts each target's full fixed-capacity
  scatter buffer, including unused sentinel records. The exact emitted record
  count is device-side state, but CUB receives its item count as a host-side
  launch parameter during capture. Avoiding the extra sentinel work during
  replay would require synchronization, graph rebuild, or a custom
  device-driven sort/reduce path. This limitation is specific to graph capture;
  ordinary deterministic launches read the emitted count and sort only the
  valid prefix.
- Deterministic scatter buffer capacity is limited to ``2**31 - 1`` records
  because the native scatter buffer metadata and CUB sort/reduce counts use
  32-bit signed integers.
- ``wp.DeterministicMode.GPU_TO_GPU`` currently falls back to Warp's explicit segmented
  reduction path for scalar scatter reductions. Each segment head accumulates
  its segment serially so the accumulation order is fully controlled by Warp.
  This is correct but much slower than the ``wp.DeterministicMode.RUN_TO_RUN`` CUB ``ReduceByKey``
  fast path in high-contention cases.
- Deterministic scatter overflow detection is disabled for CUDA graph capture
  and replay to keep graph launches asynchronous. Graph workloads should size
  buffers conservatively with ``deterministic_max_records``.
- Deterministic Pattern A scatter kernels and Pattern B counter kernels are
  supported in ordinary CUDA graph capture/replay. Warp retains the temporary
  scatter, counter, scan, and sort/reduce buffers on the captured graph object
  so those allocations remain valid for graph replay.
- Deterministic kernels are not supported inside CUDA conditional body graphs
  such as ``wp.capture_while()`` or ``wp.capture_if()`` when the deterministic
  launch would need to allocate scatter buffers or sort/reduce workspaces while
  capturing the conditional body. Capture a fixed sequence, run that region
  outside conditional graph nodes, or disable deterministic mode there until
  Warp exposes a caller-provided reusable workspace for conditional body
  capture.
- APIC serialization (``apic=True`` capture for ``wp.capture_save()``) is not
  currently supported for deterministic CUDA kernels. APIC records
  user-visible launches and arguments, but deterministic mode adds hidden phase
  launches, temporary scatter/counter buffers, CUB workspace arrays, and native
  sort/reduce calls that APIC does not yet serialize as a self-contained
  workload. Use ordinary CUDA graph capture/replay without APIC serialization,
  or disable deterministic mode for kernels captured with ``apic=True``.
- Deterministic scatter launches are limited to ``2**31 - 1`` records because
  scatter buffers use signed 32-bit record slots.

## Testing Strategy

The suite in ``warp/tests/test_deterministic.py`` covers:

- **Bit-exact reproducibility** (Pattern A): launch the same kernel 10 times
  with the module ``deterministic`` option set to ``wp.DeterministicMode.RUN_TO_RUN``, assert
  ``np.array_equal`` across all runs for
  float32 scatter-add, ``+=`` syntax, float64, and atomic-sub.
- **Composite leaf types**: deterministic ``wp.vec3`` atomic-add and
  component-wise ``atomic_min``/``atomic_max``, plus deterministic ``wp.mat33``
  atomic-add.
- **Correctness** (Pattern A): compare GPU deterministic output against a
  sequential CPU reference within ``rtol=1e-4``.
- **Multiple arrays**: kernel that atomically adds to three different output
  arrays simultaneously.
- **Deterministic ``@wp.func`` propagation**: direct and nested ``@wp.func``
  calls containing deterministic atomics compile and execute correctly, and
  remain graph-capture-safe.
- **Mixed reduce ops on one array**: deterministic mode rejects mixing
  normalized reduction families on the same destination array.
- **Multi-dimensional indexing**: 2D array ``atomic_add`` with row/col indices.
- **Scatter capacity accounting**: kernels with more than two deterministic
  scatters per thread to the same target do not overflow a fixed heuristic
  buffer, and the native postpass receives the emitted record count instead of
  full scatter capacity outside CUDA graph capture.
- **Counter reproducibility** (Pattern B): ``slot = atomic_add(counter, index, 1);
  output[slot] = data[tid]`` produces identical output arrays across 10 runs.
- **Phase 0 store handling**: ordinary global output writes are skipped in the
  counting pass, including pure write helper calls and stores that occur before
  helper calls whose reachable call graph contains a consumed-return counter.
  Local scratch writes and stores into known counter targets are preserved.
- **Counter correctness**: verifies counter value equals N and output is a
  permutation of input, variable per-thread contributions whose final thread
  contributes zero, fixed nonzero counter indices, data-dependent counter
  indices, sliced counter views, pre-existing nonzero counter values, in-kernel
  counter resets, and dynamic loops with multiple reservations per thread.
- **Conditional counter**: stream compaction (only elements above threshold),
  verifying correct count and reproducible output.
- **Mixed pattern**: both counter and accumulation in one kernel.
- **Integer passthrough**: integer ``atomic_add`` with unused return incurs no
  transformation; result matches ``np.bincount``.
- **Per-module override**: ``@wp.kernel(module_options={"deterministic": wp.DeterministicMode.GPU_TO_GPU},
  module="unique")`` works with global config off.
- **Recorded launch support**: ``wp.launch(..., record_cmd=True)`` works for
  deterministic CUDA kernels.
- **Graph capture support**: deterministic scatter and counter launches can be
  captured and replayed with CUDA graphs, including composite ``wp.vec3``
  reductions and consumed-return counter atomics.
- **Tape/backward support**: generated backward kernels launch through the
  deterministic path, including scalar and ``wp.vec3`` gather-style gradient
  scatters and custom ``wp.adjoint[...]`` accumulation. Generated backward
  replay of consumed-return counter atomics is tested as a rejected case, while
  explicit ``@wp.func_replay`` slot mapping is tested as the supported path.
- All tests run on both CPU and CUDA where applicable.  Existing
  ``test_atomic.py`` (158 tests) passes with zero regressions.
