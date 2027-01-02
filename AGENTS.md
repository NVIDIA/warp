# Warp Development Guidelines

- Prefer `uv run` to run Python (`uv run script.py`, `uv run -m module_name`, `uv run python -c "..."`), or activate `.venv` first. Do not use the system Python directly.
  - With extras: `uv run --extra dev -m warp.tests`
  - With additional packages: `uv run --with rich script.py`
- If `warp/bin/` is empty, build first with `build_lib.py` (or `--quick`).
- Never use `python -c "..."` to run temporary scripts that define `@wp.kernel` functions—always write to a `.py` file because Warp's codegen calls `inspect.getsourcelines()`, which fails for code not in a file.
- Always capitalize proper names in docstrings and error messages (NumPy, not numpy; Warp, not warp).
- Use subscript syntax for Warp array types in annotations and overload signatures, such as `wp.array2d[float]`. Do not use factory syntax, such as `wp.array2d(dtype=float)`, unless a test specifically covers factory-style compatibility.
- Comments in source and config files explain behavior and non-obvious reasons. Keep measurements, rejected alternatives, and comparisons with `main` out of them; put those in the MR or PR description.
- Start new files, except changelog fragments, with the two-line SPDX header from `CONTRIBUTING.md`, using the current year, not the long Apache license text.
- Create a feature branch before committing—never commit directly to `main`. Use `username/short-description`.
- Always use imperative mood in commit messages ("Fix X", not "Fixed X"), ~50 char subject, reference issues as `[GH-XXX]`. Body explains *why*, not what.
- Always use `git commit --signoff` (or `-s`) to add a `Signed-off-by` line (DCO).
- CI lives in both GitLab (`.gitlab-ci.yml`) and GitHub (`.github/workflows/`). Lightweight jobs (linting, docs, packaging) may exist in both—keep them in sync. GPU-dependent jobs differ by platform.
- Pin GitHub Actions to commit hashes, not tags, and add a comment with the corresponding tag. Good: `uses: astral-sh/setup-uv@d4b2f3b6ecc6e67c4457f6d3e41ec42d3d0fcb86 # v4`. Bad: `uses: astral-sh/setup-uv@v4`. The internal `nv-gha-runners/setup-proxy-cache` action is exempt and may use `@main`.
- Let uv infer Python version from `.python-version`. Use `uv python install` without arguments.

Run `uvx pre-commit run --files <files>` to format changed files, or `-a` for all files. Rebuild native libraries only after changes to `warp/native/` C++/CUDA code:

- Standard build: `uv run build_lib.py` (~5 min)
- Quick build: `uv run build_lib.py --quick` (~2-4 min)
  - Only use if CUDA driver version ≥ Toolkit version
  - Check: `nvidia-smi` (driver) vs Toolkit (set via WARP_CUDA_PATH, CUDA_HOME, CUDA_PATH, or `which nvcc`)

Build docs (~1 min) with `uv run --extra docs build_docs.py 2>&1 | tee /tmp/build_docs.log` so you can inspect warnings without re-running.

## PR Instructions

- If opening a pull request on GitHub, use the template in `.github/PULL_REQUEST_TEMPLATE.md`.
- If opening a merge request on GitLab, pick the template in `.gitlab/merge_request_templates/` that fits the change (for example, `github-pr.md` for a merge request that brings in a GitHub pull request), falling back to `Default.md`. If a GitHub issue exists for the change, end the MR title with a reference (e.g., `[GH-123]`).
- Never set, change, or clear assignees or reviewers on GitHub pull requests or GitLab merge requests unless explicitly asked; leave values added by users, automation, or project defaults untouched.
- Never resolve a review thread someone else opened; reply with what changed and let the reviewer resolve it.
- Before pushing to an open MR or PR, rebase on the latest `main` and resolve conflicts.
- Follow `changelog/README.md`: add a fragment when a change affects users,
  and do not edit `CHANGELOG.md` directly.
- For complex features, consider adding a design doc in `design/`. See `design/README.md` for guidelines.

## Tests

Always use `unittest`, not pytest.

### Running tests

- Run all tests (~10-20 min): `uv run --extra dev -m warp.tests -s autodetect`
- Run all tests in a specific file: `uv run warp/tests/test_modules_lite.py`
- Prefer running multiple test classes in parallel over running test files one at a time in a loop: `uv run --extra dev -m warp.tests -s autodetect -k TestArray -k TestCodeGen -k TestFunc`

### Writing tests

- Keep `warp/tests/**` for core Warp Python library unit tests. Do not add
  meta-tests there for docs config, CI/release scripts, packaging, or test
  harness machinery; verify those workflows directly instead.
- Always add new test modules to `default_suite` in `warp/tests/unittest_suites.py`.
- Use standard `unittest.TestCase` methods when tests target a fixed device (e.g., CPU-only). Use `add_function_test()` only when tests need to run across multiple devices via `get_test_devices()`.
- Test through public APIs, real launches, or subprocesses. Don't mock or patch Warp internals unless the condition can't be produced on a test machine.
- Keep tests small and in the style of existing files: a module-level kernel, a launch, and an assertion. Cover each changed branch once.
- Don't reference NVIDIA/warp issues (`GH-123` or issue URLs) in test names or comments; describe the behavior in the test's docstring instead. A full URL to an issue in another repository is fine.
- Use `np.testing.assert_allclose()` instead of `np.allclose()` for detailed error messages on failure.

### Kernel compilation time

- Finish a shared module before its first launch: declare generic kernel overloads with `wp.overload()` next to the kernel, and use `module="unique"` for kernels defined inside a test. Anything added later rebuilds the whole module.
- Launch at a `block_dim` the file already uses unless the test depends on another one, and put kernels that need another one in their own module. Each `block_dim` builds the whole module again.

### Parallel runs and synchronization

- Avoid timing-based assertions (e.g., asserting speedup ratios)—they are flaky in parallel CI environments with variable CPU load.
- Never call `wp.clear_kernel_cache()` or `wp.clear_lto_cache()` in test files—not in `__main__` blocks, test methods, or module scope. Cache clearing is not multi-process-safe; concurrent clears cause LLVM crashes. The test suite runner and `build_lib.py` already handle this.
- Explicit synchronization is rarely needed for correct behavior—most operations (e.g., `.numpy()`) implicitly synchronize.
- A test registered with `add_function_test()` needs no trailing sync because the harness synchronizes all devices before checking output; with `check_output=False`, end the test with `wp.synchronize_device(device)` unless it already syncs.
- Prefer `wp.synchronize_device(device)` over `wp.synchronize()` (the latter syncs all devices).

## ASV Benchmarking

- Leave `rounds` unset so benchmarks inherit the default of 2. Set it only to raise it above 2, with measured justification; never set it below 2.
- When adding a benchmark, always measure the wall time it adds and keep it proportionate to the existing benchmarks in the suite.
- `asv_runner` 0.3.0 (pinned in `asv.conf.json`) runs `setup()` and `teardown()` between the `number` calls and times each call separately, so a larger `number` doesn't amortize setup or timer overhead.
- Set `number` and `repeat` explicitly from measurements, not copied from neighboring benchmarks. Balance them so the 99% confidence interval stays under 5% of the median, half of CI's `ASV_FACTOR` of 1.10.

## Docstrings

Follow Google-style docstrings. Give each new public API a short doctest example that shows typical use, and run it with `build_docs.py --doctest`. Doctests run with minimal dependencies, so for APIs that need JAX, PyTorch, or other optional packages, use a `.. code-block:: python` example instead.

- In doctests, use `>>>` for short calls where the returned value is the point. Use `.. testcode::` with `.. testoutput::` for longer examples or ones that define a kernel.
- Wrap code examples in docstrings, `builtins.py`, `.rst`, and Markdown at 80 columns, measured from the example's left edge, so they don't scroll in the HTML docs. Ruff only wraps some docstring examples, so check the rest yourself. Leave verbatim output unwrapped.
- Document `__init__` parameters in the class docstring, not the `__init__` method
- Don't repeat default values from signatures—Sphinx autodoc shows them automatically
- Use double backticks for code elements and parameter cross-references (RST syntax): ``` ``data`` ```, ``` ``.nvdb`` ```—not italics (`*data*`)
- Use attribute docstrings (`"""..."""` after members) for enum/class constant docs, not `#:` comments—Sphinx supports both but only attribute docstrings work in VSCode/Pylance
- Use Sphinx roles for cross-references: `:class:`warp.array``, `:func:`warp.launch``, `:mod:`warp.render``, `:attr:`FILTER_LINEAR``
- In `builtins.py`, use `Args:` and `Returns:` (Google style), not `:param:` and `:returns:` (RST style)
- Public docstrings state the contract: what callers pass, get, and must do, including dtype, gradient, and size limits. Leave implementation details and design rationale to `design/`.

## Public API

- Name a new public function or type so it autocompletes with its closest sibling: keep the sibling's prefix and append the qualifier, as in `intersect_tri_tri` and `intersect_tri_tri_self`, not `self_intersect_tri_tri`.
- Name and document a public API by the capability it provides rather than the backend that provides it today, as in `use_graph`, not `use_cuda_graph`.
- Prefer `Literal` strings for new mode and algorithm parameters, and `enum.IntEnum` for values passed to kernels or native code.
- Use the `DeviceLike` type annotation (from `warp._src.context`) for `device` parameters. In modules where importing it at runtime would create a circular import, import it under `TYPE_CHECKING`.

## Codebase Internals

- The native library (`build_lib.py`) statically embeds: NVRTC (CUDA runtime compiler, Linux/Windows only), LLVM/Clang (CPU kernel compiler), and libmathdx (cuBLASDx/cuFFTDx for tile operations, Linux/Windows only).
- JIT compilation artifacts (`.cpp`/`.cu` from `codegen.py`, `.cubin`/`.ptx`/`.o`) live in a kernel cache directory (see `warp/_src/build.py:init_kernel_cache`).
- Refer to `warp/examples/` for reference patterns for kernels, launches, and array usage.
- Always import from `warp` in public-facing code, not `warp._src`. In internal code, import directly from `warp/_src/` modules. Public API is re-exported through `warp/__init__.py`.
- `warp._src.utils` imports `warp._src.context` at module level—importing from `utils` in early-loaded modules (e.g., `texture.py`) causes circular imports. Use lazy imports (`from warp._src.utils import ... # noqa: PLC0415` inside functions) when needed.
- Native bindings use ctypes; function signatures are registered in `Runtime.__init__` in `warp/_src/context.py`.
- When changing a builtin's derivative in `warp/native/`, update its overload in `warp/_src/jet.py` to match, and vice versa.
- When changing a validation check, find every code path that performs the same check, such as a builtin and its type constructor, and route them through one implementation or update them together.
- Avoid adding `__trap()` to native or generated CUDA code, and avoid tests or benchmarks that trigger one where possible. A trap leaves the CUDA context in a sticky error state, and even a trap in an isolated subprocess can break CUDA work in other processes on the same GPU.
