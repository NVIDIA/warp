# Contributing to Warp

Community participation in Warp is welcome. The best way to start is with an
issue that describes a bug you hit or a feature you need, and how it affects your
work.

Pull requests come after that, once a maintainer has agreed to one in the issue.
Review time is limited, and agreeing first helps your effort go into something we
can merge. Small documentation fixes and publication entries don't need an issue.

Some ways to contribute to the development of Warp include:

* Reporting bugs and requesting new features on [GitHub](https://github.com/NVIDIA/warp/issues).
* Asking questions, sharing your work, or participating in discussion threads on
  [GitHub](https://github.com/NVIDIA/warp/discussions).
* Adding new examples to the Warp repository.
* Documentation improvements.
* Proposing changes based on problems or needs encountered while using Warp.
* Adding your work to the [publications list](https://github.com/NVIDIA/warp/blob/main/PUBLICATIONS.md).

## Contents

* [Planning a Contribution](#planning-a-contribution)
* [Code Contributions](#code-contributions)
* [Quality Expectations](#quality-expectations)
* [Coding Guidelines](#coding-guidelines)
* [Linting and Formatting](#linting-and-formatting)
* [Building Docs](#building-docs)
* [Pull Requests](#pull-requests)
* [Testing Warp](#testing-warp)
* [Benchmarks](#benchmarks)

## Planning a Contribution

Search [GitHub Issues](https://github.com/NVIDIA/warp/issues) and
[Discussions](https://github.com/NVIDIA/warp/discussions) for earlier reports and
relevant context, then open an issue to report a bug, request a feature, or
propose another substantial change. Use Discussions for questions and early
exploration.

In the issue, explain the problem or need and why it matters. If it affects an
application, library, research project, or production system that uses Warp,
describe the impact and link to the repository if it's public. Include a
reproduction when possible. Issues with a clear impact or use case are more
likely to get our attention than edge cases found only by inspecting the code.

Issues track bugs, feature requests, and work our team has planned. An open
issue doesn't mean we're looking for someone to work on it. Before you work on
one, including one you filed yourself, indicate in the issue that you're
interested in working on a pull request for it, and please wait for a maintainer
to agree before you start. If someone else filed the issue, explain how the
problem affects your use of Warp.

If you already have a fix, link your branch in the issue. We can't reply to every
offer, so if you don't hear back, we aren't ready to take a pull request for that
issue. We may close pull requests that no maintainer agreed to.

Changes to code that runs on the GPU need to be tested on an NVIDIA GPU; a cloud
GPU is fine. If you don't have access to one, say so in the issue before you start.

We can't review every pull request, so the ones we've agreed to in an issue come
first. We add the `status: triaged` label to pull requests we plan to review.

## Code Contributions

Code contributions from the community are welcome.
Rather than requiring a formal Contributor License Agreement (CLA), we use the
[Developer Certificate of Origin](https://developercertificate.org/) to
ensure contributors have the right to submit their contributions to this project.
Please ensure that all commits have a
[sign-off](https://git-scm.com/docs/git-commit#Documentation/git-commit.txt--s)
added with an email address that matches the commit author
to agree to the DCO terms for each particular contribution.

### Developer Certificate of Origin

```text
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

### Contribution Workflow

1. Create a fork of the [Warp GitHub repository](https://github.com/NVIDIA/warp/fork).
2. Clone your fork on your local machine, e.g. `git clone git@github.com:username/warp.git`.
3. Create a `username/short-description` branch for your contribution.
4. Make your desired changes.

   * Please familiarize yourself with the [Coding Guidelines](#coding-guidelines).
   * Ensure that code changes pass [linting and formatting checks](#linting-and-formatting).
   * Test cases should be written to verify correctness ([Testing Warp](#testing-warp)).
   * Documentation should be added for new features ([Building Docs](#building-docs)).
   * Add a [changelog fragment](https://github.com/NVIDIA/warp/blob/main/changelog/README.md)
     when the change affects users.

5. Prepare your commits.

   * Use imperative mood in commit messages (e.g. "Fix array bounds check", not "Fixed array bounds check").
   * Keep the subject line under ~50 characters. Use the body to explain *why* the change
     was made, not *what* changed (the diff shows that).
   * Reference related GitHub issues in the commit message, e.g. `[GH-1234]`.
   * Sign off every commit with `git commit --signoff` (or `-s`) to certify the
     Developer Certificate of Origin.
   * **Squash your branch into one commit** before the pull request can be merged,
     unless a maintainer agreed to keep the change as multiple commits.
     Pull requests naturally accumulate merge commits, review fixups, and
     work-in-progress saves. These clutter `git log` and make
     `git bisect` and `git cherry-pick` less effective on `main`.

     ```bash
     # Update your branch with main, then squash it into one commit.
     # If the merge has conflicts, resolve and commit them before the reset.
     git fetch https://github.com/NVIDIA/warp.git main
     git merge FETCH_HEAD
     git reset --soft FETCH_HEAD
     git commit -s
     ```

     If a maintainer agreed to multiple commits, each one should be a coherent
     unit of change, pass tests on its own, and have a clear commit message.

6. Push your branch to your GitHub fork, e.g. `git push origin username/short-description`.
   If you squashed commits that were already pushed, add `--force-with-lease`.
7. Submit a pull request on GitHub to the `main` branch ([Pull Requests](#pull-requests)).
   Work with reviewers to ensure the pull request is in a state suitable for merging.

## Quality Expectations

Besides correctness, we look at performance, consistency, portability, and
maintainability, so a change that passes every test can still be declined. Please
make sure your contribution meets these expectations:

* **Include tests.** Bug fixes should include tests that reproduce the failure without
  the fix and pass with it. New features need tests that cover the core functionality
  and important edge cases. Pull requests that modify core library code without
  adequate test coverage will not be merged. That said, every test adds to the suite
  runtime, so focus on meaningful tests that verify real behavior rather than
  exhaustively testing trivial variations. See [Testing Warp](#testing-warp) for guidance.
* **Test and measure on an NVIDIA GPU.** If a change could affect code that runs on
  the GPU, test it on a supported NVIDIA GPU, even if the problem was discovered on
  CPU, and include before-and-after performance measurements. Fixes for behavior
  shared by CPU and CUDA must address both. Please do this testing before you ask for
  review; our CI is a second check. If you have not performed this testing, state that
  clearly in the pull request description.
* **Keep changes focused.** A pull request should address a single bug fix, feature, or
  improvement. Do not bundle unrelated changes; split them into separate PRs.

## Coding Guidelines

### General Guidelines

* Include the NVIDIA SPDX copyright header on all newly created files, updating the year to the current year at the
  time of initial file creation. Use the two-line form:

  ```text
  # SPDX-FileCopyrightText: Copyright (c) <YEAR> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  # SPDX-License-Identifier: Apache-2.0
  ```

  (Use `//` instead of `#` for C/C++/CUDA files.)
* Aim for consistency in variable and function names.

  * Use the existing terminology when possible when naming new functions (e.g. use `points` instead of `vertex_buffer`).
  * Don't introduce new abbreviations if one already exists in the code base.
  * Also be mindful of consistency and clarity when naming local function variables.

* Avoid generic function names like `get_data()`.
* Prioritize matching the existing style and conventions of the file being modified to maintain consistency.
* Avoid introducing new dependencies. New required dependencies are not accepted. Optional
  dependencies may be considered on a case-by-case basis (e.g. for examples or interop),
  but even optional dependencies require an internal license review of the package and all
  of its transitive dependencies to ensure compatibility with Warp's license. Discuss in
  the issue or PR before adding one.

### Python Guidelines

* Follow [PEP 8](https://peps.python.org/pep-0008/) as the baseline for coding style.
* Use [snake case](https://en.wikipedia.org/wiki/Snake_case) for all function names.
* Use [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings).
* Use both `inputs` and `outputs` parameters in `wp.launch()` in functions that are expected to be used in
  differentiable programming applications to aid in visualization and debugging tools.

### C++ Guidelines

* Follow the clang-format style configuration in `.clang-format` (WebKit-based style with 120-character line limit).

  * WebKit brace style: Function braces on new line, control statement braces on same line
  * Left-aligned pointers and references: `Type* var` not `Type *var`
  * No indentation inside namespaces
  * Automatic include sorting with `warp.h` always first

* **Symbol Naming**: All exported C/C++ symbols (functions, global variables) must be prefixed with `wp_`
  to prevent namespace pollution. This is enforced by a GitLab CI job that inspects the compiled libraries.

  * Good: `wp_init()`, `wp_cuda_launch_kernel()`, `wp_graph_coloring()`
  * Bad: `init()`, `cuda_launch_kernel()`, `graph_coloring()`
  * Note: Symbols inside the `wp` namespace in header files don't need this prefix, but C symbols and `extern "C"`
    functions exported from implementation files must use the `wp_` prefix

## Linting and Formatting

[Ruff](https://docs.astral.sh/ruff/) is used as the linter and code formatter for Python code in the Warp repository.
The contents of pull requests will automatically be checked to ensure adherence to our formatting and linting standards.

We recommend running the linters and formatters locally on your branch before opening a pull request.
From the project root, run:

```bash
uvx pre-commit run --all-files
```

This command will attempt to fix any lint violations and then format the code.
Some lint violations cannot be [fixed automatically](https://docs.astral.sh/ruff/linter/#fix-safety)
and will require manual resolution.

To run linting and formatting checks automatically at `git commit` time, install the
pre-commit hooks:

```bash
uvx pre-commit install
```

### C++ Code Formatting

C++ code in the Warp repository must adhere to the clang-format style defined in `.clang-format`.
The CI/CD pipeline will automatically check C++ formatting compliance for all pull requests.

**Using clang-format**

The same pre-commit setup handles both Python (Ruff) and C++ (clang-format) code:

```bash
# Run only clang-format on C++ files
uvx pre-commit run clang-format --all-files
```

**Optional: Installing clang-format locally**

Pre-commit automatically downloads and uses the correct clang-format version, so manual
installation is not required. However, if you want to install clang-format locally for IDE
integration (e.g., VS Code format-on-save), install the version specified in `.pre-commit-config.yaml`:

```bash
# Ubuntu/Debian - Install from apt.llvm.org
# See https://apt.llvm.org/ for repository setup instructions
# Check .pre-commit-config.yaml for the current version
sudo apt-get install clang-format-23
```

For other platforms, consult the LLVM documentation for installation instructions.

**Running clang-format directly:**

If you have clang-format installed locally, you can run it directly from the command line:

```bash
# Format all C++ files in warp/ (from repository root)
# Note: nanovdb files are automatically skipped due to DisableFormat in nanovdb/.clang-format
clang-format -i warp/**/*.{h,cpp,cu}

# Format a specific file
clang-format -i warp/native/mesh.h
```

**Disabling clang-format for specific code blocks:**

In rare cases where automatic formatting would break critical formatting (e.g., dependency-sensitive include order,
carefully aligned matrices), you can disable clang-format for a specific section:

```cpp
// clang-format off
#include "vec.h"
#include "mat.h"
#include "quat.h"
// clang-format on
```

Use this sparingly. Add a comment explaining why if the reason isn't obvious. See `warp/native/builtin.h` for examples.

**Note:** The NanoVDB (`warp/native/nanovdb/`) and cuBQL (`warp/native/cuBQL/`) directories are third-party code and
are automatically excluded via their own `.clang-format` configurations.

## Building Docs

The Warp library should first be built locally by running `build_lib.py` before building the Sphinx documentation.
The documentation can then be built by running the following from the project root:

```bash
uv run --extra docs build_docs.py
```

The default behavior skips running the
[doctest tests](https://www.sphinx-doc.org/en/master/usage/extensions/doctest.html),
which take approximately 2 minutes to run.
If your changes modify core library functionality, it can be a good idea to run `build_docs.py`
with the `--doctest` flag to ensure that the documentation code snippets are still up to date.
The `--no-html` flag can also be used to skip building the HTML documentation, e.g.

```bash
# Run only the doctest tests
uv run --extra docs build_docs.py --no-html --doctest

# Build the HTML documentation AND run the doctest tests
uv run --extra docs build_docs.py --doctest
```

By default, warnings are not treated as errors, so a local build still succeeds (and produces
output) even when, for example, external [intersphinx](https://www.sphinx-doc.org/en/master/usage/extensions/intersphinx.html)
inventories cannot be reached without network access. CI builds run with the `--warnings-as-errors`
flag to enforce strictness, so pass it locally to reproduce the CI build and catch warnings before
opening a pull request:

```bash
uv run --extra docs build_docs.py --warnings-as-errors
```

If you are building offline and want to skip the external cross-reference resolution entirely
(avoiding the fetch attempts and their warnings), set `WARP_DOCS_OFFLINE=1`.

Running `build_docs.py` also regenerates both the stub file (`warp/__init__.pyi`) and the reStructuredText files for the
reference pages. After building the documentation, it is recommended to run a `git status` to
check if your changes have modified these files. If so, please commit the modified files to your branch.

## Pull Requests

Fill out the [pull request template](https://github.com/NVIDIA/warp/blob/main/.github/PULL_REQUEST_TEMPLATE.md)
when you open a pull request.

### Design Documents

For complex features (new user-facing APIs, architectural changes, or features with
non-obvious design trade-offs), consider adding a design document in the `design/`
directory at the repository root. See `design/README.md` for guidelines and the
template.

Reviewers may request a design document during the review process for changes that
would benefit from one.

### What to Expect from a Review

We may start reviewing a pull request and still decide not to merge it. Review
sometimes shows that a change needs more work than we have time to support, or
that its tradeoffs need broader testing across applications and GPU
architectures. We may also choose to implement a different approach ourselves.

If we decide to stop, we'll say so on the pull request. If we build on your
work, we'll credit you in the commit message.

## Testing Warp

### Running the Test Suite

Warp's test suite uses the [unittest](https://docs.python.org/3/library/unittest.html) unit testing framework,
along with [unittest-parallel](https://github.com/craigahobbs/unittest-parallel) to run tests in parallel.

The majority of the Warp tests are located in the [warp/tests](https://github.com/NVIDIA/warp/tree/main/warp/tests)
directory. As part of the test suite, most examples in the `warp/examples` subdirectories are tested via
[test_examples.py](https://github.com/NVIDIA/warp/blob/main/warp/tests/test_examples.py).

After building the Warp library (`uv run build_lib.py` from the project root), run the test suite using
`uv run --extra dev -m warp.tests`. The tests should take approximately 10–20 minutes to run. By default, only the test modules
defined in `default_suite()` (in `warp/tests/unittest_suites.py`) are run. To run the test suite
using [test discovery](https://docs.python.org/3/library/unittest.html#test-discovery), use
`uv run --extra dev -m warp.tests -s autodetect`, which will discover tests in modules matching the path
`warp/tests/test*.py`.

> The runner uses up to eight test processes, capped further by the detected CPU count and the 
> number of selected test classes. On systems with sufficient CPU and GPU resources, the limit can be raised
> with ``--maxjobs N``. Performance gains depend on the workload and hardware and generally diminish at higher
> process counts. Additional workers running CUDA tests can also increase peak GPU memory usage.

> The native libraries in ``warp/bin`` are not rebuilt automatically. After merging or rebasing
> on ``main``, or otherwise pulling changes to ``warp/native/``, rebuild with
> ``uv run build_lib.py`` (or ``uv run build_lib.py --quick`` when the installed CUDA driver is at
> least as new as the CUDA Toolkit). Running against stale binaries can crash or corrupt
> JIT-compiled kernels in confusing ways, such as when a merge changed a native struct layout.

#### Running a Subset of Tests

Instead of running the full test suite, there are two main ways to select a subset of tests to run.
These options must be used with the `-s autodetect` option.

Use `-p PATTERN` to define a pattern to match test files.
For example, to run only tests that have `mesh` in the file name, use:

```bash
uv run --extra dev -m warp.tests -s autodetect -p '*mesh*.py'
```

Use `-k TESTNAMEPATTERNS` to define [wildcard test name patterns](https://docs.python.org/3/library/unittest.html#unittest.TestLoader.testNamePatterns).
This option can be used multiple times.
For example, to run only tests that have either `mgpu` or `cuda` in their name, use:

```bash
uv run --extra dev -m warp.tests -s autodetect -k 'mgpu' -k 'cuda'
```

### Adding New Tests

For tests that should be run on multiple devices, e.g. `"cpu"`, `"cuda:0"`, and `"cuda:1"`, we recommend
first defining a test function at the module scope and then using `add_function_test()` to add multiple
test methods (a separate method for each device) to a test class.

Always add new test modules to `default_suite()` in `warp/tests/unittest_suites.py`
so they are included in the default test run.

> **Important:** Never call `wp.clear_kernel_cache()` or `wp.clear_lto_cache()` in test files —
> not in `__main__` blocks, test methods, or at module scope. Cache clearing is not
> multi-process-safe; concurrent clears cause LLVM crashes. The test suite runner and
> `build_lib.py` already handle cache management.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import warp as wp
from warp.tests.unittest_utils import *


def test_amazing_code_test_one(test, device):
    pass


devices = get_test_devices()


class TestAmazingCode(unittest.TestCase):
    pass


add_function_test(TestAmazingCode, "test_amazing_code_test_one", test_amazing_code_test_one, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
```

If we directly run this module, we get the following output:

```bash
uv run test_amazing_code.py
Warp 1.11.1 initialized:
CUDA Toolkit 12.9, Driver 13.1
Devices:
    "cpu"      : "x86_64"
    "cuda:0"   : "NVIDIA RTX 6000 Ada Generation" (48 GiB, sm_89, mempool enabled)
    "cuda:1"   : "NVIDIA RTX 6000 Ada Generation" (48 GiB, sm_89, mempool enabled)
CUDA peer access:
    Supported fully (all-directional)
Kernel cache:
    /home/nvidia/.cache/warp/1.11.1
test_amazing_code_test_one_cpu (__main__.TestAmazingCode) ... ok
test_amazing_code_test_one_cuda_0 (__main__.TestAmazingCode) ... ok
test_amazing_code_test_one_cuda_1 (__main__.TestAmazingCode) ... ok

----------------------------------------------------------------------
Ran 3 tests in 0.001s

OK
```

Note that the output indicated that three tests were run, despite us only writing a single test function called
`test_amazing_code_test_one()`.
A closer inspection reveals that the test function was run on three separate devices: `"cpu"`, `"cuda:0"`, and
`cuda:1`. This is a result of calling `add_function_test()` in our test script with the `devices=devices` argument.
`add_function_test()` is defined in `warp/tests/unittest_utils.py`.

A caveat of using `add_function_test()` is that this by itself is not sufficient to ensure that the registered test
function (e.g. `test_amazing_code_test_one()`) is run on different devices. It is up to the body of the test to make use
of the `device` argument in ensuring that data is allocated on and kernels are run on the intended `device` for the
test, e.g.

```python
def test_amazing_code_test_one(test, device):
    with wp.ScopedDevice(device):
        score = wp.zeros(1, dtype=float, requires_grad=True)
```

or

```python
def test_amazing_code_test_one(test, device):
    score = wp.zeros(1, dtype=float, requires_grad=True, device=device)
```

### Checking for Expected Behaviors

Due to the use of the test-registration function `add_function_test()`, the `test` parameter actually refers to the
instance of the test class, which always subclasses `unittest.TestCase`.

The `unittest` library also provides methods to check that assertions are raised, as it is also important to test code
paths that trigger errors. The [`assertRaises()`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertRaises)
and [`assertRaisesRegex()`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertRaisesRegex)
methods can be used to test that a block of code correctly raises an exception.

Sometimes we need to compare the contents of a Warp array with an expected result.
Some functions that are helpful include:

* `assert_np_equal()`: Accepts two NumPy arrays as input parameters along with an optional absolute tolerance `tol`
  defaulted to 0. If the tolerance is 0, the arrays are compared using `np.testing.assert_array_equal()`. Otherwise,
  both NumPy arrays are flattened and compared with `np.testing.assert_allclose()`.
* `assert_array_equal()`: Accepts two Warp arrays as input parameters, converts each array to a NumPy array on the
  CPU, and then compares the arrays using `np.testing.assert_equal()`.
* `wp.expect_eq()`: Unlike the previous two functions, the array(s) are to be compared by running a Warp kernel
  so the data can remain in the GPU. This is important if the array is particularly large that an element-wise
  comparison on the CPU would be prohibitively slow.

### Skipping Tests

Warp needs to be tested on multiple operating systems including macOS, on which NVIDIA GPUs are not supported.
When it is not possible for a particular test to be executed on *any* devices, there are some mechanisms to mark the
test as *skipped*.

`unittest` provides some [methods](https://docs.python.org/3/library/unittest.html#skipping-tests-and-expected-failures)
to skip a test.

If the test function is added to a test class using `add_function_test()`, we can pass an empty list as the argument
to the `device` parameter.

The final common technique is to avoid calling `add_function_test` on a test function in order to skip it.
Examples are [test_torch.py](https://github.com/NVIDIA/warp/blob/main/warp/tests/interop/test_torch.py),
[test_jax.py](https://github.com/NVIDIA/warp/blob/main/warp/tests/interop/test_jax.py), and
[test_dlpack.py](https://github.com/NVIDIA/warp/blob/main/warp/tests/interop/test_dlpack.py).
This technique is discouraged because the test is not marked as skipped in the `unittest` framework.
Instead, the test is treated as if it does not exist.
This can create a situation in which we are unaware that a test is being skipped because it does not show up under the
skipped tests count (it doesn't show up under the passed tests count, either).

Besides the situation in which a test requires CUDA, some examples for skipping tests are:

* `usd-core` is not installed in the current environment.
* The installed JAX version is too old.
* The system does not have at least two CUDA devices available (e.g. required for a multi-GPU test).

### Tests Without a Device

Recall that we previously discussed the use of `add_function_test()` to register a test function so that it can be
run on different devices (e.g. `"cpu"` and `"cuda:0"`).
Sometimes, a test function doesn't make use of a specific device and we only want to run it a single time.

If we still want to use `add_function_test()` to register the test, we can pass `devices=None` to indicate that the
function does not make use of devices. In this case, the function will be registered only a single time to the test
class passed to `add_function_test()`.

An alternative is to avoid the use of `add_function_test()` altogether and define the test function inside the
test class *directly*.
Taking our previous example with `TestAmazingCode`, instead of the class body simply being
`pass`, we can add a device-agnostic function:

```python
class TestAmazingCode(unittest.TestCase):
    def test_amazing_code_no_device(self):
        self.assertEqual(True, True)
```

This technique can be more readable to some developers because it avoids the obfuscation of
`add_function_test(..., device=None)`.
After all, `add_function_test()` is used to facilitate the execution of a single test function on different devices
instead of having to define a separate function for each device.

## Benchmarks

Warp uses [airspeed velocity (ASV)](https://asv.readthedocs.io/en/latest/) for performance benchmarking.
Benchmark scripts live in the `asv/benchmarks/` directory, and the ASV configuration is in
`asv.conf.json`.

### Running Benchmarks

To run all benchmarks against the current commit:

```bash
uvx --python 3.12 asv run -e --launch-method spawn HEAD^!
```

To run a specific benchmark against the current commit:

```bash
uvx --python 3.12 asv run -e --launch-method spawn -b BenchmarkClassName HEAD^!
```

To run benchmarks across a range of commits (from `older_commit` to
`newer_commit`, inclusive):

```bash
uvx --python 3.12 asv run -e --launch-method spawn -b BenchmarkClassName older_commit..newer_commit
```

On Linux, ASV defaults to `forkserver`, which isolates each benchmark run with
`os.fork()` and terminates the child via `os._exit()`. Because `os._exit()`
bypasses Python's normal interpreter shutdown, `TemporaryDirectory` finalizers
never run, and NVRTC precompiled-header directories (`/tmp/wp_pch_*`,
`/tmp/__nvrtc_auto_pch_*`) accumulate in `/tmp`. These are cleaned up on
reboot, so this is mainly a concern on long-running systems. Pass
`--launch-method spawn` to avoid the issue.
