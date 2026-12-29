<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Changelog fragments

Warp uses [Towncrier](https://towncrier.readthedocs.io/) to collect release
notes. Pull requests and merge requests add small files here instead of editing
`CHANGELOG.md` directly.

Add a fragment when a change affects Warp users. Internal maintenance does not
need one, and neither does a fix to a feature that has not shipped in a release.
Reviewers decide whether a fragment is needed and whether it explains the user
impact clearly.

Examples of internal maintenance include CI runner upkeep, test-only changes,
formatting or lint cleanup, repository automation, and refactoring that does not
change user-visible behavior, performance, compatibility, or diagnostics. If
users can observe a change in the API, runtime, packaging, documentation, or a
supported workflow, add a fragment.

## Choose an identifier

Use the GitHub issue number when the work has an issue:

```text
1708.fixed.md
1708.documentation.md
```

The number identifies a GitHub issue, not a GitHub pull request or GitLab merge
request. Towncrier adds the GitHub issue link when it renders the fragment, so do
not put that link in the fragment text. Other useful links, such as migration
guides, are allowed.

When there is no GitHub issue because the change does not require one under the
contribution guidelines, use a readable orphan identifier:

```text
+clarify-array-docstring.documentation.md
```

The leading `+` tells Towncrier that the entry has no issue link. Do not use `+`
for bugs or other substantial changes; those require a GitHub issue before
opening a pull request. Prefer a short description over an opaque hash. A
normalized branch description is often a good starting point, but it is not
required. If you use one, drop the username prefix and replace runs of
non-alphanumeric characters with `-`.

## Choose a category

Use one of these suffixes. They render in this order:

1. `added`
2. `removed`
3. `deprecated`
4. `changed`
5. `fixed`
6. `documentation`

Each fragment becomes one bullet. When writing a fragment:

- Do not start its content with `-`.
- Do not add an SPDX header. Towncrier would render it as part of the entry.
- Write the first sentence in the imperative mood, describing what changes for
  users.
- Write later sentences declaratively, so only actual instructions to users,
  such as migration guidance, read as commands.
- Describe the net change relative to `main`, not the history of review
  changes, and leave out implementation details.
- Keep fragments about as long as the entries for recent releases in
  `CHANGELOG.md`.
- Include migration guidance in `changed`, `deprecated`, and `removed` entries
  when users need to update their code.

Use a numeric counter for several entries with the same identifier and category:

```text
1708.fixed.md
1708.fixed.1.md
```

If a change resolves several GitHub issues, create one fragment for each issue
with identical text. Towncrier combines them into one bullet with multiple issue
links.

## Preview pending entries

Render the pending fragments without modifying the changelog:

```console
uvx --from towncrier==26.9.0 towncrier build --draft \
  --version X.Y.Z --date YYYY-MM-DD
```
