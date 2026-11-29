<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Contributing

These rules bind every contribution to northplan, whoever or whatever
writes it: the maintainer, Jan Owoc; an outside contributor; or a coding
agent working for either. `CLAUDE.md` imports this file, so Claude Code,
started at the repository root, loads it together with `CLAUDE.md`.

Where a rule says to ask the maintainer, a person asks in the issue or
pull request, and a coding agent stops and asks whoever is directing it, who
takes the question to the maintainer unless they are the maintainer.

## Working on an issue
- Each piece of work is a GitHub issue or an open pull request. Do not start
  work that is neither.
- Read an issue's comments, not just its description:
  `gh issue view <n> --comments`. Plain `gh issue view` prints the body and a
  `comments: <count>` header line, never the comment bodies. Amendments and
  decisions from review land in comments, so an issue read without them is the
  issue as it stood before the review that changed it.
- A new issue says where it came from in its own body. Nothing in the
  repository registers it. `docs/archive/roadmap-v0.1.0.md` is the ordered
  plan that built the first version and is not updated.
- A hole that predates the issue, found in review or while probing, is
  handled by where it lies:
  - Inside the area the issue is changing (a missing test, an unchecked edge
    case in the module or behaviour under work): fold it into the issue by
    default.
  - Outside that area, whether or not the same problem also occurs inside it:
    a new issue by default, folded in only when the maintainer says so.
    Instances inside the area are still fixed under the rule above; one new
    issue covers every instance outside it.
  - Before reporting such a hole, search the whole tree for the same pattern
    (the same call, the same unbounded format, the same missing check), not
    just the module where it was found. Every hit goes into the pull request,
    or the commit message of a change made without one, with its file:line,
    sorted into inside and outside the area. The new issue names every
    instance outside, and its body gives the search that found them, so that
    whoever works on it can run it again.

  Either way, say in the pull request, or in the commit message of a change
  made without one, what you found and what you did with it.
- Name the issue in the commit message: a `Refs #12` line of its own, after
  the body and before any trailer lines. `Refs`, never `Closes`, `Fixes`,
  or `Resolves` — those close the issue when the commit reaches the default
  branch, and closing an issue is the maintainer's alone. A commit that
  serves two issues names both.

## Rules for the code

### Tax and benefit constants — the most important rule in this repo
- NEVER invent, recall, infer, or estimate a tax parameter. Not a bracket
  edge, rate, threshold, credit amount, RRIF factor, or adjustment
  percentage. Every one comes from a file under `params/` that the maintainer
  populated by hand.
- If a needed parameter is missing from `params/`, STOP and ask the
  maintainer. Do not guess, do not use a placeholder, do not "use a
  reasonable value for now". Report the exact key name and file you expected
  it under.
- Never inline a numeric tax constant in a `.py` file. If you need one,
  it goes in YAML and gets loaded.
- Files under `params/` are edited only by the maintainer, by hand, and never
  by a coding agent. That includes renaming a key, deleting a key, and adding
  a routing entry to an `indexation` block.
- A mortality table is a parameter. So is a filing month, a benefit-year start
  month, and an indexation schedule.

### Tests
- NEVER edit an expected value in a test to make it pass. If the
  implementation and the expectation disagree, report the discrepancy and
  stop. Expected values are ground truth supplied by the maintainer.
- Never delete or skip a failing test.
- Golden tests in `tests/golden/` are sacred. Their cases live in YAML files
  the maintainer writes; an agent may add the harness and may never add a case.
  Characterization snapshots in `tests/characterization/` may be regenerated
  only when the maintainer explicitly says so.
- A test may use a made-up bracket table or life table to exercise arithmetic,
  as long as it is obviously synthetic and never presented as a real value.

### Scope of the first version (decided 2026-09-04)
- Alberta residents only. No GIS or Allowances. No Quebec. No residence
  history for OAS or CPP.
- Every simplification is recorded in `docs/limitations.md` in the form
  "in reality X; we model Y", with the direction of the error. A change that
  cuts a corner adds its entry there in the same commit. A change that removes
  a simplification deletes the entry. Cite entries from code as `L12`.

### Conventions the engine holds everywhere
- Real dollars are January dollars of the scenario's start year. The two
  years of prior net income a scenario states for each person are stated as
  filed and restated to real dollars when the opening state is built, each
  valued at the middle of the year it was earned in. One parameter year
  serves the whole run. Indexed amounts are constant in real terms except
  for a per-schedule erosion factor; unindexed amounts decay.
  Which is which is declared in each parameter file's `indexation` block and
  resolved once per scenario in `engine/core/indexation.py`, never at a call
  site.
- The simulation starts on 1 January of the start year and runs every path to
  the second death. There is no separate horizon.
- Cash is an account. Every inflow and every outflow passes through it. A
  policy moves money between cash and the other accounts, and decides after
  it has seen the month's inflows and outflows.
- Tax is assessed at the December close on the current year's income,
  including the OAS repayment and the pension-splitting election. Withholding
  is remitted monthly and the balance settles from cash in the filing month.
- The timestep is one month and there is exactly one loop over time, in
  `engine/mc/simulate.py`. Annual events are phases the step invokes.
- Vectorize across paths. Every state array is `(n_paths,)` and read-only.
  Per-person and per-beneficiary state are tuples of frozen dataclasses.
- A policy reads only the opening state, the month context, and the
  parameters. Year to date is knowable; the year's total is not.
- `engine/` never imports `api`, `fastapi`, `cli`, `report`, `starlette`, or `uvicorn`.

### Docstrings
- A docstring states the contract: what the function takes and in what
  units, what it returns, what it raises, the shape convention, and the one
  non-obvious decision a caller must know to use it correctly. A module
  docstring says what the module owns and its invariants.
- The rationale, the alternatives rejected, and the review history go in the
  commit message, not the docstring. A reader who wants the argument runs
  `git log -p`. As a rule of thumb a function docstring fits in twenty-five
  lines and a module docstring in forty.

### Scope of a change
- One logical change per commit. Conventional commit messages.
- Do not refactor code outside the module the issue or pull request concerns.
- Do not add dependencies without asking the maintainer.
- Run `ruff format` on each whole file you touch. The tree is fully formatted
  and `tests/test_formatting.py` holds it there. ruff is pinned in
  `pyproject.toml`; a version bump is a commit of its own that reformats the
  tree.
