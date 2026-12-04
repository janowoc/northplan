<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Contributing

These rules bind every contribution to northplan, whoever or whatever
writes it: the maintainer, Jan Owoc; an outside contributor; a bot the
project has added; or a coding agent working for any of them. `CLAUDE.md`
imports this file, so Claude Code, started at the repository root, loads it
together with `CLAUDE.md`.

Where a rule says to ask the maintainer, a person asks in the issue or
pull request, and a coding agent stops and asks whoever is directing it, who
takes the question to the maintainer unless they are the maintainer.

Anyone other than a maintainer, and other than a bot the project has added
such as Dependabot, contributes from outside, and a pull request they open is
a pull request from outside. `.github/maintainers.toml` lists the maintainers
and the bots the project has added.

## How you can help

Most of northplan's code is written by the maintainer with coding agents. For
most issues, reviewing a pull request from outside costs the maintainer more
than making the change that way, so code from outside comes by invitation
(see "Before you write code"). Much of the most useful help is not code:

- **Report a bug.** Open an issue with the scenario, what you expected, what
  northplan gave, and the version or commit. A wrong tax or benefit figure is
  a serious bug.
- **Check the numbers.** Propose a parameter or a golden test case, as
  "Proposing a parameter or a golden case" describes.
- **Try another platform.** CI runs only on Ubuntu. A report of what fails on
  macOS or native Windows is welcome as an issue.
- **Test accessibility** of the browser page and the editor, with a screen
  reader or with the keyboard alone.
- **Propose a wider scope**, as "Changes to scope" describes.

There is no payment for contributions.

## Before you write code

- A pull request from outside, other than the fixes the last item below allows,
  needs an issue labelled `help wanted` that the maintainer has assigned to
  you. `good first issue` marks the small ones. To work on an issue without the
  label, ask in the issue. An issue labelled `human` is the maintainer's own
  work and is not assigned.
- To take an issue, say so in a comment on it, and start once the maintainer
  has assigned it to you; a comment with no reply is not a go-ahead. Issues
  are assigned to people who have discussed the issue in it, and a first-time
  contributor holds one assignment at a time. The maintainer may decline to
  assign an issue without giving a reason.
- An assignment lapses after 30 days with neither a pull request (a draft
  counts) nor an update in the issue.
- Where an issue leaves a design choice open, such as a field list, a
  signature or a default, propose it in the issue and wait for the maintainer
  to agree before writing code. A pull request built on a design that was not
  agreed may be declined.
- A pull request from outside that is not on an issue assigned to its author
  is closed without review. The one exception is a pull request that fixes
  spelling, a broken link or formatting and changes no meaning: it may come
  without an issue.

### Changes to scope

The first version's scope is set out under "Scope of the first version" below.
A change that widens it, such as GIS and the Allowances, Quebec, another
province or residence history, starts as an issue that says what would be
modelled, which entries in `docs/limitations.md` it would remove, and which new
parameters it needs. The maintainer decides. Because the maintainer sources
every new parameter by hand, a change of scope waits on the maintainer's time.
A pull request that widens the scope without an accepted issue is not merged.

## Licensing and sign-off

northplan is licensed under AGPL-3.0-or-later (see `LICENSE`). There is no
contributor licence agreement. You keep the copyright in your contribution and
license it under AGPL-3.0-or-later, the project's licence.

The sign-off, and the line of your own that this section asks you to add to a
file you create or change substantially, bind only a contribution from outside;
every source file still carries the SPDX header, which
`tests/test_licence_headers.py` checks.

Every commit in your pull request carries a sign-off, merge commits included:
bring your branch up to date by rebasing it, or by merging the project's `main`
with `git merge --signoff` or `git pull --signoff`. If the merge stops on a
conflict, finish it with `git commit -s`, since the sign-off asked for at the
start is lost. If you use GitHub's Update branch button to make a merge commit,
check that the commit carries a sign-off matching its author; if it does not,
pull the branch before making new commits, drop that merge with
`git reset --keep HEAD~1`, make it again with
`git merge --signoff 'ORIG_HEAD^2'`, and push with
`git push --force-with-lease`. If you have committed since, instead fetch the
project's `main` and your branch, rebase your branch onto the fetched `main`,
which drops the merge, and push with `git push --force-with-lease`. The
sign-off certifies the Developer Certificate of Origin 1.1
(https://developercertificate.org/): among other things, that you have the
right to submit the change under the licence indicated in the file, and that
the record of your contribution, sign-off included, is public and kept
indefinitely. `git commit -s` adds the line:

```
Signed-off-by: Your Name <you@example.com>
```

Use a name you are known by, not an anonymous handle. No commit in a pull
request from outside may name a maintainer, or a bot the project has added, as
its author or in a `Signed-off-by` line. The same name goes in the sign-off, in
the commit's author and in your copyright line; the email is the commit
author's. In the copyright line the name must begin with a letter, and it
follows the year.

Source files carry an SPDX header naming their copyright holders. In a file you
create, or one you change substantially, add your own line below the existing
ones, with the year of your change (if your line is already there from an
earlier year, make it a range, such as 2026-2027), in the file's comment style
(`#` in Python, YAML, TOML and the Dockerfile; `<!-- -->` in Markdown and
HTML; `//` in JavaScript). Keep every line already there. For example:

```
# SPDX-FileCopyrightText: 2026 Your Name
```

## Proposing a parameter or a golden case

Files under `params/` and the cases under `tests/golden/cases/` are written
only by the maintainer, by hand (see "Tax and benefit constants" and "Tests"
below). A pull request that changes them is not merged; the maintainer will
ask for an issue instead. You can still help, by proposing in an issue:

- **A parameter.** Name the file and the key, the current value and the one
  you propose, and the tax year. Give the source of record: a section of an Act
  or a regulation, a CRA or ESDC page or table, or a line of a form, with its
  URL and the date you checked it. A calculator or an article can point the way
  to a source but is never the source itself.
- **A golden case.** Give the inputs, the expected output, and the authority
  you checked it against (a government calculator, a published table, a line
  of a form), with the date. Say how you got the number. It must not come from
  running northplan.

Do not post your own tax return or anyone else's. Build a case from made-up
inputs and check it on a public calculator.

The maintainer checks the source and writes the value or the case by hand, so
that the source comment in the file records the maintainer's own check.

## Using AI tools

AI-assisted pull requests from outside are welcome on the terms that "Before
you write code" sets, and on these:

- Say in the pull request's description which tool you used and what it did:
  wrote the code, the tests or the description. Autocomplete needs no mention.
- You answer the review yourself and can explain every line. A pull request
  whose author cannot explain a change in it is closed.
- Your sign-off covers the whole pull request, including the parts a tool
  wrote.
- Your agent is bound by this file as you are. Claude Code started at the
  repository root loads it through `CLAUDE.md`; an agent that reads
  `AGENTS.md` is pointed to it there.

## Your pull request

Before you open it, check that:

- if it is from outside:
  - it is on an issue assigned to you, or it fixes spelling, a broken link
    or formatting and changes no meaning;
  - every commit in it is signed off, as "Licensing and sign-off" says;
  - each file you created or changed substantially carries your copyright
    line;
- its title is a Conventional Commit subject with a scope, `type(scope):
  summary`, such as `fix(engine): …` or `docs(readme): …`;
- its description says why the change is made and, if it is on an issue,
  names the issue with a `Refs #n` line;
- neither the description nor any commit message uses one of GitHub's closing
  keywords (close, closes, closed, fix, fixes, fixed, resolve, resolves,
  resolved) before an issue number: merged, it would close the issue, and
  closing an issue is the maintainer's alone;
- a bug fix comes with a test that fails before the fix and passes after it,
  and new behaviour with a test for each branch the issue's design names;
- a change that simplifies anything adds its entry to `docs/limitations.md`
  (see "Scope of the first version");
- the checks below pass.

### Checks

Set up as the README's "Running" section describes under "Locally, without
Docker", then run `ruff format .`, `ruff check .` and `pytest` from the
repository root. Without Node, the npm packages pinned in `tests/browser` or
Chromium, the tests that need them skip. If your change touches anything other
than Markdown documentation (a docstring, a comment or the text of the browser
page or the editor counts as code here), install the browser test setup as the
same section describes, and run the tests as CI does, so that a missing piece
fails instead of skipping:

```
NORTHPLAN_REQUIRE_NODE=1 NORTHPLAN_REQUIRE_BROWSER=1 pytest
```

Development is supported on Linux, including WSL2 on Windows. macOS and native
Windows are untested.

### Review and merging

- The maintainer reviews every pull request that "Before you write code" does
  not close, as time allows; there is no promised response time.
- CI on a pull request from a first-time contributor runs only once the
  maintainer approves it.
- When CI runs on a pull request, the `contribution` workflow checks the
  sign-offs, the identities the commits name and the changes under `params/`
  and `tests/golden/cases/`, as this file sets out. The maintainer's review
  checks them too.
- The maintainer does not push to the branch of a pull request from outside.
  A change it needs is asked for in a review comment.
- Pull requests are squash-merged, and the maintainer writes the squashed
  commit's message: your title as its subject, the reason from your
  description, the `Refs` line, and every `Signed-off-by` line. Your title and
  description therefore matter more than the messages of the commits inside the
  pull request, though each of those still carries a sign-off where "Licensing
  and sign-off" asks for one.

## Security

Report a vulnerability privately, as `SECURITY.md` describes, never in a
public issue.

## Working on an issue
- Each piece of work is a GitHub issue or an open pull request. Do not start
  work that is neither. From outside, it is an issue assigned to you, or a
  pull request that fixes spelling, a broken link or formatting and changes
  no meaning, as "Before you write code" says.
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
  stop. An expected value is ground truth. In a test you add, it comes from
  the issue, from a source the test names, or from a calculation shown in the
  test, and never from running the code under test, whoever ran it. The one
  exception is a snapshot in `tests/characterization/`, which records the
  code's output and is added or regenerated only as a bullet below says.
- Never delete or skip a failing test.
- Golden tests in `tests/golden/` are sacred. Their cases live in YAML files
  the maintainer writes; an agent may add the harness and may never add a case.
  Characterization snapshots in `tests/characterization/` may be added or
  regenerated only when the maintainer explicitly says so.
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
  The terminal return at the second death is assessed in the month of that
  death instead. The estate settles that return's tax, net of the year's
  withholding, along with any balance or refund still outstanding, and is
  floored at zero (`docs/limitations.md` L42).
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
  commit message, not the docstring; for a pull request, they go in its
  description, which the maintainer carries into the squashed commit. A reader
  who wants the argument runs `git log -p`. As a rule of thumb a function
  docstring fits in twenty-five lines and a module docstring in forty.

### Scope of a change
- One logical change per commit. Conventional commit messages.
- Do not refactor code outside the module the issue or pull request concerns.
- Do not add dependencies without asking the maintainer.
- Run `ruff format` on each whole file you touch. The tree is fully formatted
  and `tests/test_formatting.py` holds it there. ruff is pinned in
  `pyproject.toml`; a version bump is a commit of its own that reformats the
  tree.
