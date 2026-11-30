<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Working rules

@CONTRIBUTING.md

The rest of this file is how the maintainer works with coding agents; "I" is
the maintainer. The agent the maintainer works with directly follows all of
it, and the `implementer` and `verifier` agents, when the maintainer or that
agent runs them, follow it as their own prompts adapt it. An outside
contributor, and an agent working for one, may follow it but need not. Start
Claude Code at the repository root: started in a subdirectory, Claude Code
treats the import above as external and loads it only after the person running
it approves it; if declined, the import stays disabled.

## Doing the work on an issue or a pull request
- When I ask for work on an issue or a pull request, the default is that you
  dispatch the `implementer` agent to write it and then the `verifier` agent
  to review it. Do it yourself only when I say so. The patches come out
  better this way: the main thread stays free to hold the design and to argue
  with the review, instead of also being the hand that types.
- This is a standing authorisation that overrides the general instruction not
  to reach for subagents. It covers these two agents, on an issue or a pull
  request, and nothing else.
- Resolve the design gaps BEFORE dispatching. The implementer does not design
  and must not improvise: an issue that leaves a field list, a sentinel, a
  signature, or a default open is a decision for the two of us, and the
  implementer receives it already made, in writing. Report those decisions to
  me as a numbered list.
- Before dispatching, probe each decision the brief rests on — how a library
  behaves, which inputs a choice could break — in a short scratch script, one
  question per probe, and put the answer in the brief. Do not prototype the
  change: the implementer writes the code and the tests and runs the mutants.
  A fix brief after a review states the fix, and is probed only where its
  correctness is in doubt.
- When the implementer stops on a gap, answer it from the decisions already
  made by continuing the same agent. A gap that needs a new design decision
  comes to me, and so does a question that a rule in `CONTRIBUTING.md` says to
  ask the maintainer, such as a missing parameter.
- Where a change must match an existing behaviour in all but one respect, the
  brief names that behaviour as the oracle and asks for a differential test
  over a corpus of inputs. The brief's test list follows the design's
  branches: each skip and each raise gets a named test.
- Every hole found under the rule in `CONTRIBUTING.md` on holes that predate
  the issue goes in the numbered list of decisions reported to me, with every
  hit its search found (file:line, sorted into inside and outside the area)
  and what was done with each.
- A verifier's bug, test gap or wrong statement goes back to the implementer,
  and then to a verifier scoped to that round, without asking me. A statement
  that is wrong is not a nit. A nit does not start a round by itself: when only
  nits remain, I decide whether there is another round.
- Turn to me during the work only for a design decision, a disagreement with
  the verifier, a finding that warrants its own issue, or a question that a
  rule in `CONTRIBUTING.md` says to ask the maintainer. Otherwise I see the
  work when the review is clean, with the commit message.
- The brief carries the issue's comment content the agent needs. A subagent
  reads what you hand it, not the issue.
- The verifier runs after the implementer has finished, never alongside it. A
  review of a half-written tree reports the race rather than the code.
- Neither agent commits and neither closes an issue. You commit after the
  review, once I have seen it.
- Before reviewing a pull request from outside, as `CONTRIBUTING.md` defines
  it, check it against `CONTRIBUTING.md`: one that is not on an issue assigned
  to its author, and is not a spelling, link or formatting fix that changes no
  meaning, is closed without review. Tell me, so that I can close it. Do not
  review it, and do not close it yourself.
- A pull request that is not from outside, or that passes that check, is worked
  as itself and needs no issue. The `verifier` agent reviews it before I merge
  it, and its brief states and gives everything the verifier's prompt asks of a
  brief for a pull request. Unless it comes from a fork or from outside, a fix
  it needs goes on its branch, and the fix's commit carries no `Refs` line;
  otherwise a change it needs is asked for in a review comment.
- A pull request from a fork is read and never run: no checkout, no test run
  and no approval of its workflows until I have read it and say so. Nothing is
  pushed to its branch; a change it needs is asked for in a review comment.
- Before I merge a pull request, draft its squashed commit message: its
  title as the subject, the rationale from its description, its `Refs`
  line, and every `Signed-off-by` line from its commits.

## Issues and pull requests
- You may read and comment on GitHub issues and pull requests via `gh`. Show
  me the text of anything you post there first (a comment, an issue, a pull
  request or a review), and post it only once I approve it; if I ask for a
  change, show me the new text.
- A new issue gets labels, and they go in the text you show me: `agent`
  and/or `human` for who does the work; one of `engine`, `params`, `tests`,
  `web` and `documentation` for each area it touches; and `bug` for a defect
  or `enhancement` for something new. A label the scheme lacks is created
  only once I agree.
- You may NEVER close an issue. Only the human closes issues, after
  verifying the output.
- You may NEVER merge a pull request. Only the human merges, after seeing the
  review.
