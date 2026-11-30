# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The import that puts the binding rules in every Claude Code session
started at the repository root.

``CLAUDE.md`` carries the maintainer's workflow and imports ``CONTRIBUTING.md``,
which holds the rules that bind every contributor, with a bare ``@`` line. If
that line is lost, a session starts without the rules and nothing else fails.
This module owns checks over the real files: the import is present exactly
once, outside every HTML comment and fenced block and unindented, and neither
file holds an ``@`` in prose that Claude Code might expand as another import.
It also checks ``AGENTS.md``, which Claude Code expands the same way when a
user turns on reading it: it holds no ``@`` in prose and links to
``CONTRIBUTING.md``.

Claude Code does not expand an ``@`` inside a fenced code block or an HTML
comment. Only fenced blocks are removed here: an ``@`` in a code span or a
comment still counts as prose, which is the safe direction. Only the import
line and the link in ``AGENTS.md`` are judged against comments. Fence
detection judges each line on its own and knows nothing of HTML blocks or list
items, so a fence inside either can hide the prose that follows it. The
helpers are pure functions over a string so that they are tested on synthetic
text.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def _opens_fence(line: str) -> str | None:
    """Return the opening run of a fence line, or None if it is not one.

    An info string after a backtick run may not hold a backtick.
    """
    match = _FENCE.fullmatch(line)
    if match is None:
        return None
    run, info = match.groups()
    if run[0] == "`" and "`" in info:
        return None
    return run


def _closes_fence(line: str, opener: str) -> bool:
    """Say whether `line` closes a fence opened by the run `opener`.

    A closer is, after at most three spaces, a run of the opener's character at
    least as long as the opener, followed only by spaces or tabs.
    """
    match = re.fullmatch(r" {0,3}(`+|~+)[ \t]*", line)
    return (
        match is not None and match.group(1)[0] == opener[0] and len(match.group(1)) >= len(opener)
    )


def prose_lines(text: str) -> list[str]:
    """Return the lines of `text` outside fenced code blocks.

    Nothing else is removed. A fence opens on a line that, after at most three
    spaces, starts with three or more backticks or tildes; for backticks the
    rest of the line holds no backtick. It closes per ``_closes_fence``. An
    unclosed fence runs to the end of the text.
    """
    out: list[str] = []
    opener: str | None = None
    for line in text.splitlines():
        if opener is None:
            opener = _opens_fence(line)
            if opener is None:
                out.append(line)
        elif _closes_fence(line, opener):
            opener = None
    return out


def import_lines(text: str) -> list[str]:
    """Return the stripped prose lines that lie wholly outside HTML comments.

    A comment opens at ``<!--`` and closes at the first ``-->`` after it, on
    the same line or a later one. A line that is partly inside a comment is
    dropped.
    """
    out: list[str] = []
    in_comment = False
    for line in prose_lines(text):
        rest = line
        wholly_outside = not in_comment
        while True:
            if in_comment:
                end = rest.find("-->")
                if end < 0:
                    break
                rest = rest[end + 3 :]
                in_comment = False
                wholly_outside = False
            else:
                start = rest.find("<!--")
                if start < 0:
                    break
                wholly_outside = False
                rest = rest[start + 4 :]
                in_comment = True
        if wholly_outside:
            out.append(line.strip())
    return out


def at_signs_in_prose(text: str) -> list[str]:
    """Return every prose line of `text` that contains an ``@``.

    Conservative: an ``@`` in a code span, in a comment or in the middle of a
    word counts, although only a word-initial one outside both is known to be
    expanded.
    """
    return [line for line in prose_lines(text) if "@" in line]


def test_claude_md_imports_contributing():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert import_lines(text).count("@CONTRIBUTING.md") == 1
    raw = [line for line in prose_lines(text) if line.strip() == "@CONTRIBUTING.md"]
    assert raw == ["@CONTRIBUTING.md"]


def test_claude_md_has_no_other_import():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert at_signs_in_prose(text) == ["@CONTRIBUTING.md"]


def test_contributing_md_has_no_import():
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert at_signs_in_prose(text) == []


def test_agents_md_has_no_import():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert at_signs_in_prose(text) == []


def test_agents_md_points_to_contributing():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert any("[CONTRIBUTING.md](CONTRIBUTING.md)" in line for line in import_lines(text))


def test_prose_keeps_a_bare_import_line():
    assert prose_lines("a\n@CONTRIBUTING.md\nb\n") == ["a", "@CONTRIBUTING.md", "b"]


def test_prose_drops_a_backtick_fenced_block():
    assert prose_lines("a\n```\n@x.md\n```\nb\n") == ["a", "b"]


def test_prose_drops_a_tilde_fenced_block():
    assert prose_lines("a\n~~~\n@x.md\n~~~\nb\n") == ["a", "b"]


def test_prose_fence_closes_only_on_the_same_character():
    assert prose_lines("```\n@x.md\n~~~\n@y.md\n```\nb\n") == ["b"]


def test_prose_fence_closes_only_on_a_run_at_least_as_long():
    assert prose_lines("````\n@x.md\n```\n@y.md\n````\nb\n") == ["b"]


def test_prose_fence_closes_on_a_longer_run():
    assert prose_lines("```\na\n````\n@x\n") == ["@x"]


def test_prose_unclosed_fence_runs_to_the_end():
    assert prose_lines("a\n```\n@x.md\nb\n") == ["a"]


def test_prose_fence_indented_four_spaces_is_not_a_fence():
    assert prose_lines("a\n    ```\n@x.md\n") == ["a", "    ```", "@x.md"]


def test_prose_fewer_than_three_backticks_is_not_a_fence():
    assert prose_lines("`` x\n@y\n") == ["`` x", "@y"]
    assert prose_lines("` x\n@y\n") == ["` x", "@y"]


def test_prose_backtick_info_string_holding_a_backtick_is_not_a_fence():
    assert prose_lines("```foo``` see @x.md\n@y\n") == ["```foo``` see @x.md", "@y"]


def test_prose_tilde_info_string_may_hold_a_backtick():
    assert prose_lines("~~~ a`b\n@x\n~~~\n@y\n") == ["@y"]


def test_prose_fence_line_with_text_after_it_does_not_close():
    assert prose_lines("```\n```py\n@x\n```\n@y\n") == ["@y"]


def test_prose_closing_fence_may_have_trailing_spaces():
    assert prose_lines("```\n@x\n```   \n@y\n") == ["@y"]


def test_prose_closer_indented_four_spaces_does_not_close():
    assert prose_lines("```\n    ```\n@x\n```\n@y\n") == ["@y"]


def test_prose_closing_fence_may_have_a_trailing_tab():
    assert prose_lines("```\n@x\n```\t\n@y\n") == ["@y"]


def test_at_sign_found_at_word_start():
    assert at_signs_in_prose("a\nsee @foo.md here\n") == ["see @foo.md here"]


def test_at_sign_found_mid_word():
    assert at_signs_in_prose("mail a@b.md now\n") == ["mail a@b.md now"]


def test_at_sign_in_a_fence_is_not_found():
    assert at_signs_in_prose("```\n@a.md\n```\n~~~\n@c.md\n~~~\n") == []


def test_at_sign_in_a_code_span_is_found():
    assert at_signs_in_prose("see `@x.md` here") == ["see `@x.md` here"]


def test_at_sign_in_an_html_comment_is_found():
    assert at_signs_in_prose("<!-- @x.md -->") == ["<!-- @x.md -->"]


def test_import_line_inside_a_comment_block_is_not_an_import():
    assert import_lines("<!--\n@CONTRIBUTING.md\n-->\n") == []


def test_import_line_inside_a_one_line_comment_is_not_an_import():
    assert import_lines("<!-- @CONTRIBUTING.md -->\n") == []


def test_import_line_after_closed_comments_is_an_import():
    text = "<!-- a -->\n<!-- b -->\n\n# Working rules\n\n@CONTRIBUTING.md\n"
    assert "@CONTRIBUTING.md" in import_lines(text)


def test_import_line_inside_a_fence_is_not_an_import():
    assert "@CONTRIBUTING.md" not in import_lines("```\n@CONTRIBUTING.md\n```\n")
