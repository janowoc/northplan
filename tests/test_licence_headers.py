# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Every source file states who owns it and under what terms it may be used.

A file with no SPDX header is, to any automated licence scanner and to anyone
who receives it on its own, unlicensed and of unknown provenance. The AGPL's
copyleft only reaches a recipient who can tell the licence applies, so a header
missing from a file is a licence that does not travel with it.

``CPY001`` in ruff enforces the same rule, but only over ``.py`` files and only
over their first 4096 bytes. The parameter YAML, the Markdown, the Dockerfile,
the compose file and the HTML are covered here and nowhere else.

Tracked files are enumerated with ``git ls-files`` rather than a filesystem
walk: a walk descends into ``.venv/`` and cannot distinguish a file that is
under version control from one that merely exists.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: File extensions that must carry the header.
IN_SCOPE_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".md", ".toml", ".html", ".js", ".mjs"})

#: Files that must carry the header but have no extension to recognise them by.
IN_SCOPE_NAMES = frozenset({"Dockerfile"})

#: Paths, relative to the repository root, that deliberately carry no header.
#:
#: ``LICENSE`` is the FSF's own text, which carries its own copyright notice
#: and must not be annotated. A ``.gitkeep`` is empty by definition and a
#: header would give it content, which is the one thing it must not have. The
#: two ignore files do support ``#`` comments — that is not the reason — but
#: they are build and tooling configuration rather than source, and the human
#: decided in issue 26 that they carry no notice. ``.git-blame-ignore-revs`` is
#: exempt for the same reason: a list of commit hashes for ``git blame``, not
#: source. The golden source workbook is an ODF package — a zip — and any text
#: prepended to it stops it being one; its licence travels with the repository
#: it is only ever read from. ``uv.lock`` is written by uv, which rewrites the
#: whole file whenever the lock changes and drops anything added to it.
#: ``.python-version`` is a one-line tool file holding the Python version, which
#: tests/test_pins.py compares whole. ``tests/browser/package-lock.json`` is written by
#: npm, which rewrites the whole file and drops anything added to it, as uv does
#: ``uv.lock``. ``tests/browser/package.json`` is JSON, which has no comments; it states
#: its licence in its own ``license`` field.
EXEMPT = frozenset(
    {
        "LICENSE",
        ".gitignore",
        ".dockerignore",
        ".git-blame-ignore-revs",
        "tests/characterization/.gitkeep",
        "tests/golden/sources/2026.ods",
        ".python-version",
        "uv.lock",
        "tests/browser/package.json",
        "tests/browser/package-lock.json",
    }
)

#: The two kinds of header line, each anchored to a comment opener.
#:
#: The comment prefix is part of the pattern, not decoration. Without it the
#: same text uncommented would satisfy this test — and in a YAML file under
#: ``params/`` an uncommented header is not a comment at all but two spurious
#: top-level string keys, which ``yaml.safe_load`` accepts, the loader accepts,
#: and no structural test rejects, because they carry none of the ``_rate``,
#: ``_month`` or ``_annual`` stems those tests key on. That is exactly the
#: silent mutation of a parameter file this sweep exists to make impossible.
#:
#: The year is left open, so that a file first written in a later year is not
#: required to claim 2026, and it may be a single year or a range given as two years.
#: The licence is pinned: a header naming a different licence is a worse failure
#: than a header that is absent, because it looks deliberate. The holder is not
#: pinned, because contributors keep their copyright and add their own line, but
#: it must begin with a letter, in any script (``str.isalpha()``, the Unicode
#: letter categories, so a numeral such as Ⅻ does not count): that rules out a line with no
#: holder, the HTML closer, a dash, a half-written range such as
#: ``2026 - Jan Owoc`` and a second year standing in for a name. Ruff's
#: ``notice-rgx`` checks neither the holder nor the licence, so these patterns
#: are the binding constraint on both.
#:
#: ``//`` is the only comment opener in ``.js`` and ``.mjs`` files, and is accepted nowhere
#: else: ``#`` and ``<!--`` are not comments in a JavaScript module.
_OPENER = r"^\s*(?:#|<!--)\s*"
_SLASH_OPENER = r"^\s*//\s*"
_COPYRIGHT_TAIL = r"SPDX-FileCopyrightText:\s*[0-9]{4}(?:\s*-\s*[0-9]{4})?\s+(?P<holder>\S)"
COPYRIGHT_RE = re.compile(_OPENER + _COPYRIGHT_TAIL)
LICENCE_RE = re.compile(_OPENER + r"SPDX-License-Identifier:\s*AGPL-3\.0-or-later(?:\s*-->)?\s*$")
SLASH_COPYRIGHT_RE = re.compile(_SLASH_OPENER + _COPYRIGHT_TAIL)
SLASH_LICENCE_RE = re.compile(
    _SLASH_OPENER + r"SPDX-License-Identifier:\s*AGPL-3\.0-or-later(?:\s*-->)?\s*$"
)
SLASH_SUFFIXES = frozenset({".js", ".mjs"})


def tracked_files(root: Path = REPO_ROOT) -> list[str]:
    """Every file under version control in ``root``, as a path relative to ``root``, sorted.

    A name that is not valid in the filesystem encoding is returned as ``os.fsdecode`` decodes it.
    """
    completed = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    return sorted(os.fsdecode(entry) for entry in completed.stdout.split(b"\0") if entry)


def is_in_scope(relative_path: str) -> bool:
    """Whether ``relative_path`` is a file kind that must carry the header."""
    path = Path(relative_path)
    return path.suffix in IN_SCOPE_SUFFIXES or path.name in IN_SCOPE_NAMES


def header_position(text: str) -> list[str]:
    """The candidate header lines of ``text``: every non-blank line, after any frontmatter.

    Anchored rather than searched within a window. The point of a header is
    that it is the first thing in the file, and a fixed scan depth enforces
    something weaker while giving a wrong diagnostic at the boundary: a file
    whose header sat one line past the window would be reported as *missing* a
    line it plainly carries, and the reader would be told to add a duplicate.
    The caller reads the leading copyright lines and the licence line from the
    front of the returned list.

    The one exception is YAML frontmatter, which must keep its opening ``---``
    on line 1 — ``.claude/agents/*.md`` would stop being read as agent
    definitions otherwise. There the candidates start after the closing
    ``---``. An unterminated ``---`` is treated as ordinary text rather than
    swallowing the file.
    """
    lines = text.split("\n")
    start = 0
    if lines and lines[0].strip() == "---":
        for index, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                start = index + 1
                break
    return [line for line in lines[start:] if line.strip()]


def _is_copyright_line(line: str, slash: bool) -> bool:
    """Whether ``line`` is a copyright line: the pattern matches and the holder starts with a letter.

    "Letter" is ``str.isalpha()``, the Unicode letter categories, so a numeral
    such as Ⅻ or ② does not count. ``slash`` selects the ``//`` opener.
    """
    match = (SLASH_COPYRIGHT_RE if slash else COPYRIGHT_RE).match(line)
    return match is not None and match.group("holder").isalpha()


def header_fields_missing_from(text: str, suffix: str = "") -> list[str]:
    """The SPDX fields absent from where a header must be in ``text``.

    A header is one or more copyright lines, each naming a holder that begins
    with a letter, then the licence line. They are checked by position and in
    order, not searched for among the opening lines. "Somewhere near the top"
    would let a line of code sit above the copyright line and still count the
    copyright line as present, which is not what a header is. The copyright run
    is the leading lines that are copyright lines; the licence must be the line
    right after it, or the second line when the run has at most one line.

    Takes the text rather than a path so that the anchoring and the patterns
    can be exercised directly against contrived input — a test that
    reimplemented either would go on passing if this function stopped doing it.

    ``suffix`` is the file's extension: ``//`` opens a header only when it is ``.js`` or
    ``.mjs``.
    """
    opening = header_position(text)

    slash = suffix in SLASH_SUFFIXES
    licence_re = SLASH_LICENCE_RE if slash else LICENCE_RE
    run = 0
    while run < len(opening) and _is_copyright_line(opening[run], slash):
        run += 1
    licence_index = max(run, 1)
    licence = opening[licence_index] if licence_index < len(opening) else ""
    absent = []
    if run == 0:
        absent.append("SPDX-FileCopyrightText")
    if not licence_re.match(licence):
        absent.append("SPDX-License-Identifier")
    return absent


def missing_header_fields(relative_path: str) -> list[str]:
    """The SPDX fields absent from the opening of the file at ``relative_path``."""
    return header_fields_missing_from(
        (REPO_ROOT / relative_path).read_text(encoding="utf-8"), Path(relative_path).suffix
    )


def test_the_file_enumeration_is_not_empty() -> None:
    """Guard against every assertion below passing because ``git ls-files`` found nothing.

    If the subprocess ran outside a work tree, or the repository were renamed
    out from under it, the header tests would report green over zero files.
    """
    in_scope = [path for path in tracked_files() if is_in_scope(path)]
    assert in_scope, (
        f"No tracked in-scope files found under {REPO_ROOT}; the header tests are vacuous."
    )


def test_every_in_scope_file_carries_the_licence_header() -> None:
    """No tracked source file ships without its copyright and licence lines.

    Reports every offender at once. Failing on the first would turn adding a
    batch of files into one round trip per file.
    """
    offenders = [
        f"{path}: missing {' and '.join(fields)}"
        for path in tracked_files()
        if is_in_scope(path)
        for fields in [missing_header_fields(path)]
        if fields
    ]

    assert not offenders, (
        "Files under version control are missing their SPDX header. Add, at the "
        "top of each (below the YAML frontmatter block, if the file opens with "
        "one), one copyright line per holder, then the licence line:\n"
        "  SPDX-FileCopyrightText: <year> <copyright holder>\n"
        "  SPDX-License-Identifier: AGPL-3.0-or-later\n"
        "commented with `#`, wrapped in `<!-- -->`, or, in a .js or .mjs file, "
        "commented with `//`, as the format requires. A contributor adds their "
        "own copyright line below any already there:\n" + "\n".join(offenders)
    )


def test_the_exemption_list_is_exactly_the_files_agreed_to_be_exempt() -> None:
    """The set of unlicensed files is a written decision, not a side effect.

    Spelled out against a literal so that quietly adding another exemption to
    silence the test above fails here instead. Each is also required to exist:
    an exemption for a deleted file is stale, and a stale list is how a real
    file later ends up matching one by accident.
    """
    agreed = {
        "LICENSE",
        ".gitignore",
        ".dockerignore",
        ".git-blame-ignore-revs",
        "tests/characterization/.gitkeep",
        "tests/golden/sources/2026.ods",
        ".python-version",
        "uv.lock",
        "tests/browser/package.json",
        "tests/browser/package-lock.json",
    }

    assert agreed == EXEMPT, (
        "The exemption list changed. Exempting a file from the licence header "
        "is the human's decision, not a way to make the sweep pass."
    )

    absent = sorted(path for path in EXEMPT if not (REPO_ROOT / path).exists())
    assert not absent, (
        "These files are listed as exempt from the licence header but no longer "
        "exist. Remove the exemption rather than leaving it to match something "
        "else later:\n" + "\n".join(absent)
    )

    # Read as bytes: one exemption is a binary ODF package, and decoding it as
    # text raises before the assertion it is here to satisfy.
    annotated = sorted(path for path in EXEMPT if b"SPDX-" in (REPO_ROOT / path).read_bytes())
    assert not annotated, (
        "These files are listed as exempt but carry SPDX text anyway, so the "
        "exemption is recording something that is not true. Either the file "
        "should be in scope, or the text should come off it:\n" + "\n".join(annotated)
    )

    overlapping = sorted(path for path in EXEMPT if is_in_scope(path))
    assert not overlapping, (
        "These files are both exempt and in scope, so two tests here now give "
        "contradictory instructions about them — one demands the header, the "
        "other demands its absence. The two sets must stay disjoint:\n" + "\n".join(overlapping)
    )


def test_every_tracked_file_is_either_in_scope_or_exempt() -> None:
    """A new kind of file cannot enter the repository without a header decision.

    Adding, say, a shell script or a JSON fixture would otherwise be neither
    checked nor deliberately exempted: it would simply fall outside every
    assertion here and ship unlicensed.
    """
    unclassified = [
        path for path in tracked_files() if not is_in_scope(path) and path not in EXEMPT
    ]

    assert not unclassified, (
        "These tracked files are neither covered by the licence-header check nor "
        "listed as exempt. Decide which: add the extension to IN_SCOPE_SUFFIXES "
        "(or the name to IN_SCOPE_NAMES) and give the file a header, or add it to "
        "EXEMPT with a reason:\n" + "\n".join(unclassified)
    )


def test_the_header_detector_rejects_a_file_without_one() -> None:
    """The scan can fail, so the sweep above is not passing on a broken predicate.

    Without this, a regex that matched everything would make every file look
    compliant.
    """
    hash_form = (
        "# SPDX-FileCopyrightText: 2026 Jan Owoc\n# SPDX-License-Identifier: AGPL-3.0-or-later\n"
    )
    html_form = (
        "<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->\n"
        "<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->\n"
    )
    both = ["SPDX-FileCopyrightText", "SPDX-License-Identifier"]

    assert header_fields_missing_from(hash_form) == []
    assert header_fields_missing_from(html_form) == []
    assert header_fields_missing_from("") == both
    assert header_fields_missing_from("# Alberta provincial income tax parameters — 2026\n") == both

    wrong_licence = "# SPDX-FileCopyrightText: 2026 Jan Owoc\n# SPDX-License-Identifier: MIT\n"
    assert header_fields_missing_from(wrong_licence) == ["SPDX-License-Identifier"], (
        "A header relicensing the file must fail, not pass for carrying two SPDX lines."
    )

    another_holder = (
        "# SPDX-FileCopyrightText: 2026 Somebody Else\n"
        "# SPDX-License-Identifier: AGPL-3.0-or-later\n"
    )
    assert header_fields_missing_from(another_holder) == [], (
        "Contributors keep their copyright, so a holder other than the maintainer is a header."
    )


def test_the_header_must_be_the_first_thing_in_the_file() -> None:
    """A licence line further down does not count. Blank lines and frontmatter do not count against it.

    The point of the header is that someone opening the file sees it first, so
    the check is anchored to the top rather than searching a window. Both
    directions matter: a header pushed down by other content must fail, and a
    header sitting correctly below a frontmatter block must pass however long
    that block grows.
    """
    header = (
        "# SPDX-FileCopyrightText: 2026 Jan Owoc\n# SPDX-License-Identifier: AGPL-3.0-or-later\n"
    )
    both = ["SPDX-FileCopyrightText", "SPDX-License-Identifier"]

    assert header_fields_missing_from(header) == []
    assert header_fields_missing_from("\n\n\n" + header) == [], (
        "Leading blank lines are not content."
    )
    assert header_fields_missing_from("import os\n" + header) == both, (
        "A header below code is not a header."
    )
    assert header_fields_missing_from("# A note.\n" + header) == both, (
        "A header below another comment is not a header."
    )

    frontmatter = "---\n" + "".join(f"key{n}: value\n" for n in range(40)) + "---\n\n"
    assert header_fields_missing_from(frontmatter + header) == [], (
        "A header below YAML frontmatter must pass no matter how long the block is."
    )
    assert header_fields_missing_from("---\nname: x\n" + header) == both, (
        "Unterminated frontmatter must not swallow the file and excuse a missing header."
    )


def test_the_header_must_actually_be_a_comment() -> None:
    """SPDX text that is not commented out is not a header, and in YAML is data.

    ``params/2026/federal.yaml`` with the two lines uncommented parses to a
    mapping carrying two extra top-level string keys. ``yaml.safe_load``
    accepts it, the loader accepts it, and no structural test rejects it — the
    units, month and period-suffix checks all key on stems these keys do not
    have. Matching the comment opener is what keeps this sweep from certifying
    a parameter file that has been silently changed.
    """
    uncommented = (
        "SPDX-FileCopyrightText: 2026 Jan Owoc\nSPDX-License-Identifier: AGPL-3.0-or-later\n"
    )
    assert header_fields_missing_from(uncommented) == [
        "SPDX-FileCopyrightText",
        "SPDX-License-Identifier",
    ]


def test_a_slash_header_counts_in_a_js_or_mjs_file() -> None:
    """``//`` is how JavaScript comments; the sweep accepts it for ``.js`` and ``.mjs``."""
    slash = (
        "// SPDX-FileCopyrightText: 2026 Jan Owoc\n// SPDX-License-Identifier: AGPL-3.0-or-later\n"
    )
    assert header_fields_missing_from(slash, ".js") == []
    assert header_fields_missing_from(slash, ".mjs") == []
    assert ".js" in IN_SCOPE_SUFFIXES and ".mjs" in IN_SCOPE_SUFFIXES


def test_a_slash_header_does_not_count_anywhere_else() -> None:
    """In YAML ``//`` is not a comment, and no other kind of file takes it."""
    slash = (
        "// SPDX-FileCopyrightText: 2026 Jan Owoc\n// SPDX-License-Identifier: AGPL-3.0-or-later\n"
    )
    both = ["SPDX-FileCopyrightText", "SPDX-License-Identifier"]
    for suffix in (".yaml", ".yml", ".py", ".md", ".toml", ".html", ""):
        assert header_fields_missing_from(slash, suffix) == both, suffix
    assert header_fields_missing_from(slash) == both


def test_a_js_file_still_needs_the_licence_and_holder_to_be_right() -> None:
    wrong_licence = "// SPDX-FileCopyrightText: 2026 Jan Owoc\n// SPDX-License-Identifier: MIT\n"
    assert header_fields_missing_from(wrong_licence, ".js") == ["SPDX-License-Identifier"]
    assert header_fields_missing_from("const x = 1;\n", ".mjs") == [
        "SPDX-FileCopyrightText",
        "SPDX-License-Identifier",
    ]


@pytest.mark.parametrize("suffix", [".js", ".mjs"])
@pytest.mark.parametrize(
    "header",
    [
        "# SPDX-FileCopyrightText: 2026 Jan Owoc\n# SPDX-License-Identifier: AGPL-3.0-or-later\n",
        "<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->\n"
        "<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->\n",
    ],
    ids=["hash", "html"],
)
def test_a_hash_or_html_header_does_not_count_in_a_js_or_mjs_file(header: str, suffix: str) -> None:
    """Neither is a comment in a JavaScript module, so either would break the file."""
    assert header_fields_missing_from(header, suffix) == [
        "SPDX-FileCopyrightText",
        "SPDX-License-Identifier",
    ]


_HASH_LICENCE = "# SPDX-License-Identifier: AGPL-3.0-or-later\n"
_HTML_LICENCE = "<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->\n"
_SLASH_LICENCE = "// SPDX-License-Identifier: AGPL-3.0-or-later\n"


def _hash_copyright(*holders: str) -> str:
    return "".join(f"# SPDX-FileCopyrightText: 2026 {holder}\n" for holder in holders)


def _html_copyright(*holders: str) -> str:
    return "".join(f"<!-- SPDX-FileCopyrightText: 2026 {holder} -->\n" for holder in holders)


def _slash_copyright(*holders: str) -> str:
    return "".join(f"// SPDX-FileCopyrightText: 2026 {holder}\n" for holder in holders)


def test_a_header_may_name_several_holders() -> None:
    holders = ["Jan Owoc", "Somebody Else", "A Third Person"]
    for count in (2, 3):
        assert header_fields_missing_from(_hash_copyright(*holders[:count]) + _HASH_LICENCE) == []
        assert header_fields_missing_from(_html_copyright(*holders[:count]) + _HTML_LICENCE) == []


def test_a_copyright_line_must_name_a_holder() -> None:
    hash_form = "# SPDX-FileCopyrightText: 2026\n" + _HASH_LICENCE
    html_form = "<!-- SPDX-FileCopyrightText: 2026 -->\n" + _HTML_LICENCE
    assert header_fields_missing_from(hash_form) == ["SPDX-FileCopyrightText"]
    assert header_fields_missing_from(html_form) == ["SPDX-FileCopyrightText"]
    slash_form = "// SPDX-FileCopyrightText: 2026\n" + _SLASH_LICENCE
    for suffix in (".js", ".mjs"):
        assert header_fields_missing_from(slash_form, suffix) == ["SPDX-FileCopyrightText"], suffix


def test_a_copyright_line_may_give_a_range_of_years() -> None:
    for line in (
        "# SPDX-FileCopyrightText: 2026-2027 Jan Owoc\n",
        "# SPDX-FileCopyrightText: 2026 - 2027 Jan Owoc\n",
    ):
        assert header_fields_missing_from(line + _HASH_LICENCE) == [], line
    html = "<!-- SPDX-FileCopyrightText: 2026-2027 Jan Owoc -->\n" + _HTML_LICENCE
    assert header_fields_missing_from(html) == []
    slash = "// SPDX-FileCopyrightText: 2026-2027 Jan Owoc\n" + _SLASH_LICENCE
    assert header_fields_missing_from(slash, ".js") == []
    two = _hash_copyright("Jan Owoc") + "# SPDX-FileCopyrightText: 2026-2027 Somebody\n"
    assert header_fields_missing_from(two + _HASH_LICENCE) == []

    no_holder = "# SPDX-FileCopyrightText: 2026-2027\n" + _HASH_LICENCE
    assert header_fields_missing_from(no_holder) == ["SPDX-FileCopyrightText"]
    html_no_holder = "<!-- SPDX-FileCopyrightText: 2026-2027 -->\n" + _HTML_LICENCE
    assert header_fields_missing_from(html_no_holder) == ["SPDX-FileCopyrightText"]
    glued = "# SPDX-FileCopyrightText: 2026-2027Jan Owoc\n" + _HASH_LICENCE
    assert header_fields_missing_from(glued) == ["SPDX-FileCopyrightText"]
    short = "# SPDX-FileCopyrightText: 2026-27 Jan Owoc\n" + _HASH_LICENCE
    assert header_fields_missing_from(short) == ["SPDX-FileCopyrightText"]
    arabic = "# SPDX-FileCopyrightText: 2026-\u0662\u0660\u0662\u0667 Jan Owoc\n" + _HASH_LICENCE
    assert header_fields_missing_from(arabic) == ["SPDX-FileCopyrightText"]
    slash_range = "// SPDX-FileCopyrightText: 2026 - 2027 Jan Owoc\n" + _SLASH_LICENCE
    assert header_fields_missing_from(slash_range, ".js") == []


def test_the_licence_identifier_must_stand_alone() -> None:
    bad = [
        "AGPL-3.0-or-later OR MIT",
        "AGPL-3.0-or-later-only",
        "AGPL-3.0-or-later WITH Classpath-exception-2.0",
    ]
    for identifier in bad:
        text = _hash_copyright("Jan Owoc") + f"# SPDX-License-Identifier: {identifier}\n"
        assert header_fields_missing_from(text) == ["SPDX-License-Identifier"], identifier
    html = _html_copyright("Jan Owoc") + f"<!-- SPDX-License-Identifier: {bad[0]} -->\n"
    assert header_fields_missing_from(html) == ["SPDX-License-Identifier"]
    slash = _slash_copyright("Jan Owoc") + f"// SPDX-License-Identifier: {bad[2]}\n"
    assert header_fields_missing_from(slash, ".js") == ["SPDX-License-Identifier"]

    ok = "AGPL-3.0-or-later"
    html_copyright = _html_copyright("Jan Owoc")
    assert (
        header_fields_missing_from(html_copyright + f"<!-- SPDX-License-Identifier: {ok} -->\n")
        == []
    )
    assert (
        header_fields_missing_from(html_copyright + f"<!-- SPDX-License-Identifier: {ok}-->\n")
        == []
    )
    carriage = _hash_copyright("Jan Owoc") + f"# SPDX-License-Identifier: {ok}\r\n"
    assert header_fields_missing_from(carriage) == []


def test_a_holder_must_begin_with_a_letter() -> None:
    for holder in (
        "- Jan Owoc",
        "\u2013 Jan Owoc",
        "\u2014",
        "2027",
        "2027 2028",
        ".dot Holder",
        "3M Company",
        "_x",
        "\u216b",
        "\u3007",
        "\u00b2nd",
        "\u00bd",
        "\u2460 Holder",
    ):
        line = f"# SPDX-FileCopyrightText: 2026 {holder}\n"
        assert header_fields_missing_from(line + _HASH_LICENCE) == ["SPDX-FileCopyrightText"], line
    for line in (
        "# SPDX-FileCopyrightText: 2026- Jan Owoc\n",
        "# SPDX-FileCopyrightText: 2026-2027 2028\n",
    ):
        assert header_fields_missing_from(line + _HASH_LICENCE) == ["SPDX-FileCopyrightText"], line
    for holder in (
        "Jan Owoc",
        "\u00c9mile Zola",
        "\u674e\u96f7",
        "- 2027 Jan Owoc",
        "\u02bbOkina Holder",
    ):
        line = f"# SPDX-FileCopyrightText: 2026 {holder}\n"
        assert header_fields_missing_from(line + _HASH_LICENCE) == [], line
    later_letters = (
        "# SPDX-FileCopyrightText: 2026 O'Brien Ltd\n",
        "# SPDX-FileCopyrightText: 2026 Jan-Paul Owoc\n",
        "# SPDX-FileCopyrightText: 2026 Acme, Inc.\n",
    )
    for line in later_letters:
        assert header_fields_missing_from(line + _HASH_LICENCE) == [], line
    hyphenated = "// SPDX-FileCopyrightText: 2026 Jan-Paul Owoc\n" + _SLASH_LICENCE
    assert header_fields_missing_from(hyphenated, ".js") == []
    closer = "<!-- SPDX-FileCopyrightText: 2026 Owoc-->\n" + _HTML_LICENCE
    assert header_fields_missing_from(closer) == []
    for holder in ("- Jan Owoc", "3M Company", "2027", "\u216b"):
        slash = f"// SPDX-FileCopyrightText: 2026 {holder}\n" + _SLASH_LICENCE
        assert header_fields_missing_from(slash, ".js") == ["SPDX-FileCopyrightText"], holder


def test_a_copyright_line_separates_the_year_from_the_holder() -> None:
    for line in (
        "# SPDX-FileCopyrightText: 2026Jan Owoc\n",
        "# SPDX-FileCopyrightText: 20261 Jan Owoc\n",
        "# SPDX-FileCopyrightText: \u0662\u0660\u0662\u0666 Jan Owoc\n",
    ):
        assert header_fields_missing_from(line + _HASH_LICENCE) == ["SPDX-FileCopyrightText"], line
    control = "# SPDX-FileCopyrightText: 2026 Jan Owoc\n"
    assert header_fields_missing_from(control + _HASH_LICENCE) == []
    for line in (
        "// SPDX-FileCopyrightText: 2026Jan Owoc\n",
        "// SPDX-FileCopyrightText: \u0662\u0660\u0662\u0666 Jan Owoc\n",
    ):
        assert header_fields_missing_from(line + _SLASH_LICENCE, ".js") == [
            "SPDX-FileCopyrightText"
        ], line


def test_the_licence_line_follows_every_copyright_line() -> None:
    code_between = _hash_copyright("Jan Owoc", "Somebody Else") + "import os\n" + _HASH_LICENCE
    assert header_fields_missing_from(code_between) == ["SPDX-License-Identifier"]

    licence_then_copyright = _hash_copyright("Jan Owoc") + _HASH_LICENCE + _hash_copyright("Else")
    assert header_fields_missing_from(licence_then_copyright) == []


def test_a_header_without_a_licence_line_fails_however_many_holders() -> None:
    assert header_fields_missing_from(_hash_copyright("Jan Owoc", "Somebody Else")) == [
        "SPDX-License-Identifier"
    ]


def test_several_slash_holders_count_in_a_js_file() -> None:
    two = _slash_copyright("Jan Owoc", "Somebody Else") + _SLASH_LICENCE
    assert header_fields_missing_from(two, ".js") == []

    mixed = _hash_copyright("Jan Owoc") + _slash_copyright("Somebody Else") + _SLASH_LICENCE
    assert header_fields_missing_from(mixed, ".js") == [
        "SPDX-FileCopyrightText",
        "SPDX-License-Identifier",
    ]


def test_a_contributor_line_after_frontmatter_counts() -> None:
    frontmatter = "---\nname: x\n---\n\n"
    text = frontmatter + _html_copyright("Jan Owoc", "Somebody Else") + _HTML_LICENCE
    assert header_fields_missing_from(text, ".md") == []


def _single_holder_oracle(text: str, suffix: str = "") -> list[str]:
    """The previous two-line check, run with the current copyright-line and licence checks."""
    opening = header_position(text)[:2]
    first = opening[0] if opening else ""
    second = opening[1] if len(opening) > 1 else ""
    slash = suffix in SLASH_SUFFIXES
    licence_re = SLASH_LICENCE_RE if slash else LICENCE_RE
    absent = []
    if not _is_copyright_line(first, slash):
        absent.append("SPDX-FileCopyrightText")
    if not licence_re.match(second):
        absent.append("SPDX-License-Identifier")
    return absent


def _is_comparable_with_the_oracle(text: str, suffix: str = "") -> bool:
    """Whether the leading copyright run of ``text`` has at most one line."""
    slash = suffix in SLASH_SUFFIXES
    opening = header_position(text)
    return not (
        len(opening) > 1
        and _is_copyright_line(opening[0], slash)
        and _is_copyright_line(opening[1], slash)
    )


def test_the_oracle_comparison_skips_multi_holder_headers() -> None:
    one = _hash_copyright("Jan Owoc") + _HASH_LICENCE
    two = _hash_copyright("Jan Owoc", "Somebody Else") + _HASH_LICENCE
    assert _is_comparable_with_the_oracle(one)
    assert _is_comparable_with_the_oracle("")
    assert _is_comparable_with_the_oracle(_hash_copyright("Jan Owoc", "\u216b") + _HASH_LICENCE)
    assert _is_comparable_with_the_oracle(_hash_copyright("\u216b", "Jan Owoc") + _HASH_LICENCE)
    assert not _is_comparable_with_the_oracle(two)
    assert not _is_comparable_with_the_oracle(
        _slash_copyright("Jan Owoc", "Somebody Else") + _SLASH_LICENCE, ".js"
    )
    assert header_fields_missing_from(two) != _single_holder_oracle(two), (
        "The two-holder header is skipped because the old rule does not accept it."
    )


def _compare_with_the_oracle(
    files: list[tuple[str, str, str]],
) -> tuple[int, list[str], list[str]]:
    """Compare ``(path, text, suffix)`` entries; return the number compared and the paths skipped and mismatched."""
    skipped: list[str] = []
    mismatches: list[str] = []
    compared = 0
    for path, text, suffix in files:
        if not _is_comparable_with_the_oracle(text, suffix):
            skipped.append(path)
            continue
        compared += 1
        if header_fields_missing_from(text, suffix) != _single_holder_oracle(text, suffix):
            mismatches.append(path)
    return compared, skipped, mismatches


def test_the_oracle_comparison_leaves_a_multi_holder_file_out() -> None:
    one = _hash_copyright("Jan Owoc") + _HASH_LICENCE
    two = _hash_copyright("Jan Owoc", "Somebody Else") + _HASH_LICENCE
    result = _compare_with_the_oracle([("one.py", one, ".py"), ("two.py", two, ".py")])
    assert result == (1, ["two.py"], [])


def test_new_rule_matches_the_old_on_single_holder_headers() -> None:
    files = [
        (path, (REPO_ROOT / path).read_text(encoding="utf-8"), Path(path).suffix)
        for path in tracked_files()
        if is_in_scope(path)
    ]
    compared, skipped, mismatches = _compare_with_the_oracle(files)
    assert compared >= 200, f"Only {compared} tracked files were compared; skipped: {skipped}"
    assert not mismatches, mismatches

    corpus: list[tuple[str, str]] = []
    frontmatter = "---\nname: x\n---\n\n"
    openers = (
        (
            "# SPDX-FileCopyrightText: 2026 Jan Owoc\n",
            _HASH_LICENCE,
            "# SPDX-FileCopyrightText: 2026\n",
        ),
        (
            "<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->\n",
            _HTML_LICENCE,
            "<!-- SPDX-FileCopyrightText: 2026 -->\n",
        ),
        (
            "// SPDX-FileCopyrightText: 2026 Jan Owoc\n",
            _SLASH_LICENCE,
            "// SPDX-FileCopyrightText: 2026\n",
        ),
    )
    for suffix in ("", ".py", ".md", ".js", ".mjs"):
        for copyright_line, licence_line, bare in openers:
            for text in (
                "",
                "\n\n",
                licence_line,
                licence_line + copyright_line,
                copyright_line,
                copyright_line + licence_line,
                "\n\n" + copyright_line + licence_line,
                frontmatter + copyright_line + licence_line,
                "---\nname: x\n" + copyright_line + licence_line,
                "import os\n" + copyright_line + licence_line,
                copyright_line + "import os\n" + licence_line,
                bare + licence_line,
                bare,
            ):
                corpus.append((text, suffix))
    assert corpus, "The synthetic corpus is empty."
    for text, suffix in corpus:
        assert header_fields_missing_from(text, suffix) == _single_holder_oracle(text, suffix), (
            f"suffix={suffix!r} text={text!r}"
        )


@pytest.mark.usefixtures("isolated_git_environment")
def test_the_listing_keeps_unusual_names_whole(tmp_path: Path) -> None:
    names = [
        "plain",
        "a b",
        "é",
        os.fsdecode(b"\xff"),
        'quo"te',
        "back\\slash",
        "next\x85line",
        "line\u2028sep",
    ]
    for name in names:
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "--force", "."], cwd=tmp_path, check=True, capture_output=True)

    assert tracked_files(tmp_path) == sorted(names)
