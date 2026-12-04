# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""`.github/scripts/check_contribution.py` and `.github/workflows/contribution.yml` (#145).

The script is tested against scratch repositories under ``tmp_path`` with a synthetic list of
maintainers; only ``test_the_repository_list_loads`` reads the real list. The expected failure
lines are written out here from the message formats set in the design of #145.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_contribution.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "contribution.yml"

SYNTHETIC_LIST = """\
[[maintainer]]
login = "Synth-Maint"
names = ["Synth Maintainer", "synth-maint"]
emails = ["maint@synthetic.invalid"]

[[bot]]
login = "synth-bot[bot]"
names = ["synth-bot[bot]"]
emails = ["bot@synthetic.invalid", "bot-support@synthetic.invalid"]
"""

DEV = ("Dev One", "dev@synthetic.invalid")
MAINT = ("Synth Maintainer", "maint@synthetic.invalid")
OUTSIDER = "stranger"
HEADING = "Changes under params/ or tests/golden/cases/ for the maintainer to confirm:"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("northplan_check_contribution", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def signed(subject: str, who: tuple[str, str] = DEV) -> str:
    return f"{subject}\n\nSigned-off-by: {who[0]} <{who[1]}>\n"


def git(repo: Path, *args: str, who: tuple[str, str] = DEV) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": who[0],
        "GIT_AUTHOR_EMAIL": who[1],
        "GIT_COMMITTER_NAME": "Committer",
        "GIT_COMMITTER_EMAIL": "committer@synthetic.invalid",
    }
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    return done.stdout.strip()


def write(repo: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def commit(
    repo: Path,
    message: str | None = None,
    files: dict[str, str] | None = None,
    who: tuple[str, str] = DEV,
    remove: tuple[str, ...] = (),
) -> str:
    write(repo, files or {})
    for name in remove:
        (repo / name).unlink()
    git(repo, "add", "-A", who=who)
    git(repo, "commit", "--allow-empty", "-m", message or signed("change", who), who=who)
    return git(repo, "rev-parse", "HEAD")


def tip(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    request.getfixturevalue("isolated_git_environment")
    path = tmp_path / "scratch"
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    commit(
        path,
        signed("root"),
        {
            "params/a.yaml": "a: 1\n",
            "params/b.yaml": "b: 1\n",
            "tests/golden/cases/g.yaml": "g: 1\n",
            "other/x.yaml": "x: 1\n",
            "readme.txt": "r\n",
        },
    )
    return path


@pytest.fixture
def list_path(tmp_path: Path) -> Path:
    path = tmp_path / "maintainers.toml"
    path.write_text(SYNTHETIC_LIST, encoding="utf-8")
    return path


class Result:
    """What ``main`` printed: ``lines`` are those between the stop-commands markers."""

    def __init__(self, code: int, out: str, err: str, summary: str | None) -> None:
        self.code = code
        self.out = out
        self.err = err
        self.summary = summary
        self.token, self.lines = split_markers(out)


def split_markers(out: str) -> tuple[str | None, list[str]]:
    """The token and the lines between the markers; ``(None, [])`` for no output at all."""
    if out == "":
        return None, []
    raw = out.splitlines()
    first = re.fullmatch(r"::stop-commands::([0-9a-f]{32})", raw[0])
    assert first, raw[0]
    assert raw[-1] == f"::{first[1]}::"
    assert out.endswith("\n")
    return first[1], raw[1:-1]


@pytest.fixture
def run(
    repo: Path,
    list_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

    def go(base: str, head: str | None = None, opener: str = OUTSIDER) -> Result:
        code = script.main(
            [
                "--base",
                base,
                "--head",
                head or tip(repo),
                "--opener",
                opener,
                "--list",
                str(list_path),
                "--repo",
                str(repo),
            ]
        )
        captured = capsys.readouterr()
        assert captured.err == ""
        text = summary_file.read_text(encoding="utf-8") if summary_file.exists() else None
        return Result(code, captured.out, captured.err, text)

    return go


def branch(repo: Path) -> str:
    """Start the pull request's branch at the current tip; return the base."""
    base = tip(repo)
    git(repo, "checkout", "-q", "-b", "pr")
    return base


def sign_off_line(sha: str, who: tuple[str, str] = DEV) -> str:
    return (
        f"sign-off: {sha} has no Signed-off-by trailer matching its author {who[0]!r} <{who[1]!r}>"
    )


def author_line(sha: str, who: tuple[str, str]) -> str:
    return (
        f"identity: {sha} names a maintainer or project bot as its author {who[0]!r} <{who[1]!r}>"
    )


def value_line(sha: str, value: str) -> str:
    return f"identity: {sha} names a maintainer or project bot in Signed-off-by: {value!r}"


# --- list loading ---------------------------------------------------------------------------


def test_the_repository_list_loads() -> None:
    listing = script.load_list(REPO_ROOT / ".github" / "maintainers.toml")
    assert listing.logins == {"janowoc", "dependabot[bot]"}
    assert {
        "110566322+janowoc@users.noreply.github.com",
        "49699333+dependabot[bot]@users.noreply.github.com",
        "support@github.com",
    } <= listing.emails


ENTRY = 'login = "a"\nnames = ["A"]\nemails = ["a@x"]\n'
MALFORMED = {
    "not toml": ("this is = = not toml", "is not valid TOML"),
    "other top-level key": ('owner = "x"\n' + SYNTHETIC_LIST, "unknown top-level keys"),
    "maintainer not an array of tables": ('maintainer = "a"\n', "must be an array of tables"),
    "missing key": (
        '[[maintainer]]\nlogin = "a"\nnames = ["A"]\n',
        "is missing the keys ['emails']",
    ),
    "extra key": (f'[[maintainer]]\n{ENTRY}note = "n"\n', "keys that are not allowed: ['note']"),
    "login not a string": (
        '[[maintainer]]\nlogin = 3\nnames = ["A"]\nemails = ["a@x"]\n',
        "login must be a string",
    ),
    "empty login": (
        '[[maintainer]]\nlogin = ""\nnames = ["A"]\nemails = ["a@x"]\n',
        "login must not be empty",
    ),
    "names not an array": (
        '[[maintainer]]\nlogin = "a"\nnames = "A"\nemails = ["a@x"]\n',
        "names must be an array",
    ),
    "emails not an array": (
        '[[bot]]\nlogin = "a"\nnames = ["A"]\nemails = "a@x"\n',
        "emails must be an array",
    ),
    "empty names": (
        '[[maintainer]]\nlogin = "a"\nnames = []\nemails = ["a@x"]\n',
        "names must not be empty",
    ),
    "non-string in names": (
        '[[maintainer]]\nlogin = "a"\nnames = ["A", 3]\nemails = ["a@x"]\n',
        "names must contain only strings",
    ),
    "empty string in emails": (
        '[[bot]]\nlogin = "a"\nnames = ["A"]\nemails = ["a@x", ""]\n',
        "emails must not contain an empty string",
    ),
    "no entries": ("", "has no entries"),
    "integer over the digit limit": ("a = " + "1" * 5000, "is not valid TOML"),
    "deeply nested array": ("a = " + "[" * 1000 + "]" * 1000, "is not valid TOML"),
    "maintainer an array of integers": ("maintainer = [1]\n", "must be an array of tables"),
    "maintainer an array of strings": ('maintainer = ["a"]\n', "must be an array of tables"),
}


@pytest.mark.parametrize(("text", "fragment"), MALFORMED.values(), ids=MALFORMED.keys())
def test_the_list_refuses_each_malformed_shape(text: str, fragment: str, tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(script.CheckError, match=re.escape(fragment)):
        script.load_list(path)


def test_a_list_that_is_not_utf8_is_refused_as_invalid(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_bytes(b"\xff")
    with pytest.raises(script.CheckError, match="is not valid TOML") as excinfo:
        script.load_list(path)
    assert isinstance(excinfo.value.__cause__, UnicodeDecodeError)


def test_an_integer_over_the_digit_limit_is_refused_as_invalid(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("a = " + "1" * 5000, encoding="utf-8")
    with pytest.raises(script.CheckError, match="is not valid TOML") as excinfo:
        script.load_list(path)
    cause = excinfo.value.__cause__
    assert isinstance(cause, ValueError)
    assert not isinstance(cause, tomllib.TOMLDecodeError)


def test_a_deeply_nested_list_is_refused_as_invalid(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("a = " + "[" * 1000 + "]" * 1000, encoding="utf-8")
    with pytest.raises(script.CheckError, match="is not valid TOML") as excinfo:
        script.load_list(path)
    assert isinstance(excinfo.value.__cause__, RecursionError)


def test_a_failed_git_call_names_the_subcommand_and_escapes_stderr() -> None:
    done = subprocess.CompletedProcess([], 1, b"", b"x\n::y")
    error = script._failed(("--literal-pathspecs", "diff-tree", "--root"), done)
    assert str(error) == "git diff-tree failed: 'x\\n::y'"


def test_a_missing_list_is_refused(tmp_path: Path) -> None:
    with pytest.raises(script.CheckError, match="cannot read the list"):
        script.load_list(tmp_path / "absent.toml")


def test_a_malformed_list_exits_2_with_its_message_on_a_valid_repository(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("", encoding="utf-8")
    good = tip(repo)
    code = script.main(
        [
            *(
                "--base",
                good,
                "--head",
                good,
                "--opener",
                "x",
                "--list",
                str(bad),
                "--repo",
                str(repo),
            )
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err == ""
    assert split_markers(captured.out)[1] == ["error: the list has no entries"]


# --- who is from outside --------------------------------------------------------------------


def test_an_opener_on_the_list_is_not_outside_in_any_case(list_path: Path) -> None:
    listing = script.load_list(list_path)
    assert not script.is_outside(listing, "synth-maint")
    assert not script.is_outside(listing, "SYNTH-MAINT")
    assert not script.is_outside(listing, "Synth-Bot[BOT]")


def test_an_opener_not_on_the_list_is_outside(list_path: Path) -> None:
    assert script.is_outside(script.load_list(list_path), "stranger")


# --- sign-off -------------------------------------------------------------------------------


def test_a_matching_sign_off_passes(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo)
    result = run(base)
    assert (result.code, result.out) == (0, "")


def test_a_missing_sign_off_fails(repo: Path, run) -> None:
    base = branch(repo)
    sha = commit(repo, "no trailer\n")
    result = run(base)
    assert (result.code, result.lines) == (1, [sign_off_line(sha)])


def test_a_sign_off_with_another_name_fails(repo: Path, run) -> None:
    base = branch(repo)
    sha = commit(repo, signed("c", ("Other Name", DEV[1])))
    assert run(base).lines == [sign_off_line(sha)]


def test_a_sign_off_with_another_email_fails(repo: Path, run) -> None:
    base = branch(repo)
    sha = commit(repo, signed("c", (DEV[0], "other@synthetic.invalid")))
    assert run(base).lines == [sign_off_line(sha)]


def test_a_sign_off_whose_email_differs_only_in_case_passes(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, signed("c", (DEV[0], DEV[1].upper())))
    result = run(base)
    assert (result.code, result.out) == (0, "")


def test_a_sign_off_whose_name_differs_only_in_case_fails(repo: Path, run) -> None:
    base = branch(repo)
    sha = commit(repo, signed("c", (DEV[0].lower(), DEV[1])))
    assert run(base).lines == [sign_off_line(sha)]


def test_a_sign_off_outside_the_final_trailer_block_fails(repo: Path, run) -> None:
    base = branch(repo)
    sha = commit(repo, signed("c") + "\nmore prose after the trailer\n")
    assert run(base).lines == [sign_off_line(sha)]


def test_a_folded_sign_off_passes(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, f"c\n\nSigned-off-by: {DEV[0]}\n <{DEV[1]}>\n")
    result = run(base)
    assert (result.code, result.out) == (0, "")


def test_one_matching_sign_off_among_several_passes(repo: Path, run) -> None:
    base = branch(repo)
    commit(
        repo,
        "c\n\nSigned-off-by: Someone Else <else@synthetic.invalid>\n"
        f"Signed-off-by: {DEV[0]} <{DEV[1]}>\n"
        "Signed-off-by: Third Person <third@synthetic.invalid>\n",
    )
    result = run(base)
    assert (result.code, result.out) == (0, "")


def _merge_scenario(repo: Path, merge_message: str) -> tuple[str, str]:
    base = branch(repo)
    commit(repo, signed("on pr"))
    git(repo, "checkout", "-q", "-b", "side", base)
    commit(repo, signed("on side"), {"side.txt": "s\n"})
    git(repo, "checkout", "-q", "pr")
    git(repo, "merge", "--no-ff", "-m", merge_message, "side")
    return base, tip(repo)


def test_a_merge_commit_without_sign_off_fails(repo: Path, run) -> None:
    base, head = _merge_scenario(repo, "merge side\n")
    assert run(base).lines == [sign_off_line(head)]


def test_a_signed_off_merge_commit_passes(repo: Path, run) -> None:
    base, _ = _merge_scenario(repo, signed("merge side"))
    result = run(base)
    assert (result.code, result.out) == (0, "")


def test_a_mailmap_does_not_change_the_author_checked(repo: Path, run) -> None:
    base = branch(repo)
    other = ("Other Name", "other@synthetic.invalid")
    sha = commit(
        repo,
        signed("c", other),
        {".mailmap": f"{other[0]} <{other[1]}> <{DEV[1]}>\n"},
    )
    assert run(base).lines == [sign_off_line(sha)]


def test_a_listed_author_needs_no_sign_off(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, "no trailer\n", who=("Whoever", MAINT[1].upper()))
    result = run(base, opener="synth-maint")
    assert (result.code, result.out) == (0, "")


def test_an_unlisted_author_needs_a_sign_off(repo: Path, run) -> None:
    base = branch(repo)
    sha = commit(repo, "no trailer\n")
    result = run(base, opener="synth-maint")
    assert (result.code, result.lines) == (1, [sign_off_line(sha)])


def test_an_unlisted_author_with_a_sign_off_passes(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo)
    result = run(base, opener="synth-maint")
    assert (result.code, result.out) == (0, "")


# --- claimed identity -----------------------------------------------------------------------


def test_an_author_with_a_listed_name_fails(repo: Path, run) -> None:
    who = ("SYNTH MAINTAINER", "other@synthetic.invalid")
    base = branch(repo)
    sha = commit(repo, signed("c", who), who=who)
    # The commit's own sign-off carries the same listed name or email, so it is a claim too.
    assert run(base).lines == [
        author_line(sha, who),
        value_line(sha, f"{who[0]} <{who[1]}>"),
    ]


def test_an_author_with_a_listed_email_fails(repo: Path, run) -> None:
    who = ("Somebody Else", MAINT[1].upper())
    base = branch(repo)
    sha = commit(repo, signed("c", who), who=who)
    # The commit's own sign-off carries the same listed name or email, so it is a claim too.
    assert run(base).lines == [
        author_line(sha, who),
        value_line(sha, f"{who[0]} <{who[1]}>"),
    ]


def test_a_sign_off_with_a_listed_name_fails(repo: Path, run) -> None:
    value = "synth maintainer <someone@synthetic.invalid>"
    base = branch(repo)
    sha = commit(repo, signed("c") + f"Signed-off-by: {value}\n")
    assert run(base).lines == [value_line(sha, value)]


def test_a_sign_off_with_a_listed_email_fails(repo: Path, run) -> None:
    value = "Someone Else <BOT@synthetic.invalid>"
    base = branch(repo)
    sha = commit(repo, signed("c") + f"Signed-off-by: {value}\n")
    assert run(base).lines == [value_line(sha, value)]


@pytest.mark.parametrize(
    "value", ["synth-maint", "SYNTH-BOT[bot]", "maint@synthetic.invalid", "BOT@synthetic.invalid"]
)
def test_a_sign_off_that_is_only_a_listed_name_or_email_fails(repo: Path, run, value: str) -> None:
    base = branch(repo)
    sha = commit(repo, signed("c") + f"Signed-off-by: {value}\n")
    assert run(base).lines == [value_line(sha, value)]


@pytest.mark.parametrize(
    "value",
    [
        "Someone<maint@synthetic.invalid>",
        "Someone Else <maint@synthetic.invalid> (maintainer)",
        "<maint@synthetic.invalid>",
        "Someone Else < MAINT@synthetic.invalid >",
        "Synth Maintainer <other@synthetic.invalid>",
        "synth-maint<other@synthetic.invalid>",
    ],
)
def test_a_sign_off_that_spells_a_listed_identity_another_way_fails(
    repo: Path, run, value: str
) -> None:
    base = branch(repo)
    sha = commit(repo, signed("c") + f"Signed-off-by: {value}\n")
    assert run(base).lines == [value_line(sha, value)]


@pytest.mark.parametrize(
    "value",
    [
        "a bare unlisted name",
        "Third Person <third@synthetic.invalid>",
        "Someone <xmaint@synthetic.invalid>",
        "Someone <maint@synthetic.invalid.x>",
        "Synth Maintainerson <third@synthetic.invalid>",
        "Not synth-maint <third@synthetic.invalid>",
        "xmaint@synthetic.invalid",
    ],
)
def test_a_sign_off_that_names_no_listed_identity_is_not_a_claim(
    repo: Path, run, value: str
) -> None:
    base = branch(repo)
    commit(repo, signed("c") + f"Signed-off-by: {value}\n")
    result = run(base)
    assert (result.code, result.out) == (0, "")


def test_claims_are_not_checked_when_the_pull_request_is_not_from_outside(repo: Path, run) -> None:
    base = branch(repo)
    commit(
        repo,
        "c\n\nSigned-off-by: synth-bot[bot] <bot@synthetic.invalid>\n",
        who=MAINT,
    )
    result = run(base, opener="synth-maint")
    assert (result.code, result.out) == (0, "")


def test_an_unlisted_author_and_sign_offs_pass_in_a_pull_request_from_outside(
    repo: Path, run
) -> None:
    base = branch(repo)
    commit(repo, signed("c") + "Signed-off-by: Third Person <third@synthetic.invalid>\n")
    result = run(base)
    assert (result.code, result.out) == (0, "")


# --- protected paths ------------------------------------------------------------------------


def test_an_added_file_under_params_fails(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, files={"params/new.yaml": "n: 1\n"})
    result = run(base)
    assert (result.code, result.lines) == (1, ["protected path: A 'params/new.yaml'"])


def test_a_changed_file_under_params_fails(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, files={"params/a.yaml": "a: 2\n"})
    assert run(base).lines == ["protected path: M 'params/a.yaml'"]


def test_a_deleted_file_under_params_fails(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, remove=("params/a.yaml",))
    assert run(base).lines == ["protected path: D 'params/a.yaml'"]


def test_a_change_under_golden_cases_fails(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, files={"tests/golden/cases/g.yaml": "g: 2\n"})
    assert run(base).lines == ["protected path: M 'tests/golden/cases/g.yaml'"]


def test_a_file_renamed_out_of_params_shows_as_deleted(repo: Path, run) -> None:
    base = branch(repo)
    git(repo, "mv", "params/a.yaml", "other/a.yaml")
    commit(repo)
    assert run(base).lines == ["protected path: D 'params/a.yaml'"]


def test_a_file_renamed_into_params_shows_as_added(repo: Path, run) -> None:
    base = branch(repo)
    git(repo, "mv", "other/x.yaml", "params/x.yaml")
    commit(repo)
    assert run(base).lines == ["protected path: A 'params/x.yaml'"]


def test_paths_beside_the_protected_ones_pass(repo: Path, run) -> None:
    base = branch(repo)
    commit(
        repo,
        files={
            "paramsx/a.yaml": "a: 1\n",
            "tests/golden/test_x.py": "x = 1\n",
            "tests/golden/casesx/a.yaml": "a: 1\n",
            "x/params/a.yaml": "a: 1\n",
        },
    )
    result = run(base)
    assert (result.code, result.out) == (0, "")


def test_a_change_reverted_within_the_pull_request_passes(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, files={"params/a.yaml": "a: 2\n"})
    commit(repo, files={"params/a.yaml": "a: 1\n"})
    result = run(base)
    assert (result.code, result.out) == (0, "")


def test_a_params_change_brought_in_by_merging_main_passes(repo: Path, run) -> None:
    git(repo, "checkout", "-q", "-b", "pr")
    commit(repo, signed("on pr"), {"mine.txt": "m\n"})
    git(repo, "checkout", "-q", "main")
    commit(repo, signed("on main"), {"params/new.yaml": "n: 1\n"})
    newer = tip(repo)
    git(repo, "checkout", "-q", "pr")
    git(repo, "merge", "--no-ff", "-m", signed("merge main"), "main")
    result = run(newer)
    assert (result.code, result.out) == (0, "")


def test_a_file_renamed_within_params_shows_as_deleted_and_added(repo: Path, run) -> None:
    base = branch(repo)
    git(repo, "mv", "params/a.yaml", "params/z.yaml")
    commit(repo)
    assert run(base).lines == [
        "protected path: D 'params/a.yaml'",
        "protected path: A 'params/z.yaml'",
    ]


def test_a_params_change_on_the_base_after_the_branch_point_is_not_the_pull_requests(
    repo: Path, run
) -> None:
    git(repo, "checkout", "-q", "-b", "pr")
    commit(repo, signed("on pr"), {"mine.txt": "m\n"})
    git(repo, "checkout", "-q", "main")
    commit(repo, signed("on main"), {"params/a.yaml": "a: 2\n", "params/new.yaml": "n: 1\n"})
    newer = tip(repo)
    git(repo, "checkout", "-q", "pr")
    result = run(newer)
    assert (result.code, result.out) == (0, "")


def test_a_protected_path_with_a_newline_is_printed_escaped(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, files={"params/first\nsecond.yaml": "n: 1\n"})
    result = run(base)
    assert result.code == 1
    assert result.lines == ["protected path: A 'params/first\\nsecond.yaml'"]
    assert not any(line.startswith("second.yaml") for line in result.lines)


def test_an_author_name_with_quotes_is_printed_as_its_repr(repo: Path, run) -> None:
    who = ("Dev 'Quote' One", "dev@synthetic.invalid")
    base = branch(repo)
    sha = commit(repo, "no trailer\n", who=who)
    assert run(base).lines == [sign_off_line(sha, who)]


def test_protected_changes_are_listed_not_failed(repo: Path, run) -> None:
    base = branch(repo)
    e1 = commit(repo, signed("edit a"), {"params/a.yaml": "a: 2\n"})
    git(repo, "mv", "params/b.yaml", "other/b.yaml")
    e2 = commit(repo, signed("move b out"))
    git(repo, "checkout", "-q", "-b", "side", base)
    m1 = commit(repo, signed("main adds new"), {"params/new.yaml": "n: 1\n"})
    git(repo, "checkout", "-q", "-b", "side2", base)
    s1 = commit(repo, signed("side work"), {"side.txt": "s\n"})
    git(repo, "checkout", "-q", "pr")
    git(repo, "merge", "--no-ff", "-m", signed("merge new"), "side")
    clean_merge = tip(repo)
    git(repo, "merge", "-s", "ours", "--no-commit", "side2")
    write(repo, {"params/c.yaml": "c: 1\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-m", signed("ours merge adding c"))
    ours_merge = tip(repo)
    result = run(base, opener="synth-maint")
    assert (result.code, result.out) == (0, "")
    assert clean_merge not in (result.summary or "")
    assert result.summary == (
        f"\n{HEADING}\n"
        f"- M 'params/a.yaml': {e1}\n"
        f"- D 'params/b.yaml': {e2}\n"
        f"- A 'params/c.yaml': {ours_merge}\n"
        f"- A 'params/new.yaml': {m1}\n"
    )
    assert s1 not in result.summary


def test_a_root_commit_merged_from_another_history_is_listed(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, signed("on pr"), {"mine.txt": "m\n"})
    git(repo, "checkout", "-q", "--orphan", "side")
    git(repo, "rm", "-rf", "-q", ".")
    root = commit(repo, signed("a history of its own"), {"params/r.yaml": "r: 1\n"})
    git(repo, "checkout", "-q", "pr")
    git(repo, "merge", "--allow-unrelated-histories", "-m", signed("merge it"), "side")
    result = run(base, opener="synth-maint")
    assert (result.code, result.out) == (0, "")
    assert result.summary == f"\n{HEADING}\n- A 'params/r.yaml': {root}\n"


def test_a_protected_path_with_glob_characters_is_matched_literally(repo: Path, run) -> None:
    base = branch(repo)
    glob_file = commit(repo, signed("add the glob-named file"), {"params/[ab].yaml": "g: 1\n"})
    plain = commit(repo, signed("edit a"), {"params/a.yaml": "a: 2\n"})
    result = run(base, opener="synth-maint")
    assert result.code == 0
    assert result.summary == (
        f"\n{HEADING}\n- A 'params/[ab].yaml': {glob_file}\n- M 'params/a.yaml': {plain}\n"
    )


def test_a_file_named_after_a_commit_does_not_make_the_revision_ambiguous(repo: Path, run) -> None:
    base = branch(repo)
    first = commit(repo, "no trailer\n")
    commit(repo, files={first: "a file named like the commit before it\n"})
    result = run(base)
    assert (result.code, result.lines) == (1, [sign_off_line(first)])


def test_a_file_no_commit_touches_is_said_so(tmp_path: Path) -> None:
    lines = script.summary_lines(tmp_path, [], [("A", "params/x.yaml")])
    assert lines == [HEADING, "- A 'params/x.yaml': no commit in the pull request touches it"]


@pytest.mark.parametrize("email", [MAINT[1], MAINT[1].upper()])
def test_protected_changes_are_not_listed_without_a_checked_commit(
    repo: Path, run, email: str
) -> None:
    base = branch(repo)
    commit(repo, "no trailer\n", {"params/a.yaml": "a: 2\n"}, who=(MAINT[0], email))
    result = run(base, opener="synth-maint")
    assert (result.code, result.out) == (0, "")
    assert result.summary is None


# --- plumbing -------------------------------------------------------------------------------


def test_an_empty_pull_request_passes(repo: Path, run) -> None:
    result = run(tip(repo), tip(repo))
    assert (result.code, result.out) == (0, "")


def test_unrelated_histories_exit_2(repo: Path, run) -> None:
    base = tip(repo)
    git(repo, "checkout", "-q", "--orphan", "unrelated")
    head = commit(repo, signed("unrelated root"))
    result = run(base, head)
    assert (result.code, result.lines) == (2, [f"error: no merge base between {base} and {head}"])


@pytest.mark.parametrize("which", ["base", "head"])
def test_a_sha_that_is_not_a_commit_exits_2(repo: Path, run, which: str) -> None:
    good = tip(repo)
    missing = "0" * 40
    result = run(missing, good) if which == "base" else run(good, missing)
    assert (result.code, result.lines) == (2, [f"error: {missing!r} names no commit"])


def test_the_summary_is_appended_when_github_step_summary_is_set(repo: Path, run, tmp_path) -> None:
    summary_file = tmp_path / "summary.md"
    summary_file.write_text("earlier\n", encoding="utf-8")
    base = branch(repo)
    sha = commit(repo, "no trailer\n")
    result = run(base)
    assert result.summary == (
        f"earlier\n- sign-off: {sha} has no Signed-off-by trailer matching its author "
        "'Dev One' &lt;'dev@synthetic.invalid'&gt;\n"
    )


def test_nothing_is_written_when_github_step_summary_is_unset(
    repo: Path,
    list_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    base = branch(repo)
    sha = commit(repo, "no trailer\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    code = script.main(
        [
            *("--base", base, "--head", sha, "--opener", OUTSIDER),
            *("--list", str(list_path), "--repo", str(repo)),
        ]
    )
    assert code == 1
    assert split_markers(capsys.readouterr().out)[1] == [sign_off_line(sha)]
    assert list(elsewhere.iterdir()) == []


# --- the step summary is escaped ----------------------------------------------------------


def test_html_in_a_sign_off_value_is_escaped_in_the_summary_and_raw_on_stdout(
    repo: Path, run
) -> None:
    # Git strips angle brackets from an author name, so the markup comes in a sign-off value.
    value = "synth-maint <details><summary>ok</summary>"
    base = branch(repo)
    sha = commit(repo, signed("c") + f"Signed-off-by: {value}\n")
    result = run(base)
    assert result.lines == [value_line(sha, value)]
    assert "<details>" in result.out
    assert result.summary is not None
    assert "&lt;details&gt;&lt;summary&gt;ok&lt;/summary&gt;" in result.summary
    assert "<details>" not in result.summary


def test_an_ampersand_in_an_author_name_is_escaped_in_the_summary(repo: Path, run) -> None:
    who = ("Dev & One", DEV[1])
    base = branch(repo)
    sha = commit(repo, "no trailer\n", who=who)
    result = run(base)
    assert "'Dev & One'" in result.out
    assert result.summary is not None
    assert "'Dev &amp; One'" in result.summary
    assert sha in result.summary


def test_an_angle_bracket_is_not_double_escaped(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, signed("c") + "Signed-off-by: synth-maint <x\n")
    result = run(base)
    assert result.summary is not None
    assert "'synth-maint &lt;x'" in result.summary
    assert "&amp;lt;" not in result.summary


def test_a_protected_path_with_angle_brackets_is_escaped_in_the_listing(repo: Path, run) -> None:
    base = branch(repo)
    sha = commit(repo, signed("add"), {"params/<x>.yaml": "x: 1\n"})
    result = run(base, opener="synth-maint")
    assert result.code == 0
    assert result.summary == f"\n{HEADING}\n- A 'params/&lt;x&gt;.yaml': {sha}\n"


# --- workflow commands in the output -----------------------------------------------------------


def _inside_markers(result: Result, needle: str) -> None:
    raw = result.out.splitlines()
    hits = [i for i, line in enumerate(raw) if needle in line]
    assert hits
    assert all(0 < i < len(raw) - 1 for i in hits)


def test_a_workflow_command_in_a_name_appears_only_between_the_markers(repo: Path, run) -> None:
    who = ("Dev ##[group]x", DEV[1])
    base = branch(repo)
    sha = commit(repo, "no trailer\n", who=who)
    result = run(base)
    assert result.lines == [sign_off_line(sha, who)]
    _inside_markers(result, "##[group]")


def test_a_workflow_command_in_a_path_appears_only_between_the_markers(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, files={"params/::warning::x.yaml": "n: 1\n"})
    result = run(base)
    assert result.lines == ["protected path: A 'params/::warning::x.yaml'"]
    _inside_markers(result, "::warning::")


def test_the_markers_carry_one_random_token_per_run(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo, "no trailer\n")
    first, second = run(base), run(base)
    assert first.token and second.token
    assert re.fullmatch(r"[0-9a-f]{32}", first.token)
    assert re.fullmatch(r"[0-9a-f]{32}", second.token)
    assert first.token != second.token


def test_an_error_is_printed_between_the_markers_on_stdout(run) -> None:
    result = run("0" * 40)
    assert result.code == 2
    assert result.token is not None
    assert result.err == ""
    assert result.lines == [f"error: {'0' * 40!r} names no commit"]


def test_a_clean_pass_prints_nothing(repo: Path, run) -> None:
    base = branch(repo)
    commit(repo)
    result = run(base)
    assert (result.code, result.out, result.token) == (0, "", None)


# --- the workflow ---------------------------------------------------------------------------


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    return _workflow()["jobs"]["check"]["steps"]


def test_the_workflow_runs_on_pull_request_only() -> None:
    assert list(_workflow()[True]) == ["pull_request"]


def test_the_workflow_token_is_read_only() -> None:
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in workflow["jobs"]["check"]


def test_the_checkout_fetches_all_history_without_credentials() -> None:
    checkout = next(s for s in _steps() if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}


def test_no_run_script_interpolates_an_expression() -> None:
    runs = [s["run"] for s in _steps() if "run" in s]
    assert runs
    assert not any("${{" in run for run in runs)


def test_the_workflow_runs_the_script_on_the_merge_parents() -> None:
    steps = [s for s in _steps() if "run" in s]
    assert len(steps) == 1
    step = steps[0]
    for text in (
        ".github/scripts/check_contribution.py",
        'base="$(git rev-parse HEAD^1)"',
        'head="$(git rev-parse HEAD^2)"',
        '--base "$base"',
        '--head "$head"',
        '--opener "$OPENER"',
    ):
        assert text in step["run"]
    assert step["env"] == {"OPENER": "${{ github.event.pull_request.user.login }}"}
