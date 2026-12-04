# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check a pull request against the sign-off, identity and protected-path rules of CONTRIBUTING.md.

Usage: ``python3 check_contribution.py --base SHA --head SHA --opener LOGIN [--list PATH]
[--repo PATH]``. Standard library only. ``--repo`` defaults to the current directory and
``--list`` to ``<repo>/.github/maintainers.toml``, a TOML file of ``[[maintainer]]`` and
``[[bot]]`` tables, each with a non-empty string ``login`` and non-empty arrays of non-empty
strings ``names`` and ``emails`` and no other key; at least one entry is required.

A pull request is from outside unless its opener's login, case-folded, is listed. The commits
checked are those of ``git rev-list --topo-order --reverse base..head``, merge commits
included, by author only (``%an`` and ``%ae``, so a ``.mailmap`` changes nothing).

Failures, one stdout line each:

* ``sign-off``: a checked commit has no ``Signed-off-by`` trailer (as git reads the final
  trailer block, folded lines unfolded) whose name equals the author's name exactly and whose
  email equals the author's email ignoring case. In a pull request from outside every commit
  is checked; otherwise a commit is checked when its author email is not listed.
* ``identity``: in a pull request from outside, a commit whose author name or email is
  listed, or a ``Signed-off-by`` value that claims a listed identity: the text before its
  first ``<`` (the whole value if it has none) equals a listed name, or the inside of any
  ``<...>`` group, or the whole value if it has no ``<``, equals a listed email, all
  stripped and case-folded.
* ``protected path``: in a pull request from outside, each file under ``params/`` or
  ``tests/golden/cases/`` that ``git diff --no-renames --name-status base...head`` lists.

In a pull request not from outside with at least one checked commit, those files are not
failures: they are listed in the step summary with the commits that touch each. Untrusted text
is printed with ``repr``. When ``GITHUB_STEP_SUMMARY`` is set, the failures (as list items)
and that list are appended to the file it names, with ``&``, ``<`` and ``>`` in each line
replaced by ``&amp;``, ``&lt;`` and ``&gt;``; stdout keeps the plain text.

All output, error messages included, goes to stdout; only argparse's usage errors, which
carry no text from the pull request, go to stderr. When there is any output on stdout, it is
wrapped in ``::stop-commands::TOKEN`` and ``::TOKEN::`` lines (TOKEN is 32 random hex digits),
so the Actions runner acts on no workflow command in it; with nothing to print, nothing is
printed.

Exit status: 0 passed, 1 a rule failed, 2 an error (bad list, unknown SHA, no merge base, a
git command failed).
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

PROTECTED = ("params/", "tests/golden/cases/")
SUMMARY_HEADING = "Changes under params/ or tests/golden/cases/ for the maintainer to confirm:"
_SIGN_OFF = re.compile(r"(?P<name>.*) <(?P<email>[^<>]*)>")
_EMAIL_GROUP = re.compile(r"<([^<>]*)>")
_ENTRY_KEYS = {"login", "names", "emails"}


class CheckError(Exception):
    """The check could not run; ``main`` reports it and exits 2."""


@dataclass(frozen=True)
class Listing:
    """The listed identities, case-folded."""

    logins: frozenset[str]
    names: frozenset[str]
    emails: frozenset[str]


@dataclass(frozen=True)
class Commit:
    sha: str
    name: str
    email: str
    sign_offs: tuple[str, ...]


def _strings(value: object, where: str) -> list[str]:
    if not isinstance(value, list):
        raise CheckError(f"{where} must be an array")
    if not value:
        raise CheckError(f"{where} must not be empty")
    if not all(isinstance(item, str) for item in value):
        raise CheckError(f"{where} must contain only strings")
    if not all(value):
        raise CheckError(f"{where} must not contain an empty string")
    return value


def load_list(path: Path) -> Listing:
    """Read the list of maintainers and bots; raise ``CheckError`` if it is missing or malformed."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CheckError(f"cannot read the list {str(path)!r}: {exc}") from exc
    except (ValueError, RecursionError) as exc:
        raise CheckError(f"the list {str(path)!r} is not valid TOML: {exc}") from exc
    unknown = set(data) - {"maintainer", "bot"}
    if unknown:
        raise CheckError(f"the list has unknown top-level keys {sorted(unknown)!r}")
    logins: set[str] = set()
    names: set[str] = set()
    emails: set[str] = set()
    count = 0
    for table in ("maintainer", "bot"):
        entries = data.get(table, [])
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise CheckError(f"[[{table}]] must be an array of tables")
        for entry in entries:
            count += 1
            where = f"a [[{table}]] entry"
            missing = _ENTRY_KEYS - set(entry)
            if missing:
                raise CheckError(f"{where} is missing the keys {sorted(missing)!r}")
            extra = set(entry) - _ENTRY_KEYS
            if extra:
                raise CheckError(f"{where} has keys that are not allowed: {sorted(extra)!r}")
            login = entry["login"]
            if not isinstance(login, str):
                raise CheckError(f"{where}: login must be a string")
            if not login:
                raise CheckError(f"{where}: login must not be empty")
            logins.add(login.casefold())
            names.update(n.casefold() for n in _strings(entry["names"], f"{where}: names"))
            emails.update(e.casefold() for e in _strings(entry["emails"], f"{where}: emails"))
    if count == 0:
        raise CheckError("the list has no entries")
    return Listing(frozenset(logins), frozenset(names), frozenset(emails))


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise CheckError(f"cannot run git: {exc}") from exc


def _failed(args: tuple[str, ...], done: subprocess.CompletedProcess[bytes]) -> CheckError:
    subcommand = next(a for a in args if not a.startswith("-"))
    message = done.stderr.decode("utf-8", "replace").strip()
    return CheckError(f"git {subcommand} failed: {message!r}")


def _git(repo: Path, *args: str) -> bytes:
    done = _run(repo, *args)
    if done.returncode != 0:
        raise _failed(args, done)
    return done.stdout


def _text(raw: bytes) -> str:
    return raw.decode("utf-8", "surrogateescape")


def resolve_commit(repo: Path, revision: str) -> str:
    """The full SHA of the commit ``revision`` names; raise ``CheckError`` if it names none."""
    args = ("rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}")
    done = _run(repo, *args)
    if done.returncode == 1 and not done.stderr.strip():
        raise CheckError(f"{revision!r} names no commit")
    if done.returncode != 0:
        raise _failed(args, done)
    return _text(done.stdout).strip()


def read_commit(repo: Path, sha: str) -> Commit:
    fmt = "--format=%an%x00%ae%x00%(trailers:key=Signed-off-by,valueonly,unfold,separator=%x00)"
    out = _text(_git(repo, "log", "-1", fmt, sha, "--")).removesuffix("\n")
    name, email, *values = out.split("\0")
    return Commit(sha, name, email, tuple(v for v in values if v))


def is_outside(listing: Listing, opener: str) -> bool:
    return opener.casefold() not in listing.logins


def _signed_off(commit: Commit) -> bool:
    for value in commit.sign_offs:
        match = _SIGN_OFF.fullmatch(value)
        if (
            match
            and match["name"] == commit.name
            and match["email"].casefold() == commit.email.casefold()
        ):
            return True
    return False


def _claims(listing: Listing, name: str, email: str) -> bool:
    return name.casefold() in listing.names or email.casefold() in listing.emails


def _value_claims(listing: Listing, value: str) -> bool:
    """Whether a ``Signed-off-by`` value names a listed identity, however it is spelt."""
    if "<" not in value and value.strip().casefold() in listing.emails:
        return True
    if value.split("<", 1)[0].strip().casefold() in listing.names:
        return True
    return any(e.strip().casefold() in listing.emails for e in _EMAIL_GROUP.findall(value))


def commit_failures(commit: Commit, listing: Listing, outside: bool) -> list[str]:
    """The sign-off and identity failures of one commit, as output lines."""
    lines: list[str] = []
    if (outside or commit.email.casefold() not in listing.emails) and not _signed_off(commit):
        lines.append(
            f"sign-off: {commit.sha} has no Signed-off-by trailer matching its author "
            f"{commit.name!r} <{commit.email!r}>"
        )
    if outside:
        if _claims(listing, commit.name, commit.email):
            lines.append(
                f"identity: {commit.sha} names a maintainer or project bot as its author "
                f"{commit.name!r} <{commit.email!r}>"
            )
        for value in commit.sign_offs:
            if _value_claims(listing, value):
                lines.append(
                    f"identity: {commit.sha} names a maintainer or project bot in "
                    f"Signed-off-by: {value!r}"
                )
    return lines


def protected_changes(repo: Path, base: str, head: str) -> list[tuple[str, str]]:
    """``(status, path)`` for each file changed under the protected paths since the merge base."""
    out = _text(
        _git(
            repo,
            "diff",
            "--no-renames",
            "--name-status",
            "-z",
            f"{base}...{head}",
            "--",
            *PROTECTED,
        )
    )
    fields = out.split("\0")
    if fields and fields[-1] == "":
        fields.pop()
    if len(fields) % 2:
        raise CheckError("git diff printed an odd number of fields")
    return list(zip(fields[0::2], fields[1::2], strict=True))


def commits_touching(repo: Path, commits: Sequence[Commit], path: str) -> list[str]:
    touching = []
    for commit in commits:
        out = _git(
            repo,
            "--literal-pathspecs",
            "diff-tree",
            "--no-commit-id",
            "--root",
            "--no-renames",
            "-r",
            "-c",
            "--name-only",
            "-z",
            commit.sha,
            "--",
            path,
        )
        if out.strip(b"\0"):
            touching.append(commit.sha)
    return touching


def summary_lines(
    repo: Path, commits: Sequence[Commit], changes: Sequence[tuple[str, str]]
) -> list[str]:
    """The step-summary list of protected-path changes with the commits that touch each."""
    lines = [SUMMARY_HEADING]
    for status, path in changes:
        touching = commits_touching(repo, commits, path)
        shown = ", ".join(touching) if touching else "no commit in the pull request touches it"
        lines.append(f"- {status} {path!r}: {shown}")
    return lines


def check(
    repo: Path, listing: Listing, base: str, head: str, opener: str
) -> tuple[list[str], list[str]]:
    """Run every check; return ``(failures, summary_only)`` output lines."""
    base = resolve_commit(repo, base)
    head = resolve_commit(repo, head)
    done = _run(repo, "merge-base", base, head)
    if done.returncode == 1:
        raise CheckError(f"no merge base between {base} and {head}")
    if done.returncode != 0:
        raise _failed(("merge-base",), done)
    outside = is_outside(listing, opener)
    shas = _text(
        _git(repo, "rev-list", "--topo-order", "--reverse", f"{base}..{head}", "--")
    ).split()
    commits = [read_commit(repo, sha) for sha in shas]
    failures: list[str] = []
    for commit in commits:
        failures.extend(commit_failures(commit, listing, outside))
    changes = protected_changes(repo, base, head)
    listed: list[str] = []
    if outside:
        failures.extend(f"protected path: {status} {path!r}" for status, path in changes)
    elif changes and any(c.email.casefold() not in listing.emails for c in commits):
        listed = summary_lines(repo, commits, changes)
    return failures, listed


def _markdown_safe(line: str) -> str:
    """``line`` with ``&``, ``<`` and ``>`` escaped, ``&`` first, for the step summary."""
    return line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def emit(lines: Sequence[str]) -> None:
    """Print ``lines`` to stdout between stop-commands markers; print nothing if there are none."""
    if not lines:
        return
    token = secrets.token_hex(16)
    print(f"::stop-commands::{token}")
    for line in lines:
        print(line)
    print(f"::{token}::", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--opener", required=True)
    parser.add_argument("--list", type=Path, default=None)
    parser.add_argument("--repo", type=Path, default=Path())
    args = parser.parse_args(argv)
    list_path = args.list or args.repo / ".github" / "maintainers.toml"
    try:
        listing = load_list(list_path)
        failures, listed = check(args.repo, listing, args.base, args.head, args.opener)
    except CheckError as exc:
        emit([f"error: {exc}"])
        return 2
    emit(failures)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and (failures or listed):
        with Path(summary).open("a", encoding="utf-8", errors="surrogateescape") as handle:
            for line in failures:
                handle.write(f"- {_markdown_safe(line)}\n")
            if listed:
                handle.write("\n")
                for line in listed:
                    handle.write(_markdown_safe(line) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
