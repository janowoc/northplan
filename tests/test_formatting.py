# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Every Python file is exactly as ``ruff format`` would leave it.

With the whole tree formatted, formatting a whole file changes only the lines
its author touched, so a diff shows the change and nothing else. The ruff
version is pinned in ``pyproject.toml`` because the formatter's style changes
between releases; the installed ruff must be the pinned one, or this check
reports a style the repository never adopted.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ruff(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ruff", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def listed_python_files(root: Path = REPO_ROOT) -> list[str]:
    """Tracked or untracked-but-not-ignored Python files, one per NUL-delimited entry."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "*.py"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    return sorted(os.fsdecode(name) for name in listed.split(b"\0") if name)


def test_installed_ruff_is_the_pinned_version() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    pins = [
        requirement
        for requirement in pyproject["project"]["optional-dependencies"]["dev"]
        if re.match(r"ruff\b", requirement)
    ]
    assert len(pins) == 1 and pins[0].startswith("ruff=="), pins
    pinned = pins[0].removeprefix("ruff==")

    installed = _ruff("--version").stdout.split()[-1]
    assert installed == pinned, f"ruff {installed} installed; pyproject.toml pins {pinned}."


def test_every_python_file_is_formatted() -> None:
    completed = _ruff("format", "--check", ".")
    assert completed.returncode == 0, (
        "Run `ruff format .` and commit the result.\n" + completed.stdout + completed.stderr
    )

    # Tracked or untracked but not ignored: the set ruff walks. An exclude
    # that dropped a file would otherwise pass as "already formatted".
    listed = listed_python_files()
    assert listed
    checked = re.search(r"(\d+) files? already formatted", completed.stdout)
    assert checked is not None, completed.stdout
    assert int(checked.group(1)) == len(listed), (completed.stdout, len(listed))


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows cannot store file names with invalid UTF-8 bytes"
)
def test_listed_python_files_keep_names_that_splitlines_would_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Drop the GIT_* variables a hook may export and the global/system config so
    # the scratch repository's git commands cannot reach the real repository.
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    names = [
        "plain.py",
        "with space.py",
        "one\u2028two.py",
        "three\u0085four.py",
        os.fsdecode(b"\xff.py"),
    ]
    for name in names:
        (tmp_path / name).write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "core.quotePath", "false"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "--force", "."], cwd=tmp_path, check=True, capture_output=True)

    # With git's default quoting the non-ASCII names come out octal-escaped as
    # single ASCII lines, so splitlines() counts them correctly and no decode
    # fails. Both effects here need quotePath=false: the raw invalid byte makes
    # text=True raise, and U+0085/U+2028 split into extra lines. -z avoids both.
    with pytest.raises(UnicodeDecodeError):
        subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
            cwd=tmp_path,
            capture_output=True,
            check=True,
            text=True,
        )
    assert listed_python_files(tmp_path) == sorted(names)

    # A second repository without the invalid byte isolates the miscount: the
    # line-separator names are valid UTF-8, so only splitlines() breaks.
    split_names = ["plain.py", "one\u2028two.py", "three\u0085four.py"]
    split_root = tmp_path / "split"
    split_root.mkdir()
    for name in split_names:
        (split_root / name).write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=split_root, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "core.quotePath", "false"],
        cwd=split_root,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "--force", "."], cwd=split_root, check=True, capture_output=True)
    old = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
        cwd=split_root,
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    assert len(old.splitlines()) > len(split_names)
    assert listed_python_files(split_root) == sorted(split_names)
