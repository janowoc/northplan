# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""browser/build.py: what the site holds, that it is reproducible, and what it refuses.

A test that runs git in a scratch repository uses ``isolated_git_environment``, and ``git`` and
``listed`` here refuse to run git elsewhere than ``REPO_ROOT`` without it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SITE_FILES = {
    "index.html",
    "worker.js",
    "editor.js",
    "northplan.zip",
    "example.yaml",
    "minimal.yaml",
    "build-info.json",
}


def load_build() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "northplan_build_under_test", REPO_ROOT / "browser" / "build.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_isolated_git(root: Path) -> None:
    """Fail the test unless ``root`` is ``REPO_ROOT`` or the environment is isolated.

    Isolated means ``GIT_CONFIG_GLOBAL`` is ``os.devnull``, ``GIT_CONFIG_NOSYSTEM`` is ``"1"``,
    and no other ``GIT_*`` variable is set. For ``root`` equal to ``REPO_ROOT``, compared exactly,
    the environment is not checked.
    """
    if root == REPO_ROOT:
        return
    stray = sorted(
        key
        for key in os.environ
        if key.startswith("GIT_") and key not in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM")
    )
    if (
        os.environ.get("GIT_CONFIG_GLOBAL") != os.devnull
        or os.environ.get("GIT_CONFIG_NOSYSTEM") != "1"
        or stray
    ):
        pytest.fail(
            f"git would run in {root} without the isolated_git_environment fixture; "
            "request it in the test"
        )


def git(root: Path, *arguments: str) -> str:
    require_isolated_git(root)
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def listed(root: Path) -> list[str]:
    require_isolated_git(root)
    out = subprocess.run(
        ["git", "ls-files", "-z", "engine", "report", "params"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout
    return sorted(os.fsdecode(name) for name in out.split(b"\0") if name)


@pytest.fixture(scope="module")
def build_module() -> ModuleType:
    return load_build()


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory, build_module: ModuleType) -> Path:
    out = tmp_path_factory.mktemp("built") / "site"
    build_module.build(out)
    return out


def test_the_site_holds_exactly_its_files(site: Path) -> None:
    assert {path.name for path in site.iterdir()} == SITE_FILES
    assert all(path.is_file() for path in site.iterdir())


def test_the_pages_files_are_byte_copies(site: Path) -> None:
    for name in ("index.html", "worker.js"):
        assert (site / name).read_bytes() == (REPO_ROOT / "browser" / name).read_bytes()
    assert (site / "example.yaml").read_bytes() == (
        REPO_ROOT / "scenarios" / "example.yaml"
    ).read_bytes()


def test_editor_js_is_a_byte_copy_in_the_site(site: Path) -> None:
    assert (site / "editor.js").read_bytes() == (
        REPO_ROOT / "api" / "web" / "editor.js"
    ).read_bytes()


def test_the_minimal_scenario_is_a_byte_copy(site: Path) -> None:
    assert (site / "minimal.yaml").read_bytes() == (
        REPO_ROOT / "scenarios" / "minimal.yaml"
    ).read_bytes()


def test_the_archive_ships_the_editors_calls(site: Path) -> None:
    with zipfile.ZipFile(site / "northplan.zip") as archive:
        assert "report/editor_calls.py" in archive.namelist()


def test_the_archive_holds_the_listed_files_and_the_entry_point_only(site: Path) -> None:
    with zipfile.ZipFile(site / "northplan.zip") as archive:
        names = archive.namelist()
    assert names == sorted(names)
    assert sorted(names) == sorted([*listed(REPO_ROOT), "northplan_browser.py"])
    assert not [name for name in names if "__pycache__" in name or name.endswith(".pyc")]
    assert any(name.startswith("params/2026/") for name in names)


def test_the_archive_holds_the_working_trees_content(site: Path) -> None:
    with zipfile.ZipFile(site / "northplan.zip") as archive:
        assert (
            archive.read("northplan_browser.py")
            == (REPO_ROOT / "browser" / "northplan_browser.py").read_bytes()
        )
        assert archive.read("report/run.py") == (REPO_ROOT / "report" / "run.py").read_bytes()


def test_the_archive_has_fixed_timestamps_and_is_deflated(site: Path) -> None:
    with zipfile.ZipFile(site / "northplan.zip") as archive:
        infos = archive.infolist()
    assert {info.date_time for info in infos} == {(1980, 1, 1, 0, 0, 0)}
    assert {info.compress_type for info in infos} == {zipfile.ZIP_DEFLATED}


def test_two_builds_of_one_tree_are_byte_identical(
    site: Path, tmp_path: Path, build_module: ModuleType
) -> None:
    again = tmp_path / "again"
    build_module.build(again)
    for name in SITE_FILES:
        assert (again / name).read_bytes() == (site / name).read_bytes(), name


def test_build_info_names_the_parameter_years_the_commit_the_version_and_the_release(
    site: Path,
) -> None:
    info = json.loads((site / "build-info.json").read_text(encoding="utf-8"))
    commit = git(REPO_ROOT, "rev-parse", "HEAD").strip()
    version = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    tagged = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/v{version}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert info == {
        "parameter_years": ["2026"],
        "commit": commit,
        "version": version,
        "released": tagged.returncode == 0 and tagged.stdout.strip() == commit,
    }
    assert list(info) == ["parameter_years", "commit", "version", "released"]


def test_a_non_empty_out_dir_is_refused(tmp_path: Path, build_module: ModuleType) -> None:
    (tmp_path / "stray.txt").write_text("x", encoding="utf-8")
    with pytest.raises(build_module.BuildError, match="not an empty directory"):
        build_module.build(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["stray.txt"]


def test_an_empty_existing_out_dir_is_accepted(tmp_path: Path, build_module: ModuleType) -> None:
    build_module.build(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == SITE_FILES


def test_the_command_line_refuses_a_non_empty_out_dir_with_a_message(tmp_path: Path) -> None:
    (tmp_path / "stray.txt").write_text("x", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "browser" / "build.py"), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1
    assert "not an empty directory" in completed.stderr


def make_repository(root: Path) -> None:
    """A small repository with the layout build.py reads, one commit."""
    for relative, content in {
        "engine/__init__.py": "",
        "report/__init__.py": "",
        "params/2031/federal.yaml": "a: 1\n",
        "params/notes.yaml": "b: 2\n",
        "browser/index.html": "<html></html>\n",
        "browser/worker.js": "// worker\n",
        "browser/northplan_browser.py": "# entry\n",
        "api/web/editor.js": "// editor\n",
        "scenarios/example.yaml": "name: x\n",
        "scenarios/minimal.yaml": "name: y\n",
        "README.md": "readme\n",
        "pyproject.toml": '[project]\nname = "scratch"\nversion = "7.7.7"\n',
    }.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", ".")
    commit_all(root)


def commit_all(root: Path) -> None:
    git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
    )


@pytest.mark.usefixtures("isolated_git_environment")
def test_an_untracked_file_under_engine_is_not_shipped(
    tmp_path: Path, build_module: ModuleType
) -> None:
    repository = tmp_path / "repository"
    make_repository(repository)
    (repository / "engine" / "untracked.py").write_text("x = 1\n", encoding="utf-8")
    (repository / "engine" / "__pycache__").mkdir()
    (repository / "engine" / "__pycache__" / "a.pyc").write_bytes(b"\0")
    build_module.build(tmp_path / "out", repository)
    with zipfile.ZipFile(tmp_path / "out" / "northplan.zip") as archive:
        assert archive.namelist() == [
            "engine/__init__.py",
            "northplan_browser.py",
            "params/2031/federal.yaml",
            "params/notes.yaml",
            "report/__init__.py",
        ]


@pytest.mark.usefixtures("isolated_git_environment")
def test_an_intent_to_add_file_is_shipped_from_the_working_tree(
    tmp_path: Path, build_module: ModuleType
) -> None:
    repository = tmp_path / "repository"
    make_repository(repository)
    (repository / "report" / "new.py").write_text("y = 2\n", encoding="utf-8")
    git(repository, "add", "-N", "report/new.py")
    build_module.build(tmp_path / "out", repository)
    with zipfile.ZipFile(tmp_path / "out" / "northplan.zip") as archive:
        assert archive.read("report/new.py") == b"y = 2\n"


@pytest.mark.usefixtures("isolated_git_environment")
def test_a_listed_file_missing_on_disk_is_an_error(
    tmp_path: Path, build_module: ModuleType
) -> None:
    repository = tmp_path / "repository"
    make_repository(repository)
    (repository / "engine" / "__init__.py").unlink()
    with pytest.raises(build_module.BuildError, match=r"engine/__init__\.py"):
        build_module.build(tmp_path / "out", repository)


@pytest.mark.usefixtures("isolated_git_environment")
def test_the_parameter_years_are_the_four_digit_directories_in_the_archive(
    tmp_path: Path, build_module: ModuleType
) -> None:
    repository = tmp_path / "repository"
    make_repository(repository)
    (repository / "params" / "2030").mkdir()
    (repository / "params" / "2030" / "federal.yaml").write_text("a: 1\n", encoding="utf-8")
    (repository / "params" / "12345").mkdir()
    (repository / "params" / "12345" / "x.yaml").write_text("a: 1\n", encoding="utf-8")
    (repository / "params" / "2029").mkdir()
    (repository / "params" / "2029" / "x.yaml").write_text("a: 1\n", encoding="utf-8")
    git(repository, "add", "params/2030", "params/12345")
    build_module.build(tmp_path / "out", repository)
    info = json.loads((tmp_path / "out" / "build-info.json").read_text(encoding="utf-8"))
    assert info["parameter_years"] == ["2030", "2031"]


def test_the_default_parameters_root_is_the_archives_params(site: Path, tmp_path: Path) -> None:
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(site / "northplan.zip") as archive:
        archive.extractall(unpacked)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from engine.params.loader import DEFAULT_PARAMS_ROOT; print(DEFAULT_PARAMS_ROOT)",
            str(unpacked),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(completed.stdout.strip()) == unpacked / "params"
    assert (unpacked / "params" / "2026").is_dir()


def scratch_info(tmp_path: Path, build_module: ModuleType, root: Path) -> dict[str, object]:
    out = tmp_path / "out"
    build_module.build(out, root)
    info: dict[str, object] = json.loads((out / "build-info.json").read_text(encoding="utf-8"))
    return info


@pytest.fixture
def scratch(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    request.getfixturevalue("isolated_git_environment")
    repository = tmp_path / "repository"
    make_repository(repository)
    return repository


def tag(root: Path, *arguments: str) -> None:
    git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "tag",
        *arguments,
    )


def test_an_annotated_tag_on_head_is_a_release(
    tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    tag(scratch, "-a", "v7.7.7", "-m", "synthetic")
    info = scratch_info(tmp_path, build_module, scratch)
    assert info["version"] == "7.7.7"
    assert info["released"] is True


def test_a_lightweight_tag_on_head_is_a_release(
    tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    tag(scratch, "v7.7.7")
    assert scratch_info(tmp_path, build_module, scratch)["released"] is True


def test_a_tag_on_an_earlier_commit_is_not_a_release(
    tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    tag(scratch, "v7.7.7")
    commit_all(scratch)
    assert scratch_info(tmp_path, build_module, scratch)["released"] is False


def test_no_tag_is_not_a_release(tmp_path: Path, build_module: ModuleType, scratch: Path) -> None:
    info = scratch_info(tmp_path, build_module, scratch)
    assert info["released"] is False
    assert info["version"] == "7.7.7"


def test_a_tag_for_another_version_is_not_a_release(
    tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    tag(scratch, "v9.9.9")
    assert scratch_info(tmp_path, build_module, scratch)["released"] is False


def test_a_branch_named_like_the_tag_is_not_a_release(
    tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    git(scratch, "branch", "v7.7.7")
    assert scratch_info(tmp_path, build_module, scratch)["released"] is False


def test_a_tag_on_a_tree_is_not_a_release(
    tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    tag(scratch, "v7.7.7", "HEAD^{tree}")
    assert scratch_info(tmp_path, build_module, scratch)["released"] is False


def test_a_missing_pyproject_is_refused_and_writes_nothing(
    tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    (scratch / "pyproject.toml").unlink()
    out = tmp_path / "out"
    with pytest.raises(build_module.BuildError, match=r"pyproject\.toml"):
        build_module.build(out, scratch)
    assert not out.exists()


@pytest.mark.parametrize(
    "content",
    [
        b"[project\nversion = ",
        b'[tool.other]\nversion = "7.7.7"\n',
        b'[project]\nname = "scratch"\n',
        b"[project]\nversion = 7\n",
        b'[project]\nversion = "\xff"\n',
    ],
    ids=["invalid-toml", "no-project", "no-version", "non-string-version", "not-utf-8"],
)
def test_a_pyproject_without_a_string_version_is_refused(
    content: bytes, tmp_path: Path, build_module: ModuleType, scratch: Path
) -> None:
    (scratch / "pyproject.toml").write_bytes(content)
    out = tmp_path / "out"
    with pytest.raises(build_module.BuildError, match=r"pyproject\.toml"):
        build_module.build(out, scratch)
    assert not out.exists()


def test_a_tag_lookup_that_exits_otherwise_is_refused(
    tmp_path: Path, build_module: ModuleType, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = subprocess.run

    def run(command: list[str], *args: object, **kwargs: object) -> object:
        if command[:3] == ["git", "rev-parse", "--verify"]:
            return subprocess.CompletedProcess(command, 128, b"", b"fatal")
        return real(command, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(build_module.subprocess, "run", run)
    out = tmp_path / "out"
    with pytest.raises(build_module.BuildError, match="git rev-parse --verify"):
        build_module.build(out, scratch)
    assert not out.exists()


def test_a_tag_lookup_that_cannot_run_git_is_refused(
    tmp_path: Path, build_module: ModuleType, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = subprocess.run

    def run(command: list[str], *args: object, **kwargs: object) -> object:
        if command[:3] == ["git", "rev-parse", "--verify"]:
            raise FileNotFoundError("git")
        return real(command, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(build_module.subprocess, "run", run)
    out = tmp_path / "out"
    with pytest.raises(build_module.BuildError, match="git rev-parse --verify"):
        build_module.build(out, scratch)
    assert not out.exists()


@pytest.mark.usefixtures("isolated_git_environment")
def test_the_listing_keeps_unusual_names_whole_and_stays_in_its_directories(
    tmp_path: Path,
) -> None:
    names = [
        "plain.py",
        "a b.py",
        "é.py",
        os.fsdecode(b"\xff.py"),
        'quo"te.py',
        "back\\slash.py",
        "next\x85line.py",
        "line\u2028sep.py",
    ]
    expected = []
    for index, name in enumerate(names):
        directory = ("engine", "report", "params")[index % 3]
        (tmp_path / directory).mkdir(exist_ok=True)
        (tmp_path / directory / name).write_text("x\n", encoding="utf-8")
        expected.append(f"{directory}/{name}")
    (tmp_path / "browser").mkdir()
    (tmp_path / "browser" / "outside.py").write_text("x\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "--force", ".")

    assert listed(tmp_path) == sorted(expected)


@pytest.mark.usefixtures("isolated_git_environment")
def test_a_listed_name_that_is_not_valid_utf8_is_an_error_naming_it(
    tmp_path: Path, build_module: ModuleType
) -> None:
    repository = tmp_path / "repository"
    make_repository(repository)
    for directory, raw in (("report", b"\xff.py"), ("engine", b"\xfe.py")):
        (repository / directory / os.fsdecode(raw)).write_text("x = 1\n", encoding="utf-8")
    git(repository, "add", "--force", "engine", "report")
    commit_all(repository)
    out = tmp_path / "out"
    expected = "files listed for the archive have names that are not valid UTF-8: " + ", ".join(
        [repr(b"engine/\xfe.py"), repr(b"report/\xff.py")]
    )
    with pytest.raises(build_module.BuildError) as excinfo:
        build_module.build(out, repository)
    assert str(excinfo.value) == expected
    assert not out.exists()


@pytest.mark.usefixtures("isolated_git_environment")
def test_a_listed_name_with_non_ascii_utf8_is_shipped(
    tmp_path: Path, build_module: ModuleType
) -> None:
    repository = tmp_path / "repository"
    make_repository(repository)
    (repository / "engine" / "é.py").write_text("x = 1\n", encoding="utf-8")
    git(repository, "add", "--force", "engine")
    commit_all(repository)
    build_module.build(tmp_path / "out", repository)
    with zipfile.ZipFile(tmp_path / "out" / "northplan.zip") as archive:
        assert "engine/é.py" in archive.namelist()


def decoy_environment(config_home: Path) -> dict[str, str]:
    """An environment of its own for building a repository the test then watches.

    ``config_home`` is an existing, empty directory standing in for ``XDG_CONFIG_HOME``.
    """
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return environment | {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "XDG_CONFIG_HOME": str(config_home),
    }


def build_decoy(root: Path, config_home: Path) -> None:
    """A repository with one commit, built without the helpers that refuse."""
    root.mkdir()
    (root / "decoy.txt").write_text("decoy\n", encoding="utf-8")
    for arguments in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "d"],
    ):
        subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            env=decoy_environment(config_home),
        )


def decoy_state(root: Path, config_home: Path) -> tuple[bytes, str, str]:
    """The decoy's index bytes, its refs and its HEAD, read with its own environment."""

    def read(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=True,
            capture_output=True,
            text=True,
            env=decoy_environment(config_home),
        ).stdout

    return (
        (root / ".git" / "index").read_bytes(),
        read("for-each-ref"),
        read("rev-parse", "HEAD"),
    )


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("GIT_CONFIG_GLOBAL", None),
        ("GIT_CONFIG_GLOBAL", Path("another-file")),
        ("GIT_CONFIG_NOSYSTEM", None),
        ("GIT_CONFIG_NOSYSTEM", "0"),
        ("GIT_DIR", Path("stray-directory")),
        ("GIT_CONFIG_PARAMETERS", "'user.name'='hook'"),
    ],
    ids=[
        "global-config-not-switched-off",
        "global-config-is-another-file",
        "system-config-not-switched-off",
        "system-config-switch-is-zero",
        "stray-git-variable",
        "config-parameters-from-a-hook",
    ],
)
def test_git_refuses_a_scratch_directory_when_the_environment_is_not_isolated(
    variable: str,
    value: str | Path | None,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request.getfixturevalue("isolated_git_environment")
    if value is None:
        monkeypatch.delenv(variable)
    elif isinstance(value, Path):
        monkeypatch.setenv(variable, str(tmp_path / value))
    else:
        monkeypatch.setenv(variable, value)
    scratch_directory = tmp_path / "scratch"
    scratch_directory.mkdir()
    with pytest.raises(pytest.fail.Exception, match="isolated_git_environment"):
        git(scratch_directory, "init", "-q")
    assert not (scratch_directory / ".git").exists()
    assert not (tmp_path / "stray-directory").exists()


def test_git_refuses_a_scratch_directory_that_a_hooks_variables_would_aim_elsewhere(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    request.getfixturevalue("isolated_git_environment")
    config_home = tmp_path / "decoy-config"
    config_home.mkdir()
    decoy = tmp_path / "decoy"
    build_decoy(decoy, config_home)
    before = decoy_state(decoy, config_home)
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(decoy / ".git" / "index"))
    scratch_directory = tmp_path / "scratch"
    scratch_directory.mkdir()
    (scratch_directory / "file.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception, match="isolated_git_environment"):
        git(scratch_directory, "add", ".")
    assert decoy_state(decoy, config_home) == before


def test_listed_refuses_a_scratch_directory_when_the_environment_is_not_isolated(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    request.getfixturevalue("isolated_git_environment")
    monkeypatch.delenv("GIT_CONFIG_NOSYSTEM")
    with pytest.raises(pytest.fail.Exception, match="isolated_git_environment"):
        listed(tmp_path)


def test_the_real_repository_is_exempt_from_the_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_NORTHPLAN_UNISOLATED", "1")
    with pytest.raises(pytest.fail.Exception, match="isolated_git_environment"):
        require_isolated_git(tmp_path)
    assert Path(git(REPO_ROOT, "rev-parse", "--show-toplevel").strip()) == REPO_ROOT


def test_a_build_in_a_scratch_repository_leaves_the_repository_a_hook_names_alone(
    tmp_path: Path,
    build_module: ModuleType,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_home = tmp_path / "decoy-config"
    config_home.mkdir()
    decoy = tmp_path / "decoy"
    build_decoy(decoy, config_home)
    before = decoy_state(decoy, config_home)
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(decoy / ".git" / "index"))
    request.getfixturevalue("isolated_git_environment")

    repository = tmp_path / "repository"
    make_repository(repository)
    tag(repository, "v7.7.7")
    out = tmp_path / "out"
    build_module.build(out, repository)

    assert (repository / ".git").is_dir()
    info = json.loads((out / "build-info.json").read_text(encoding="utf-8"))
    assert info["commit"] == git(repository, "rev-parse", "HEAD").strip()
    assert info["released"] is True
    assert decoy_state(decoy, config_home) == before
