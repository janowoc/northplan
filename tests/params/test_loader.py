# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the parameter loader — the guardrail behind the parameter rule.

The rule "never invent a tax parameter" is only as strong as the loader's
refusal to produce a value nobody wrote down. These tests assert that refusal
directly, including the absence of any defaulting API, because an added
``default=`` argument would quietly turn every missing parameter into a
plausible wrong number.
"""

from __future__ import annotations

import base64
import datetime
import errno
import inspect
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import pytest
import yaml

from engine.params.loader import (
    DEFAULT_PARAMS_ROOT,
    DuplicateYamlKeyError,
    MalformedParamFileError,
    MissingParameterError,
    ParamDirectoryUnreadableError,
    ParamError,
    ParamFileMissingError,
    ParamSet,
    ParamYearMissingError,
    YamlConstructionError,
    YamlMergeKeyError,
    check_params_root,
    integer_value,
    is_finite,
    load_year,
    parse_yaml,
)

#: Scaffolding marker left on every unverified line of a draft parameter file.
#: Spelled by concatenation so that this file does not itself trip the scan.
MARKER = "PLACE" + "HOLDER"

#: The parameter sets that must exist for 2026. Recording the names is
#: deliberate friction: dropping a file into a year directory without adding
#: its name here fails, which is the point. ``"mortality"`` arrived with issue
#: 5; the template at the ``params/`` root stays out of ``load_year``'s reach
#: and is not a member.
EXPECTED_2026_SETS: Final[tuple[str, ...]] = (
    "ab",
    "cpp",
    "federal",
    "mortality",
    "oas",
    "resp",
    "rrif",
    "tfsa",
)


def _files_with_markers(root: Path) -> list[str]:
    """Every ``path:line: text`` under ``root``'s year directories still marked.

    Scoped to the year directories because those are the only files
    ``load_year`` reads. Takes the root as an argument so the scan itself can
    be exercised against a tree that deliberately contains an offender.
    """
    year_directories = sorted(
        path for path in root.iterdir() if path.is_dir() and path.name.isdigit()
    )
    assert year_directories, f"No parameter year directories under {root}."
    return [
        f"{path.relative_to(root)}:{number}: {line.strip()}"
        for directory in year_directories
        for path in sorted(directory.rglob("*.yaml"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if MARKER in line
    ]


@pytest.fixture
def params_root(tmp_path: Path) -> Path:
    """A params tree with one populated year and one stub year."""
    year = tmp_path / "2030"
    year.mkdir()
    (year / "federal.yaml").write_text(
        "# header comment\n"
        "basic_personal_amount: 1234.5  # <source-url> checked 2030-01-01\n"
        "brackets:\n"
        "  edges: [0, 100, 200]\n"
        "  rates: [0.1, 0.2, 0.3]\n"
        "indexed: true\n"
        "name: federal\n",
        encoding="utf-8",
    )
    (year / "ab.yaml").write_text("# stub, no values yet\n", encoding="utf-8")
    return tmp_path


# --- Loading -----------------------------------------------------------------


def test_loads_every_yaml_file_in_the_year_directory(params_root: Path) -> None:
    year = load_year(2030, params_root)
    assert year.names() == ("ab", "federal")
    assert year.year == 2030


def test_missing_year_raises_named_error(params_root: Path) -> None:
    with pytest.raises(ParamYearMissingError) as exc:
        load_year(1999, params_root)
    assert "1999" in str(exc.value)
    assert "2030" in str(exc.value), "The error should list the years that do exist."


def test_a_root_that_is_a_file_is_reported_as_not_a_directory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.write_text("not a directory\n", encoding="utf-8")
    with pytest.raises(ParamYearMissingError) as exc:
        load_year(2026, root)
    assert "the params root is not a directory" in str(exc.value)
    assert "itself does not exist" not in str(exc.value)


def test_a_root_that_does_not_exist_is_reported_as_missing(tmp_path: Path) -> None:
    with pytest.raises(ParamYearMissingError) as exc:
        load_year(2026, tmp_path / "absent")
    assert "the params root itself does not exist" in str(exc.value)


def test_missing_file_raises_named_error(params_root: Path) -> None:
    year = load_year(2030, params_root)
    with pytest.raises(ParamFileMissingError) as exc:
        year["bc"]
    assert "bc" in str(exc.value)
    assert "ab" in str(exc.value), "The error should list the files that do exist."


def test_malformed_file_raises(tmp_path: Path) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    (year / "federal.yaml").write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(MalformedParamFileError):
        load_year(2030, tmp_path)


def test_non_utf8_file_raises_malformed_naming_that_file(tmp_path: Path) -> None:
    """A hand-edited file saved in the wrong encoding names itself, not `UnicodeDecodeError`.

    The bad file (``federal.yaml``) sorts between two valid ones (``ab.yaml``
    and ``on.yaml``) in ``load_year``'s ``sorted(glob(...))`` order, so the
    test shows the loader naming the file that actually failed rather than
    the first or last one it happened to read.
    """
    year = tmp_path / "2030"
    year.mkdir()
    (year / "ab.yaml").write_text("x: 1\n", encoding="utf-8")
    bad_file = year / "federal.yaml"
    bad_file.write_bytes("# Québec\nx: 1\n".encode("cp1252"))
    (year / "on.yaml").write_text("x: 1\n", encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(bad_file) in message
    assert "UTF-8" in message
    assert isinstance(excinfo.value.__cause__, UnicodeDecodeError)
    assert "ab.yaml" not in message
    assert "on.yaml" not in message


# --- Repeated keys ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "line", "key"),
    [
        pytest.param("71: a\n71: b\n", 2, 71, id="int"),
        pytest.param("1.5: a\n1.5: b\n", 2, 1.5, id="float"),
        pytest.param("yes: a\ntrue: b\n", 2, True, id="bool"),
        pytest.param("~: a\nnull: b\n", 2, None, id="null"),
        pytest.param("2026-01-01: a\n2026-01-01: b\n", 2, datetime.date(2026, 1, 1), id="date"),
        pytest.param("!!binary aGk=: a\n!!binary aGk=: b\n", 2, b"hi", id="binary"),
        pytest.param("a: &k foo\n*k : 1\nfoo: 2\n", 3, "foo", id="anchor-alias"),
        pytest.param("71: a\n71.0: b\n", 2, 71.0, id="int-then-float"),
        pytest.param("1: a\ntrue: b\n", 2, True, id="int-then-bool"),
    ],
)
def test_parse_yaml_refuses_a_repeat_under_each_scalar_tag(
    text: str, line: int, key: object
) -> None:
    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(text)

    message = str(excinfo.value)
    assert f"line {line}" in message
    assert f"key {key!r} appears" in message


def test_repeated_top_level_key_raises_malformed_naming_line_and_key(tmp_path: Path) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    path.write_text(
        "zzz_synthetic_key: 1\nzzz_synthetic_key: 2\n",
        encoding="utf-8",
    )

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(path) in message
    assert "line 2" in message
    assert repr("zzz_synthetic_key") in message
    assert "not valid YAML" not in message
    assert isinstance(excinfo.value.__cause__, DuplicateYamlKeyError)


def test_repeated_key_in_a_nested_mapping_raises_malformed_naming_line_and_key(
    tmp_path: Path,
) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    path.write_text(
        "outer:\n  zzz_synthetic_key: 1\n  zzz_synthetic_key: 2\n",
        encoding="utf-8",
    )

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(path) in message
    assert "line 3" in message
    assert repr("zzz_synthetic_key") in message
    assert "not valid YAML" not in message
    assert isinstance(excinfo.value.__cause__, DuplicateYamlKeyError)


def test_repeated_age_row_in_a_factor_table_raises_malformed(tmp_path: Path) -> None:
    """A repeated integer age row is refused through ``load_year``, naming the file, line and key.

    The committed tables keyed by integer age are ``rrif.yaml``'s
    ``rrif.minimum_factors.by_age``, ``ab.yaml``'s ``lif.maximum_factors.by_age``
    and ``mortality.yaml``'s ``q_x.f`` and ``q_x.m``.
    """
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "rrif.yaml"
    path.write_text("factors:\n  71: 0.5\n  72: 0.6\n  71: 0.7\n", encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(path) in message
    assert "line 4" in message
    assert f"key {71!r} appears" in message


def test_same_key_in_two_sibling_mappings_loads_both_values(tmp_path: Path) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    (year / "federal.yaml").write_text(
        "a: {zzz_synthetic_key: 1}\nb: {zzz_synthetic_key: 2}\n",
        encoding="utf-8",
    )

    federal = load_year(2030, tmp_path)["federal"]

    assert federal.get("a.zzz_synthetic_key") == 1
    assert federal.get("b.zzz_synthetic_key") == 2


def test_duplicate_yaml_key_error_is_a_value_error_not_a_yaml_error() -> None:
    assert issubclass(DuplicateYamlKeyError, ValueError)
    assert not issubclass(DuplicateYamlKeyError, yaml.YAMLError)


def test_parse_yaml_syntax_error_raises_yaml_error_not_duplicate_key_error() -> None:
    with pytest.raises(yaml.YAMLError) as excinfo:
        parse_yaml("a: [unterminated\n")
    assert not isinstance(excinfo.value, DuplicateYamlKeyError)
    assert not isinstance(excinfo.value, YamlConstructionError)


def test_parse_yaml_reports_a_construction_error_ahead_of_a_later_syntax_error() -> None:
    """Pins the docstring's claim: a construction error is possibly reported
    ahead of a syntax error later in the same text.

    ``yaml.safe_load`` of the same text raises a ``yaml.YAMLError`` at the
    unterminated flow node in ``b`` — not a :class:`YamlConstructionError` —
    while ``parse_yaml`` never gets that far, because building the malformed
    ``!!int`` key fails first.
    """
    text = "a:\n  !!int abc: 1\nb: [\n"

    with pytest.raises(YamlConstructionError) as excinfo:
        parse_yaml(text)
    assert isinstance(excinfo.value.__cause__, ValueError)

    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(text)


@pytest.mark.parametrize(
    ("text", "cause_type"),
    [
        pytest.param("x: !!int abc\n", ValueError, id="int"),
        pytest.param("x: !!bool maybe\n", KeyError, id="bool"),
        pytest.param("x: !!timestamp abc\n", AttributeError, id="timestamp"),
        pytest.param("rate: !!float\n", IndexError, id="float-no-value"),
        pytest.param('x: !!int ""\n', IndexError, id="int-empty-string"),
        pytest.param("x: !!float 1" + ":1" * 400 + "\n", ValueError, id="base-60"),
        pytest.param("[" * (sys.getrecursionlimit() + 1), RecursionError, id="deep-nesting"),
    ],
)
def test_parse_yaml_wraps_a_bare_construction_error_once(
    text: str, cause_type: type[Exception]
) -> None:
    with pytest.raises(YamlConstructionError) as excinfo:
        parse_yaml(text)

    assert isinstance(excinfo.value, yaml.YAMLError)
    assert isinstance(excinfo.value.__cause__, cause_type)


def test_parse_yaml_does_not_wrap_a_base_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """``parse_yaml``'s ``except Exception`` must not catch a ``BaseException``.

    ``KeyboardInterrupt`` is not an ``Exception``, so it passes through the
    ``except Exception`` wrap unchanged. A guard widened to ``BaseException``
    would turn it into a ``YamlConstructionError``.
    """
    import engine.params.loader as loader

    def _raise_keyboard_interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(loader._UniqueKeyLoader, "compose_mapping_node", _raise_keyboard_interrupt)

    with pytest.raises(KeyboardInterrupt):
        parse_yaml("a: 1\n")


def test_parse_yaml_reports_a_nested_repeat_ahead_of_a_later_syntax_error() -> None:
    """A repeated key in a nested mapping is refused before a later syntax error.

    ``yaml.safe_load`` of the same text raises a ``yaml.YAMLError`` at the
    unterminated flow node in ``c``; ``parse_yaml`` never gets that far,
    because the repeated key ``b`` is refused first.
    """
    text = "a:\n  b: 1\n  b: 2\nc: [\n"

    with pytest.raises(DuplicateYamlKeyError):
        parse_yaml(text)

    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(text)


def test_parse_yaml_reports_an_alias_key_repeat_at_the_anchor() -> None:
    """Pins documented behaviour: a repeat made through an alias key is
    reported at the anchor's location, not the alias's.
    """
    text = "&k foo: 1\nx: 0\n*k : 2\n"

    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(text)

    message = str(excinfo.value)
    assert "line 1" in message
    assert repr("foo") in message


def test_parse_yaml_unhashable_key_raises_yaml_error_not_type_error() -> None:
    with pytest.raises(yaml.YAMLError) as excinfo:
        parse_yaml("? [a, b]\n: 1\n")
    assert not isinstance(excinfo.value, YamlConstructionError)


def test_load_year_on_a_file_with_an_unhashable_key_raises_malformed_naming_that_file(
    tmp_path: Path,
) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    path.write_text("? [a, b]\n: 1\n", encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    assert str(path) in str(excinfo.value)


@pytest.mark.parametrize(
    ("text", "cause_type"),
    [
        pytest.param("x: !!int abc\n", ValueError, id="int"),
        pytest.param("x: !!bool maybe\n", KeyError, id="bool"),
        pytest.param("x: !!timestamp abc\n", AttributeError, id="timestamp"),
        pytest.param("by_age:\n  2026-13-45: 1\n", ValueError, id="out-of-range-date-key"),
        pytest.param("rate: !!float\n", IndexError, id="float-no-value"),
    ],
)
def test_load_year_on_a_construction_error_raises_malformed_naming_that_file(
    tmp_path: Path, text: str, cause_type: type[Exception]
) -> None:
    """PyYAML's scalar constructors raise a bare ``ValueError``, ``KeyError``,
    ``AttributeError`` or ``IndexError`` on a malformed tagged or date scalar,
    with no filename attached; ``load_year`` must still name the file rather
    than let one escape. ``parse_yaml`` converts the bare exception to
    :class:`YamlConstructionError` once, so it is that class's ``__cause__``
    that carries the original.
    """
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(path) in message
    assert "not valid YAML" in message
    assert isinstance(excinfo.value.__cause__, YamlConstructionError)
    assert isinstance(excinfo.value.__cause__.__cause__, cause_type)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("m:\n  <<: {x: 1, x: 2}\n  y: 0\n", id="inline merge source"),
        pytest.param("m:\n  <<: [{x: 1, x: 2}]\n", id="merge source in a sequence"),
    ],
)
def test_parse_yaml_refuses_a_repeat_inside_a_merge_source(text: str) -> None:
    """A repeat in a merge key's inline source is reported before the merge key, because the
    source mapping is composed first."""
    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(text)

    message = str(excinfo.value)
    assert "line 2" in message
    assert repr("x") in message


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("=: 1\n", id="= at the top level"),
        pytest.param("a:\n  =: 1\n", id="= in a nested mapping"),
    ],
)
def test_parse_yaml_matches_safe_load_for_a_bare_equals_key(text: str) -> None:
    """A bare ``=`` key loads as it does under ``safe_load``.

    PyYAML tags a bare ``=`` key ``tag:yaml.org,2002:value``, which SafeLoader
    has no constructor for until ``flatten_mapping`` rewrites it. The check
    must not construct it directly.
    """
    assert parse_yaml(text) == yaml.safe_load(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("!!map a: 1\n", id="map-tagged key"),
        pytest.param("!!set a: 1\n", id="set-tagged key"),
        pytest.param("x: {!!seq a: 1}\n", id="seq-tagged key, nested"),
    ],
)
def test_parse_yaml_on_a_collection_tagged_key_raises_yaml_error_not_type_error(
    text: str,
) -> None:
    """A scalar key with a collection tag builds an unhashable object.

    ``safe_load`` refuses it with ``ConstructorError``. The check must not let
    a bare ``TypeError`` from ``key in seen`` escape instead.
    """
    with pytest.raises(yaml.YAMLError):
        parse_yaml(text)


def test_load_year_on_a_collection_tagged_key_raises_malformed_naming_that_file(
    tmp_path: Path,
) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    path.write_text("!!map a: 1\n", encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    assert str(path) in str(excinfo.value)


def test_parse_yaml_matches_safe_load_with_two_value_tagged_keys() -> None:
    text = "!!value a: 1\n!!value b: 2\n"
    assert parse_yaml(text) == yaml.safe_load(text)


def test_parse_yaml_refuses_a_value_tagged_key_matching_a_plain_one_by_text() -> None:
    """A ``!!value`` key is compared by its text, not the literal ``"="``."""
    text = "!!value a: 1\na: 2\n"
    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(text)

    message = str(excinfo.value)
    assert "line 2" in message
    assert repr("a") in message


def test_top_level_key_collision_after_str_cast_raises_malformed(tmp_path: Path) -> None:
    """``"1"`` and ``1`` are different YAML keys but the same key once stored as text."""
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    text = '"1": a\n1: b\n'
    path.write_text(text, encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(path) in message
    assert repr("1") in message
    assert repr(1) in message
    assert "top level" in message
    assert f"{'1'!r} and {1!r}" in message
    assert isinstance(excinfo.value.__cause__, MalformedParamFileError)

    # parse_yaml alone, with no str-cast, sees two distinct keys.
    assert parse_yaml(text) == {"1": "a", 1: "b"}


def test_nested_key_collision_after_str_cast_names_the_path(tmp_path: Path) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    path.write_text('outer:\n  - {"65": a, 65: b}\n', encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(path) in message
    assert "outer.0" in message


def test_nested_key_collision_after_str_cast_names_the_depth_two_path(tmp_path: Path) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    path = year / "federal.yaml"
    path.write_text('outer:\n  inner:\n    - {"65": a, 65: b}\n', encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    message = str(excinfo.value)
    assert str(path) in message
    assert "outer.inner.0" in message


def test_same_key_text_in_sibling_mappings_loads(tmp_path: Path) -> None:
    """Control: the same text in two different mappings is not a collision."""
    year = tmp_path / "2030"
    year.mkdir()
    (year / "federal.yaml").write_text(
        'a: {"65": 1}\nb: {65: 2}\n',
        encoding="utf-8",
    )

    federal = load_year(2030, tmp_path)["federal"]

    assert federal.get("a.65") == 1
    assert federal.get("b.65") == 2


def test_every_loader_error_is_a_param_error() -> None:
    """One exception root, so a caller can catch the whole category."""
    for error in (
        MissingParameterError,
        ParamDirectoryUnreadableError,
        ParamFileMissingError,
        ParamYearMissingError,
        MalformedParamFileError,
    ):
        assert issubclass(error, ParamError)


# --- The refusal to invent a value -------------------------------------------


def test_missing_parameter_raises_rather_than_returning_none(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(MissingParameterError):
        federal.get("age_amount")


def test_missing_parameter_error_names_the_file_and_the_key(params_root: Path) -> None:
    """The error has to tell a human which file to edit, or it will be worked around."""
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(MissingParameterError) as exc:
        federal.get("age_amount")
    message = str(exc.value)
    assert "federal.yaml" in message
    assert "age_amount" in message
    assert "source" in message, "The error should say where a real value comes from."
    assert "Never substitute" in message, (
        "The error should close off the estimated-value escape hatch explicitly."
    )


def test_stub_file_lookup_raises_and_says_it_is_a_stub(params_root: Path) -> None:
    """An empty file is a valid stub, not a load failure — but reading it still raises."""
    alberta = load_year(2030, params_root)["ab"]
    assert alberta.is_stub()
    with pytest.raises(MissingParameterError) as exc:
        alberta.get("brackets.rates")
    assert "stub" in str(exc.value).lower()


def test_the_repository_params_load_and_are_populated() -> None:
    """The real 2026 files parse and hold values.

    This replaced an assertion that every file was still an empty stub, which
    guarded the period before any value had been entered by hand. That period
    ended when the 2026 files were populated. What is worth guarding now is
    that no file silently reverts to empty — a stub reads as "parameter
    missing" at every lookup, which is loud, but a file emptied by a bad merge
    should fail here rather than at the first simulation — and that the set of
    jurisdictions is deliberate rather than whatever happens to be on disk.

    Adding a province or a program is therefore a two-part change: the file,
    and this tuple. That is the intended friction. The tuple itself lives in
    ``EXPECTED_2026_SETS`` so that a change to it is visible at the top of this
    module rather than buried in an assertion.
    """
    year = load_year(2026, DEFAULT_PARAMS_ROOT)
    assert year.names() == EXPECTED_2026_SETS
    assert not any(year[name].is_stub() for name in year.names())


def test_no_repository_param_file_contains_a_placeholder_marker() -> None:
    """No value under ``params/`` is still carrying its scaffolding marker.

    Draft parameter files are written with implausible repdigit values and a
    trailing ``# PLACEHOLDER`` on every unverified line, so that
    ``grep -c PLACEHOLDER`` counts the work remaining. A file promoted into
    ``params/`` with markers still on it is the failure mode that workflow
    exists to prevent: the numbers around them look finished, and a plausible
    fake reads exactly like a verified value at the call site.

    This asserts the last step of that workflow rather than trusting it to be
    remembered. It scans the text, not the loaded values, because the marker
    lives in a YAML comment and the loader discards comments by design.

    Scoped to the year directories, which are the only files ``load_year``
    reads. A draft parked at the ``params/`` root — ``gis_not_implemented.yaml``
    is one — is unreachable by the engine and is *expected* to be full of
    markers; that is what makes it a draft. The line this test draws is the one
    that matters: a file is allowed to be unfinished right up until it is moved
    into a year directory, and from that moment it must be clean.
    """
    offenders = _files_with_markers(DEFAULT_PARAMS_ROOT)
    assert not offenders, (
        "Placeholder markers remain in files under params/. Verify each value "
        "against its source, then replace the number and the marker together, "
        "leaving a comment with the source URL and check date:\n" + "\n".join(offenders)
    )


def test_the_marker_scan_catches_a_template_promoted_into_a_year_directory(
    tmp_path: Path,
) -> None:
    """The scan above only means something if it can fail, so make it fail.

    Copying ``params/mortality-template.yaml`` into a year directory with its
    markers still on it is the exact mistake issue 5 could make: the file loads,
    every structural test passes, and every number in it is fake. This proves
    the guard fires on that.
    """
    year = tmp_path / "2030"
    year.mkdir()
    shutil.copyfile(DEFAULT_PARAMS_ROOT / "mortality-template.yaml", year / "mortality.yaml")

    offenders = _files_with_markers(tmp_path)
    assert offenders, "A template full of markers was copied in and the scan found nothing."
    assert any("mortality.yaml" in offender for offender in offenders), (
        f"The scan must name the offending file; it reported {offenders[:3]}."
    )


def test_get_has_no_default_argument() -> None:
    """No defaulting API, at all.

    A ``default=`` on any lookup would make "the parameter is missing" a silent
    condition. This asserts the absence structurally so it cannot be added back
    without a test failing.
    """
    for method in (ParamSet.get, ParamSet.number, ParamSet.sequence, ParamSet.numbers):
        parameters = set(inspect.signature(method).parameters)
        assert parameters == {"self", "path"}, (
            f"{method.__qualname__} must take only (self, path). A default value "
            f"argument would let a caller proceed without a hand-verified parameter."
        )


def test_loader_module_exposes_no_defaulting_helper() -> None:
    import engine.params.loader as loader

    for name in ("get_or", "get_default", "getdefault", "fallback"):
        assert not hasattr(loader, name), f"{name!r} would undermine the parameter rule."


# --- Lookup behaviour --------------------------------------------------------


def test_nested_lookup_by_dotted_path(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    assert federal.get("brackets.rates") == (0.1, 0.2, 0.3)


def test_traversing_through_a_scalar_raises(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(MissingParameterError) as exc:
        federal.get("basic_personal_amount.nested")
    assert "not a mapping" in str(exc.value)


def test_number_returns_a_float(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    assert federal.number("basic_personal_amount") == pytest.approx(1234.5)


def test_number_rejects_a_boolean(params_root: Path) -> None:
    """YAML ``true`` must never silently become ``1.0`` in a tax calculation."""
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(MalformedParamFileError):
        federal.number("indexed")


def test_number_rejects_a_string(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(MalformedParamFileError):
        federal.number("name")


def test_number_on_a_missing_key_raises_missing_not_malformed(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(MissingParameterError):
        federal.number("age_amount")


def test_numbers_returns_a_tuple_of_floats(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    edges = federal.numbers("brackets.edges")
    assert edges == (0.0, 100.0, 200.0)
    assert all(isinstance(edge, float) for edge in edges)


def test_numbers_rejects_a_scalar(params_root: Path) -> None:
    """A one-entry table is a data error worth surfacing, not a value to wrap."""
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(MalformedParamFileError):
        federal.numbers("basic_personal_amount")


def test_numbers_reports_the_offending_element_index(tmp_path: Path) -> None:
    year = tmp_path / "2030"
    year.mkdir()
    (year / "federal.yaml").write_text("rates: [0.1, oops, 0.3]\n", encoding="utf-8")
    federal = load_year(2030, tmp_path)["federal"]
    with pytest.raises(MalformedParamFileError) as exc:
        federal.numbers("rates")
    assert "element 1" in str(exc.value)


def test_has_reports_presence_without_raising(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    assert federal.has("basic_personal_amount")
    assert not federal.has("age_amount")


# --- Immutability ------------------------------------------------------------


def test_param_set_is_frozen(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises((AttributeError, TypeError)):
        federal.name = "tampered"  # type: ignore[misc]


def test_values_cannot_be_mutated(params_root: Path) -> None:
    """Parameters are shared across every path and every policy evaluation."""
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(TypeError):
        federal.values["basic_personal_amount"] = 0  # type: ignore[index]


def test_nested_mappings_cannot_be_mutated(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    with pytest.raises(TypeError):
        federal.get("brackets")["rates"] = ()  # type: ignore[index]


def test_sequences_load_as_tuples(params_root: Path) -> None:
    federal = load_year(2030, params_root)["federal"]
    assert isinstance(federal.get("brackets.edges"), tuple)


# --- Convenience accessors ---------------------------------------------------


def test_named_accessors_reach_the_right_files(params_root: Path) -> None:
    year = load_year(2030, params_root)
    assert year.federal.name == "federal"
    assert year.province("AB").name == "ab", "Province codes are case-insensitive."


def test_named_accessor_for_a_missing_file_raises(params_root: Path) -> None:
    year = load_year(2030, params_root)
    with pytest.raises(ParamFileMissingError):
        _ = year.cpp


# =============================================================================
# Merge keys, ordered maps
# =============================================================================


def _merge_bomb(levels: int) -> str:
    """Anchors ``b0`` to ``b<levels>``: each merges ten copies of the one before."""
    lines = ["b0: &b0 {" + ", ".join(f"k{j}: {j}" for j in range(10)) + "}"]
    for i in range(1, levels + 1):
        lines.append(f"b{i}: &b{i} {{<<: [{', '.join([f'*b{i - 1}'] * 10)}]}}")
    return "\n".join(lines) + "\n"


_MERGE_MESSAGE: Final[str] = (
    "line {line}, column {column}: a merge key (<<) is not accepted. "
    "Write the keys out in full, or repeat a whole value with an alias (*name)."
)


def _first_merge_key_position(text: str) -> tuple[int, int]:
    """The 1-based line and column of the first ``<<`` in ``text``, counted from the text."""
    index = text.index("<<")
    line_start = text.rfind("\n", 0, index) + 1
    return text.count("\n", 0, index) + 1, index - line_start + 1


def test_parse_yaml_refuses_a_merge_bomb_quickly() -> None:
    text = _merge_bomb(6)
    assert len(text) == 469

    start = time.perf_counter()
    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml(text)
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0
    # ``b1: &b1 {<<: ...``: line 2, and the ``<<`` follows the nine characters ``b1: &b1 {``.
    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=2, column=10)


def _flat_merge_list(n: int) -> str:
    """One ``n``-key mapping, then a mapping whose ``<<`` lists ``n`` aliases to it."""
    base = "b: &b {" + ", ".join(f"k{j}: {j}" for j in range(n)) + "}\n"
    return base + "m: {<<: [" + ", ".join(["*b"] * n) + "]}\n"


def _mappings_that_each_merge_one(n: int) -> str:
    """One ``n``-key mapping, then a list of ``n`` mappings that each merge it."""
    base = "b: &b {" + ", ".join(f"k{j}: {j}" for j in range(n)) + "}\n"
    return base + "m: [" + ", ".join(["{<<: *b}"] * n) + "]\n"


class _FlattenMappingCalledError(BaseException):
    """Raised by a stand-in for ``flatten_mapping``, which SafeLoader calls for every mapping it
    builds, merge key or not.

    A ``BaseException``, so that ``parse_yaml``'s ``except Exception`` cannot wrap it.
    """


def _forbid_flatten_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    import engine.params.loader as loader

    def flatten_mapping(*_args: object) -> None:
        raise _FlattenMappingCalledError

    monkeypatch.setattr(loader._UniqueKeyLoader, "flatten_mapping", flatten_mapping)


@pytest.mark.parametrize(
    ("text", "column"),
    [
        # ``m: {`` is four characters, so the ``<<`` is at column 5 of line 2.
        pytest.param(_flat_merge_list(4000), 5, id="a flat merge list"),
        # ``m: [{`` is five characters, so the ``<<`` is at column 6 of line 2.
        pytest.param(_mappings_that_each_merge_one(1000), 6, id="mappings that each merge one"),
    ],
)
def test_parse_yaml_refuses_a_merge_key_before_building_any_merge(
    text: str, column: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A merge key is refused while the document is composed, so PyYAML never merges."""
    _forbid_flatten_mapping(monkeypatch)

    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml(text)

    assert _first_merge_key_position(text) == (2, column)
    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=2, column=column)


def test_flatten_mapping_is_called_for_a_mapping_without_a_merge_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stand-in used above is reached by ordinary parsing, so a merge could not slip past it."""
    _forbid_flatten_mapping(monkeypatch)

    with pytest.raises(_FlattenMappingCalledError):
        parse_yaml("a: {b: 1}\n")


_MERGE_DOCUMENTS = [
    pytest.param(
        "base: &base\n  zzz_synthetic_key: 1\n  other_synthetic_key: 2\n"
        "merged:\n  <<: *base\n  other_synthetic_key: 3\n",
        id="override after a merge",
    ),
    pytest.param(
        "a: &a {k: 1}\nx:\n  b: &b\n    <<: *a\n    k: 2\nc:\n  <<: *b\n  k: 3\n",
        id="nested merge source",
    ),
    pytest.param(
        "a: &a {k: 1}\nx:\n  - &b\n    <<: *a\n    k: 2\nc:\n  <<: [*b]\n  k: 3\n",
        id="merge source in a sequence",
    ),
    pytest.param("a: &a {x: 1}\nb: &b {y: 2}\nm:\n  <<: *a\n  <<: *b\n", id="two merge keys"),
    pytest.param(
        "a: &a {x: 1, y: 1, z: 1}\nb: &b {y: 2, w: 2}\nm:\n  <<: [*a, *b]\n",
        id="precedence across a merge list",
    ),
    pytest.param(
        "a: &a {x: 1, y: 1, z: 1}\nb: &b {y: 2, w: 2}\nm:\n  <<: [*b, *a]\n",
        id="precedence across a reversed merge list",
    ),
    pytest.param(
        "a: &a {x: 1, y: 1}\nm:\n  y: 9\n  <<: *a\n  q: 0\n",
        id="explicit key before the merge",
    ),
    pytest.param(
        "a: &a {x: 1, y: 1}\nm:\n  q: 0\n  <<: *a\n  y: 9\n",
        id="explicit key after the merge",
    ),
    pytest.param(
        "a: &a {x: 1}\nb: &b {<<: *a, y: 2}\nc: &c {<<: *b, z: 3}\nd: {<<: [*c, *a], x: 7}\n",
        id="a merge whose source is a merge",
    ),
    pytest.param(
        "A: &A {1: a}\nB: &B {1.0: b}\nx: {<<: [*B, *A], 1: c}\n",
        id="1 and 1.0 across a merge list",
    ),
    pytest.param("A: &A {~: a}\nB: &B {null: b}\nx: {<<: [*B, *A], ~: c}\n", id="~ and null"),
    pytest.param(
        "A: &A {true: a}\nB: &B {yes: b}\nx: {<<: [*B, *A], true: c}\n", id="true and yes"
    ),
    pytest.param(
        "A: &A {1: a}\nB: &B {+1: b}\nC: &C {0x1: c}\nx: {<<: [*C, *B, *A], 1: d}\n",
        id="1, +1 and 0x1",
    ),
    pytest.param(
        "m0: &m0 {1.0: v00}\nm1: &m1 {+1: v10, <<: [*m0]}\nm2: {<<: [*m0, *m1], a: z}\n",
        id="three-level spellings",
    ),
    pytest.param(_merge_bomb(1), id="bomb level 1"),
    pytest.param(_merge_bomb(2), id="bomb level 2"),
    pytest.param(_merge_bomb(3), id="bomb level 3"),
    pytest.param(
        "a: &a {k: A}\nb: &b {k: B}\nm: {<<: [*a, *b]}\n", id="merge list, a repeated key"
    ),
    pytest.param("m: {<<: [{k: A}, {k: B}]}\n", id="inline merge list"),
    pytest.param(
        "a: &a {k: A}\nb: &b {k: B}\nm: {<<: [*a, *b], k: M}\n", id="own key over the merge"
    ),
    pytest.param(
        "a: &a {k: A}\nb: &b {<<: *a, k: B}\nm: {<<: *b}\n",
        id="a source's own key over its merge",
    ),
]


@pytest.mark.parametrize("text", _MERGE_DOCUMENTS)
def test_parse_yaml_refuses_a_merge_key_in_a_document_that_once_loaded(text: str) -> None:
    """Each document held a plain ``<<`` key as its first one, which is the one reported."""
    line, column = _first_merge_key_position(text)

    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml(text)

    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=line, column=column)


@pytest.mark.parametrize(
    ("text", "line", "column"),
    [
        # Each position is counted from the literal: the first character of the key node,
        # which for a tagged key is the tag.
        pytest.param("m:\n  <<: {a: 1}\n", 2, 3, id="block mapping, plain"),
        pytest.param("m: {<<: {a: 1}}\n", 1, 5, id="flow mapping"),
        pytest.param("<<: {a: 1}\n", 1, 1, id="top level"),
        pytest.param("m:\n  ? <<\n  : {a: 1}\n", 2, 5, id="explicit key"),
        pytest.param("m: {!!merge <<: {x: 1}}\n", 1, 5, id="tagged scalar key"),
        pytest.param(
            "!<tag:yaml.org,2002:merge> zz: {a: 1}\n", 1, 1, id="verbatim merge tag, any text"
        ),
        pytest.param("a: &a {x: 1}\nb: &b {y: 2}\nm:\n  <<: [*a, *b]\n", 4, 3, id="merge list"),
        pytest.param("m:\n  <<: 1\n", 2, 3, id="value that is not a mapping"),
        # ``m: {`` is four characters and the key node starts at the ``!``: column 5.
        pytest.param("m: {! <<: {a: 1}}\n", 1, 5, id="non-specific tag"),
        pytest.param("m: {! '<<': {a: 1}}\n", 1, 5, id="non-specific tag, quoted"),
        pytest.param("m: [<<: {a: 1}]\n", 1, 5, id="mapping inside a sequence"),
        pytest.param("m: !!omap\n- <<: {a: 1}\n", 2, 3, id="omap entry"),
        pytest.param("m: !!pairs\n- <<: 1\n", 2, 3, id="pairs entry"),
        pytest.param("m: !!set {<<}\n", 1, 11, id="set"),
        pytest.param("m: {? !!merge {a: 1} : 1}\n", 1, 7, id="mapping key tagged as a merge"),
        pytest.param("m: {? !!merge [{a: 1}] : 1}\n", 1, 7, id="sequence key tagged as a merge"),
    ],
)
def test_parse_yaml_refuses_a_merge_key(text: str, line: int, column: int) -> None:
    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml(text)

    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=line, column=column)
    assert isinstance(excinfo.value, ValueError)
    assert not isinstance(excinfo.value, yaml.YAMLError)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("'<<': 1\n", {"<<": 1}, id="single-quoted"),
        pytest.param('"<<": 1\n', {"<<": 1}, id="double-quoted"),
        pytest.param("!!str <<: 1\n", {"<<": 1}, id="str-tagged"),
        pytest.param("<<x: 1\n", {"<<x": 1}, id="longer plain text"),
    ],
)
def test_parse_yaml_takes_a_quoted_or_str_tagged_merge_spelling_as_text(
    text: str, expected: dict[str, int]
) -> None:
    assert parse_yaml(text) == expected


@pytest.mark.parametrize("text", ["x: <<\n", "m: !!merge 1\n", "m: [<<]\n"])
def test_parse_yaml_keeps_pyyaml_s_error_for_a_merge_tagged_value(text: str) -> None:
    """Only a mapping key is refused as a merge key; a value keeps PyYAML's own error."""
    with pytest.raises(yaml.constructor.ConstructorError) as excinfo:
        parse_yaml(text)

    assert not isinstance(excinfo.value, YamlMergeKeyError)
    assert "tag:yaml.org,2002:merge" in str(excinfo.value)


def test_parse_yaml_reports_a_repeat_before_a_later_merge_key() -> None:
    with pytest.raises(DuplicateYamlKeyError):
        parse_yaml("m: {a: 1, a: 2, <<: {b: 1}}\n")


def test_parse_yaml_reports_a_merge_key_before_a_later_repeat() -> None:
    text = (
        "base: &base\n"
        "  zzz_synthetic_key: 1\n"
        "  other_synthetic_key: 2\n"
        "merged:\n"
        "  <<: *base\n"
        "  other_synthetic_key: 3\n"
        "  other_synthetic_key: 4\n"
    )
    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml(text)

    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=5, column=3)


def test_parse_yaml_reports_a_merge_key_ahead_of_a_later_syntax_error() -> None:
    """The mapping is composed when it ends, so before the unclosed ``[`` on line 2 is met.

    ``m: {`` is four characters, so the ``<<`` is at line 1, column 5.
    """
    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml("m: {<<: {a: 1}}\nx: [unclosed\n")

    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=1, column=5)
    assert not isinstance(excinfo.value, yaml.YAMLError)


def test_parse_yaml_reports_a_merge_key_made_through_an_alias_at_the_anchor() -> None:
    """The key of ``m`` is ``*k``, an alias of the plain ``<<`` on line 1.

    The key node is the anchored one, which starts at the ``&``: ``k: `` is three characters,
    so line 1, column 4.
    """
    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml("k: &k <<\nm: {? *k : 1}\n")

    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=1, column=4)


def test_parse_yaml_reports_a_nested_merge_key_before_its_parent_s() -> None:
    """A mapping is composed before the one holding it, so the inner ``<<`` is the one reported.

    The outer ``<<`` is at line 2, column 3. The inner one follows ``  <<: {``, seven
    characters, so it is at column 8.
    """
    with pytest.raises(YamlMergeKeyError) as excinfo:
        parse_yaml("m:\n  <<: {<<: {a: 1}}\n")

    assert str(excinfo.value) == _MERGE_MESSAGE.format(line=2, column=8)


# Keys that read as numbers, booleans and null in more than one spelling, none of them one of
# the YAML 1.1 octal (``010``) or base-60 (``1:40``) forms the loader reads as text, and none
# of them ``<<``. It is why ``safe_load`` is a valid oracle for these documents.
_RANDOM_KEYS = ["1", "1.0", "+1", "0x1", "true", "yes", "~", "null", "a", "'1'"]


def _random_alias_document(rng: random.Random) -> str:
    lines = []
    for m in range(4):
        keys = rng.sample(_RANDOM_KEYS, rng.randint(1, 3))
        pairs = [f"{key}: v{m}{j}" for j, key in enumerate(keys)]
        if m > 0 and rng.random() < 0.8:
            pairs.insert(rng.randint(0, len(pairs)), f"r{m}: *m{rng.randrange(m)}")
        lines.append(f"m{m}: &m{m} {{{', '.join(pairs)}}}")
    return "\n".join(lines) + "\n"


def test_parse_yaml_matches_safe_load_on_random_alias_documents() -> None:
    """Draw documents until 2,000 are accepted; a draw with a repeat is legitimately refused.

    Most keys in the list read the same as another once built (``1``, ``1.0``, ``+1``,
    ``0x1``, ``true`` and ``yes`` are one key), so many draws are refused. No document holds
    a merge key, and ``_RANDOM_KEYS`` holds no octal or base-60 spelling, so ``safe_load``
    reads each document as ``parse_yaml`` does.
    """
    rng = random.Random(7)
    compared = 0
    for _ in range(20_000):
        text = _random_alias_document(rng)
        assert "<<" not in text
        try:
            loaded = parse_yaml(text)
        except DuplicateYamlKeyError:
            continue
        assert repr(loaded) == repr(yaml.safe_load(text)), text
        compared += 1
        if compared == 2_000:
            break
    assert compared >= 1_000


_REPO_ROOT: Final = Path(__file__).resolve().parents[2]


def _tracked_yaml_files(root: Path = _REPO_ROOT) -> list[str]:
    listing = subprocess.run(
        ["git", "ls-files", "-z", "*.yaml", "*.yml"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout.split(b"\0")
    return [str(root / os.fsdecode(name)) for name in listing if name]


@pytest.mark.parametrize(
    "path",
    _tracked_yaml_files(),
    ids=lambda path: Path(path).relative_to(_REPO_ROOT).as_posix(),
)
def test_parse_yaml_matches_safe_load_on_every_tracked_yaml(
    path: str, request: pytest.FixtureRequest
) -> None:
    relative = Path(path).relative_to(_REPO_ROOT).as_posix()
    assert request.node.callspec.id == relative.encode("unicode_escape").decode("ascii"), (
        f"test ID {request.node.callspec.id!r} is not the relative path {relative!r}"
    )
    text = Path(path).read_text(encoding="utf-8")
    assert repr(parse_yaml(text)) == repr(yaml.safe_load(text))


def test_tracked_yaml_listing_is_not_empty() -> None:
    assert len(_tracked_yaml_files()) > 10


@pytest.mark.usefixtures("isolated_git_environment")
def test_tracked_yaml_listing_keeps_names_with_spaces_and_non_ascii(tmp_path: Path) -> None:
    names = ["a b.yaml", "é.yaml", "sub/c.yml", "d.txt", os.fsdecode(b"\xff.yaml")]
    for name in names:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("k: 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "--force", "."], cwd=tmp_path, check=True, capture_output=True)

    assert sorted(_tracked_yaml_files(tmp_path)) == sorted(
        str(tmp_path / name) for name in names if not name.endswith(".txt")
    )


def test_parse_yaml_refuses_a_repeated_key_in_an_omap() -> None:
    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml("o: !!omap [{a: 1}, {a: 2}]\n")

    message = str(excinfo.value)
    assert "line 1" in message
    assert repr("a") in message
    assert "ordered map" in message


def test_parse_yaml_refuses_an_omap_repeat_that_reads_the_same() -> None:
    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml("o: !!omap [{1: x}, {1.0: y}]\n")

    assert "ordered map" in str(excinfo.value)


def test_parse_yaml_keeps_an_omap_without_repeats() -> None:
    text = "o: !!omap [{a: 1}, {b: 2}, {c: 3}]\n"
    assert parse_yaml(text) == yaml.safe_load(text)
    assert parse_yaml(text) == {"o": [("a", 1), ("b", 2), ("c", 3)]}


def test_parse_yaml_keeps_repeated_keys_in_pairs() -> None:
    text = "o: !!pairs [{a: 1}, {a: 2}]\n"
    assert parse_yaml(text) == yaml.safe_load(text)
    assert parse_yaml(text) == {"o": [("a", 1), ("a", 2)]}


def test_omap_override_leaves_safe_load_alone() -> None:
    assert yaml.safe_load("o: !!omap [{a: 1}, {a: 2}]\n") == {"o": [("a", 1), ("a", 2)]}


# --- Directories the operating system will not read ---------------------------

DENIED = os.strerror(errno.EACCES)

Lock = Callable[[Path, int], None]


def _assert_refused(action: Callable[[], object]) -> None:
    """The operating system, not the loader, refuses ``action`` with a ``PermissionError``."""
    with pytest.raises(PermissionError):
        action()


def _lookup_message(year: int | str, root: Path) -> str:
    return f"Cannot look up tax year {year} in the parameters directory {root}: {DENIED}."


def _listing_message(directory: Path) -> str:
    return f"Cannot list the parameters directory {directory}: {DENIED}."


def _root_with_a_year(tmp_path: Path, params_root: Path, name: str = "root") -> Path:
    """A fresh root inside ``tmp_path``, which is also the fixture's root.

    It holds a copy of the fixture's 2030 directory.
    """
    root = tmp_path / name
    shutil.copytree(params_root / "2030", root / "2030")
    return root


def test_a_root_that_cannot_be_entered_or_read_is_unreadable(params_root: Path, lock: Lock) -> None:
    lock(params_root, 0o000)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        load_year(2030, params_root)
    assert str(exc.value) == _lookup_message(2030, params_root)


def test_a_root_that_can_be_read_but_not_entered_is_unreadable(
    params_root: Path, lock: Lock
) -> None:
    lock(params_root, 0o444)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        load_year(2030, params_root)
    assert str(exc.value) == _lookup_message(2030, params_root)


@pytest.mark.parametrize("present", [True, False], ids=["present", "absent"])
def test_a_root_whose_parent_cannot_be_entered_is_unreadable(
    tmp_path: Path, params_root: Path, lock: Lock, present: bool
) -> None:
    parent = tmp_path / "outer"
    root = parent / "params"
    if present:
        shutil.copytree(params_root / "2030", root / "2030")
    else:
        parent.mkdir()
        assert not root.exists()
    lock(parent, 0o000)
    _assert_refused(root.stat)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        load_year(2030, root)
    assert str(exc.value) == _lookup_message(2030, root)


def test_a_root_that_can_be_entered_but_not_read_still_loads(params_root: Path, lock: Lock) -> None:
    before = load_year(2030, params_root).names()
    assert before == ("ab", "federal")
    lock(params_root, 0o111)
    _assert_refused(lambda: list(params_root.iterdir()))
    assert load_year(2030, params_root).names() == before


@pytest.mark.parametrize("mode", [0o000, 0o111], ids=["000", "111"])
def test_a_year_directory_that_cannot_be_listed_is_unreadable(
    params_root: Path, lock: Lock, mode: int
) -> None:
    year_dir = params_root / "2030"
    lock(year_dir, mode)
    _assert_refused(lambda: list(year_dir.iterdir()))
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        load_year(2030, params_root)
    assert str(exc.value) == _listing_message(year_dir)


def test_a_year_directory_that_can_be_read_but_not_entered_names_the_file(
    params_root: Path, lock: Lock
) -> None:
    year_dir = params_root / "2030"
    first = sorted(year_dir.glob("*.yaml"))[0]
    lock(year_dir, 0o444)
    assert first in list(year_dir.iterdir())  # the listing works
    with pytest.raises(ParamFileMissingError) as exc:
        load_year(2030, params_root)
    assert str(exc.value).startswith(f"Cannot read parameter file {first}: ")


def test_an_unreadable_parameter_file_is_a_file_error(params_root: Path, lock: Lock) -> None:
    path = params_root / "2030" / "ab.yaml"
    lock(path, 0o000)
    with pytest.raises(PermissionError) as refused:
        path.read_text(encoding="utf-8")
    with pytest.raises(ParamFileMissingError) as exc:
        load_year(2030, params_root)
    assert str(exc.value) == f"Cannot read parameter file {path}: {refused.value}"


def test_a_missing_year_under_a_root_that_cannot_be_listed_says_unknown(
    params_root: Path, lock: Lock
) -> None:
    lock(params_root, 0o111)
    _assert_refused(lambda: list(params_root.iterdir()))
    with pytest.raises(ParamYearMissingError) as exc:
        load_year(1999, params_root)
    assert str(exc.value).endswith(
        f"Available years: unknown — {params_root} cannot be listed: {DENIED}."
    )


def test_a_missing_year_under_a_root_that_cannot_be_entered_is_unreadable(
    params_root: Path, lock: Lock
) -> None:
    lock(params_root, 0o444)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        load_year(1999, params_root)
    assert str(exc.value) == _lookup_message(1999, params_root)


def _root_with_an_unlookable_year(tmp_path: Path, params_root: Path, lock: Lock) -> Path:
    """A root whose ``2031`` is a symlink into a directory the process cannot enter."""
    root = _root_with_a_year(tmp_path, params_root)
    other = tmp_path / "other"
    (other / "inner").mkdir(parents=True)
    (root / "2031").symlink_to(other / "inner", target_is_directory=True)
    lock(other, 0o000)
    _assert_refused(lambda: (root / "2031").stat())
    return root


def test_a_year_entry_that_cannot_be_looked_up_is_left_out_of_the_available_years(
    tmp_path: Path, params_root: Path, lock: Lock
) -> None:
    root = _root_with_an_unlookable_year(tmp_path, params_root, lock)
    with pytest.raises(ParamYearMissingError) as with_link:
        load_year(1999, root)
    (root / "2031").unlink()
    with pytest.raises(ParamYearMissingError) as without_link:
        load_year(1999, root)
    assert "2030" in str(with_link.value)
    assert "2031" not in str(with_link.value)
    assert str(with_link.value) == str(without_link.value)


def test_a_root_that_is_a_symlink_loop_is_missing(tmp_path: Path) -> None:
    root = tmp_path / "loop"
    root.symlink_to("loop")
    with pytest.raises(OSError) as raised:
        root.stat()
    assert raised.value.errno == errno.ELOOP
    with pytest.raises(ParamYearMissingError) as exc:
        load_year(2030, root)
    assert str(exc.value) == (
        f"No parameters for tax year 2030: {root / '2030'} does not exist. "
        "Available years: none — the params root itself does not exist."
    )


def test_a_year_that_is_a_symlink_loop_is_missing(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "1999").symlink_to(root / "1999")
    with pytest.raises(ParamYearMissingError) as exc:
        load_year(1999, root)
    assert "does not exist" in str(exc.value)


def test_a_root_with_a_nul_byte_is_missing(tmp_path: Path) -> None:
    with pytest.raises(ParamYearMissingError) as exc:
        load_year(2030, tmp_path / "a\0b")
    assert "the params root itself does not exist" in str(exc.value)


def test_the_year_listing_matches_glob(tmp_path: Path) -> None:
    year_dir = tmp_path / "2030"
    year_dir.mkdir()
    created = [
        "a.yaml",
        ".h.yaml",
        ".yaml",
        "b.YAML",
        "c.yaml.bak",
        "d.yml",
        "n\n.yaml",
        "a[1].yaml",
        "*.yaml",
        "x.yaml ",
        "é.yaml",
    ]
    for name in created:
        (year_dir / name).write_text("", encoding="utf-8")
    (year_dir / "link.yaml").symlink_to(year_dir / "a.yaml")
    (year_dir / "sub").mkdir()
    (year_dir / "sub" / "nested.yaml").write_text("", encoding="utf-8")
    matched = sorted(path.stem for path in year_dir.glob("*.yaml"))
    assert len(matched) >= 8
    assert sum(1 for name in [*created, "sub"] if Path(name).stem not in matched) >= 4
    assert load_year(2030, tmp_path).names() == tuple(matched)


@pytest.mark.parametrize("kind", ["directory", "broken link"])
def test_a_directory_or_broken_link_named_yaml_is_a_file_error(tmp_path: Path, kind: str) -> None:
    year_dir = tmp_path / "2030"
    year_dir.mkdir()
    path = year_dir / ("dir.yaml" if kind == "directory" else "broken.yaml")
    if kind == "directory":
        path.mkdir()
    else:
        path.symlink_to(year_dir / "absent")
    with pytest.raises(ParamFileMissingError) as exc:
        load_year(2030, tmp_path)
    assert str(exc.value).startswith(f"Cannot read parameter file {path}: ")


# --- check_params_root --------------------------------------------------------


def test_check_passes_a_readable_root(tmp_path: Path, params_root: Path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(DEFAULT_PARAMS_ROOT, copy)
    assert check_params_root(params_root) is None
    assert check_params_root(copy) is None


def test_check_passes_an_empty_readable_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    assert check_params_root(root) is None


@pytest.mark.parametrize("kind", ["absent", "file"])
def test_check_passes_a_root_that_does_not_exist_or_is_a_file(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "root"
    if kind == "file":
        root.write_text("not a directory\n", encoding="utf-8")
    assert check_params_root(root) is None


@pytest.mark.parametrize("present", [True, False], ids=["present", "absent"])
def test_check_refuses_a_root_whose_parent_cannot_be_entered(
    tmp_path: Path, params_root: Path, lock: Lock, present: bool
) -> None:
    parent = tmp_path / "outer"
    root = parent / "params"
    if present:
        shutil.copytree(params_root / "2030", root / "2030")
    else:
        parent.mkdir()
        assert not root.exists()
    lock(parent, 0o000)
    _assert_refused(root.stat)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        check_params_root(root)
    assert str(exc.value) == f"Cannot look up the parameters directory {root}: {DENIED}."


def test_check_refuses_a_root_that_cannot_be_entered_or_read(params_root: Path, lock: Lock) -> None:
    lock(params_root, 0o000)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        check_params_root(params_root)
    assert str(exc.value) == _listing_message(params_root)


def test_check_passes_a_root_that_can_be_entered_but_not_read(
    params_root: Path, lock: Lock
) -> None:
    lock(params_root, 0o111)
    _assert_refused(lambda: list(params_root.iterdir()))
    assert check_params_root(params_root) is None


def test_check_passes_a_root_that_can_be_entered_but_not_read_holding_an_unreadable_year(
    params_root: Path, lock: Lock
) -> None:
    lock(params_root / "2030", 0o000)
    lock(params_root, 0o111)
    _assert_refused(lambda: list(params_root.iterdir()))
    _assert_refused(lambda: list((params_root / "2030").iterdir()))
    assert check_params_root(params_root) is None


def test_check_passes_a_root_that_can_be_entered_but_not_read_holding_an_unlookable_year(
    tmp_path: Path, params_root: Path, lock: Lock
) -> None:
    root = _root_with_an_unlookable_year(tmp_path, params_root, lock)
    lock(root, 0o111)
    _assert_refused(lambda: list(root.iterdir()))
    _assert_refused(lambda: (root / "2031").stat())
    assert check_params_root(root) is None


def test_check_refuses_a_root_that_can_be_read_but_not_entered(
    tmp_path: Path, params_root: Path, lock: Lock
) -> None:
    root = _root_with_a_year(tmp_path, params_root)
    lock(root, 0o444)
    assert [entry.name for entry in root.iterdir()] == ["2030"]
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        check_params_root(root)
    assert str(exc.value) == _lookup_message(2030, root)


def test_check_refuses_a_root_that_can_be_read_but_not_entered_holding_a_year_file(
    tmp_path: Path, lock: Lock
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "2031").write_text("", encoding="utf-8")
    lock(root, 0o444)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        check_params_root(root)
    assert str(exc.value) == _lookup_message(2031, root)


@pytest.mark.parametrize("mode", [0o000, 0o111], ids=["000", "111"])
def test_check_refuses_a_year_directory_that_cannot_be_listed(
    params_root: Path, lock: Lock, mode: int
) -> None:
    year_dir = params_root / "2030"
    lock(year_dir, mode)
    _assert_refused(lambda: list(year_dir.iterdir()))
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        check_params_root(params_root)
    assert str(exc.value) == _listing_message(year_dir)


def test_check_skips_entries_not_named_as_years(tmp_path: Path, lock: Lock) -> None:
    root = tmp_path / "root"
    names = ["lost+found", "templates", "²"]
    for name in names:
        (root / name).mkdir(parents=True)
    (root / "2031").write_text("not a directory\n", encoding="utf-8")
    for name in names:
        lock(root / name, 0o000)
    _assert_refused(lambda: list((root / "lost+found").iterdir()))
    assert check_params_root(root) is None


@pytest.mark.parametrize("kind", ["year directory", "file"])
def test_check_does_not_read_files(params_root: Path, lock: Lock, kind: str) -> None:
    year_dir = params_root / "2030"
    lock(
        year_dir if kind == "year directory" else year_dir / "ab.yaml",
        0o444 if kind == "year directory" else 0o000,
    )
    assert check_params_root(params_root) is None
    with pytest.raises(ParamFileMissingError):
        load_year(2030, params_root)


def test_check_refuses_a_year_entry_that_cannot_be_looked_up(
    tmp_path: Path, params_root: Path, lock: Lock
) -> None:
    root = _root_with_an_unlookable_year(tmp_path, params_root, lock)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        check_params_root(root)
    assert str(exc.value) == _lookup_message(2031, root)


def _too_long(tmp_path: Path) -> Path:
    name_max = os.pathconf(tmp_path, "PC_NAME_MAX")
    assert name_max > 0, "the filesystem reports no limit on a name's length"
    return tmp_path / ("x" * (name_max + 1))


def test_a_root_whose_name_is_too_long_is_unreadable(tmp_path: Path) -> None:
    root = _too_long(tmp_path)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        load_year(2030, root)
    reason = os.strerror(errno.ENAMETOOLONG)
    assert str(exc.value) == (
        f"Cannot look up tax year 2030 in the parameters directory {root}: {reason}."
    )


def test_check_refuses_a_root_whose_name_is_too_long(tmp_path: Path) -> None:
    root = _too_long(tmp_path)
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        check_params_root(root)
    reason = os.strerror(errno.ENAMETOOLONG)
    assert str(exc.value) == f"Cannot look up the parameters directory {root}: {reason}."


def test_check_passes_a_root_that_can_be_read_but_not_entered_with_no_year(
    tmp_path: Path, lock: Lock
) -> None:
    root = tmp_path / "root"
    (root / "templates").mkdir(parents=True)
    lock(root, 0o444)
    _assert_refused((root / "templates").stat)
    assert check_params_root(root) is None
    with pytest.raises(ParamDirectoryUnreadableError) as exc:
        load_year(2030, root)
    assert str(exc.value) == _lookup_message(2030, root)


@pytest.mark.parametrize("kind", ["loop", "nul"])
def test_check_passes_a_root_that_is_a_symlink_loop_or_holds_a_nul_byte(
    tmp_path: Path, kind: str
) -> None:
    if kind == "loop":
        root = tmp_path / "loop"
        root.symlink_to(root.name)
    else:
        root = tmp_path / "a\0b"
    assert check_params_root(root) is None


def test_check_passes_a_year_entry_that_is_a_symlink_loop(
    tmp_path: Path, params_root: Path
) -> None:
    root = _root_with_a_year(tmp_path, params_root)
    (root / "2031").symlink_to("2031")
    with pytest.raises(OSError) as raised:
        (root / "2031").stat()
    assert raised.value.errno == errno.ELOOP
    assert check_params_root(root) is None


# --- Finite numbers and integers ---------------------------------------------

_SYNTHETIC_FILE: Final[Path] = Path("/synthetic/params/2099/example.yaml")


def _synthetic(values: dict[str, Any]) -> ParamSet:
    """A parameter set over obviously synthetic values, frozen like a loaded one."""
    return ParamSet("example", 2099, _SYNTHETIC_FILE, MappingProxyType(values))


def _where(key: str) -> str:
    return f"{_SYNTHETIC_FILE}[{key}]"


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
def test_number_refuses_a_non_finite_value(value: float) -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": value}).number("key")
    assert str(raised.value) == f"{_where('key')}: expected a finite number, found {value!r}."


def test_number_refuses_an_int_too_large_for_a_float() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": 10**400}).number("key")
    assert str(raised.value) == f"{_where('key')}: expected a finite number, found {10**400!r}."


def test_number_accepts_the_extreme_finite_values() -> None:
    ps = _synthetic({"big": 1.7976931348623157e308, "tiny": 5e-324, "zero": -0.0, "int": 2**1023})
    assert ps.number("big") == 1.7976931348623157e308
    assert ps.number("tiny") == 5e-324
    assert math.copysign(1.0, ps.number("zero")) == -1.0
    assert ps.number("int") == float(2**1023)


@pytest.mark.parametrize(
    ("elements", "index", "shown"),
    [
        ((1.0, math.nan, 2.0), 1, "nan"),
        ((10**400, 1.0), 0, repr(10**400)),
        ((1.0, 2.0, -math.inf), 2, "-inf"),
    ],
    ids=["nan", "huge-int", "-inf"],
)
def test_numbers_refuses_a_non_finite_element_naming_its_index(
    elements: tuple[float, ...], index: int, shown: str
) -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": elements}).numbers("key")
    assert str(raised.value) == (
        f"{_where('key')}: element {index} is {shown}, expected a finite number."
    )


def test_integer_returns_an_int_for_a_yaml_int() -> None:
    result = _synthetic({"key": 71}).integer("key")
    assert result == 71
    assert type(result) is int


def test_integer_accepts_an_integral_float_and_returns_an_int() -> None:
    ps = _synthetic({"a": 71.0, "b": -0.0})
    assert ps.integer("a") == 71
    assert type(ps.integer("a")) is int
    assert ps.integer("b") == 0
    assert type(ps.integer("b")) is int


def test_integer_keeps_a_yaml_int_beyond_float_precision_exact() -> None:
    assert _synthetic({"key": 2**53 + 1}).integer("key") == 2**53 + 1


def test_integer_refuses_a_fraction() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": 110.5}).integer("key")
    assert str(raised.value) == f"{_where('key')}: expected an integer, found 110.5."


@pytest.mark.parametrize(
    "value", [math.nan, math.inf, -math.inf, 10**400], ids=["nan", "inf", "-inf", "huge-int"]
)
def test_integer_refuses_a_non_finite_value(value: float) -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": value}).integer("key")
    assert str(raised.value) == f"{_where('key')}: expected a finite number, found {value!r}."


@pytest.mark.parametrize(
    ("value", "shown"), [(True, "bool (True)"), ("71", "str ('71')")], ids=["bool", "str"]
)
def test_integer_refuses_a_boolean_and_a_string(value: object, shown: str) -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": value}).integer("key")
    assert str(raised.value) == f"{_where('key')}: expected an integer, found {shown}."


def test_integer_on_a_missing_key_raises_missing_not_malformed() -> None:
    with pytest.raises(MissingParameterError):
        _synthetic({"other": 1}).integer("key")


def test_integer_value_messages_begin_with_the_where_it_is_given() -> None:
    where = "/synthetic/file.yaml[some.path.0.age]"
    for value in ("x", math.nan, 1.5):
        with pytest.raises(MalformedParamFileError) as raised:
            integer_value(value, where)
        assert str(raised.value).startswith(f"{where}: ")
    assert integer_value(71.0, where) == 71


def test_integer_keys_returns_the_keys_as_ints_in_file_order() -> None:
    ps = _synthetic({"table": MappingProxyType({"72": 1.0, "71": 2.0, "0": 3.0, "-3": 4.0})})
    assert ps.integer_keys("table") == (72, 71, 0, -3)


@pytest.mark.parametrize("key", ["071", "71.0", "x", "+7", "-0", " 7", "7 ", "7_1", "\u0663"])
def test_integer_keys_refuses_a_key_not_in_plain_decimal(key: str) -> None:
    ps = _synthetic({"table": MappingProxyType({"70": 1.0, key: 2.0})})
    with pytest.raises(MalformedParamFileError) as raised:
        ps.integer_keys("table")
    assert str(raised.value) == (
        f"{_where('table')}: key {key!r} is not an integer written in plain decimal, such as 71."
    )


def test_integer_keys_refuses_a_non_mapping() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"table": (1.0, 2.0)}).integer_keys("table")
    assert str(raised.value) == f"{_where('table')}: expected a mapping, found tuple ((1.0, 2.0))."


def test_integer_keys_refuses_an_empty_mapping() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"table": MappingProxyType({})}).integer_keys("table")
    assert str(raised.value) == (
        f"{_where('table')}: the mapping is empty; a table needs at least one row."
    )


def test_integer_keys_on_a_missing_key_raises_missing() -> None:
    with pytest.raises(MissingParameterError):
        _synthetic({"other": 1}).integer_keys("table")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, True),
        (-0.0, True),
        (1e308, True),
        (2**1023, True),
        (math.nan, False),
        (math.inf, False),
        (-math.inf, False),
        (10**400, False),
    ],
)
def test_is_finite(value: float, expected: bool) -> None:
    assert is_finite(value) is expected


def _numeric_leaves(node: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Every dotted path to an int or float leaf under nested mappings, not into lists."""
    for key, child in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(child, Mapping):
            yield from _numeric_leaves(child, path)
        elif isinstance(child, (int, float)) and not isinstance(child, bool):
            yield path, child


def _all_files_2026() -> list[ParamSet]:
    year = load_year(2026)
    return [year[name] for name in year.names()]


#: Measured on the shipped 2026 files: the leaf count the walk visits, the
#: number of all-numeric lists, and the integer-like keys. Floors, so that an
#: empty walk cannot pass.
_MIN_SCALAR_LEAVES: Final[int] = 359
_MIN_NUMERIC_LISTS: Final[int] = 22
_MIN_INTEGER_LIKE_LEAVES: Final[int] = 19


def _is_integer_like(path: str) -> bool:
    return (
        path.endswith(("_age_years", "_months"))
        or path == "filing_month"
        or path.endswith("restored_after_n_year_ends")
    )


def _walk_lists(node: Any, prefix: str = "") -> Iterator[tuple[str, tuple[Any, ...]]]:
    for key, child in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(child, Mapping):
            yield from _walk_lists(child, path)
        elif isinstance(child, tuple) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in child
        ):
            yield path, child


def test_number_matches_float_on_every_repository_leaf() -> None:
    scalars = 0
    lists = 0
    for ps in _all_files_2026():
        for path, raw in _numeric_leaves(ps.values):
            assert ps.number(path) == float(raw), (ps.name, path)
            scalars += 1
        for path, raw in _walk_lists(ps.values):
            assert ps.numbers(path) == tuple(float(v) for v in raw), (ps.name, path)
            lists += 1
    assert scalars >= _MIN_SCALAR_LEAVES
    assert lists >= _MIN_NUMERIC_LISTS


def test_integer_matches_number_on_every_integer_like_repository_key() -> None:
    checked = 0
    for ps in _all_files_2026():
        for path, _ in _numeric_leaves(ps.values):
            if _is_integer_like(path):
                assert ps.integer(path) == ps.number(path), (ps.name, path)
                assert type(ps.integer(path)) is int, (ps.name, path)
                checked += 1
    assert checked >= _MIN_INTEGER_LIKE_LEAVES


# =============================================================================
# Keys and values a parameter file may not hold (issue 99)
# =============================================================================


@pytest.fixture
def int_digit_limit() -> Iterator[None]:
    """Pin Python's limit on integer digits to its minimum for one test.

    ``PYTHONINTMAXSTRDIGITS`` then cannot change whether an integer is "too
    long to write in decimal".
    """
    old = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(640)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(old)


def _write_federal(tmp_path: Path, text: str) -> Path:
    year = tmp_path / "2030"
    year.mkdir(exist_ok=True)
    path = year / "federal.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _cut(shown: str) -> str:
    return shown[:40] + "…"


def _oracle_hex_key(literal: str) -> str:
    """The shown form of an integer key, built from what PyYAML makes of ``literal``."""
    (value,) = yaml.safe_load(f"? {literal}\n: 1\n")
    return _cut(hex(value))


_HUGE_INT_SPELLINGS: Final[tuple[Any, ...]] = (
    pytest.param("0x" + "f" * 600, id="hex"),
    pytest.param("-0x" + "f" * 600, id="negative-hex"),
    pytest.param("0b" + "1" * 2200, id="binary"),
)


@pytest.mark.parametrize(
    ("text", "place"),
    [
        pytest.param("a: !!set {x, y}\n", "at a", id="in-a-mapping"),
        pytest.param("a: !!set {}\n", "at a", id="empty"),
        pytest.param("a: [1, !!set {x}]\n", "at a.1", id="in-a-list"),
        pytest.param("a: {b: !!set {x}}\n", "at a.b", id="nested"),
    ],
)
def test_a_set_value_is_refused_naming_its_place(tmp_path: Path, text: str, place: str) -> None:
    path = _write_federal(tmp_path, text)

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    assert str(excinfo.value) == (
        f"{path}: the value {place} is a set (!!set), which does not keep the order it was "
        "written in. Write it as a list."
    )
    assert isinstance(excinfo.value.__cause__, MalformedParamFileError)


_NOT_TEXT_MESSAGE: Final[str] = (
    "key {shown} in the mapping {location} is neither text nor an integer. Write it as "
    "plain text, without a tag such as !!binary, and quote it if YAML would read it as "
    "something else, as it reads on, 1.5 or 2026-01-01."
)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        pytest.param("!!binary aw==: 1\n", "b'k'", id="binary"),
        pytest.param("on: 1\n", "True", id="bool"),
        pytest.param("1.5: 1\n", "1.5", id="float"),
        pytest.param("~: 1\n", "None", id="null"),
        pytest.param("2026-01-01: 1\n", "datetime.date(2026, 1, 1)", id="date"),
        pytest.param(
            "2026-01-01 10:00:00: 1\n",
            "datetime.datetime(2026, 1, 1, 10, 0)",
            id="timestamp",
        ),
    ],
)
def test_a_mapping_key_that_is_neither_text_nor_an_integer_is_refused(
    tmp_path: Path, text: str, shown: str
) -> None:
    path = _write_federal(tmp_path, text)

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    expected = _NOT_TEXT_MESSAGE.format(shown=shown, location="at the top level")
    assert str(excinfo.value) == f"{path}: {expected}"
    assert isinstance(excinfo.value.__cause__, MalformedParamFileError)


def test_a_nested_key_that_is_not_text_names_its_mapping(tmp_path: Path) -> None:
    path = _write_federal(tmp_path, "outer:\n  - {true: 1}\n")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    expected = _NOT_TEXT_MESSAGE.format(shown="True", location="at outer.0")
    assert str(excinfo.value) == f"{path}: {expected}"


def test_a_long_key_that_is_not_text_is_shown_cut(tmp_path: Path) -> None:
    encoded = base64.b64encode(b"k" * 100).decode("ascii")
    path = _write_federal(tmp_path, f"? !!binary {encoded}\n: 1\n")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    expected = _NOT_TEXT_MESSAGE.format(shown=_cut(repr(b"k" * 100)), location="at the top level")
    assert str(excinfo.value) == f"{path}: {expected}"


_HUGE_KEY_MESSAGE: Final[str] = (
    "key {shown} in the mapping {location} is an integer with more digits than Python "
    "will write in decimal."
)


@pytest.mark.usefixtures("int_digit_limit")
@pytest.mark.parametrize("literal", _HUGE_INT_SPELLINGS)
def test_an_integer_key_too_long_for_decimal_is_refused_shown_in_hex(
    tmp_path: Path, literal: str
) -> None:
    path = _write_federal(tmp_path, f"? {literal}\n: 1\n")
    shown = _oracle_hex_key(literal)

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    expected = _HUGE_KEY_MESSAGE.format(shown=shown, location="at the top level")
    assert str(excinfo.value) == f"{path}: {expected}"
    assert isinstance(excinfo.value.__cause__, MalformedParamFileError)
    assert isinstance(excinfo.value.__cause__.__cause__, ValueError)


@pytest.mark.usefixtures("int_digit_limit")
def test_a_nested_integer_key_too_long_for_decimal_names_its_mapping(tmp_path: Path) -> None:
    literal = "0x" + "f" * 600
    path = _write_federal(tmp_path, f"a:\n  ? {literal}\n  : 1\n")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    expected = _HUGE_KEY_MESSAGE.format(shown=_oracle_hex_key(literal), location="at a")
    assert str(excinfo.value) == f"{path}: {expected}"


@pytest.mark.usefixtures("int_digit_limit")
def test_the_last_integer_that_can_be_written_in_decimal_loads_as_key_and_value(
    tmp_path: Path,
) -> None:
    largest = 10**640 - 1
    _write_federal(tmp_path, f"? {hex(largest)}\n: 1\nv: {hex(largest)}\n")

    federal = load_year(2030, tmp_path)["federal"]

    assert federal.get("9" * 640) == 1
    assert federal.get("v") == largest


@pytest.mark.usefixtures("int_digit_limit")
def test_the_first_integer_that_cannot_be_written_in_decimal_is_refused(tmp_path: Path) -> None:
    smallest = 10**640
    _write_federal(tmp_path, f"? {hex(smallest)}\n: 1\n")
    with pytest.raises(MalformedParamFileError, match="an integer with more digits"):
        load_year(2030, tmp_path)

    _write_federal(tmp_path, f"v: {hex(smallest)}\n")
    with pytest.raises(MalformedParamFileError, match="the value at v is an integer"):
        load_year(2030, tmp_path)


@pytest.mark.usefixtures("int_digit_limit")
@pytest.mark.parametrize(
    ("template", "place"),
    [
        pytest.param("a: {literal}\n", "at a", id="mapping-value"),
        pytest.param("b: [1, {literal}]\n", "at b.1", id="list-element"),
        pytest.param("o: !!omap\n- ? {literal}\n  : 1\n", "at o.0.0", id="omap-key"),
    ],
)
def test_an_integer_value_too_long_for_decimal_is_refused(
    tmp_path: Path, template: str, place: str
) -> None:
    path = _write_federal(tmp_path, template.format(literal="0x" + "f" * 600))

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    assert str(excinfo.value) == (
        f"{path}: the value {place} is an integer with more digits than Python will write "
        "in decimal."
    )
    assert isinstance(excinfo.value.__cause__.__cause__, ValueError)


def test_a_key_is_checked_before_its_value(tmp_path: Path) -> None:
    path = _write_federal(tmp_path, "? !!binary aw==\n: !!set {x}\n")

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    expected = _NOT_TEXT_MESSAGE.format(shown="b'k'", location="at the top level")
    assert str(excinfo.value) == f"{path}: {expected}"


@pytest.mark.parametrize("tag", ["!!omap", "!!pairs"])
def test_an_omap_or_pairs_key_is_not_checked_for_text(tmp_path: Path, tag: str) -> None:
    """Control: such a key is a tuple element, so only its value-hood is checked."""
    _write_federal(tmp_path, f"o: {tag}\n- !!binary aw==: 1\n")

    federal = load_year(2030, tmp_path)["federal"]

    assert federal.get("o") == ((b"k", 1),)


_REPEAT_MAPPING_TAIL: Final[str] = (
    " appears more than once in this mapping. YAML forbids it, and PyYAML would keep "
    "the last, so one of the values would be discarded silently."
)
_REPEAT_OMAP_TAIL: Final[str] = (
    " appears more than once in this ordered map. YAML forbids it, and PyYAML would "
    "keep the last, so one of the values would be discarded silently."
)


def test_a_repeated_long_key_is_shown_cut_in_a_mapping() -> None:
    encoded = base64.b64encode(b"k" * 3000).decode("ascii")
    text = f"? !!binary {encoded}\n: 1\n? !!binary {encoded}\n: 2\n"

    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(text)

    shown = _cut(repr(b"k" * 3000))
    assert str(excinfo.value) == f"line 3, column 3: key {shown}{_REPEAT_MAPPING_TAIL}"


def test_a_repeated_long_key_is_shown_cut_in_an_omap() -> None:
    encoded = base64.b64encode(b"k" * 3000).decode("ascii")
    text = f"o: !!omap\n- ? !!binary {encoded}\n  : 1\n- ? !!binary {encoded}\n  : 2\n"

    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(text)

    shown = _cut(repr(b"k" * 3000))
    assert str(excinfo.value) == f"line 4, column 5: key {shown}{_REPEAT_OMAP_TAIL}"


@pytest.mark.parametrize(
    ("length", "shown"),
    [
        pytest.param(38, repr("x" * 38), id="exactly-forty-characters"),
        pytest.param(39, repr("x" * 39)[:40] + "…", id="one-over"),
    ],
)
def test_the_cut_of_a_repeated_key_falls_after_forty_characters(length: int, shown: str) -> None:
    key = "x" * length

    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(f"{key}: 1\n{key}: 2\n")

    assert len(repr(key)) == length + 2
    assert str(excinfo.value) == f"line 2, column 1: key {shown}" + _REPEAT_MAPPING_TAIL


@pytest.mark.usefixtures("int_digit_limit")
@pytest.mark.parametrize(
    ("template", "where", "tail"),
    [
        pytest.param(
            "? {k}\n: 1\n? {k}\n: 2\n", "line 3, column 3", _REPEAT_MAPPING_TAIL, id="mapping"
        ),
        pytest.param(
            "o: !!omap\n- ? {k}\n  : 1\n- ? {k}\n  : 2\n",
            "line 4, column 5",
            _REPEAT_OMAP_TAIL,
            id="omap",
        ),
    ],
)
def test_a_repeated_integer_key_too_long_for_decimal_is_reported_as_a_repeat(
    template: str, where: str, tail: str
) -> None:
    literal = "0x" + "f" * 5000
    (value,) = yaml.safe_load(f"? {literal}\n: 1\n")

    with pytest.raises(DuplicateYamlKeyError) as excinfo:
        parse_yaml(template.format(k=literal))

    assert str(excinfo.value) == f"{where}: key {hex(value)[:40]}…{tail}"


def test_a_collision_message_shows_each_key_cut(tmp_path: Path) -> None:
    digits = "1" * 100
    path = _write_federal(tmp_path, f'"{digits}": a\n{digits}: b\n')

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    s = _cut(repr(digits))
    i = _cut(repr(int(digits)))
    assert str(excinfo.value) == (
        f"{path}: {s} and {i} both read as {s} once stored as text, in the mapping at the "
        "top level. Keys are stored as text, so one of the two values would be discarded "
        "silently."
    )


# =============================================================================
# Aliases, a construction error's text, integer keys, and the stack (issue 99)
# =============================================================================

_CYCLE_MESSAGE: Final[str] = (
    "the value {place} is a YAML alias to a value that contains it, so it has no finite value."
)


@pytest.mark.parametrize(
    ("text", "place"),
    [
        pytest.param("a: &x [*x]\n", "at a.0", id="list-in-itself"),
        pytest.param("a: &x {b: *x}\n", "at a.b", id="mapping-in-itself"),
        pytest.param("a: &x !!omap [{k: *x}]\n", "at a.0.1", id="omap-in-itself"),
        pytest.param("a: &x [1, [2, *x]]\n", "at a.1.1", id="two-levels-down"),
        pytest.param("top: &t\n  b: *t\n", "at top.b", id="block-mapping"),
        pytest.param("a: &x {b: [*x]}\nc: *x\n", "at a.b.0", id="mapping-through-a-list"),
        pytest.param("a: &x !!pairs [{k: *x}]\n", "at a.0.1", id="pairs-in-itself"),
    ],
)
def test_a_value_that_contains_itself_is_refused_naming_its_place(
    tmp_path: Path, text: str, place: str
) -> None:
    path = _write_federal(tmp_path, text)

    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)

    assert str(excinfo.value) == f"{path}: " + _CYCLE_MESSAGE.format(place=place)
    assert isinstance(excinfo.value.__cause__, MalformedParamFileError)


def test_a_container_reached_through_two_aliases_is_not_a_cycle(tmp_path: Path) -> None:
    _write_federal(tmp_path, "a: &x [1, 2]\nb: [*x, *x]\n")

    federal = load_year(2030, tmp_path)["federal"]

    assert federal.get("b") == ((1, 2), (1, 2))
    assert federal.get("b")[0] is federal.get("b")[1] is federal.get("a")


def test_a_mapping_reached_through_two_aliases_is_not_a_cycle(tmp_path: Path) -> None:
    _write_federal(tmp_path, "a: &x {k: 1}\nb: [*x, *x]\n")

    federal = load_year(2030, tmp_path)["federal"]

    assert federal.get("b")[0] is federal.get("b")[1] is federal.get("a")


def test_a_container_reached_through_many_aliases_is_frozen_once(tmp_path: Path) -> None:
    lines = ["l0: &l0 [" + ", ".join(["x"] * 10) + "]"]
    for i in range(1, 6):
        lines.append(f"l{i}: &l{i} [" + ", ".join([f"*l{i - 1}"] * 10) + "]")
    _write_federal(tmp_path, "\n".join(lines) + "\n")

    federal = load_year(2030, tmp_path)["federal"]

    for i in range(1, 6):
        assert all(element is federal.get(f"l{i - 1}") for element in federal.get(f"l{i}"))


@pytest.mark.usefixtures("int_digit_limit")
def test_integer_keys_refuses_a_key_with_too_many_digits_to_read() -> None:
    key = "1" * 700
    ps = _synthetic({"table": MappingProxyType({key: 1.0})})

    with pytest.raises(MalformedParamFileError) as raised:
        ps.integer_keys("table")

    assert str(raised.value) == (
        f"{_where('table')}: key {repr(key)[:40]}… is an integer with more digits than Python "
        "will read in decimal."
    )
    assert isinstance(raised.value.__cause__, ValueError)


@pytest.mark.usefixtures("int_digit_limit")
def test_integer_keys_reads_the_longest_key_python_will_read() -> None:
    ps = _synthetic({"table": MappingProxyType({"9" * 640: 1.0})})

    assert ps.integer_keys("table") == (int("9" * 640),)


def test_integer_keys_shows_a_long_key_that_is_not_decimal_cut() -> None:
    key = "x" * 3000
    ps = _synthetic({"table": MappingProxyType({key: 1.0})})

    with pytest.raises(MalformedParamFileError) as raised:
        ps.integer_keys("table")

    assert str(raised.value) == (
        f"{_where('table')}: key {repr(key)[:40]}… is not an integer written in plain "
        "decimal, such as 71."
    )


_FLOAT_ERROR_PREFIX_LENGTH: Final[int] = len("could not convert string to float: ''")
_DETAIL_LIMIT: Final[int] = 200


@pytest.mark.parametrize(
    ("digits", "cause_length"),
    [
        pytest.param(_DETAIL_LIMIT - _FLOAT_ERROR_PREFIX_LENGTH - 1, 200, id="exactly-200"),
        pytest.param(_DETAIL_LIMIT - _FLOAT_ERROR_PREFIX_LENGTH, 201, id="one-over"),
        pytest.param(3000, None, id="long"),
    ],
)
def test_a_construction_error_quotes_at_most_200_characters(
    digits: int, cause_length: int | None
) -> None:
    with pytest.raises(YamlConstructionError) as excinfo:
        parse_yaml(f"a: !!float {'9' * digits}x\n")

    text = str(excinfo.value.__cause__)
    if cause_length is not None:
        assert len(text) == cause_length
    shown = text if len(text) <= 200 else text[:200] + "…"
    assert str(excinfo.value) == "the document could not be built: ValueError: " + shown


def _flow_sequence(depth: int) -> str:
    return "a: " + "[" * depth + "1" + "]" * depth + "\n"


def _flow_mapping(depth: int) -> str:
    return "a: " + "{a: " * depth + "1" + "}" * depth + "\n"


def _deepest_that_parses(shape: Callable[[int], str]) -> int:
    """The largest depth ``parse_yaml`` builds, found by bisection."""
    low, high = 1, sys.getrecursionlimit()
    while low < high:
        middle = (low + high + 1) // 2
        try:
            parse_yaml(shape(middle))
        except YamlConstructionError:
            high = middle - 1
        else:
            low = middle
    return low


@pytest.mark.parametrize("shape", [_flow_sequence, _flow_mapping], ids=["sequence", "mapping"])
def test_freezing_never_runs_out_of_stack_where_parsing_did_not(
    tmp_path: Path, shape: Callable[[int], str]
) -> None:
    deepest = _deepest_that_parses(shape)

    _write_federal(tmp_path, shape(deepest - 3))
    load_year(2030, tmp_path)
    for depth in range(deepest - 2, deepest + 1):
        _write_federal(tmp_path, shape(depth))
        try:
            load_year(2030, tmp_path)
        except MalformedParamFileError as exc:
            assert isinstance(exc.__cause__, YamlConstructionError), depth


_TOO_DEEP_MESSAGE: Final[str] = (
    "the value {place} nests too deeply, through YAML aliases, to be frozen."
)


def _merge_reordered_chain(levels: int) -> str:
    """Each anchor holds the one before; a merge key puts the deepest alias first."""
    lines = ["m:", "  k0: &l0 [1]"]
    lines += [f"  k{i}: &l{i} [*l{i - 1}]" for i in range(1, levels)]
    lines.append(f"  <<: {{deep: *l{levels - 1}}}")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    ("text", "line", "column"),
    [
        pytest.param("m:\n  <<: {a: 1}\n", 2, 3, id="a plain one"),
        # ``a: &x {b: 1, c: {`` is seventeen characters, so the ``<<`` is at column 18.
        pytest.param("a: &x {b: 1, c: {<<: *x}}\n", 1, 18, id="through-a-merge"),
        # The key is on the line after the ``levels`` anchors and the ``m:`` line, so on line
        # ``levels + 2``, indented two characters.
        pytest.param(_merge_reordered_chain(10), 12, 3, id="a short reordered chain"),
        pytest.param(
            _merge_reordered_chain(sys.getrecursionlimit()),
            sys.getrecursionlimit() + 2,
            3,
            id="a reordered chain as deep as the recursion limit",
        ),
    ],
)
def test_a_merge_key_in_a_parameter_file_is_refused(
    tmp_path: Path, text: str, line: int, column: int
) -> None:
    path = _write_federal(tmp_path, text)

    start = time.perf_counter()
    with pytest.raises(MalformedParamFileError) as excinfo:
        load_year(2030, tmp_path)
    elapsed = time.perf_counter() - start

    assert elapsed < 5.0
    assert str(excinfo.value) == f"{path}: " + _MERGE_MESSAGE.format(line=line, column=column)
    assert isinstance(excinfo.value.__cause__, YamlMergeKeyError)


def test_too_deep_to_freeze_is_reported_at_the_place_given() -> None:
    import engine.params.loader as loader

    nested: list[Any] = []
    innermost = nested
    for _ in range(sys.getrecursionlimit()):
        innermost.append([])
        innermost = innermost[0]

    with pytest.raises(MalformedParamFileError) as excinfo:
        loader._freeze(nested, where="m.n")

    assert str(excinfo.value) == _TOO_DEEP_MESSAGE.format(place="at m.n")
    assert isinstance(excinfo.value.__cause__, RecursionError)


# =============================================================================
# Values and YAML errors a message shows are bounded
# =============================================================================

_VALUE_CUT: Final[int] = 500
_DETAIL_CUT: Final[int] = 200


def _cut_oracle(text: str, n: int) -> str:
    """``text`` cut at ``n`` characters and followed by "…" when longer.

    The tests apply it to the text a value is shown as (its repr, or the hex of an int too long
    for decimal) and to the fields of a YAML error.
    """
    return text if len(text) <= n else text[:n] + "…"


def _shown(value: Any) -> str:
    from engine.params.loader import shown_value

    return shown_value(value)


def _repr_of_length(wrap: Callable[[str], Any], length: int) -> Any:
    """``wrap(text)`` with ``text`` a run of ``x`` chosen so that ``repr`` is ``length`` long."""
    base = len(repr(wrap("")))
    value = wrap("x" * (length - base))
    assert len(repr(value)) == length
    return value


_SHOWN_CORPUS: Final[tuple[Any, ...]] = (
    pytest.param("it's", id="str-single-quote"),
    pytest.param('say "hi"', id="str-double-quote"),
    pytest.param('it\'s "both"', id="str-both-quotes"),
    pytest.param("café ☃ " + chr(0xA0) + chr(0x200B), id="str-non-ascii"),
    pytest.param("tab\tnew\nnull\x00bell\x07", id="str-control"),
    pytest.param(b"\x00\xff'\"abc", id="bytes-escapes"),
    pytest.param(65, id="int"),
    pytest.param(10**400, id="int-401-digits"),
    pytest.param(0.1, id="float"),
    pytest.param(math.nan, id="nan"),
    pytest.param(math.inf, id="inf"),
    pytest.param(-math.inf, id="-inf"),
    pytest.param(-0.0, id="negative-zero"),
    pytest.param(True, id="true"),
    pytest.param(False, id="false"),
    pytest.param(None, id="none"),
    pytest.param(datetime.date(2030, 1, 2), id="date"),
    pytest.param(datetime.datetime(2030, 1, 2, 3, 4, 5), id="datetime"),
    pytest.param((), id="empty-tuple"),
    pytest.param((1,), id="one-tuple"),
    pytest.param((1, 2), id="pair"),
    pytest.param(((1,), ((), (2, 3))), id="nested-tuples"),
    pytest.param(MappingProxyType({}), id="empty-proxy"),
    pytest.param(MappingProxyType({"a": 1, "b": (1, 2)}), id="proxy"),
    pytest.param((MappingProxyType({"a": (MappingProxyType({}),)}), 2), id="proxies-in-tuples"),
    pytest.param(
        MappingProxyType({"a": (1,), "b": MappingProxyType({"c": ()})}), id="tuples-in-proxies"
    ),
    pytest.param({}, id="empty-dict"),
    pytest.param({"a": 1, "b": [1, {"c": (2,)}]}, id="dict-nested"),
    pytest.param([], id="empty-list"),
    pytest.param([1, [2, [3, ()]], {"k": "v"}], id="list-nested"),
    pytest.param({1: "a", (2, 3): ["b"]}, id="dict-nonstring-keys"),
    *(pytest.param(_repr_of_length(lambda t: t, n), id=f"str-repr-{n}") for n in (499, 500, 501)),
    *(
        pytest.param(_repr_of_length(lambda t: (t,), n), id=f"tuple-repr-{n}")
        for n in (499, 500, 501)
    ),
    *(
        pytest.param(_repr_of_length(lambda t: [t], n), id=f"list-repr-{n}")
        for n in (499, 500, 501)
    ),
    *(
        pytest.param(_repr_of_length(lambda t: MappingProxyType({"k": t}), n), id=f"proxy-repr-{n}")
        for n in (499, 500, 501)
    ),
    pytest.param(("a" * 300, "b" * 300), id="cut-inside-a-nested-element"),
    pytest.param((1, ("a" * 300, ["b" * 300])), id="cut-inside-a-deeper-element"),
)


@pytest.mark.parametrize("value", _SHOWN_CORPUS)
def test_shown_value_matches_repr_cut_at_500(value: Any) -> None:
    assert _shown(value) == _cut_oracle(repr(value), _VALUE_CUT)


@pytest.mark.parametrize("length", [499, 500, 501])
def test_shown_value_corpus_straddles_the_cut(length: int) -> None:
    for wrap in (lambda t: t, lambda t: (t,), lambda t: [t], lambda t: MappingProxyType({"k": t})):
        assert len(repr(_repr_of_length(wrap, length))) == length
    assert len(_shown(_repr_of_length(lambda t: (t,), 501))) == _VALUE_CUT + 1
    assert not _shown(_repr_of_length(lambda t: (t,), 500)).endswith("…")


def _fan_out_text(levels: int) -> str:
    lines = ["l0: &l0 [" + ", ".join(["x"] * 10) + "]"]
    for i in range(1, levels):
        lines.append(f"l{i}: &l{i} [" + ", ".join([f"*l{i - 1}"] * 10) + "]")
    return "\n".join(lines) + "\n"


def test_shown_value_of_the_six_level_fan_out_is_its_repr_cut_at_500(tmp_path: Path) -> None:
    _write_federal(tmp_path, _fan_out_text(6))
    federal = load_year(2030, tmp_path)["federal"]
    value = federal.get("l5")

    shown = _shown(value)

    assert len(shown) == _VALUE_CUT + 1
    assert shown == _cut_oracle(repr(value), _VALUE_CUT)


@pytest.mark.usefixtures("int_digit_limit")
def test_shown_value_shows_an_int_too_long_for_decimal_in_hex() -> None:
    huge = 10**700
    with pytest.raises(ValueError):
        repr(huge)
    assert _shown(huge) == _cut_oracle(hex(huge), _VALUE_CUT)
    assert _shown(-huge) == _cut_oracle(hex(-huge), _VALUE_CUT)


@pytest.mark.usefixtures("int_digit_limit")
@pytest.mark.parametrize(
    ("build", "expected"),
    [
        pytest.param(lambda n: (1, n, 2), lambda n: f"(1, {hex(n)}, 2)", id="tuple"),
        pytest.param(lambda n: [n], lambda n: f"[{hex(n)}]", id="list"),
        pytest.param(lambda n: (n,), lambda n: f"({hex(n)},)", id="one-tuple"),
        pytest.param(
            lambda n: MappingProxyType({"k": n}),
            lambda n: f"mappingproxy({{'k': {hex(n)}}})",
            id="proxy",
        ),
        pytest.param(lambda n: {n: 1}, lambda n: f"{{{hex(n)}: 1}}", id="dict-key"),
    ],
)
def test_shown_value_shows_an_int_in_a_container_in_hex(
    build: Callable[[int], Any], expected: Callable[[int], str]
) -> None:
    huge = 10**700
    assert _shown(build(huge)) == _cut_oracle(expected(huge), _VALUE_CUT)


def test_shown_value_keeps_a_value_error_that_is_not_a_long_int() -> None:
    class Unprintable:
        def __repr__(self) -> str:
            raise ValueError("no repr")

    with pytest.raises(ValueError, match="no repr"):
        _shown(Unprintable())


_LONG = "x" * 600


def _fan_out(levels: int) -> tuple[Any, ...]:
    """The tenfold fan-out a YAML file of aliases loads as, built with shared tuples."""
    value: tuple[Any, ...] = ("x",) * 10
    for _ in range(levels - 1):
        value = (value,) * 10
    return value


def _long_shown(value: Any) -> str:
    shown = _cut_oracle(repr(value), _VALUE_CUT)
    assert shown.endswith("…")
    return shown


def test_number_message_bounds_a_value_that_is_not_a_number() -> None:
    fan = _fan_out(6)
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": fan}).number("key")
    assert str(raised.value) == (
        f"{_where('key')}: expected a number, found tuple ({_long_shown(fan)})."
    )


@pytest.mark.usefixtures("int_digit_limit")
def test_number_message_bounds_a_value_that_is_not_finite() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": 10**600}).number("key")
    assert str(raised.value) == (
        f"{_where('key')}: expected a finite number, found {_long_shown(10**600)}."
    )


def test_sequence_message_bounds_a_value_that_is_not_a_list() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": _LONG}).sequence("key")
    assert str(raised.value) == (
        f"{_where('key')}: expected a list, found str ({_long_shown(_LONG)})."
    )


def test_numbers_message_bounds_an_element_that_is_not_a_number() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": (1.0, _LONG)}).numbers("key")
    assert str(raised.value) == (
        f"{_where('key')}: element 1 is str ({_long_shown(_LONG)}), expected a number."
    )


@pytest.mark.usefixtures("int_digit_limit")
def test_numbers_message_bounds_an_element_that_is_not_finite() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": (1.0, 10**600)}).numbers("key")
    assert str(raised.value) == (
        f"{_where('key')}: element 1 is {_long_shown(10**600)}, expected a finite number."
    )


def test_integer_keys_message_bounds_a_value_that_is_not_a_mapping() -> None:
    value = _fan_out(6)
    with pytest.raises(MalformedParamFileError) as raised:
        _synthetic({"key": value}).integer_keys("key")
    assert str(raised.value) == (
        f"{_where('key')}: expected a mapping, found tuple ({_long_shown(value)})."
    )


def test_integer_value_message_bounds_a_value_that_is_not_a_number() -> None:
    fan = _fan_out(6)
    with pytest.raises(MalformedParamFileError) as raised:
        integer_value(fan, "where")
    assert str(raised.value) == f"where: expected an integer, found tuple ({_long_shown(fan)})."


@pytest.mark.usefixtures("int_digit_limit")
def test_integer_value_message_bounds_a_value_that_is_not_finite() -> None:
    with pytest.raises(MalformedParamFileError) as raised:
        integer_value(10**600, "where")
    assert str(raised.value) == f"where: expected a finite number, found {_long_shown(10**600)}."


def test_integer_value_message_for_a_fractional_float_is_the_whole_repr() -> None:
    # A float's repr is never long, so this test pins the message unchanged; the next test, with
    # a float whose repr is long, proves the branch goes through the cut.
    with pytest.raises(MalformedParamFileError) as raised:
        integer_value(1.5, "where")
    assert str(raised.value) == "where: expected an integer, found 1.5."


def test_integer_value_message_for_a_fractional_float_goes_through_the_cut() -> None:
    class LongRepr(float):
        def __repr__(self) -> str:
            return "1." + "5" * 600

    with pytest.raises(MalformedParamFileError) as raised:
        integer_value(LongRepr(1.5), "where")
    assert str(raised.value) == f"where: expected an integer, found {'1.' + '5' * 498}…."


# --- YAML errors -------------------------------------------------------------

_LONG_ALIAS: Final[str] = "a: *" + "x" * 5000 + "\n"
_LONG_TAG: Final[str] = "a: !" + "x" * 5000 + " 1\n"
_LONG_ANCHOR: Final[str] = "a: &" + "x" * 5000 + " 1\nb: &" + "x" * 5000 + " 2\n"
_LONG_HANDLE: Final[str] = "a: !" + "x" * 5000 + "!y 1\n"


def _original_yaml_error(text: str) -> yaml.MarkedYAMLError:
    with pytest.raises(yaml.MarkedYAMLError) as raised:
        yaml.load(text, Loader=yaml.SafeLoader)
    return raised.value


@pytest.mark.parametrize(
    ("text", "cls", "field"),
    [
        pytest.param(_LONG_ALIAS, yaml.composer.ComposerError, "problem", id="undefined-alias"),
        pytest.param(_LONG_TAG, yaml.constructor.ConstructorError, "problem", id="unknown-tag"),
        pytest.param(_LONG_ANCHOR, yaml.composer.ComposerError, "context", id="reused-anchor"),
        pytest.param(_LONG_HANDLE, yaml.parser.ParserError, "problem", id="long-tag-handle"),
    ],
)
def test_parse_yaml_cuts_a_long_field_of_a_yaml_error(text: str, cls: type, field: str) -> None:
    original = _original_yaml_error(text)
    assert type(original) is cls

    with pytest.raises(yaml.MarkedYAMLError) as caught:
        parse_yaml(text)
    raised = caught.value

    assert type(raised) is type(original)
    for name in ("context", "problem", "note"):
        expected = getattr(original, name)
        if name == field:
            assert len(expected) > _DETAIL_CUT
            expected = _cut_oracle(expected, _DETAIL_CUT)
        assert getattr(raised, name) == expected
    assert str(raised.context_mark) == str(original.context_mark)
    assert str(raised.problem_mark) == str(original.problem_mark)
    assert (raised.context_mark is None) == (original.context_mark is None)
    assert (raised.problem_mark is None) == (original.problem_mark is None)
    cause = raised.__cause__
    assert type(cause) is type(original)
    assert getattr(cause, field) == getattr(original, field)
    assert len(str(raised)) < 1000


def test_parse_yaml_raises_a_short_yaml_error_unchanged() -> None:
    text = "a: [1, 2\n"
    original = _original_yaml_error(text)

    with pytest.raises(yaml.YAMLError) as caught:
        parse_yaml(text)

    assert type(caught.value) is type(original)
    assert caught.value.__cause__ is None
    assert str(caught.value) == str(original)


def _alias_text_with_problem_of_length(length: int) -> str:
    overhead = len(_original_yaml_error("a: *x\n").problem) - 1
    return "a: *" + "x" * (length - overhead) + "\n"


def test_parse_yaml_does_not_cut_a_field_of_exactly_200_characters() -> None:
    text = _alias_text_with_problem_of_length(_DETAIL_CUT)
    original = _original_yaml_error(text)
    assert len(original.problem) == _DETAIL_CUT

    with pytest.raises(yaml.MarkedYAMLError) as caught:
        parse_yaml(text)

    assert caught.value.__cause__ is None
    assert caught.value.problem == original.problem
    assert str(caught.value) == str(original)


def test_parse_yaml_cuts_a_field_of_201_characters() -> None:
    text = _alias_text_with_problem_of_length(_DETAIL_CUT + 1)
    original = _original_yaml_error(text)
    assert len(original.problem) == _DETAIL_CUT + 1

    with pytest.raises(yaml.MarkedYAMLError) as caught:
        parse_yaml(text)

    assert caught.value.problem == _cut_oracle(original.problem, _DETAIL_CUT)
    assert caught.value.problem.endswith("…")
    assert type(caught.value.__cause__) is type(original)


def test_load_year_bounds_a_long_yaml_error(tmp_path: Path) -> None:
    path = _write_federal(tmp_path, _LONG_ALIAS)

    with pytest.raises(MalformedParamFileError) as caught:
        load_year(2030, tmp_path)

    message = str(caught.value)
    assert len(message) < 1000 + len(str(path))
    assert "…" in message
    assert "line 1, column" in message


class _ReprRecorder:
    """An element that notes whether anyone asked for its repr."""

    def __init__(self) -> None:
        self.asked = False

    def __repr__(self) -> str:
        self.asked = True
        return "recorder"


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda later: ("x" * 600, later), id="tuple"),
        pytest.param(lambda later: ["x" * 600, later], id="list"),
        pytest.param(lambda later: {"k": "x" * 600, "later": later}, id="dict"),
        pytest.param(lambda later: MappingProxyType({"k": "x" * 600, "later": later}), id="proxy"),
        pytest.param(lambda later: (("x" * 600,), later), id="nested"),
    ],
)
def test_shown_value_does_not_write_an_element_after_the_cut(
    build: Callable[[_ReprRecorder], Any],
) -> None:
    later = _ReprRecorder()

    shown = _shown(build(later))

    assert len(shown) == _VALUE_CUT + 1
    assert not later.asked


def _nested(kind: str, depth: int) -> Any:
    value: Any = 1
    for _ in range(depth):
        if kind == "tuple":
            value = (value,)
        elif kind == "list":
            value = [value]
        elif kind == "dict":
            value = {"a": value}
        else:
            value = MappingProxyType({"a": value})
    return value


@pytest.mark.parametrize("depth", [600, 2000])
@pytest.mark.parametrize("kind", ["tuple", "list", "dict", "proxy"])
def test_shown_value_matches_repr_at_any_nesting_depth(kind: str, depth: int) -> None:
    # Only the tuple and list walks go deep (501 levels); the dict and proxy cases pin the output.
    # The deep-stack test below proves the walk does not recurse.
    value = _nested(kind, depth)
    assert _shown(value) == _cut_oracle(repr(value), _VALUE_CUT)


def test_shown_value_ends_on_a_value_that_contains_itself() -> None:
    # The loader refuses a value that contains itself, so this only pins that the walk ends: every
    # step writes at least one character and the cut stops it.
    looped_list: list[Any] = []
    looped_list.append(looped_list)
    looped_dict: dict[str, Any] = {}
    looped_dict["a"] = looped_dict
    for value in (looped_list, looped_dict):
        shown = _shown(value)
        assert len(shown) == _VALUE_CUT + 1
        assert shown.endswith("…")


@pytest.mark.parametrize("kind", ["tuple", "list"])
def test_shown_value_does_not_recurse_when_called_deep_in_the_stack(kind: str) -> None:
    value = _nested(kind, 600)
    expected = _cut_oracle(repr(value), _VALUE_CUT)
    depth = 0
    frame: Any = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(depth + 100)
    try:
        shown = _shown(value)
    finally:
        sys.setrecursionlimit(old_limit)

    assert shown == expected


def test_parse_yaml_cuts_a_long_note(monkeypatch: pytest.MonkeyPatch) -> None:
    import engine.params.loader as loader

    original = yaml.composer.ComposerError(None, None, "p", None, "n" * 300)

    def _raise_error(*_args: object, **_kwargs: object) -> None:
        raise original

    monkeypatch.setattr(loader._UniqueKeyLoader, "compose_mapping_node", _raise_error)

    with pytest.raises(yaml.composer.ComposerError) as caught:
        parse_yaml("a: 1\n")

    assert type(caught.value) is yaml.composer.ComposerError
    assert caught.value.note == "n" * _DETAIL_CUT + "…"
    assert caught.value.problem == "p"
    assert caught.value.context is None
    assert caught.value.__cause__ is original
    assert original.note == "n" * 300


def test_parse_yaml_raises_a_yaml_error_without_marks_unchanged() -> None:
    text = "a: \x07\n"
    with pytest.raises(yaml.YAMLError) as original:
        yaml.load(text, Loader=yaml.SafeLoader)
    with pytest.raises(yaml.reader.ReaderError) as caught:
        parse_yaml(text)

    assert type(caught.value) is yaml.reader.ReaderError
    assert str(caught.value) == str(original.value)
    assert caught.value.__cause__ is None


@pytest.mark.usefixtures("int_digit_limit")
def test_shown_value_raises_for_a_long_int_inside_a_subclass_container() -> None:
    class Row(tuple):  # type: ignore[type-arg]
        pass

    with pytest.raises(ValueError):
        _shown(Row((10**700,)))


# --- YAML 1.1 octal and base-60 numbers are read as text ---------------------

_NUMBER_FORMS_SAFELOADER_AND_PARSE_YAML_SHARE: Final[tuple[str, ...]] = (
    "0",
    "-0",
    "+0",
    "08",
    "09",
    "1",
    "-1",
    "+12",
    "1_000",
    "0b101",
    "-0b1",
    "0x1F",
    "0xff_ff",
    "0o17",
    "1:60",
    "0:40",
    "0.5",
    "00.5",
    "010.5",
    "-0.0",
    ".5",
    "1.",
    "1e5",
    "1.0e+5",
    "1.0e5",
    ".inf",
    "-.inf",
    ".nan",
    "2026-01-01",
    '"2026-01-01 10:00:00"',
    "true",
    "on",
    "~",
    "null",
    "100",
    "abc",
    "'010'",
    '"1:40"',
)

_TAGGED_NUMBERS_SAFELOADER_AND_PARSE_YAML_SHARE: Final[tuple[str, ...]] = (
    "!!int 0",
    "!!int -0",
    "!!int 0x1f",
    "!!int 0b101",
    "!!int 0o17",
    "!!int 1_000",
    "!!int 7",
    "!!float 010",
    "!!float 1",
    "!!float .inf",
    "!!float -.inf",
    "!!float .nan",
    "!!float 1_0.5",
)

_OCTAL_SPELLINGS: Final[tuple[str, ...]] = ("00", "07", "010", "-010", "+010", "0_7", "012")
_BASE_60_INT_SPELLINGS: Final[tuple[str, ...]] = (
    "1:40",
    "190:20:30",
    "-1:30",
    "12:30",
    "1:2:3",
)
_BASE_60_FLOAT_SPELLINGS: Final[tuple[str, ...]] = ("1:30.5", "-1:30.5", "+1:30.5")


def _same(a: Any, b: Any) -> bool:
    """Equality that reads NaN as equal to NaN, and an int as unequal to a bool."""
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


@pytest.mark.parametrize("spelling", _NUMBER_FORMS_SAFELOADER_AND_PARSE_YAML_SHARE)
def test_parse_yaml_reads_an_unchanged_spelling_as_safe_load_does(spelling: str) -> None:
    for text in (f"v: {spelling}\n", f"? {spelling}\n: 1\n"):
        assert _same(parse_yaml(text), yaml.safe_load(text)), text


@pytest.mark.parametrize("tagged", _TAGGED_NUMBERS_SAFELOADER_AND_PARSE_YAML_SHARE)
def test_parse_yaml_reads_an_explicit_number_tag_as_safe_load_does(tagged: str) -> None:
    text = f"v: {tagged}\n"
    assert _same(parse_yaml(text), yaml.safe_load(text)), text


def test_the_unchanged_corpus_reaches_every_kind_of_value() -> None:
    kinds = {
        type(yaml.safe_load(f"v: {s}\n")["v"])
        for s in _NUMBER_FORMS_SAFELOADER_AND_PARSE_YAML_SHARE
    }
    assert {int, float, str, bool, type(None), datetime.date} <= kinds
    assert math.isnan(parse_yaml("v: .nan\n")["v"])


@pytest.mark.parametrize("spelling", _OCTAL_SPELLINGS)
def test_a_plain_octal_spelling_loads_as_its_text(spelling: str) -> None:
    assert yaml.safe_load(f"v: {spelling}\n")["v"] != spelling, "the oracle reads it as a number"
    assert parse_yaml(f"v: {spelling}\n") == {"v": spelling}
    assert parse_yaml(f"? {spelling}\n: 1\n") == {spelling: 1}


@pytest.mark.parametrize("spelling", _BASE_60_INT_SPELLINGS + _BASE_60_FLOAT_SPELLINGS)
def test_a_plain_base_60_spelling_loads_as_its_text(spelling: str) -> None:
    assert yaml.safe_load(f"v: {spelling}\n")["v"] != spelling, "the oracle reads it as a number"
    assert parse_yaml(f"v: {spelling}\n") == {"v": spelling}
    assert parse_yaml(f"? {spelling}\n: 1\n") == {spelling: 1}


def test_a_base_60_float_spelling_is_a_float_to_the_oracle() -> None:
    assert isinstance(yaml.safe_load("v: 1:30.5\n")["v"], float)
    assert isinstance(yaml.safe_load("v: 1:40\n")["v"], int)


def test_safe_loader_is_untouched_by_importing_and_using_the_loader() -> None:
    parse_yaml("v: 010\nw: 1:40\n")
    assert yaml.safe_load("v: 010\nw: 1:40\n") == {"v": 8, "w": 100}


def test_keys_that_used_to_collide_no_longer_do() -> None:
    assert parse_yaml("010: a\n8: b\n") == {"010": "a", 8: "b"}


@pytest.mark.parametrize(
    ("tagged", "expected"),
    [
        ("!!int 010", 10),
        ("!!int -010", -10),
        ("!!int +010", 10),
        ("!!int 08", 8),
        ("!!int 09", 9),
        ("!!int 0_10", 10),
        ("!!int 00", 0),
        ("!!int '010'", 10),
        ("!!int |\n  010\n", 10),
        ('!!int "010 "', 10),
        ('!!int " 010"', 10),
        ('!!int " -010"', -10),
        ('!!int "0\u0661\u0660"', 10),
        ('!!int "\\u001c010"', 10),
    ],
)
def test_an_int_tag_reads_digits_after_a_leading_zero_in_decimal(
    tagged: str, expected: int
) -> None:
    value = parse_yaml(f"v: {tagged}\n")["v"]
    assert value == expected
    assert type(value) is int


@pytest.mark.parametrize(
    "tagged",
    ["!!int 1:40", "!!int -1:40", "!!float 1:30.5", "!!float 1:40"],
)
def test_a_base_60_number_under_an_explicit_tag_is_not_built(tagged: str) -> None:
    with pytest.raises(YamlConstructionError) as raised:
        parse_yaml(f"v: {tagged}\n")
    assert isinstance(raised.value.__cause__, ValueError)


def _federal_with(tmp_path: Path, text: str) -> ParamSet:
    year = tmp_path / "2030"
    year.mkdir()
    (year / "federal.yaml").write_text(text, encoding="utf-8")
    return load_year(2030, tmp_path)["federal"]


@pytest.mark.parametrize("read", ["number", "integer"])
def test_a_param_value_written_in_octal_is_refused_as_a_str(tmp_path: Path, read: str) -> None:
    federal = _federal_with(tmp_path, "rate: 010\n")
    with pytest.raises(MalformedParamFileError) as raised:
        getattr(federal, read)("rate")
    assert "found str" in str(raised.value)
    assert "'010'" in str(raised.value)


def test_a_param_table_with_a_plain_octal_key_is_refused_by_integer_keys(tmp_path: Path) -> None:
    federal = _federal_with(tmp_path, "table:\n  '70': 1.0\n  071: 2.0\n")
    with pytest.raises(MalformedParamFileError) as raised:
        federal.integer_keys("table")
    assert str(raised.value) == (
        f"{federal.source}[table]: key '071' is not an integer written in plain decimal, "
        "such as 71."
    )
