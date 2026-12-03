# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Refusing a province of residence with no parameter file (docs/limitations.md L1).

``bc`` stands for any province without a parameter file. A synthetic parameter
year's directory holds empty files, which load as stubs: the check looks only at
which files exist.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import yaml

from engine.params.loader import ParamFileMissingError, ParamYear, load_year
from engine.scenario import (
    LockedInJurisdictionError,
    ProvinceNotFiledError,
    Scenario,
    ScenarioError,
    check_locked_in,
    check_province,
    load_scenario,
)
from engine.scenario.province import filed_codes

REPO_ROOT = Path(__file__).resolve().parents[2]
MINIMAL = REPO_ROOT / "scenarios" / "minimal.yaml"

START_YEAR = 2026


@pytest.fixture(scope="module")
def params() -> ParamYear:
    return load_year(START_YEAR)


def _scenario(province: str) -> Scenario:
    values = yaml.safe_load(MINIMAL.read_text(encoding="utf-8"))
    values["household"]["province"] = province
    return Scenario.model_validate(values)


def _root(tmp_path: Path, *stems: str) -> ParamYear:
    """A parameter year for ``START_YEAR`` whose directory holds one empty file per stem."""
    year_dir = tmp_path / str(START_YEAR)
    year_dir.mkdir(parents=True)
    for stem in stems:
        (year_dir / f"{stem}.yaml").write_text("", encoding="utf-8")
    return load_year(START_YEAR, root=tmp_path)


def test_a_filed_province_is_accepted(params: ParamYear) -> None:
    check_province(_scenario("ab"), params)  # must not raise


def test_the_shipped_scenarios_pass() -> None:
    for name in ("minimal.yaml", "example.yaml", "late_life_couple.yaml"):
        check_province(load_scenario(REPO_ROOT / "scenarios" / name), load_year(START_YEAR))


def test_an_unfiled_province_is_refused(params: ParamYear) -> None:
    with pytest.raises(ProvinceNotFiledError) as excinfo:
        check_province(_scenario("bc"), params)

    error = excinfo.value
    expected = (
        "household.province: 'bc' has no parameter file for tax year 2026 in "
        f"{params.root}. Available: ab (docs/limitations.md L1)."
    )
    assert str(error) == expected
    assert isinstance(error, ScenarioError)
    assert isinstance(error.__cause__, ParamFileMissingError)
    available = str(error).split("Available: ")[1]
    assert "cpp" not in available
    assert "federal" not in available


def test_a_wrong_parameter_year_is_a_plain_value_error(params: ParamYear) -> None:
    wrong = dataclasses.replace(params, year=START_YEAR + 1)
    with pytest.raises(ValueError) as excinfo:
        check_province(_scenario("ab"), wrong)

    assert type(excinfo.value) is ValueError
    assert not isinstance(excinfo.value, ScenarioError)
    assert str(excinfo.value) == (
        "check_province: params is for tax year 2027 but scenario.start_year is 2026. "
        "Load params/2026/ for this scenario."
    )


def test_a_wrong_parameter_year_is_refused_before_the_province(params: ParamYear) -> None:
    wrong = dataclasses.replace(params, year=START_YEAR + 1)
    with pytest.raises(ValueError, match="check_province: params is for tax year 2027") as excinfo:
        check_province(_scenario("bc"), wrong)

    assert type(excinfo.value) is ValueError


def test_a_root_with_no_two_letter_file_lists_none(tmp_path: Path) -> None:
    year = _root(tmp_path, "federal")
    with pytest.raises(ProvinceNotFiledError) as excinfo:
        check_province(_scenario("bc"), year)

    assert str(excinfo.value) == (
        f"household.province: 'bc' has no parameter file for tax year 2026 in {year.root}. "
        "Available: none (docs/limitations.md L1)."
    )


def test_only_two_lower_case_letter_stems_are_listed(tmp_path: Path) -> None:
    year = _root(tmp_path, "on", "sk", "AB", "a1", "a", "federal")
    with pytest.raises(ProvinceNotFiledError) as excinfo:
        check_province(_scenario("bc"), year)

    assert str(excinfo.value).endswith("Available: on, sk (docs/limitations.md L1).")


def test_filed_codes(tmp_path: Path) -> None:
    assert filed_codes(_root(tmp_path / "a", "on", "sk", "AB", "a1", "a", "federal")) == (
        "on",
        "sk",
    )
    assert filed_codes(_root(tmp_path / "b", "federal")) == ()


def test_the_province_and_locked_in_refusals_list_the_same_codes(tmp_path: Path) -> None:
    year = _root(tmp_path, "on", "sk", "AB", "a1", "a", "federal")
    with pytest.raises(ProvinceNotFiledError) as province_error:
        check_province(_scenario("bc"), year)

    values: dict[str, Any] = yaml.safe_load(MINIMAL.read_text(encoding="utf-8"))
    person = values["household"]["persons"][0]
    person.setdefault("accounts", {})["lira"] = {"balance": 1000.0, "jurisdiction": "bc"}
    locked = Scenario.model_validate(values)
    with pytest.raises(LockedInJurisdictionError) as locked_error:
        check_locked_in(locked, year)

    def listed(error: BaseException) -> str:
        return str(error).split("Available: ")[1].split(" (docs")[0]

    assert listed(province_error.value) == "on, sk"
    assert listed(locked_error.value) == listed(province_error.value)
