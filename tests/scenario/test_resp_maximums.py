# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Refusing an opening RESP balance above a lifetime maximum.

Every maximum is read from ``params/2026/resp.yaml`` through ``load_year``, never
typed, except in the two tests that build a synthetic parameter year under
``tmp_path`` (a maximum of 1, and an empty ``resp.yaml``) to show that a missing
maximum propagates and that none is read without a beneficiary.
The scenario is the committed example, whose one beneficiary is ``child1``; the balances
are synthetic.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from engine.core.indexation import real_year
from engine.params.loader import MissingParameterError, ParamYear, load_year
from engine.scenario import (
    RespMaximumError,
    Scenario,
    ScenarioError,
    check_resp_maximums,
    load_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "scenarios" / "example.yaml"

CONTRIBUTIONS_KEY = "contributions.maximum_lifetime"
GRANTS_KEY = "grant.maximum_lifetime"


@pytest.fixture(scope="module")
def params() -> ParamYear:
    return load_year(2026)


@pytest.fixture(scope="module")
def contributions_maximum(params: ParamYear) -> float:
    return params.resp.number(CONTRIBUTIONS_KEY)


@pytest.fixture(scope="module")
def grants_maximum(params: ParamYear) -> float:
    return params.resp.number(GRANTS_KEY)


def with_resp(*balances: tuple[float, float]) -> Scenario:
    """The example with one beneficiary per ``(contributions, grants)``, ids child1, child2, ..."""
    scenario = load_scenario(EXAMPLE)
    first = scenario.household.beneficiaries[0]
    beneficiaries = []
    for i, (contributions, grants) in enumerate(balances, start=1):
        resp = first.resp.model_copy(update={"contributions": contributions, "grants": grants})
        beneficiaries.append(first.model_copy(update={"id": f"child{i}", "resp": resp}))
    household = scenario.household.model_copy(update={"beneficiaries": tuple(beneficiaries)})
    return scenario.model_copy(update={"household": household})


def refusal(scenario: Scenario, params: ParamYear) -> RespMaximumError:
    with pytest.raises(RespMaximumError) as excinfo:
        check_resp_maximums(scenario, params)
    return excinfo.value


def test_the_committed_example_is_within_both_maximums(params: ParamYear) -> None:
    assert check_resp_maximums(load_scenario(EXAMPLE), params) is None


def test_contributions_at_the_maximum_load(params: ParamYear, contributions_maximum: float) -> None:
    assert check_resp_maximums(with_resp((contributions_maximum, 0.0)), params) is None


def test_contributions_above_the_maximum_are_refused(
    params: ParamYear, contributions_maximum: float
) -> None:
    error = refusal(with_resp((contributions_maximum + 0.01, 0.0)), params)

    assert "resp.contributions" in str(error)


def test_grants_at_the_maximum_load(params: ParamYear, grants_maximum: float) -> None:
    assert check_resp_maximums(with_resp((0.0, grants_maximum)), params) is None


def test_grants_above_the_maximum_are_refused(params: ParamYear, grants_maximum: float) -> None:
    error = refusal(with_resp((0.0, grants_maximum + 0.01)), params)

    assert "resp.grants" in str(error)


def test_the_maximum_is_the_published_value_not_the_deflated_one(
    params: ParamYear, grants_maximum: float
) -> None:
    deflated = real_year(params, 0.02).resp.annual_amount(GRANTS_KEY, 0)
    # Control: the published amount is above the engine's own start-year cap, so a check
    # against that cap would refuse it.
    assert grants_maximum > deflated

    scenario = with_resp((0.0, grants_maximum))
    inflating = scenario.model_copy(
        update={
            "assumptions": scenario.assumptions.model_copy(update={"inflation": 0.02}),
        }
    )

    assert check_resp_maximums(inflating, params) is None


def test_contributions_are_checked_before_grants(
    params: ParamYear, contributions_maximum: float, grants_maximum: float
) -> None:
    error = refusal(with_resp((contributions_maximum + 1, grants_maximum + 1)), params)

    assert "resp.contributions" in str(error)
    assert "resp.grants" not in str(error)


def test_a_second_beneficiary_over_the_maximum_is_refused(
    params: ParamYear, grants_maximum: float
) -> None:
    error = refusal(with_resp((0.0, grants_maximum), (0.0, grants_maximum + 1)), params)

    assert "'child2'" in str(error)
    assert "'child1'" not in str(error)


def test_the_message_names_the_key_value_and_source(
    params: ParamYear, grants_maximum: float
) -> None:
    stated = grants_maximum + 100.0

    error = refusal(with_resp((0.0, stated)), params)

    assert str(error) == (
        f"household.beneficiaries: 'child1' states resp.grants {stated}, above "
        f"{GRANTS_KEY} ({grants_maximum}) in {params.resp.source}. The opening balances "
        f"are taken as the lifetime totals and compared with the published maximum in "
        f"nominal dollars (docs/limitations.md L63)."
    )


def test_a_parameter_year_other_than_the_start_year_raises(params: ParamYear) -> None:
    other = dataclasses.replace(params, year=2027)

    with pytest.raises(ValueError, match="check_resp_maximums: params is for tax year 2027") as e:
        check_resp_maximums(load_scenario(EXAMPLE), other)

    assert type(e.value) is ValueError


def test_resp_maximum_error_is_a_scenario_error() -> None:
    assert issubclass(RespMaximumError, ScenarioError)


def _synthetic_year(root: Path, resp_yaml: str) -> ParamYear:
    """A parameter year holding only the given (obviously synthetic) ``resp.yaml``."""
    year = load_scenario(EXAMPLE).start_year
    (root / str(year)).mkdir()
    (root / str(year) / "resp.yaml").write_text(resp_yaml, encoding="utf-8")
    return load_year(year, root)


def test_a_missing_maximum_propagates(tmp_path: Path) -> None:
    synthetic = _synthetic_year(tmp_path, "contributions:\n  maximum_lifetime: 1\n")

    with pytest.raises(MissingParameterError, match=re.escape("grant.maximum_lifetime")):
        check_resp_maximums(with_resp((0.0, 0.0)), synthetic)


def test_no_maximum_is_read_without_a_beneficiary(tmp_path: Path) -> None:
    synthetic = _synthetic_year(tmp_path, "")
    scenario = load_scenario(EXAMPLE)
    household = scenario.household.model_copy(update={"beneficiaries": ()})
    childless = scenario.model_copy(update={"household": household})

    assert check_resp_maximums(childless, synthetic) is None
