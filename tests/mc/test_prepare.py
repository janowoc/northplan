# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``engine.mc.prepare``: ``prepare_run`` and ``evaluate`` against the hand-assembled pipeline.

Every statutory number is read from ``load_year(2026)`` (or the scenario's own
``start_year``), never typed in. ``EXAMPLE`` and ``COUPLE`` are the two
committed scenarios; each mutation below starts from a fresh
``yaml.safe_load`` of one of them, so no test can see another test's edit.
"""

from __future__ import annotations

import dataclasses
import functools
import re
import shutil
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import pytest
import yaml

import engine.mc.prepare as prepare_module
from engine.core.build import (
    build_deterministic_draws,
    build_draws,
    build_initial_state,
    build_market_inputs,
    draw_deaths,
    with_death_months,
)
from engine.core.indexation import real_year
from engine.core.timeline import MONTHS_PER_YEAR
from engine.mc.prepare import (
    MAX_CANDIDATE_PATHS,
    MAX_CANDIDATES,
    MAX_PATHS,
    PreparedRun,
    RunTooLargeError,
    check_scenario,
    evaluate,
    prepare_run,
)
from engine.mc.simulate import SimulationResult, run
from engine.params.loader import (
    DEFAULT_PARAMS_ROOT,
    MalformedParamFileError,
    MissingParameterError,
    ParamError,
    ParamYear,
    load_year,
)
from engine.policy.build import build_policy, expand_grid
from engine.scenario import (
    CeilingBracketNotAllowedError,
    LifespanNotRepresentableError,
    LockedInAgeError,
    PolicySpec,
    ProvinceNotFiledError,
    RespMaximumError,
    Scenario,
    ScenarioError,
    StartAgeNotAllowedError,
    load_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "scenarios" / "example.yaml"
COUPLE = REPO_ROOT / "scenarios" / "late_life_couple.yaml"
MINIMAL = REPO_ROOT / "scenarios" / "minimal.yaml"


def _values(path: Path) -> dict[str, Any]:
    """A fresh, mutable parse of the scenario at ``path``."""
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(values, dict)
    return values


def _policy(values: dict[str, Any], name: str = "taxable-first") -> dict[str, Any]:
    for policy in values["policies"]:
        if policy["name"] == name:
            return policy
    raise AssertionError(f"no policy named {name!r}")


def _birth_for_age_at_open(start_year: int, age_months: int) -> tuple[int, int]:
    """A ``(birth_year, birth_month)`` giving exactly ``age_months`` on 1 January of ``start_year``."""
    years_back = -(-age_months // MONTHS_PER_YEAR)  # ceiling division
    birth_month = 1 - age_months + MONTHS_PER_YEAR * years_back
    assert 1 <= birth_month <= MONTHS_PER_YEAR
    return start_year - years_back, birth_month


def _append_minimal_person(
    values: dict[str, Any], person_id: str, birth_year: int, birth_month: int
) -> None:
    """Append a second, minimal adult -- CPP and OAS already in pay, no accounts or db_pensions --
    so nothing else about them can refuse the scenario first.
    """
    values["household"]["persons"].append(
        {
            "id": person_id,
            "birth_year": birth_year,
            "birth_month": birth_month,
            "sex": "f",
            "cpp": {"in_pay_monthly": 800.0},
            "oas": {"in_pay_monthly": 500.0},
            "prior_year_net_income": 0,
            "net_income_two_years_prior": 0,
        }
    )


def _hand_run(
    scenario: Scenario,
    spec: PolicySpec,
    *,
    n_paths: int | None,
    deterministic: bool = False,
    trace_path: int | None = None,
    death_months: tuple[int | None, ...] | None = None,
) -> SimulationResult:
    """The oracle: the pipeline ``tests/mc/test_trace.py::_run`` assembles by hand, minus the trace.

    ``scenario`` must already be grid-expanded, matching what :func:`prepare_run` hands
    :func:`~engine.mc.simulate.run`.
    """
    params = load_year(scenario.start_year)
    mortality = params["mortality"]
    market = build_market_inputs(scenario.assumptions)
    real_params = real_year(params, scenario.assumptions.inflation)
    if deterministic:
        draws = build_deterministic_draws(scenario, market, mortality)
    else:
        assert n_paths is not None
        draws = build_draws(scenario, market, n_paths, mortality)
    state = build_initial_state(scenario, draws.n_paths, policy=spec)
    state = draw_deaths(state, draws, mortality)
    if death_months is not None:
        state = with_death_months(state, death_months)
    policy = build_policy(spec, scenario.household)
    return run(state, policy, draws, market, real_params, trace_path=trace_path)


def _assert_results_equal(a: SimulationResult, b: SimulationResult) -> None:
    for field in dataclasses.fields(SimulationResult):
        va = getattr(a, field.name)
        vb = getattr(b, field.name)
        if field.name == "seed":
            assert va == vb, field.name
        elif field.name == "trace":
            assert va == () and vb == (), field.name
        else:
            assert isinstance(va, np.ndarray) and isinstance(vb, np.ndarray), field.name
            assert va.dtype == vb.dtype, field.name
            assert va.shape == vb.shape, field.name
            assert np.array_equal(va, vb), field.name


_EXAMPLE_RAW = load_scenario(EXAMPLE)
_COUPLE_RAW = load_scenario(COUPLE)
_EXAMPLE_EXPANDED = expand_grid(_EXAMPLE_RAW)
_COUPLE_EXPANDED = expand_grid(_COUPLE_RAW)


# =============================================================================
# Differential against the hand-assembled pipeline
# =============================================================================

_DIFFERENTIAL_CASES = (
    [
        pytest.param(
            _EXAMPLE_RAW, _EXAMPLE_EXPANDED, spec, 50, False, id=f"example-n50-{spec.name}"
        )
        for spec in _EXAMPLE_EXPANDED.policies
    ]
    + [
        pytest.param(_COUPLE_RAW, _COUPLE_EXPANDED, spec, 50, False, id=f"couple-n50-{spec.name}")
        for spec in _COUPLE_EXPANDED.policies
    ]
    + [
        pytest.param(
            _EXAMPLE_RAW,
            _EXAMPLE_EXPANDED,
            _EXAMPLE_EXPANDED.policies[0],
            None,
            True,
            id="example-deterministic",
        ),
        pytest.param(
            _COUPLE_RAW,
            _COUPLE_EXPANDED,
            _COUPLE_EXPANDED.policies[0],
            None,
            True,
            id="couple-deterministic",
        ),
    ]
)


@pytest.mark.parametrize(
    "raw_scenario,expanded_scenario,spec,n_paths,deterministic", _DIFFERENTIAL_CASES
)
def test_evaluate_matches_the_hand_assembled_pipeline(
    raw_scenario, expanded_scenario, spec, n_paths, deterministic
) -> None:
    prepared = prepare_run(raw_scenario, n_paths=n_paths, deterministic=deterministic)
    result = evaluate(prepared, spec)
    oracle = _hand_run(expanded_scenario, spec, n_paths=n_paths, deterministic=deterministic)
    _assert_results_equal(result, oracle)


# =============================================================================
# prepare_run / evaluate mechanics
# =============================================================================


def test_trace_path_is_forwarded() -> None:
    prepared = prepare_run(_EXAMPLE_RAW, deterministic=True)
    spec = prepared.scenario.policies[0]

    result = evaluate(prepared, spec, trace_path=0)
    oracle = _hand_run(_EXAMPLE_EXPANDED, spec, n_paths=None, deterministic=True, trace_path=0)

    assert len(result.trace) > 0
    assert len(result.trace) == len(oracle.trace)


def test_n_paths_none_uses_the_scenarios_n_paths() -> None:
    prepared = prepare_run(_EXAMPLE_RAW)
    assert prepared.draws.n_paths == _EXAMPLE_RAW.n_paths


def test_deterministic_gives_one_path() -> None:
    prepared = prepare_run(_EXAMPLE_RAW, deterministic=True)
    assert prepared.draws.n_paths == 1


def test_deterministic_with_n_paths_raises() -> None:
    with pytest.raises(ValueError, match="deterministic"):
        prepare_run(_EXAMPLE_RAW, deterministic=True, n_paths=5)


def test_deterministic_with_n_paths_raises_before_the_start_age_guard() -> None:
    """A scenario that would separately fail ``check_start_ages`` still raises the
    deterministic/``n_paths`` message, since that check runs first, before anything else.
    """
    values = _values(EXAMPLE)
    values["grid"] = {"elections.cpp_start_age_years.a": [50, 65]}
    scenario = Scenario.model_validate(values)

    with pytest.raises(StartAgeNotAllowedError):
        prepare_run(scenario, n_paths=2)

    with pytest.raises(
        ValueError, match=re.escape("deterministic=True and n_paths=5 were both given")
    ):
        prepare_run(scenario, deterministic=True, n_paths=5)


# =============================================================================
# The load-time guards, their order, and a committed scenario that passes them
# =============================================================================


def test_grid_cpp_start_age_50_is_refused() -> None:
    params = load_year(2026)
    assert params.cpp.number("start_age.earliest_months") > 50 * MONTHS_PER_YEAR

    values = _values(EXAMPLE)
    values["grid"] = {"elections.cpp_start_age_years.a": [50, 65]}
    scenario = Scenario.model_validate(values)

    with pytest.raises(StartAgeNotAllowedError) as excinfo:
        prepare_run(scenario)

    assert "elections.cpp_start_age_years.a=50" in str(excinfo.value)


def test_person_past_the_life_table_is_refused() -> None:
    params = load_year(2026)
    terminal_age_years = int(params["mortality"].number("terminal_age_years"))

    values = _values(EXAMPLE)
    age_months = (terminal_age_years + 1) * MONTHS_PER_YEAR
    birth_year, birth_month = _birth_for_age_at_open(values["start_year"], age_months)
    _append_minimal_person(values, "b", birth_year, birth_month)
    scenario = Scenario.model_validate(values)

    with pytest.raises(LifespanNotRepresentableError) as excinfo:
        prepare_run(scenario)

    assert "'b'" in str(excinfo.value)


def test_start_ages_runs_before_lifespan() -> None:
    """The scenario carries both a too-old person and an out-of-window CPP grid; the
    CPP refusal wins, since check_start_ages runs before check_lifespan.
    """
    params = load_year(2026)
    terminal_age_years = int(params["mortality"].number("terminal_age_years"))

    values = _values(EXAMPLE)
    age_months = (terminal_age_years + 1) * MONTHS_PER_YEAR
    birth_year, birth_month = _birth_for_age_at_open(values["start_year"], age_months)
    _append_minimal_person(values, "b", birth_year, birth_month)
    values["grid"] = {"elections.cpp_start_age_years.a": [50, 65]}
    scenario = Scenario.model_validate(values)

    with pytest.raises(StartAgeNotAllowedError, match=re.escape("cpp_start_age_years.a=50")):
        prepare_run(scenario)


def _minimal_with_a_young_lif() -> dict[str, Any]:
    """The minimal scenario, its one person holding an empty LIF while a year too young for it."""
    unlocking_age = load_year(2026).jurisdiction("ab").integer("lif.unlocking_age_years")
    values = _values(MINIMAL)
    person = values["household"]["persons"][0]
    person["birth_year"] = values["start_year"] - unlocking_age + 1
    person["accounts"] = {"lif": {"balance": 0.0, "jurisdiction": "ab"}}
    return values


def test_a_lif_below_the_unlocking_age_is_refused_by_prepare_run_and_check_scenario() -> None:
    scenario = Scenario.model_validate(_minimal_with_a_young_lif())

    with pytest.raises(LockedInAgeError, match="'a'"):
        prepare_run(scenario)
    with pytest.raises(LockedInAgeError, match="'a'"):
        check_scenario(scenario, paths=None, load_params=load_year)


def test_lifespan_runs_before_locked_in() -> None:
    """The scenario carries both a too-old person and a LIF held too young; the lifespan
    refusal wins, since check_lifespan runs before check_locked_in.
    """
    terminal_age_years = int(load_year(2026)["mortality"].number("terminal_age_years"))
    values = _minimal_with_a_young_lif()
    birth_year, birth_month = _birth_for_age_at_open(
        values["start_year"], (terminal_age_years + 1) * MONTHS_PER_YEAR
    )
    _append_minimal_person(values, "b", birth_year, birth_month)
    scenario = Scenario.model_validate(values)

    with pytest.raises(LifespanNotRepresentableError):
        prepare_run(scenario)
    with pytest.raises(LifespanNotRepresentableError):
        check_scenario(scenario, paths=None, load_params=load_year)


def test_rrif_conversion_above_limit_is_refused() -> None:
    params = load_year(2026)
    limit = int(params.rrif.number("conversion_age_years"))

    values = _values(EXAMPLE)
    _policy(values)["elections"]["rrif_conversion"]["age_years"] = limit + 1
    scenario = Scenario.model_validate(values)

    with pytest.raises(StartAgeNotAllowedError, match=re.escape("rrif_conversion.age_years")):
        prepare_run(scenario)


def test_grid_rrif_conversion_above_limit_is_refused() -> None:
    """A grid value for the RRIF conversion election is checked like a written one, because
    check_start_ages runs on the expanded scenario: one combination, at the limit, would pass
    alone, but the other, one above it, refuses the whole expansion.
    """
    params = load_year(2026)
    limit = int(params.rrif.number("conversion_age_years"))

    values = _values(EXAMPLE)
    values["grid"] = {"elections.rrif_conversion.age_years": [limit, limit + 1]}
    scenario = Scenario.model_validate(values)

    with pytest.raises(StartAgeNotAllowedError) as excinfo:
        prepare_run(scenario)

    assert f"elections.rrif_conversion.age_years={limit + 1}" in str(excinfo.value)


def test_late_life_couple_prepares() -> None:
    prepared = prepare_run(_COUPLE_RAW, n_paths=2)
    assert isinstance(prepared, PreparedRun)


# =============================================================================
# The RESP offset check, and params_root
# =============================================================================


def test_resp_offset_check_runs_at_the_opening(tmp_path: Path) -> None:
    shutil.copytree(DEFAULT_PARAMS_ROOT / "2026", tmp_path / "2026")
    resp_file = tmp_path / "2026" / "resp.yaml"
    original = resp_file.read_text(encoding="utf-8")
    modified = original.replace("income_year_offset: -2", "income_year_offset: -1")
    assert modified != original
    resp_file.write_text(modified, encoding="utf-8")

    with pytest.raises(ValueError, match="income_year_offset"):
        prepare_run(_EXAMPLE_RAW, n_paths=2, params_root=tmp_path)


def test_a_fractional_conversion_age_is_refused_as_a_param_error(tmp_path: Path) -> None:
    shutil.copytree(DEFAULT_PARAMS_ROOT / "2026", tmp_path / "2026")
    rrif_file = tmp_path / "2026" / "rrif.yaml"
    original = rrif_file.read_text(encoding="utf-8")
    modified = original.replace("conversion_age_years: 71 ", "conversion_age_years: 71.5 ")
    assert modified != original
    rrif_file.write_text(modified, encoding="utf-8")

    with pytest.raises(MalformedParamFileError) as raised:
        prepare_run(_EXAMPLE_RAW, n_paths=2, params_root=tmp_path)
    assert isinstance(raised.value, ParamError)
    assert str(raised.value) == (
        f"{rrif_file}[conversion_age_years]: expected an integer, found 71.5."
    )


def test_params_root_is_honoured(tmp_path: Path) -> None:
    shutil.copytree(DEFAULT_PARAMS_ROOT / "2026", tmp_path / "2026")
    prepared = prepare_run(_EXAMPLE_RAW, n_paths=2, params_root=tmp_path)
    assert str(prepared.params.cpp.source).startswith(str(tmp_path))


# =============================================================================
# evaluate's membership-by-value check
# =============================================================================


def test_evaluate_refuses_the_unexpanded_policy() -> None:
    prepared = prepare_run(_EXAMPLE_RAW, n_paths=2)
    unexpanded_spec = _EXAMPLE_RAW.policies[0]

    with pytest.raises(ValueError, match=re.escape(f"spec {unexpanded_spec.name!r} is not one of")):
        evaluate(prepared, unexpanded_spec)


def test_evaluate_accepts_an_equal_copy_of_an_expanded_spec() -> None:
    prepared = prepare_run(_EXAMPLE_RAW, n_paths=2)
    spec = prepared.scenario.policies[0]
    copy = spec.model_copy()
    assert copy is not spec
    assert copy == spec

    result = evaluate(prepared, copy)
    assert isinstance(result, SimulationResult)


# =============================================================================
# death_months is forwarded
# =============================================================================


def test_death_months_is_forwarded() -> None:
    prepared = prepare_run(_COUPLE_RAW, n_paths=50)
    spec = prepared.scenario.policies[0]
    start_year = prepared.scenario.start_year
    forced_month = 27
    expected_year = start_year + forced_month // MONTHS_PER_YEAR

    forced_result = evaluate(prepared, spec, death_months=(forced_month, None))
    assert np.all(forced_result.death_year[0] == expected_year)

    unforced_result = evaluate(prepared, spec)
    assert not np.all(unforced_result.death_year[0] == expected_year)


# =============================================================================
# The size of a run
# =============================================================================


def _sized(n_paths: int, grid: dict[str, list[int]] | None = None, policies: int = 1) -> Scenario:
    """The example with ``n_paths``, a grid, and ``policies`` copies of its policy."""
    values = _values(EXAMPLE)
    values["n_paths"] = n_paths
    values["grid"] = grid or {}
    first = values["policies"][0]
    values["policies"] = [
        {**first, "name": first["name"] if i == 0 else f"{first['name']}-{i}"}
        for i in range(policies)
    ]
    return Scenario.model_validate(values)


def test_run_too_large_error_is_a_scenario_error() -> None:
    assert issubclass(RunTooLargeError, ScenarioError)


def test_prepare_run_refuses_n_paths_over_the_limit() -> None:
    with pytest.raises(RunTooLargeError, match="100,001 paths") as excinfo:
        prepare_run(_sized(MAX_PATHS + 1))
    assert "at most 100,000" in str(excinfo.value)


def test_prepare_run_refuses_a_paths_override_over_the_limit() -> None:
    with pytest.raises(RunTooLargeError, match="100,001 paths") as excinfo:
        prepare_run(_sized(10), n_paths=MAX_PATHS + 1)
    assert "at most 100,000" in str(excinfo.value)


def test_prepare_run_counts_the_override_not_the_scenario() -> None:
    prepared = prepare_run(_sized(MAX_PATHS + 1), n_paths=3)
    assert prepared.draws.n_paths == 3


def test_prepare_run_counts_one_path_when_deterministic() -> None:
    prepared = prepare_run(_sized(MAX_PATHS + 1), deterministic=True)
    assert prepared.draws.n_paths == 1


def test_prepare_run_paths_limit_is_inclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare_module, "MAX_PATHS", 4)
    assert prepare_run(_sized(10), n_paths=4).draws.n_paths == 4
    with pytest.raises(RunTooLargeError, match="5 paths") as excinfo:
        prepare_run(_sized(10), n_paths=5)
    assert "at most 4." in str(excinfo.value)


_WIDE_GRID = {
    "elections.cpp_start_age_years.a": list(range(60, 71)),
    "elections.oas_start_age_years.a": list(range(65, 75)),
}


# 11 x 11 x 11 = 1,331 candidates: over MAX_CANDIDATES, and within MAX_CANDIDATE_PATHS on
# one path.
_MANY_CANDIDATES_GRID = {
    "elections.cpp_start_age_years.a": list(range(60, 71)),
    "elections.oas_start_age_years.a": list(range(65, 76)),
    "elections.rrif_conversion.age_years": list(range(60, 71)),
}


def _forbid_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("expanded or drew before the size check")

    monkeypatch.setattr(prepare_module, "expand_grid", forbidden)
    monkeypatch.setattr(prepare_module, "build_draws", forbidden)


def test_prepare_run_refuses_candidates_over_the_limit_when_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _sized(10, _MANY_CANDIDATES_GRID)
    assert MAX_CANDIDATE_PATHS >= 1_331 * 1
    _forbid_expansion(monkeypatch)
    with pytest.raises(RunTooLargeError) as excinfo:
        prepare_run(scenario, deterministic=True)
    assert str(excinfo.value) == (
        "the run has 1,331 candidate policies, and a run may have at most 1,000. "
        "Fewer policies or grid values bring it under."
    )


def test_prepare_run_refuses_candidates_over_the_limit_with_one_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_expansion(monkeypatch)
    with pytest.raises(RunTooLargeError, match="the run has 1,331 candidate policies, and"):
        prepare_run(_sized(10, _MANY_CANDIDATES_GRID), n_paths=1)


def test_prepare_run_candidate_count_limit_is_inclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _sized(2, {"elections.cpp_start_age_years.a": [60, 65, 70]})
    monkeypatch.setattr(prepare_module, "MAX_CANDIDATES", 3)
    assert prepare_run(scenario, n_paths=2).draws.n_paths == 2
    monkeypatch.setattr(prepare_module, "MAX_CANDIDATES", 2)
    with pytest.raises(RunTooLargeError, match="the run has 3 candidate policies, and"):
        prepare_run(scenario, n_paths=2)


def test_prepare_run_refuses_candidates_times_paths_over_the_limit() -> None:
    scenario = _sized(MAX_PATHS, _WIDE_GRID)
    assert 11 * 10 * MAX_PATHS > MAX_CANDIDATE_PATHS
    with pytest.raises(RunTooLargeError) as excinfo:
        prepare_run(scenario)
    message = str(excinfo.value)
    assert "the run has 110 candidate policies on 100,000 paths each" in message
    assert "11,000,000 in all" in message
    assert "at most 10,000,000" in message


def test_prepare_run_candidate_limit_is_inclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = _sized(2, {"elections.cpp_start_age_years.a": [60, 65]})
    monkeypatch.setattr(prepare_module, "MAX_CANDIDATE_PATHS", 2 * 3)
    assert prepare_run(scenario, n_paths=3).draws.n_paths == 3
    with pytest.raises(RunTooLargeError, match="2 candidate policies on 4 paths each, 8 in all"):
        prepare_run(scenario, n_paths=4)


def test_prepare_run_counts_candidates_as_policies_times_grid_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _sized(
        5,
        {
            "elections.cpp_start_age_years.a": [60, 65],
            "elections.oas_start_age_years.a": [65, 66, 67],
        },
        policies=2,
    )
    monkeypatch.setattr(prepare_module, "MAX_CANDIDATE_PATHS", 12 * 5 - 1)
    with pytest.raises(RunTooLargeError, match="the run has 12 candidate policies"):
        prepare_run(scenario)


def test_prepare_run_refuses_before_expanding_or_drawing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("expanded or drew before the size check")

    monkeypatch.setattr(prepare_module, "expand_grid", forbidden)
    monkeypatch.setattr(prepare_module, "build_draws", forbidden)

    with pytest.raises(RunTooLargeError, match="100,001 paths"):
        prepare_run(_sized(MAX_PATHS + 1))

    with pytest.raises(RunTooLargeError, match="110 candidate policies"):
        prepare_run(_sized(MAX_PATHS, _WIDE_GRID))


# =============================================================================
# check_scenario: the checks prepare_run makes for the scenario's own sake
# =============================================================================


def _recording_loader() -> tuple[list[int], list[ParamYear], Callable[[int], ParamYear]]:
    """A loader wrapping ``load_year`` that records its years and what it returned."""
    calls: list[int] = []
    returned: list[ParamYear] = []

    def load(year: int) -> ParamYear:
        calls.append(year)
        params = load_year(year)
        returned.append(params)
        return params

    return calls, returned, load


def _forbidden_loader(_year: int) -> ParamYear:
    raise AssertionError("loaded the parameter year before the size check")


def test_check_scenario_returns_the_expanded_scenario_and_what_load_params_returned() -> None:
    values = _values(EXAMPLE)
    values["grid"] = {"elections.cpp_start_age_years.a": [60, 65]}
    scenario = Scenario.model_validate(values)
    _calls, returned, load = _recording_loader()

    expanded, params = check_scenario(scenario, paths=None, load_params=load)

    assert expanded == prepare_run(scenario).scenario
    assert not expanded.grid
    assert len(returned) == 1
    assert params is returned[0]


def test_check_scenario_calls_load_params_once_with_the_expanded_start_year() -> None:
    scenario = Scenario.model_validate(_values(EXAMPLE))
    calls, _returned, load = _recording_loader()
    check_scenario(scenario, paths=None, load_params=load)
    assert calls == [scenario.start_year]


def test_check_scenario_paths_none_counts_the_scenarios_n_paths() -> None:
    with pytest.raises(RunTooLargeError, match="100,001 paths"):
        check_scenario(_sized(MAX_PATHS + 1), paths=None, load_params=_forbidden_loader)


def test_check_scenario_counts_the_given_paths_not_the_scenarios() -> None:
    expanded, _params = check_scenario(_sized(MAX_PATHS + 1), paths=1, load_params=load_year)
    assert expanded.n_paths == MAX_PATHS + 1


def test_check_scenario_refuses_paths_over_the_limit() -> None:
    with pytest.raises(RunTooLargeError, match="100,001 paths"):
        check_scenario(_sized(10), paths=MAX_PATHS + 1, load_params=_forbidden_loader)


def test_check_scenario_refuses_candidates_over_the_limit() -> None:
    scenario = _sized(10, _MANY_CANDIDATES_GRID)
    assert MAX_CANDIDATES < 1_331
    assert MAX_CANDIDATE_PATHS >= 1_331 * 1
    with pytest.raises(RunTooLargeError, match="the run has 1,331 candidate policies, and"):
        check_scenario(scenario, paths=1, load_params=_forbidden_loader)


def test_check_scenario_refuses_candidates_times_paths_over_the_limit() -> None:
    scenario = _sized(MAX_PATHS, _WIDE_GRID)
    assert 11 * 10 * MAX_PATHS > MAX_CANDIDATE_PATHS
    with pytest.raises(RunTooLargeError) as excinfo:
        check_scenario(scenario, paths=None, load_params=_forbidden_loader)
    message = str(excinfo.value)
    assert "the run has 110 candidate policies on 100,000 paths each" in message
    assert "11,000,000 in all" in message


def test_check_scenario_refuses_before_expanding_or_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("expanded before the size check")

    monkeypatch.setattr(prepare_module, "expand_grid", forbidden)

    with pytest.raises(RunTooLargeError, match="100,001 paths"):
        check_scenario(_sized(MAX_PATHS + 1), paths=None, load_params=_forbidden_loader)
    with pytest.raises(RunTooLargeError, match="110 candidate policies"):
        check_scenario(_sized(MAX_PATHS, _WIDE_GRID), paths=None, load_params=_forbidden_loader)


def test_check_scenario_refuses_a_grid_value_the_schema_refuses() -> None:
    values = _values(EXAMPLE)
    values["grid"] = {"elections.rrif_conversion.fraction": [0.5, 1.5]}
    scenario = Scenario.model_validate(values)
    calls, _returned, load = _recording_loader()

    with pytest.raises(
        pydantic.ValidationError, match=re.escape("rrif_conversion.fraction")
    ) as excinfo:
        check_scenario(scenario, paths=None, load_params=load)

    assert "input_value=1.5" in str(excinfo.value)
    assert calls == []


def test_check_scenario_lets_the_loaders_error_through(tmp_path: Path) -> None:
    scenario = Scenario.model_validate(_values(EXAMPLE))
    with pytest.raises(ParamError):
        check_scenario(
            scenario, paths=None, load_params=functools.partial(load_year, root=tmp_path)
        )


def test_check_scenario_lets_a_guards_parameter_error_through() -> None:
    def without_earliest(year: int) -> ParamYear:
        loaded = load_year(year)
        start_age = {
            k: v for k, v in loaded.cpp.values["start_age"].items() if k != "earliest_months"
        }
        values = types.MappingProxyType(
            {**loaded.cpp.values, "start_age": types.MappingProxyType(start_age)}
        )
        cpp = dataclasses.replace(loaded.cpp, values=values)
        return dataclasses.replace(loaded, sets=types.MappingProxyType({**loaded.sets, "cpp": cpp}))

    scenario = Scenario.model_validate(_values(EXAMPLE))
    with pytest.raises(
        MissingParameterError, match=re.escape("cpp.yaml[start_age.earliest_months]")
    ):
        check_scenario(scenario, paths=None, load_params=without_earliest)


def test_check_scenario_refuses_a_parameter_year_for_another_year() -> None:
    def wrong_year(year: int) -> ParamYear:
        return dataclasses.replace(load_year(year), year=year + 1)

    scenario = Scenario.model_validate(_values(EXAMPLE))
    with pytest.raises(
        ValueError, match=re.escape("check_province: params is for tax year 2027")
    ) as excinfo:
        check_scenario(scenario, paths=None, load_params=wrong_year)
    assert type(excinfo.value) is ValueError


def _unfiled_province() -> dict[str, Any]:
    values = _values(EXAMPLE)
    values["household"]["province"] = "bc"
    return values


def test_check_scenario_refuses_an_unfiled_province() -> None:
    scenario = Scenario.model_validate(_unfiled_province())
    with pytest.raises(ProvinceNotFiledError, match=re.escape("'bc'")):
        check_scenario(scenario, paths=None, load_params=load_year)


def test_prepare_run_refuses_an_unfiled_province() -> None:
    scenario = Scenario.model_validate(_unfiled_province())
    with pytest.raises(ProvinceNotFiledError, match=re.escape("'bc'")):
        prepare_run(scenario)


def test_check_scenario_runs_the_province_before_the_start_ages() -> None:
    values = _unfiled_province()
    values["grid"] = {"elections.cpp_start_age_years.a": [50, 65]}

    live = _values(EXAMPLE)
    live["grid"] = values["grid"]
    with pytest.raises(StartAgeNotAllowedError, match=re.escape("cpp_start_age_years.a=50")):
        check_scenario(Scenario.model_validate(live), paths=None, load_params=load_year)

    with pytest.raises(ProvinceNotFiledError):
        check_scenario(Scenario.model_validate(values), paths=None, load_params=load_year)


def test_check_scenario_refuses_a_start_age_the_year_does_not_allow() -> None:
    params = load_year(2026)
    assert params.cpp.number("start_age.earliest_months") > 50 * MONTHS_PER_YEAR

    values = _values(EXAMPLE)
    values["grid"] = {"elections.cpp_start_age_years.a": [50, 65]}
    scenario = Scenario.model_validate(values)

    with pytest.raises(StartAgeNotAllowedError, match=re.escape("cpp_start_age_years.a=50")):
        check_scenario(scenario, paths=None, load_params=load_year)


def test_check_scenario_refuses_a_person_past_the_life_table() -> None:
    params = load_year(2026)
    terminal_age_years = int(params["mortality"].number("terminal_age_years"))

    values = _values(EXAMPLE)
    age_months = (terminal_age_years + 1) * MONTHS_PER_YEAR
    birth_year, birth_month = _birth_for_age_at_open(values["start_year"], age_months)
    _append_minimal_person(values, "b", birth_year, birth_month)
    scenario = Scenario.model_validate(values)

    with pytest.raises(LifespanNotRepresentableError) as excinfo:
        check_scenario(scenario, paths=None, load_params=load_year)

    assert "'b'" in str(excinfo.value)


def test_check_scenario_runs_start_ages_before_lifespan() -> None:
    params = load_year(2026)
    terminal_age_years = int(params["mortality"].number("terminal_age_years"))

    values = _values(EXAMPLE)
    age_months = (terminal_age_years + 1) * MONTHS_PER_YEAR
    birth_year, birth_month = _birth_for_age_at_open(values["start_year"], age_months)
    _append_minimal_person(values, "b", birth_year, birth_month)
    values["grid"] = {"elections.cpp_start_age_years.a": [50, 65]}
    scenario = Scenario.model_validate(values)

    with pytest.raises(StartAgeNotAllowedError, match=re.escape("cpp_start_age_years.a=50")):
        check_scenario(scenario, paths=None, load_params=load_year)


def test_check_scenario_runs_start_ages_before_the_lifespans_parameter_lookup() -> None:
    def without_terminal_age(year: int) -> ParamYear:
        loaded = load_year(year)
        mortality = loaded.sets["mortality"]
        values = types.MappingProxyType(
            {k: v for k, v in mortality.values.items() if k != "terminal_age_years"}
        )
        sets = {**loaded.sets, "mortality": dataclasses.replace(mortality, values=values)}
        return dataclasses.replace(loaded, sets=types.MappingProxyType(sets))

    with pytest.raises(
        MissingParameterError, match=re.escape("mortality.yaml[terminal_age_years]")
    ):
        check_scenario(
            Scenario.model_validate(_values(EXAMPLE)),
            paths=None,
            load_params=without_terminal_age,
        )

    values = _values(EXAMPLE)
    values["grid"] = {"elections.cpp_start_age_years.a": [50, 65]}
    scenario = Scenario.model_validate(values)
    with pytest.raises(StartAgeNotAllowedError, match=re.escape("cpp_start_age_years.a=50")):
        check_scenario(scenario, paths=None, load_params=without_terminal_age)


EDGES = len(load_year(2026).federal.sequence("brackets.edges_annual"))


def test_check_scenario_refuses_a_ceiling_bracket_past_the_last_edge_on_the_grid() -> None:
    assert EDGES >= 2
    values = _values(EXAMPLE)
    _policy(values)["withdrawal"]["taxable_ceiling_bracket"] = 1
    values["grid"] = {"withdrawal.taxable_ceiling_bracket": [EDGES - 1, EDGES]}
    scenario = Scenario.model_validate(values)

    with pytest.raises(
        CeilingBracketNotAllowedError,
        match=re.escape(f"[withdrawal.taxable_ceiling_bracket={EDGES}]"),
    ):
        check_scenario(scenario, paths=None, load_params=load_year)


def test_prepare_run_refuses_a_ceiling_bracket_past_the_last_edge() -> None:
    values = _values(EXAMPLE)
    _policy(values)["withdrawal"]["taxable_ceiling_bracket"] = EDGES
    scenario = Scenario.model_validate(values)

    with pytest.raises(CeilingBracketNotAllowedError):
        prepare_run(scenario)


def _example_with_grants(grants: float) -> Scenario:
    values = _values(EXAMPLE)
    values["household"]["beneficiaries"][0]["resp"]["grants"] = grants
    return Scenario.model_validate(values)


def test_prepare_run_refuses_grants_over_the_lifetime_maximum() -> None:
    maximum = load_year(2026).resp.number("grant.maximum_lifetime")

    with pytest.raises(RespMaximumError, match=r"resp\.grants"):
        prepare_run(_example_with_grants(maximum + 0.01))


def test_check_scenario_accepts_grants_at_the_lifetime_maximum() -> None:
    maximum = load_year(2026).resp.number("grant.maximum_lifetime")

    check_scenario(_example_with_grants(maximum), paths=None, load_params=load_year)


def test_check_scenario_runs_the_ceiling_bracket_before_the_resp_maximums() -> None:
    maximum = load_year(2026).resp.number("grant.maximum_lifetime")
    values = _values(EXAMPLE)
    values["household"]["beneficiaries"][0]["resp"]["grants"] = maximum + 1
    _policy(values)["withdrawal"]["taxable_ceiling_bracket"] = EDGES
    scenario = Scenario.model_validate(values)

    with pytest.raises(CeilingBracketNotAllowedError):
        check_scenario(scenario, paths=None, load_params=load_year)


def test_check_scenario_runs_lifespan_before_the_ceiling_bracket() -> None:
    params = load_year(2026)
    terminal_age_years = int(params["mortality"].number("terminal_age_years"))

    values = _values(EXAMPLE)
    age_months = (terminal_age_years + 1) * MONTHS_PER_YEAR
    birth_year, birth_month = _birth_for_age_at_open(values["start_year"], age_months)
    _append_minimal_person(values, "b", birth_year, birth_month)
    _policy(values)["withdrawal"]["taxable_ceiling_bracket"] = EDGES
    scenario = Scenario.model_validate(values)

    with pytest.raises(LifespanNotRepresentableError):
        check_scenario(scenario, paths=None, load_params=load_year)
