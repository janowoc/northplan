# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Opening a run: one function from a scenario to checked, shared inputs.

:func:`prepare_run` is the one entry point that turns a
:class:`~engine.scenario.schema.Scenario` into a :class:`PreparedRun`: it runs
:func:`check_scenario`, which checks the run's size, expands the grid, loads the
parameter year and runs the load-time guards
(:func:`~engine.scenario.province.check_province`,
:func:`~engine.scenario.start_ages.check_start_ages`,
:func:`~engine.scenario.lifespan.check_lifespan`,
:func:`~engine.scenario.locked_in.check_locked_in`,
:func:`~engine.scenario.ceiling_bracket.check_ceiling_bracket`, and
:func:`~engine.scenario.resp_maximums.check_resp_maximums`) on the
expansion; then it checks the parameter year's shape -- ``resp``'s reach-back,
via :func:`~engine.accounts.resp.governing_income_year_offset` -- and builds the
market inputs and the common random numbers every candidate policy shares.
:func:`evaluate` then runs one candidate spec against a :class:`PreparedRun`. A
caller that only needs to know whether a run would refuse a scenario calls
:func:`check_scenario` alone.

Invariant: every spec :func:`evaluate` runs has passed the guards, because it
must be one of ``prepared.scenario.policies`` -- the grid-expanded, guard-passed
scenario carried on ``PreparedRun``. A spec taken from the scenario as written,
before expansion, is refused.

The lower layers this module composes --
:func:`engine.core.build.build_initial_state`,
:func:`engine.core.build.draw_deaths`, and :func:`engine.mc.simulate.run` --
stay callable directly; that is what the unit tests below this layer use, and
what this module is a convenience over, not a replacement for.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from engine.accounts import resp
from engine.core.build import (
    build_deterministic_draws,
    build_draws,
    build_initial_state,
    build_market_inputs,
    draw_deaths,
    with_death_months,
)
from engine.core.indexation import RealParamYear, real_year
from engine.mc.market import MarketInputs
from engine.mc.returns import RandomDraws
from engine.mc.simulate import SimulationResult, run
from engine.params.loader import DEFAULT_PARAMS_ROOT, ParamYear, load_year
from engine.policy.build import build_policy, expand_grid
from engine.scenario.ceiling_bracket import check_ceiling_bracket
from engine.scenario.lifespan import check_lifespan
from engine.scenario.load import ScenarioError
from engine.scenario.locked_in import check_locked_in
from engine.scenario.province import check_province
from engine.scenario.resp_maximums import check_resp_maximums
from engine.scenario.schema import PolicySpec, Scenario
from engine.scenario.start_ages import check_start_ages

__all__ = [
    "MAX_CANDIDATES",
    "MAX_CANDIDATE_PATHS",
    "MAX_PATHS",
    "PreparedRun",
    "RunTooLargeError",
    "check_scenario",
    "evaluate",
    "prepare_run",
]

# A run's size, bounded so that a mistake cannot exhaust a laptop's memory or tie it up for
# hours: about 60 KB a path at the longest horizon, search holds one candidate at a time,
# and each candidate costs a second or more whatever its paths.
MAX_PATHS = 100_000
MAX_CANDIDATES = 1_000
MAX_CANDIDATE_PATHS = 10_000_000


class RunTooLargeError(ScenarioError):
    """A run larger than a run may have.

    Too many paths, too many candidate policies, or too many candidates times paths.
    """


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """The checked, shared inputs one or more policies can be evaluated against.

    Attributes:
        scenario: The grid-expanded scenario (``grid`` empty); every policy
            in it has passed the load-time guards.
        params: The parameter year matching ``scenario.start_year``.
        real_params: ``params`` in the scenario's real-dollar view.
        market: The scenario's capital-market assumptions as arrays, from
            :func:`~engine.core.build.build_market_inputs`.
        draws: Common random numbers, shared unchanged across every
            candidate policy.

    Built by :func:`prepare_run`, which runs the guards first; a hand-built
    ``PreparedRun`` skips them.
    """

    scenario: Scenario
    params: ParamYear
    real_params: RealParamYear
    market: MarketInputs
    draws: RandomDraws


def check_scenario(
    scenario: Scenario, *, paths: int | None, load_params: Callable[[int], ParamYear]
) -> tuple[Scenario, ParamYear]:
    """Check a scenario as :func:`prepare_run` does, before anything is built.

    Raises on the first failure, in this order: the run's size, before the grid is
    expanded; the grid's expansion; ``load_params``; the province; the start ages; the
    lifespan; the locked-in accounts; the ceiling bracket; the RESP maximums. A guard's
    lookups in the parameter year, and its check of that year against ``start_year``, fail
    within the guard's own step.

    Args:
        scenario: The scenario as loaded (grid may be non-empty).
        paths: The paths the run would draw; ``None`` counts ``scenario.n_paths``.
        load_params: Returns the parameter year for a start year. Called once, with the
            expanded scenario's ``start_year``, after the size checks and the grid's
            expansion pass. That one year's parameters serve every year of the run
            (``docs/limitations.md`` L7).

    Returns:
        ``(expanded, params)``: the grid-expanded scenario (``grid`` empty) and what
        ``load_params`` returned for its start year.

    Raises:
        RunTooLargeError: More than ``MAX_PATHS`` paths, more than ``MAX_CANDIDATES``
            candidate policies, or more than ``MAX_CANDIDATE_PATHS`` candidate policies
            times paths.
        pydantic.ValidationError: A ``ValueError`` subclass, raised by
            :func:`~engine.policy.build.expand_grid` for a grid value the schema refuses.
        ValueError: ``load_params`` returned a parameter year for a year other than the
            expanded scenario's ``start_year``.
        engine.params.loader.ParamError: A subclass, from ``load_params`` when it is
            ``load_year`` or wraps it, or from a guard's lookup in the parameter year it
            returned; any other loader's exception passes through.
        engine.scenario.province.ProvinceNotFiledError: A province of residence with no
            parameter file in the year.
        engine.scenario.start_ages.StartAgeNotAllowedError: A CPP, OAS, or RRIF
            conversion age the parameter year does not allow.
        engine.scenario.lifespan.LifespanNotRepresentableError: A person or household
            the life table cannot represent.
        engine.scenario.locked_in.LockedInAgeError: A LIF stated for someone below the
            unlocking age on 1 January of the start year.
        engine.scenario.locked_in.LockedInJurisdictionError: A locked-in account whose
            jurisdiction has no parameter file, or a couple in which one person's
            LIRA holds a balance and names a jurisdiction other than the one the
            other person states for a LIRA or a LIF.
        engine.scenario.ceiling_bracket.CeilingBracketNotAllowedError: A withdrawal
            ``taxable_ceiling_bracket`` with no federal bracket edge at that index in the
            parameter year.
        engine.scenario.resp_maximums.RespMaximumError: A beneficiary whose opening RESP
            contributions or grants are above a lifetime maximum of the parameter year.
    """
    paths = paths if paths is not None else scenario.n_paths
    candidates = len(scenario.policies) * math.prod(len(v) for v in scenario.grid.values())
    if paths > MAX_PATHS:
        raise RunTooLargeError(
            f"the run asks for {paths:,} paths, and a run may have at most {MAX_PATHS:,}. "
            "Lower n_paths, or the paths given for this run."
        )
    if candidates > MAX_CANDIDATES:
        raise RunTooLargeError(
            f"the run has {candidates:,} candidate policies, and a run may have at most "
            f"{MAX_CANDIDATES:,}. Fewer policies or grid values bring it under."
        )
    if candidates * paths > MAX_CANDIDATE_PATHS:
        raise RunTooLargeError(
            f"the run has {candidates:,} candidate policies on {paths:,} paths each, "
            f"{candidates * paths:,} in all, and a run may have at most "
            f"{MAX_CANDIDATE_PATHS:,}. Fewer policies, grid values or paths bring it under."
        )

    expanded = expand_grid(scenario)
    params = load_params(expanded.start_year)
    check_province(expanded, params)
    check_start_ages(expanded, params)
    check_lifespan(expanded, params)
    check_locked_in(expanded, params)
    check_ceiling_bracket(expanded, params)
    check_resp_maximums(expanded, params)
    return expanded, params


def prepare_run(
    scenario: Scenario,
    *,
    n_paths: int | None = None,
    deterministic: bool = False,
    params_root: Path | str = DEFAULT_PARAMS_ROOT,
) -> PreparedRun:
    """Expand, check, and build the shared inputs for a scenario's run.

    The guards run on the *expanded* scenario, so a grid value is checked
    like a written one.

    Args:
        scenario: The scenario to prepare, as loaded (grid may be non-empty).
        n_paths: Monte Carlo paths; ``None`` uses ``scenario.n_paths``. Must
            not be given when ``deterministic`` is true.
        deterministic: Build zero-volatility, single-path draws instead of
            Monte Carlo draws.
        params_root: Root directory ``load_year`` loads under.

    Returns:
        A :class:`PreparedRun` ready for :func:`evaluate`.

    Raises:
        ValueError: ``deterministic`` and ``n_paths`` both given; whatever
            :func:`~engine.mc.returns.generate` refuses; or the RESP offset
            check's refusal.
        pydantic.ValidationError: A ``ValueError`` subclass, raised by
            :func:`~engine.policy.build.expand_grid` for a grid value the
            schema refuses.
        engine.params.loader.ParamError: A subclass, from ``load_year`` or from a
            lookup in the parameter year it loaded.
        engine.scenario.province.ProvinceNotFiledError: A province of residence with no
            parameter file in the year.
        engine.scenario.start_ages.StartAgeNotAllowedError: A CPP, OAS, or
            RRIF conversion age the parameter year does not allow, including
            a CPP or OAS pension in pay for someone too young to receive it.
        engine.scenario.lifespan.LifespanNotRepresentableError: A person or
            household the life table cannot represent.
        engine.scenario.locked_in.LockedInAgeError: A LIF stated for someone below the
            unlocking age on 1 January of the start year.
        engine.scenario.locked_in.LockedInJurisdictionError: A locked-in account whose
            jurisdiction has no parameter file, or a couple in which one person's
            LIRA holds a balance and names a jurisdiction other than the one the
            other person states for a LIRA or a LIF.
        engine.scenario.ceiling_bracket.CeilingBracketNotAllowedError: A withdrawal
            ``taxable_ceiling_bracket`` with no federal bracket edge at that index in the
            parameter year.
        engine.scenario.resp_maximums.RespMaximumError: A beneficiary whose opening RESP
            contributions or grants are above a lifetime maximum of the parameter year.
        RunTooLargeError: More than ``MAX_PATHS`` paths, more than
            ``MAX_CANDIDATES`` candidate policies, or more than
            ``MAX_CANDIDATE_PATHS`` candidate policies times paths. Checked before
            the grid is expanded.
    """
    if deterministic and n_paths is not None:
        raise ValueError(
            f"prepare_run: deterministic=True and n_paths={n_paths!r} were both given; "
            "the deterministic run is always exactly one path."
        )

    paths = 1 if deterministic else n_paths
    expanded, params = check_scenario(
        scenario, paths=paths, load_params=functools.partial(load_year, root=params_root)
    )
    real_params = real_year(params, expanded.assumptions.inflation)
    resp.governing_income_year_offset(real_params.resp)
    market = build_market_inputs(expanded.assumptions)
    mortality = params["mortality"]
    if deterministic:
        draws = build_deterministic_draws(expanded, market, mortality)
    else:
        draws = build_draws(
            expanded,
            market,
            n_paths if n_paths is not None else expanded.n_paths,
            mortality,
        )

    return PreparedRun(
        scenario=expanded, params=params, real_params=real_params, market=market, draws=draws
    )


def evaluate(
    prepared: PreparedRun,
    spec: PolicySpec,
    *,
    trace_path: int | None = None,
    death_months: Sequence[int | None] | None = None,
) -> SimulationResult:
    """Run one candidate policy against a :class:`PreparedRun`'s shared inputs.

    ``spec`` is matched to ``prepared.scenario.policies`` by value (pydantic
    equality), so an equal copy is accepted; but a spec taken from the
    scenario *as written*, before grid expansion, is refused whenever the
    scenario carries a grid, since expansion rewrites each candidate's name.

    Args:
        prepared: The checked, shared inputs from :func:`prepare_run`.
        spec: The candidate policy to evaluate; must equal one of
            ``prepared.scenario.policies``.
        trace_path: Forwarded to :func:`~engine.mc.simulate.run`.
        death_months: If given, forwarded to
            :func:`~engine.core.build.with_death_months` after
            :func:`~engine.core.build.draw_deaths`.

    Returns:
        The :class:`~engine.mc.simulate.SimulationResult` for ``spec``.

    Raises:
        ValueError: ``spec`` is not one of ``prepared.scenario.policies``
            (names ``spec.name`` and the expanded policy names); or whatever
            :func:`~engine.core.build.with_death_months` refuses about
            ``death_months``.
    """
    if spec not in prepared.scenario.policies:
        names = [policy.name for policy in prepared.scenario.policies]
        raise ValueError(
            f"evaluate: spec {spec.name!r} is not one of the expanded scenario's "
            f"policies {names!r}. A spec taken from the scenario as written, before "
            "expand_grid, is refused whenever the scenario carries a grid."
        )

    state = build_initial_state(prepared.scenario, prepared.draws.n_paths, spec)
    state = draw_deaths(state, prepared.draws, prepared.params["mortality"])
    if death_months is not None:
        state = with_death_months(state, death_months)
    policy = build_policy(spec, prepared.scenario.household)
    return run(
        state, policy, prepared.draws, prepared.market, prepared.real_params, trace_path=trace_path
    )
