# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A run over an opening RESP state with a loss, and over a plan already paying.

The scenario is ``tests/optimize/resp_oracle.yaml``. The maximum is read from
``params/2026/resp.yaml``; the balances are synthetic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from engine.core.build import build_initial_state
from engine.mc.prepare import evaluate, prepare_run
from engine.params.loader import load_year
from engine.scenario import RespMaximumError, Scenario

FIXTURE = Path(__file__).resolve().parents[1] / "optimize" / "resp_oracle.yaml"


def _scenario(**resp: float) -> Scenario:
    values: dict[str, Any] = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    values["household"]["beneficiaries"][0]["resp"].update(resp)
    return Scenario.model_validate(values)


def _already_in_school(scenario: Scenario) -> Scenario:
    """Born 2006, education begun in September 2024, 48 months."""
    child = scenario.household.beneficiaries[0]
    started = child.model_copy(
        update={
            "birth_year": 2006,
            "education": child.education.model_copy(update={"start_year": 2024, "start_month": 9}),
        }
    )
    household = scenario.household.model_copy(update={"beneficiaries": (started,)})
    return scenario.model_copy(update={"household": household})


def test_an_opening_loss_is_carried_into_the_built_state() -> None:
    scenario = _scenario(contributions=10000.0, grants=2000.0, income=-1000.0)

    resp = build_initial_state(scenario, n_paths=1).beneficiaries[0].resp

    assert resp.income[0] == -1000.0
    assert resp.contributions_lifetime[0] == 10000.0
    assert resp.grants_lifetime[0] == 2000.0


@pytest.mark.parametrize("started", [False, True], ids=["education-ahead", "education-begun"])
@pytest.mark.parametrize(
    ("contributions", "grants", "income"),
    [(10000.0, 2000.0, -1000.0), (24000.35, 4800.1, -28800.45)],
    ids=["loss", "total-loss-cancelling-in-decimal"],
)
def test_a_run_with_an_opening_loss_completes(
    started: bool, contributions: float, grants: float, income: float
) -> None:
    scenario = _scenario(contributions=contributions, grants=grants, income=income)
    if started:
        scenario = _already_in_school(scenario)

    prepared = prepare_run(scenario, deterministic=True)
    result = evaluate(prepared, prepared.scenario.policies[0])

    assert len(result.years) > 0


def test_a_plan_already_in_school_holding_more_grant_than_the_maximum_is_refused() -> None:
    maximum = load_year(2026).resp.number("grant.maximum_lifetime")
    scenario = _already_in_school(_scenario(grants=maximum + 1.0))

    with pytest.raises(RespMaximumError, match=r"resp\.grants"):
        prepare_run(scenario, deterministic=True)
