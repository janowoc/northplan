# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Refusing an opening RESP balance above a lifetime maximum.

One refusal, raised as :class:`RespMaximumError`: a beneficiary whose opening
``resp.contributions`` is above ``contributions.maximum_lifetime``, or whose
opening ``resp.grants`` is above ``grant.maximum_lifetime``, both read from the
parameter year's ``resp`` set. A balance equal to the maximum is accepted. The
opening balances are also taken as the lifetime totals
(``docs/limitations.md`` L63).

The comparison is in nominal dollars, against the published value: the opening
balances are amounts on 1 January of the start year, when real and nominal
dollars coincide, and the maximums limit nominal sums. The engine's own
start-year cap, ``RealParamSet.annual_amount(key, 0)``, includes the annual
erosion factor and is below the published value whenever inflation is above
zero, so a check against it would refuse a plan holding the full grant.

A parameter year that does not match ``scenario.start_year`` is a caller
mistake and raises ``ValueError``, as in
:func:`engine.scenario.ceiling_bracket.check_ceiling_bracket`.

:func:`engine.mc.prepare.check_scenario` calls :func:`check_resp_maximums` once,
on the grid-expanded scenario, right after
:func:`~engine.scenario.ceiling_bracket.check_ceiling_bracket`.
"""

from __future__ import annotations

from engine.params.loader import ParamYear
from engine.scenario.load import ScenarioError
from engine.scenario.schema import Scenario

__all__ = ["RespMaximumError", "check_resp_maximums"]


class RespMaximumError(ScenarioError):
    """An opening RESP balance above a lifetime maximum of the parameter year.

    Raised by :func:`check_resp_maximums`. The message names the beneficiary,
    the bucket, the stated amount, the parameter key and its published value,
    and the parameter file's source.
    """


def check_resp_maximums(scenario: Scenario, params: ParamYear) -> None:
    """Refuse an opening RESP balance above a lifetime maximum in ``params``.

    Beneficiaries are checked in household order, contributions before grants,
    and this raises on the first refusal, never collecting more than one. The
    amounts are compared with the published maximums, not the deflated ones.

    Args:
        scenario: The validated scenario.
        params: The parameter year matching ``scenario.start_year``.

    Raises:
        ValueError: If ``params.year != scenario.start_year``.
        engine.params.loader.ParamError: A subclass, from reading a maximum from
            the ``resp`` set, such as ``MissingParameterError`` when one is
            absent. The maximums are read only when the scenario has a
            beneficiary.
        RespMaximumError: On the first beneficiary whose opening contributions
            or grants are above the maximum.
    """
    if params.year != scenario.start_year:
        raise ValueError(
            f"check_resp_maximums: params is for tax year {params.year} but "
            f"scenario.start_year is {scenario.start_year}. Load "
            f"params/{scenario.start_year}/ for this scenario."
        )

    for beneficiary in scenario.household.beneficiaries:
        for bucket, amount, key in (
            ("contributions", beneficiary.resp.contributions, "contributions.maximum_lifetime"),
            ("grants", beneficiary.resp.grants, "grant.maximum_lifetime"),
        ):
            maximum = params.resp.number(key)
            if amount > maximum:
                raise RespMaximumError(
                    f"household.beneficiaries: {beneficiary.id!r} states resp.{bucket} "
                    f"{amount}, above {key} ({maximum}) in {params.resp.source}. The "
                    f"opening balances are taken as the lifetime totals and compared "
                    f"with the published maximum in nominal dollars "
                    f"(docs/limitations.md L63)."
                )
