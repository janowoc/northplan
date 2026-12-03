# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Refusing a province of residence that has no parameter file.

:func:`check_province` raises :class:`ProvinceNotFiledError`, a
:class:`~engine.scenario.load.ScenarioError`, when ``household.province`` names
a province with no file in the parameter year (``docs/limitations.md`` L1). Only
the presence of the file is checked, not its contents.

A parameter year that does not match ``scenario.start_year`` is a caller
mistake and raises ``ValueError``, as in
:func:`engine.scenario.start_ages.check_start_ages`. It is checked before the
province is looked at.

:func:`filed_codes` lists the two-letter jurisdiction codes with a file in a
parameter year; the refusals here and in :mod:`engine.scenario.locked_in` name
them.

:func:`engine.mc.prepare.check_scenario` calls :func:`check_province` once, on
the grid-expanded scenario, right after the parameter year is loaded and before
:func:`~engine.scenario.start_ages.check_start_ages`.
"""

from __future__ import annotations

import re

from engine.params.loader import ParamFileMissingError, ParamYear
from engine.scenario.load import ScenarioError
from engine.scenario.schema import JURISDICTION_CODE_PATTERN, Scenario

__all__ = ["ProvinceNotFiledError", "check_province", "filed_codes"]


class ProvinceNotFiledError(ScenarioError):
    """A province of residence with no parameter file in the parameter year.

    Raised by :func:`check_province`. The message names the code, the year, the
    directory the year's files were read from, and the two-letter codes that do
    have a file; the ``ParamFileMissingError`` is its ``__cause__``.
    """


def filed_codes(params: ParamYear) -> tuple[str, ...]:
    """The two-letter jurisdiction codes with a parameter file in ``params``.

    Used in the refusals of :func:`check_province` and of
    :func:`engine.scenario.locked_in.check_locked_in`.

    Args:
        params: A parameter year.

    Returns:
        The names in ``params.names()`` that match ``JURISDICTION_CODE_PATTERN``
        in full, in that order (sorted). Empty when none does.
    """
    return tuple(name for name in params.names() if re.fullmatch(JURISDICTION_CODE_PATTERN, name))


def check_province(scenario: Scenario, params: ParamYear) -> None:
    """Refuse a province of residence with no parameter file in ``params``.

    Args:
        scenario: The validated scenario.
        params: The parameter year matching ``scenario.start_year``.

    Raises:
        ValueError: If ``params.year != scenario.start_year``.
        ProvinceNotFiledError: If ``scenario.household.province`` has no
            parameter file in ``params``.
    """
    if params.year != scenario.start_year:
        raise ValueError(
            f"check_province: params is for tax year {params.year} but "
            f"scenario.start_year is {scenario.start_year}. Load "
            f"params/{scenario.start_year}/ for this scenario."
        )

    code = scenario.household.province
    try:
        params.province(code)
    except ParamFileMissingError as error:
        available = ", ".join(filed_codes(params))
        raise ProvinceNotFiledError(
            f"household.province: {code!r} has no parameter file for tax year "
            f"{params.year} in {params.root}. Available: {available or 'none'} "
            f"(docs/limitations.md L1)."
        ) from error
