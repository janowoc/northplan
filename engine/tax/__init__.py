# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Array-valued pure functions for Canadian income tax.

Every function here takes and returns NumPy arrays of shape ``(n_paths,)`` and
is pure: same inputs, same outputs, no state. Bracket logic uses ``np.clip``
and ``np.where`` rather than Python branching, so a scalar input works by
broadcasting and a golden-number test exercises the same code path as a
100,000-path Monte Carlo run.

The assessment is annual: ``close_year`` in ``engine/core/step.py`` calls
``combined.household_assessment`` once per simulated year, on income
accumulated over that year's twelve monthly steps. What
``household_assessment`` returns is an assessment, not a cash flow: the cash
leaves in the following year's filing month, less withholding. The year of the
second death is assessed instead by ``combined.person_assessment``, on the
terminal return, in the month of that death. The estate settles that return's
tax, net of the year's withholding, along with any balance or refund still
outstanding, and is floored at zero (L42). An income figure reaches
``federal`` or ``provincial`` as one of three things: the taxation year's
income, in an assessment; an annualised single-source approximation rather
than the calendar year's income, from
``withholding.payroll_withholding_monthly``, which scales one month's amount
to a year (L16); or, for ``federal`` alone, a year-to-date figure, built from
the ledger in any month by ``federal.net_income`` for the bracket fill in
``engine.policy.withdrawal`` and by ``federal.eligible_pension_income`` in
phase 6 of ``engine.core.step.advance_month``.

``withholding`` works month by month rather than once a year.
``registered_withholding`` takes one withdrawal and the month index of that
withdrawal; its band is measured against that single withdrawal and never
against a year's, so a year's total handed to it takes the top band on the
whole amount where several small withdrawals each take the lowest.
``payroll_withholding_monthly`` takes one month's amount and is called every
month. What they return is a prepayment, reconciled against the year's
assessment.

Everything in the package reaches a dollar the same way: brackets, credits,
and bands arrive already indexed and deflated to real dollars, through
``engine.core.indexation.RealParamSet``; there is never a numeric tax
constant here.
"""
