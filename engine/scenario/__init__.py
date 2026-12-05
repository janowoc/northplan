# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The scenario: everything a run is told, and nothing it works out.

A scenario is the household's side of the calculation — who they are, what they
hold, what they expect the market to do, and which policies to try. The other
side is ``params/``, which holds the rules, and the two never mix: no tax
figure appears in a scenario file and no household figure appears in a
parameter file.

``schema`` says what a well-formed scenario is; ``load`` turns a file into one.
``province`` refuses a province of residence with no parameter file in the
scenario's parameter year. ``start_ages`` refuses a CPP or OAS start age, or a
RRIF conversion age, the scenario's parameter year does not allow.
``lifespan`` refuses a scenario the parameter year's life table cannot
represent, either for one person past the terminal age or for a household no one
in which can be alive at the run's first December close. ``locked_in`` refuses
a LIF stated for someone below the unlocking age, and a locked-in account whose
jurisdiction has no parameter file. It also refuses a couple in which one
person's LIRA holds a balance and names a jurisdiction other than the one the
other person states for a LIRA or a LIF. ``ceiling_bracket`` refuses a
withdrawal ``taxable_ceiling_bracket`` with no federal bracket edge at that
index in the parameter year. ``resp_maximums`` refuses a beneficiary whose
opening RESP contributions or grants are above a lifetime maximum of the
parameter year. Building engine state from a scenario lives in
``engine/core/build.py``, not here — this package hands out no NumPy arrays.

Names ending in ``Spec`` are the deliberate exceptions to plain naming: they
describe an input that the engine also has a *runtime* class for, and the two
have to be importable side by side in the builder without an alias.
"""

from engine.scenario.ceiling_bracket import (
    CeilingBracketNotAllowedError,
    check_ceiling_bracket,
)
from engine.scenario.lifespan import (
    LifespanNotRepresentableError,
    check_lifespan,
)
from engine.scenario.load import (
    DuplicateKeyError,
    InvalidScenarioError,
    MalformedScenarioFileError,
    ScenarioError,
    ScenarioFileMissingError,
    ScenarioFileUnreadableError,
    load_scenario,
)
from engine.scenario.locked_in import (
    LockedInAgeError,
    LockedInJurisdictionError,
    check_locked_in,
)
from engine.scenario.province import (
    ProvinceNotFiledError,
    check_province,
)
from engine.scenario.resp_maximums import (
    RespMaximumError,
    check_resp_maximums,
)
from engine.scenario.schema import (
    CONTRIBUTION_KINDS,
    DEFAULT_ALLOCATION,
    INVESTABLE_KINDS,
    WITHDRAWAL_KINDS,
    Accounts,
    AssetClass,
    Assumptions,
    Beneficiary,
    CashAccount,
    ContributionRule,
    CppEntitlement,
    DbPension,
    Education,
    ElectionsSpec,
    Employment,
    Household,
    LifAccount,
    LiraAccount,
    OasEntitlement,
    Person,
    PolicySpec,
    Resp,
    RrifAccount,
    RrifConversion,
    RrspAccount,
    Scenario,
    Spending,
    SpendingBand,
    TaxableAccount,
    TfsaAccount,
    WithdrawalRule,
    resolve_policy_path,
)
from engine.scenario.start_ages import (
    StartAgeNotAllowedError,
    check_start_ages,
)

__all__ = [
    "CONTRIBUTION_KINDS",
    "DEFAULT_ALLOCATION",
    "INVESTABLE_KINDS",
    "WITHDRAWAL_KINDS",
    "Accounts",
    "AssetClass",
    "Assumptions",
    "Beneficiary",
    "CashAccount",
    "CeilingBracketNotAllowedError",
    "ContributionRule",
    "CppEntitlement",
    "DbPension",
    "DuplicateKeyError",
    "Education",
    "ElectionsSpec",
    "Employment",
    "Household",
    "InvalidScenarioError",
    "LifAccount",
    "LifespanNotRepresentableError",
    "LiraAccount",
    "LockedInAgeError",
    "LockedInJurisdictionError",
    "MalformedScenarioFileError",
    "OasEntitlement",
    "Person",
    "PolicySpec",
    "ProvinceNotFiledError",
    "Resp",
    "RespMaximumError",
    "RrifAccount",
    "RrifConversion",
    "RrspAccount",
    "Scenario",
    "ScenarioError",
    "ScenarioFileMissingError",
    "ScenarioFileUnreadableError",
    "Spending",
    "SpendingBand",
    "StartAgeNotAllowedError",
    "TaxableAccount",
    "TfsaAccount",
    "WithdrawalRule",
    "check_ceiling_bracket",
    "check_lifespan",
    "check_locked_in",
    "check_province",
    "check_resp_maximums",
    "check_start_ages",
    "load_scenario",
    "resolve_policy_path",
]
