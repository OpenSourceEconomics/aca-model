"""The functions of an ACA regime.

An ACA regime is a baseline regime with some of its functions replaced and some
added. Every baseline function an ACA regime keeps is named here, so a function
added to the baseline does not reach the ACA regimes until it is listed.
"""

from lcm.regime import FunctionEntry
from lcm.typing import FunctionName

from aca_model.aca import health_insurance as aca_hi
from aca_model.aca.health_insurance import PolicyVariant
from aca_model.baseline import health_insurance as baseline_hi
from aca_model.baseline.regimes._common import RegimeSpec
from aca_model.environment import taxes

# Baseline functions that every ACA regime carrying them keeps, whatever the policy.
_ALWAYS_KEPT = frozenset(
    {
        # Preferences and work
        "utility",
        "leisure",
        "fixed_cost_of_work",
        "wage",
        "working_hours_value",
        "labor_income",
        # Health and medical spending
        "good_health",
        "is_disabled",
        "oop_costs",
        "negative_oop_costs",
        "hic_premium",
        # Social Security
        "ss_benefit",
        "ssdi_pia",
        "benefit_withheld_fraction",
        "carried_pia",
        "pia_adjusted_next_period",
        "pia_unadjusted_next_period",
        # Pensions
        "full_benefit",
        "full_benefit_next_period",
        "imputed_pension_wealth_next_period",
        "pension_accrual",
        "pension_assets_adjustment",
        "pension_benefit",
        "pension_wealth_next_before_adjustment",
        "target_his",
        # Assets
        "assets_before_bill",
        "assets_before_bill_when_dead",
        "resources",
        "savings",
    }
)

# Kept unless the policy expands Medicaid.
_KEPT_WITHOUT_MEDICAID_EXPANSION = frozenset({"is_medicaid_eligible"})

# Kept unless the policy reforms the non-group market the regime buys on.
_KEPT_WITHOUT_MARKET_REFORM = frozenset(
    {
        "cash_on_hand",
        "plan_premium",
        "predicted_hcc_insurer",
        "premium_default",
        "primary_oop",
        "private_premium_intercept",
    }
)


def build_aca_functions(
    *,
    baseline: frozendict[FunctionName, FunctionEntry],
    spec: RegimeSpec,
    policy: PolicyVariant,
) -> frozendict[FunctionName, FunctionEntry]:
    """Build a regime's functions under an ACA policy.

    Every variant charges the ACA surtaxes in every regime: the 3.8% surtax
    on unearned income above 200,000, plus, under the full ACA only, the
    0.9% surtax on earnings above 200,000 (struct-ret's composition).

    Three orthogonal feature flags derived from the policy variant:

    - **Medicaid expansion**: two-track eligibility (categorical SSI plus the
      under-65 MAGI expansion) installed on all regimes. The expansion arm is
      internally scoped to the under-65 population, disabled or not, so only
      post-65 households keep the categorical track with its asset test.
    - **Market reform**: the reformed non-group market (nongroup+nomc only): the
      community-rated plan premium, premium credits, cost-sharing
      reductions, and their consuming functions. Credits and cost-sharing
      mask to their neutral value when Medicaid-eligible (minimum-essential
      coverage). The risk-rated premium's inputs have no reader left.
    - **Mandate**: individual mandate penalty (nongroup+nomc only, requires
      the market reform), waived when Medicaid-eligible. Without a mandate,
      `mandate_penalty` is a fixed param (0.0), not a function.

    Args:
        baseline: The regime's functions in the baseline model.
        spec: The regime's structure.
        policy: The ACA policy.

    Returns:
        The baseline functions the regime keeps and its ACA functions.

    """
    has_medicaid_expansion = policy not in (
        PolicyVariant.ACA_NO_MEDICAID_EXPANSION,
        PolicyVariant.ACA_NO_MEDICAID_EXPANSION_NO_MANDATE,
    )
    has_market_reform = (
        policy != PolicyVariant.ACA_ONLY_MEDICAID_EXPANSION
        and spec.his == "nongroup"
        and spec.mc == "nomc"
    )
    has_mandate = has_market_reform and policy in (
        PolicyVariant.ACA,
        PolicyVariant.ACA_NO_MEDICAID_EXPANSION,
    )

    kept = _ALWAYS_KEPT
    functions: dict[FunctionName, FunctionEntry] = {
        "after_tax_income_before_aca_surtaxes": taxes.after_tax_income,
        "after_tax_income": (
            taxes.after_tax_income_with_aca_surtaxes
            if policy == PolicyVariant.ACA
            else taxes.after_tax_income_with_aca_investment_surtax
        ),
    }

    if has_medicaid_expansion:
        functions["aca_magi"] = baseline_hi.aca_magi
        functions["is_medicaid_eligible"] = aca_hi.is_medicaid_eligible
    else:
        kept |= _KEPT_WITHOUT_MEDICAID_EXPANSION

    if has_market_reform:
        functions["plan_premium"] = aca_hi.community_rated_premium
        functions["hic_premium_subsidy"] = aca_hi.premium_subsidy
        # Split at the bracket, which takes finitely many values, so the
        # out-of-pocket bill can be averaged per bracket.
        functions["cost_sharing_bracket"] = aca_hi.cost_sharing_bracket
        functions["cost_sharing_scale"] = aca_hi.cost_sharing_scale_of_bracket
        functions["premium_default"] = aca_hi.premium_default
        functions["cash_on_hand"] = aca_hi.cash_on_hand
        functions["primary_oop"] = aca_hi.primary_oop
    else:
        kept |= _KEPT_WITHOUT_MARKET_REFORM

    if has_mandate:
        functions["mandate_penalty"] = aca_hi.mandate_penalty

    return frozendict(
        {name: func for name, func in baseline.items() if name in kept} | functions
    )
