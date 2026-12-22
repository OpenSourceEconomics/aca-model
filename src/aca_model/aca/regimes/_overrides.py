"""ACA function overrides applied on top of baseline regimes.

Replaces baseline functions with ACA-aware versions based on the active
PolicyVariant. Baseline regimes have no ACA placeholders: the override adds
new DAG nodes and swaps the consuming functions that need them.
"""

from lcm.regime import FunctionEntry
from lcm.typing import FunctionName

from aca_model.aca import health_insurance as aca_hi
from aca_model.aca.health_insurance import PolicyVariant
from aca_model.baseline import health_insurance as baseline_hi
from aca_model.baseline.regimes._common import RegimeSpec
from aca_model.environment import taxes


def apply_aca_overrides(
    functions: frozendict[FunctionName, FunctionEntry],
    spec: RegimeSpec,
    policy: PolicyVariant,
) -> frozendict[FunctionName, FunctionEntry]:
    """Return a baseline regime's functions with the ACA versions swapped in.

    Every variant charges the ACA surtaxes in every regime: the 3.8% surtax
    on unearned income above 200,000, plus, under the full ACA only, the
    0.9% surtax on earnings above 200,000 (struct-ret's composition).

    Three orthogonal feature flags derived from the policy variant:

    - **Medicaid expansion**: two-track eligibility (categorical SSI plus the
      under-65 MAGI expansion) installed on all regimes. The expansion arm is
      internally scoped to the under-65 population, disabled or not, so only
      post-65 households keep the categorical track with its asset test.
    - **Subsidies**: the reformed non-group market (nongroup+nomc only): the
      community-rated plan premium, premium credits, cost-sharing
      reductions, and their consuming functions. Credits and cost-sharing
      mask to their neutral value when Medicaid-eligible (minimum-essential
      coverage).
    - **Mandate**: individual mandate penalty (nongroup+nomc only, requires
      subsidies), waived when Medicaid-eligible.
    """
    has_medicaid_expansion = policy not in (
        PolicyVariant.ACA_NO_MEDICAID_EXPANSION,
        PolicyVariant.ACA_NO_MEDICAID_EXPANSION_NO_MANDATE,
    )
    has_subsidies = policy != PolicyVariant.ACA_ONLY_MEDICAID_EXPANSION
    has_mandate = policy in (
        PolicyVariant.ACA,
        PolicyVariant.ACA_NO_MEDICAID_EXPANSION,
    )

    overridden = dict(functions)
    overridden["after_tax_income_before_aca_surtaxes"] = taxes.after_tax_income
    overridden["after_tax_income"] = (
        taxes.after_tax_income_with_aca_surtaxes
        if policy == PolicyVariant.ACA
        else taxes.after_tax_income_with_aca_investment_surtax
    )

    if has_medicaid_expansion:
        overridden["aca_magi"] = baseline_hi.aca_magi
        overridden["is_medicaid_eligible"] = aca_hi.is_medicaid_eligible

    if has_subsidies and spec.his == "nongroup" and spec.mc == "nomc":
        if has_mandate:
            overridden["mandate_penalty"] = aca_hi.mandate_penalty
        # No mandate: mandate_penalty is a fixed param (0.0) in the params
        # dict, not a DAG function — no entry needed here.
        overridden["plan_premium"] = aca_hi.community_rated_premium
        # The community-rated premium replaces the risk-rated one, so the
        # risk-rated inputs have no consumer left.
        overridden.pop("private_premium_intercept", None)
        overridden.pop("predicted_hcc_insurer", None)
        overridden["hic_premium_subsidy"] = aca_hi.premium_subsidy
        # Split at the bracket, which takes finitely many values, so the
        # out-of-pocket bill can be averaged per bracket.
        overridden["cost_sharing_bracket"] = aca_hi.cost_sharing_bracket
        overridden["cost_sharing_scale"] = aca_hi.cost_sharing_scale_of_bracket
        overridden["premium_default"] = aca_hi.premium_default
        overridden["cash_on_hand"] = aca_hi.cash_on_hand
        overridden["primary_oop"] = aca_hi.primary_oop

    return frozendict(overridden)
