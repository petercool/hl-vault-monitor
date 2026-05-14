"""Filter gates, scoring weights, and risk-profile presets."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FilterGates:
    """Structural + quality gates applied before scoring."""

    # Structural
    min_age_days: float = 60.0
    min_tvl_usd: float = 10_000.0
    min_obs: int = 20
    exclude_closed: bool = True
    exclude_hlp_family: bool = True

    # Quality (None = no gate)
    min_sortino: float | None = None
    min_calmar: float | None = None
    min_sharpe: float | None = None
    max_drawdown_floor: float | None = None  # e.g. -0.30 means max DD must be > -30%
    require_positive_cagr: bool = True
    max_abs_autocorr: float | None = 0.5
    min_skewness: float | None = -2.0


@dataclass(frozen=True)
class ScoringWeights:
    """Default weights for the composite score (z-scored / percentile-ranked components).

    Each component is winsorized at [p5, p95] then percentile-ranked within the
    filtered set; the final score is a weighted sum on [0, 1].
    """

    sortino: float = 0.30
    calmar: float = 0.20
    ulcer_inverted: float = 0.15      # lower Ulcer is better → invert before ranking
    linearity_r_squared: float = 0.10
    win_rate: float = 0.05
    maturity_prior: float = 0.10       # log(age_days) * log(TVL)
    leader_alignment: float = 0.10     # leaderFraction


@dataclass(frozen=True)
class RiskProfile:
    """A named preset bundling filter gates + scoring weights."""

    name: str
    description: str
    gates: FilterGates
    weights: ScoringWeights = field(default_factory=ScoringWeights)


CONSERVATIVE = RiskProfile(
    name="conservative",
    description="Tight gates: long track record, low drawdown, strong Sortino. Favors steady compounders.",
    gates=FilterGates(
        min_age_days=180.0,
        min_tvl_usd=500_000.0,
        min_obs=30,
        min_sortino=2.0,
        max_drawdown_floor=-0.15,
        max_abs_autocorr=0.3,
        min_skewness=-1.5,
    ),
    weights=ScoringWeights(
        sortino=0.20,
        calmar=0.25,
        ulcer_inverted=0.25,
        linearity_r_squared=0.10,
        win_rate=0.05,
        maturity_prior=0.10,
        leader_alignment=0.05,
    ),
)

BALANCED = RiskProfile(
    name="balanced",
    description="Loose v1 defaults — start permissive, see the distribution, then tighten.",
    gates=FilterGates(
        min_age_days=60.0,
        min_tvl_usd=10_000.0,
        min_obs=20,
        max_abs_autocorr=0.5,
        min_skewness=-2.0,
    ),
    weights=ScoringWeights(),  # default mix
)

AGGRESSIVE = RiskProfile(
    name="aggressive",
    description="Almost no gates — surface high-vol/high-return young vaults too.",
    gates=FilterGates(
        min_age_days=30.0,
        min_tvl_usd=5_000.0,
        min_obs=10,
        require_positive_cagr=False,
        max_abs_autocorr=None,
        min_skewness=None,
    ),
    weights=ScoringWeights(
        sortino=0.35,
        calmar=0.15,
        ulcer_inverted=0.10,
        linearity_r_squared=0.05,
        win_rate=0.05,
        maturity_prior=0.05,
        leader_alignment=0.25,
    ),
)

# Calibrated after first-pass: most top-of-Balanced vaults turned out too small to be
# investable, and many had Sortino > 50 driven by a near-zero downside-vol that
# really meant "vault hasn't been tested yet". Strict raises the TVL/age/obs bars and
# adds quality gates without going full Conservative.
STRICT = RiskProfile(
    name="strict",
    description="Investable shortlist: meaningful TVL, real track record, robust quality gates.",
    gates=FilterGates(
        min_age_days=120.0,
        min_tvl_usd=250_000.0,
        min_obs=30,
        min_sortino=1.0,
        max_drawdown_floor=-0.25,
        max_abs_autocorr=0.3,
        min_skewness=-1.5,
    ),
    weights=ScoringWeights(
        sortino=0.25,
        calmar=0.20,
        ulcer_inverted=0.20,
        linearity_r_squared=0.10,
        win_rate=0.05,
        maturity_prior=0.15,
        leader_alignment=0.05,
    ),
)

PRESETS: dict[str, RiskProfile] = {
    "conservative": CONSERVATIVE,
    "strict": STRICT,
    "balanced": BALANCED,
    "aggressive": AGGRESSIVE,
}
