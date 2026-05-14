"""Gate filtering, winsorize → percentile-rank → weighted scoring."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FilterGates, RiskProfile, ScoringWeights
from .metrics import VaultMetrics


@dataclass
class RankedVault:
    metrics: VaultMetrics
    component_ranks: dict[str, float]   # percentile ranks per component, 0..1
    composite_score: float              # weighted sum, 0..1


# ---------- gate filtering --------------------------------------------------


def _passes_gates(m: VaultMetrics, g: FilterGates) -> tuple[bool, str | None]:
    """Return (passes, rejection_reason)."""
    if g.exclude_closed and m.tvl <= 0:  # closed vaults effectively zeroed
        return False, "closed_or_zero_tvl"
    if g.exclude_hlp_family and m.is_hlp_family:
        return False, "hlp_family"
    if m.age_days < g.min_age_days:
        return False, f"age<{g.min_age_days}d"
    if m.tvl < g.min_tvl_usd:
        return False, f"tvl<${g.min_tvl_usd:,.0f}"
    if m.n_obs < g.min_obs:
        return False, f"obs<{g.min_obs}"
    if g.require_positive_cagr and not (m.cagr > 0):
        return False, "negative_cagr"
    if g.min_sortino is not None and not (m.sortino >= g.min_sortino):
        return False, f"sortino<{g.min_sortino}"
    if g.min_calmar is not None and not (m.calmar >= g.min_calmar):
        return False, f"calmar<{g.min_calmar}"
    if g.min_sharpe is not None and not (m.sharpe >= g.min_sharpe):
        return False, f"sharpe<{g.min_sharpe}"
    if g.max_drawdown_floor is not None and not (m.max_drawdown >= g.max_drawdown_floor):
        return False, f"max_dd<{g.max_drawdown_floor}"
    if g.max_abs_autocorr is not None and not (abs(m.lag1_autocorr) <= g.max_abs_autocorr):
        return False, f"|autocorr|>{g.max_abs_autocorr}"
    if g.min_skewness is not None and not (m.skewness >= g.min_skewness):
        return False, f"skew<{g.min_skewness}"
    return True, None


def apply_gates(
    metrics: list[VaultMetrics], gates: FilterGates
) -> tuple[list[VaultMetrics], dict[str, int]]:
    """Split metrics into kept + tally of rejection reasons."""
    kept: list[VaultMetrics] = []
    rejections: dict[str, int] = {}
    for m in metrics:
        ok, reason = _passes_gates(m, gates)
        if ok:
            kept.append(m)
        else:
            assert reason is not None
            rejections[reason] = rejections.get(reason, 0) + 1
    return kept, rejections


# ---------- scoring ---------------------------------------------------------


_COMPONENT_EXTRACTORS = {
    "sortino": lambda m: _finite(m.sortino),
    "calmar": lambda m: _finite(m.calmar),
    "ulcer_inverted": lambda m: -m.ulcer_index if math.isfinite(m.ulcer_index) else np.nan,
    "linearity_r_squared": lambda m: _finite(m.linearity_r_squared),
    "win_rate": lambda m: _finite(m.win_rate),
    "maturity_prior": lambda m: (
        math.log(max(m.age_days, 1.0)) * math.log(max(m.tvl, 1.0))
    ),
    "leader_alignment": lambda m: _finite(m.leader_fraction),
}


def _finite(x: float) -> float:
    return x if math.isfinite(x) else np.nan


def _winsorize(values: pd.Series, lo: float = 0.05, hi: float = 0.95) -> pd.Series:
    if values.dropna().empty:
        return values
    lo_v, hi_v = values.quantile(lo), values.quantile(hi)
    return values.clip(lower=lo_v, upper=hi_v)


def _percentile_rank(values: pd.Series) -> pd.Series:
    """Map values to [0, 1] via rank percentile; NaN stays NaN, becomes 0 in score."""
    return values.rank(method="average", pct=True, na_option="keep")


def score_vaults(
    metrics: list[VaultMetrics], weights: ScoringWeights
) -> list[RankedVault]:
    """Compute composite scores by winsorize → percentile-rank → weighted sum."""
    if not metrics:
        return []

    addresses = [m.vault_address for m in metrics]
    component_dfs: dict[str, pd.Series] = {}
    for name, extractor in _COMPONENT_EXTRACTORS.items():
        raw = pd.Series([extractor(m) for m in metrics], index=addresses, name=name)
        winsor = _winsorize(raw)
        ranks = _percentile_rank(winsor).fillna(0.0)
        component_dfs[name] = ranks

    weight_map = {
        "sortino": weights.sortino,
        "calmar": weights.calmar,
        "ulcer_inverted": weights.ulcer_inverted,
        "linearity_r_squared": weights.linearity_r_squared,
        "win_rate": weights.win_rate,
        "maturity_prior": weights.maturity_prior,
        "leader_alignment": weights.leader_alignment,
    }
    total_weight = sum(weight_map.values())
    if total_weight <= 0:
        raise ValueError("scoring weights sum to zero")

    ranked: list[RankedVault] = []
    for m in metrics:
        ranks = {name: float(component_dfs[name].loc[m.vault_address]) for name in weight_map}
        score = sum(weight_map[n] * ranks[n] for n in weight_map) / total_weight
        ranked.append(RankedVault(metrics=m, component_ranks=ranks, composite_score=score))

    ranked.sort(key=lambda r: r.composite_score, reverse=True)
    return ranked


def rank_with_profile(
    metrics: list[VaultMetrics], profile: RiskProfile
) -> tuple[list[RankedVault], dict[str, int]]:
    kept, rejections = apply_gates(metrics, profile.gates)
    ranked = score_vaults(kept, profile.weights)
    return ranked, rejections


# ---------- distribution summary -------------------------------------------


def distribution_summary(metrics: list[VaultMetrics]) -> pd.DataFrame:
    """p10/p50/p90/min/max for the headline metrics across a metric list."""
    if not metrics:
        return pd.DataFrame()
    df = pd.DataFrame([m.as_dict() for m in metrics])
    cols = [
        "tvl",
        "age_days",
        "n_obs",
        "cagr",
        "vol_annualized",
        "max_drawdown",
        "sharpe",
        "sortino",
        "calmar",
        "ulcer_index",
        "linearity_r_squared",
        "win_rate",
        "lag1_autocorr",
        "skewness",
        "leader_fraction",
        "recent_full_sharpe_ratio",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].describe(percentiles=[0.1, 0.5, 0.9]).T[["count", "min", "10%", "50%", "90%", "max"]]
