"""Heuristic strategy tags for a vault, derived from its metrics.

These tags are *advisory* — they help the user filter the ranked list
("show me MM vaults only", "exclude copy-farms"), but they're not inputs
to the composite score.
"""
from __future__ import annotations

from .metrics import VaultMetrics


def tags_for(m: VaultMetrics) -> list[str]:
    """Return a list of advisory tags for one vault."""
    tags: list[str] = []

    # Market-maker / delta-neutral signature: very smooth equity, low vol, high autocorr
    if (
        m.linearity_r_squared > 0.9
        and m.vol_annualized < 0.30
        and m.lag1_autocorr > 0.3
    ):
        tags.append("mm-like")

    # Trend-following signature: negative skew, bursty PnL, win rate < 50%
    if m.skewness < -0.5 and m.win_rate < 0.5 and m.vol_annualized > 0.5:
        tags.append("trend")

    # Operator-aligned: leader has meaningful skin in the game
    if m.leader_fraction > 0.20:
        tags.append("leader-aligned")

    # Copy-trading farm signature: huge TVL, tiny leader stake
    if m.leader_fraction < 0.01 and m.tvl > 1_000_000:
        tags.append("copy-farm")

    # Suspect / potentially gameable: very high autocorr (smoothed marks?) or extreme skew
    if m.lag1_autocorr > 0.5:
        tags.append("smoothed-suspect")
    if m.skewness < -2.0:
        tags.append("fat-left-tail")

    # Untested downside: very high Sortino driven by near-zero downside vol —
    # often means the vault simply hasn't experienced a real drawdown yet rather
    # than that risk is being managed well.
    if m.sortino > 20 and m.max_drawdown > -0.02 and m.age_days < 365:
        tags.append("untested-downside")

    # Stale: no recent activity (full-history Sharpe but recent Sharpe collapsed)
    if m.recent_full_sharpe_ratio == m.recent_full_sharpe_ratio and m.recent_full_sharpe_ratio < 0.2:
        tags.append("deteriorating")
    if m.recent_full_sharpe_ratio == m.recent_full_sharpe_ratio and m.recent_full_sharpe_ratio > 5:
        tags.append("regime-shift")

    # Young vault (less than 90 days) — be cautious of metric stability
    if m.age_days < 90:
        tags.append("young")

    return tags
