"""Gate filter + percentile scoring behavior."""
from __future__ import annotations

import math

from hl_vault.config import BALANCED, CONSERVATIVE, ScoringWeights
from hl_vault.filters import apply_gates, distribution_summary, score_vaults
from hl_vault.metrics import VaultMetrics


def _m(
    *,
    address: str,
    name: str = "fake",
    tvl: float = 100_000.0,
    age_days: float = 200.0,
    sortino: float = 2.0,
    calmar: float = 2.0,
    cagr: float = 0.3,
    max_dd: float = -0.1,
    autocorr: float = 0.0,
    skew: float = 0.0,
    n_obs: int = 30,
    leader_fraction: float = 0.1,
    is_hlp: bool = False,
    ulcer: float = 0.05,
    r2: float = 0.8,
    win_rate: float = 0.6,
) -> VaultMetrics:
    return VaultMetrics(
        vault_address=address,
        name=name,
        leader="0xdead",
        is_hlp_family=is_hlp,
        tvl=tvl,
        age_days=age_days,
        leader_fraction=leader_fraction,
        leader_commission=0.1,
        follower_count=10,
        n_obs=n_obs,
        obs_days=age_days,
        effective_periods_per_year=52.0,
        cum_pnl_usd=tvl * cagr * (age_days / 365),
        cagr=cagr,
        mean_log_return=math.log(1 + cagr) / max(1, n_obs),
        api_apr=cagr,
        vol_annualized=0.3,
        downside_vol_annualized=0.15,
        max_drawdown=max_dd,
        max_drawdown_duration_days=30,
        ulcer_index=ulcer,
        sharpe=2.0,
        sortino=sortino,
        calmar=calmar,
        skewness=skew,
        lag1_autocorr=autocorr,
        win_rate=win_rate,
        longest_losing_streak=3,
        linearity_r_squared=r2,
        recent_full_sharpe_ratio=1.0,
        flow_contamination_warning=False,
    )


def test_balanced_gates_let_decent_vault_through() -> None:
    decent = _m(address="0x1", sortino=2.0, max_dd=-0.1, autocorr=0.1, skew=0.0)
    kept, rej = apply_gates([decent], BALANCED.gates)
    assert len(kept) == 1
    assert rej == {}


def test_balanced_gates_reject_negative_cagr() -> None:
    bad = _m(address="0x2", cagr=-0.1)
    kept, rej = apply_gates([bad], BALANCED.gates)
    assert kept == []
    assert rej == {"negative_cagr": 1}


def test_balanced_gates_reject_high_autocorr() -> None:
    smoothed = _m(address="0x3", autocorr=0.9)
    kept, rej = apply_gates([smoothed], BALANCED.gates)
    assert kept == []
    assert "|autocorr|>0.5" in rej


def test_balanced_gates_reject_extreme_negative_skew() -> None:
    tail = _m(address="0x4", skew=-3.0)
    kept, rej = apply_gates([tail], BALANCED.gates)
    assert kept == []
    assert "skew<-2.0" in rej


def test_balanced_gates_exclude_hlp() -> None:
    hlp = _m(address="0x5", is_hlp=True)
    kept, rej = apply_gates([hlp], BALANCED.gates)
    assert kept == []
    assert rej == {"hlp_family": 1}


def test_conservative_gates_strict_age_and_tvl() -> None:
    small = _m(address="0x6", tvl=100_000.0, age_days=90.0, sortino=3.0)
    kept, _ = apply_gates([small], CONSERVATIVE.gates)
    assert kept == []  # fails age >= 180


def test_score_vaults_ranks_in_descending_order() -> None:
    weak = _m(address="0xA", sortino=0.5, calmar=0.5, ulcer=0.4, r2=0.3, win_rate=0.4, age_days=90, tvl=20_000, leader_fraction=0.05)
    strong = _m(address="0xB", sortino=5.0, calmar=10.0, ulcer=0.05, r2=0.95, win_rate=0.7, age_days=400, tvl=2_000_000, leader_fraction=0.3)
    mid = _m(address="0xC", sortino=2.0, calmar=2.0, ulcer=0.15, r2=0.6, win_rate=0.55, age_days=200, tvl=200_000, leader_fraction=0.15)
    ranked = score_vaults([weak, strong, mid], ScoringWeights())
    addresses_in_order = [r.metrics.vault_address for r in ranked]
    assert addresses_in_order == ["0xB", "0xC", "0xA"]
    assert ranked[0].composite_score > ranked[-1].composite_score


def test_score_components_are_percentile_ranks_in_zero_one() -> None:
    ms = [_m(address=f"0x{i}", sortino=float(i)) for i in range(1, 11)]
    ranked = score_vaults(ms, ScoringWeights())
    for r in ranked:
        for val in r.component_ranks.values():
            assert 0.0 <= val <= 1.0
        assert 0.0 <= r.composite_score <= 1.0


def test_distribution_summary_basic() -> None:
    ms = [_m(address=f"0x{i}", sortino=float(i), tvl=1000.0 * i) for i in range(1, 6)]
    df = distribution_summary(ms)
    assert "sortino" in df.index
    assert "tvl" in df.index
    assert df.loc["sortino", "count"] == 5
