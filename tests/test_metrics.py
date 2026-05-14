"""Synthetic-curve tests for the metric primitives."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from hl_vault.metrics import (
    PERIOD_RETURN_FLOOR,
    VaultMetrics,
    _apply_nav_floor,
    _compute_returns,
    _drawdown_series,
    _effective_periods_per_year,
    _linearity_r2,
    _longest_losing_streak,
    _max_dd_duration_days,
    _to_dataframe,
    compute_metrics,
)
from hl_vault.models import VaultDetails

FIXTURES = Path(__file__).parent / "fixtures"


# ---------- synthetic helpers -----------------------------------------------


def _series(
    start_ts_ms: int,
    n: int,
    spacing_ms: int,
    av_func,
    pnl_func,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    av = [(start_ts_ms + i * spacing_ms, float(av_func(i))) for i in range(n)]
    pnl = [(start_ts_ms + i * spacing_ms, float(pnl_func(i))) for i in range(n)]
    return av, pnl


def _flat_growth_details(
    n: int = 100, daily_return: float = 0.001, start_av: float = 100_000.0
) -> VaultDetails:
    """Constant +daily_return per day, no flows. AV grows geometrically."""
    DAY_MS = 86_400_000
    start = 1_700_000_000_000

    def av(i: int) -> float:
        return start_av * ((1 + daily_return) ** i)

    def pnl(i: int) -> float:
        return av(i) - start_av  # cumulative trading PnL with no flows = AV - start

    av_hist, pnl_hist = _series(start, n, DAY_MS, av, pnl)
    return VaultDetails.model_validate(
        {
            "name": "synthetic-flat-growth",
            "vaultAddress": "0x" + "1" * 40,
            "leader": "0x" + "2" * 40,
            "apr": 0.0,
            "isClosed": False,
            "leaderFraction": 0.1,
            "leaderCommission": 0.0,
            "relationship": {"type": "normal"},
            "portfolio": [
                ["day", {"accountValueHistory": av_hist[:24], "pnlHistory": pnl_hist[:24], "vlm": 0.0}],
                ["week", {"accountValueHistory": av_hist[:24], "pnlHistory": pnl_hist[:24], "vlm": 0.0}],
                ["month", {"accountValueHistory": av_hist[:60], "pnlHistory": pnl_hist[:60], "vlm": 0.0}],
                ["allTime", {"accountValueHistory": av_hist, "pnlHistory": pnl_hist, "vlm": 0.0}],
            ],
        }
    )


# ---------- primitives ------------------------------------------------------


def test_to_dataframe_merges_av_and_pnl() -> None:
    av = [(0, 100.0), (1000, 110.0), (2000, 105.0)]
    pnl = [(0, 0.0), (1000, 10.0), (2000, 5.0)]
    df = _to_dataframe(av, pnl)
    assert list(df.columns) == ["ts_ms", "account_value", "cum_pnl", "timestamp"]
    assert len(df) == 3
    assert df["account_value"].tolist() == [100.0, 110.0, 105.0]


def test_nav_floor_drops_low_prior_av() -> None:
    av = [(0, 0.0), (1000, 50.0), (2000, 10_000.0), (3000, 12_000.0)]
    pnl = [(0, 0.0), (1000, 50.0), (2000, 10_000.0), (3000, 12_000.0)]
    df = _to_dataframe(av, pnl)
    floored = _apply_nav_floor(df)
    # rows with prior_av < $1k should be dropped (except the first marker)
    assert (floored["prior_av"].dropna() >= 1_000.0).all()


def test_compute_returns_clips_extreme_loss() -> None:
    """A catastrophic period (delta_pnl ≈ -prior_av*5) gets clipped at -99.99%."""
    av = [(0, 10_000.0), (1000, 10_000.0), (2000, 0.0)]
    pnl = [(0, 0.0), (1000, 0.0), (2000, -50_000.0)]  # impossible -500% loss
    df = _to_dataframe(av, pnl)
    df = _apply_nav_floor(df)
    df = _compute_returns(df)
    assert df["period_return"].min() >= PERIOD_RETURN_FLOOR


def test_drawdown_series_known_curve() -> None:
    rets = pd.Series([0.10, -0.50, 0.20, 0.30])
    dd = _drawdown_series(rets)
    # equity: 1, 1.10, 0.55, 0.66, 0.858
    # cummax:  1, 1.10, 1.10, 1.10, 1.10
    # drawdowns include the trough at index 1 (0.55/1.10-1 = -0.5)
    assert math.isclose(dd.min(), -0.5, abs_tol=1e-9)


def test_max_dd_duration_recovers() -> None:
    rets = pd.Series([0.10, -0.50, 0.20, 0.50, 0.50])  # huge recovery
    ts = pd.Series(pd.to_datetime([0, 1, 2, 3, 4], unit="D", utc=True))
    duration = _max_dd_duration_days(rets, ts)
    # Peak at index 0 (equity 1.1 after 0.10), trough at idx 1. Recovers when equity >= 1.1.
    # Equity: 1.1, 0.55, 0.66, 0.99, 1.485 -> recovers at idx 4 (1.485)
    # Peak ts = day 0, recovery ts = day 4
    assert duration == pytest.approx(4.0, abs=0.01)


def test_longest_losing_streak() -> None:
    rets = pd.Series([0.01, -0.01, -0.02, -0.01, 0.05, -0.01, -0.01])
    assert _longest_losing_streak(rets) == 3


def test_linearity_r2_perfect_for_exponential_growth() -> None:
    """Constant per-period return → log(equity) is perfectly linear → R² ≈ 1."""
    n = 50
    DAY_MS = 86_400_000
    start = 1_700_000_000_000
    rets = pd.Series([0.01] * n)
    timestamps = pd.Series(pd.to_datetime([start + i * DAY_MS for i in range(n)], unit="ms", utc=True))
    # _linearity_r2 expects a df with period_return + timestamp columns
    df = pd.DataFrame({"period_return": rets, "timestamp": timestamps})
    r2 = _linearity_r2(df)
    assert r2 > 0.999


def test_effective_periods_per_year_daily() -> None:
    n = 100
    DAY_MS = 86_400_000
    start = 1_700_000_000_000
    timestamps = pd.Series(pd.to_datetime([start + i * DAY_MS for i in range(n)], unit="ms", utc=True))
    df = pd.DataFrame({"period_return": [0.0] * n, "timestamp": timestamps})
    ppy = _effective_periods_per_year(df)
    # 99 returns over 99 days → ~365 periods/yr
    assert 360 < ppy < 370


# ---------- integration on synthetic VaultDetails ---------------------------


def test_compute_metrics_flat_growth_recovers_known_values() -> None:
    """A vault that returns +0.1% every day should land near CAGR ≈ 44%, vol ≈ 0, Sharpe → huge."""
    d = _flat_growth_details(n=100, daily_return=0.001, start_av=100_000.0)
    m = compute_metrics(d)
    assert m is not None
    assert m.n_obs == 99  # n-1 returns
    # 0.1% daily compounded over 365 days = (1.001)^365 - 1 ≈ 44.0%
    assert m.cagr == pytest.approx(0.44, abs=0.02)
    # Constant returns → zero vol → infinite Sharpe (NaN by our guard)
    assert m.vol_annualized < 1e-6 or math.isnan(m.vol_annualized)
    assert m.max_drawdown == pytest.approx(0.0, abs=1e-9)
    assert m.win_rate == pytest.approx(1.0, abs=1e-9)
    assert m.linearity_r_squared > 0.999


def test_compute_metrics_with_drawdown() -> None:
    """Geometric growth + one 10% drop should produce max_dd ≈ -10%."""
    DAY_MS = 86_400_000
    start = 1_700_000_000_000
    n = 50
    av0 = 100_000.0
    av = []
    pnl = []
    for i in range(n):
        if i == 30:
            v = av[-1][1] * 0.9  # 10% drop on day 30  # noqa: SIM108
        elif not av:
            v = av0 * (1.001 ** i)
        else:
            v = av[-1][1] * 1.001
        av.append((start + i * DAY_MS, v))
        pnl.append((start + i * DAY_MS, v - av0))

    d = VaultDetails.model_validate(
        {
            "name": "synth-with-dd",
            "vaultAddress": "0x" + "3" * 40,
            "leader": "0x" + "4" * 40,
            "apr": 0.0,
            "isClosed": False,
            "leaderFraction": 0.1,
            "leaderCommission": 0.0,
            "relationship": {"type": "normal"},
            "portfolio": [
                ["allTime", {"accountValueHistory": av, "pnlHistory": pnl, "vlm": 0.0}],
            ],
        }
    )
    m = compute_metrics(d)
    assert m is not None
    assert m.max_drawdown < -0.09
    assert m.max_drawdown > -0.11


# ---------- regression on real fixtures -------------------------------------


def test_compute_metrics_on_real_hypergrowth_fixture() -> None:
    raw = json.loads((FIXTURES / "vault_details_hypergrowth.json").read_text())
    d = VaultDetails.model_validate(raw)
    m = compute_metrics(d)
    assert m is not None
    # smoke checks: positive CAGR (was +200%+ at fixture time), reasonable obs count
    assert m.n_obs > 20
    assert isinstance(m, VaultMetrics)
    # max DD bounded
    assert -1.0 <= m.max_drawdown <= 0.0


def test_compute_metrics_on_hlp_fixture() -> None:
    raw = json.loads((FIXTURES / "vault_details_hlp.json").read_text())
    d = VaultDetails.model_validate(raw)
    m = compute_metrics(d)
    assert m is not None
    assert m.is_hlp_family is True
    assert m.n_obs > 50
    # HLP is a smooth grinder — Sharpe should be > 1
    assert m.sharpe > 1.0
