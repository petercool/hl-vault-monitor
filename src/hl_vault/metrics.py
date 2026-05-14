"""Per-vault performance metrics computed from the `allTime` portfolio window.

See docs/api-schema.md for the (variable) sampling cadence — annualization here
is observation-aware (`n_obs * 365.25 / observed_days`) rather than assuming
fixed daily samples.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .models import VaultDetails

log = logging.getLogger(__name__)

DAY_MS = 86_400_000
SECONDS_PER_YEAR = 365.25 * 86_400
NAV_FLOOR_ABS_USD = 1_000.0
NAV_FLOOR_FRAC_OF_MEDIAN = 0.01


@dataclass
class VaultMetrics:
    """Snapshot of all computed metrics for one vault."""

    vault_address: str
    name: str
    leader: str
    is_hlp_family: bool

    # Scale / maturity (from details + summary)
    tvl: float
    age_days: float
    leader_fraction: float
    leader_commission: float
    follower_count: int

    # Series-quality metadata
    n_obs: int
    obs_days: float
    effective_periods_per_year: float

    # Returns
    cum_pnl_usd: float
    cagr: float
    mean_log_return: float          # per-period, not annualized
    api_apr: float                  # vault-reported APR (sanity check vs CAGR)

    # Risk
    vol_annualized: float
    downside_vol_annualized: float
    max_drawdown: float             # negative fraction, e.g. -0.27
    max_drawdown_duration_days: float
    ulcer_index: float

    # Risk-adjusted
    sharpe: float
    sortino: float
    calmar: float

    # Distribution shape (gameability)
    skewness: float
    lag1_autocorr: float

    # Consistency
    win_rate: float                 # fraction of periods with positive return
    longest_losing_streak: int
    linearity_r_squared: float      # R² of log(equity) vs time

    # Regime stability — recent vs full Sharpe ratio
    recent_full_sharpe_ratio: float

    # Exposure (from clearinghouseState — NaN if not fetched / unavailable)
    net_exposure_pct: float = float("nan")        # |Σ sign(szi)·positionValue| / accountValue
    gross_exposure_pct: float = float("nan")      # Σ positionValue / accountValue
    position_count: int = 0

    # Diagnostic flags
    flow_contamination_warning: bool = False

    # Optional tags (populated by categorize.py)
    tags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------- exposure metrics (clearinghouseState) --------------------------


def compute_exposure_ratios(clearinghouse_raw: dict) -> tuple[float, float, int]:
    """Compute (net_exposure_pct, gross_exposure_pct, position_count) from a clearinghouseState response.

    - gross uses `marginSummary.totalNtlPos` directly (server-computed Σ|positionValue|).
    - net is Σ sign(szi) * positionValue across `assetPositions[]`, then `|.| / accountValue`.
    - Both expressed as fractions (0.50 = 50%); returns NaN if accountValue is unusable.
    """
    margin_summary = clearinghouse_raw.get("marginSummary") or {}
    try:
        account_value = float(margin_summary.get("accountValue", 0))
    except (TypeError, ValueError):
        return float("nan"), float("nan"), 0
    if account_value < 1.0:  # collapsed vault — exposure pct meaningless
        return float("nan"), float("nan"), 0

    asset_positions = clearinghouse_raw.get("assetPositions") or []
    net_signed = 0.0
    gross_summed = 0.0
    for entry in asset_positions:
        pos = entry.get("position") or {}
        try:
            szi = float(pos.get("szi", 0))
            position_value = float(pos.get("positionValue", 0))
        except (TypeError, ValueError):
            continue
        if position_value == 0:
            continue
        net_signed += (1.0 if szi > 0 else -1.0 if szi < 0 else 0.0) * position_value
        gross_summed += position_value

    # Prefer the server-reported totalNtlPos when present (avoids tiny float drift)
    try:
        gross_server = float(margin_summary.get("totalNtlPos", 0))
        if gross_server > 0:
            gross_summed = gross_server
    except (TypeError, ValueError):
        pass

    return abs(net_signed) / account_value, gross_summed / account_value, len(asset_positions)


# ---------- series construction ---------------------------------------------


def _to_dataframe(av_history: Iterable[tuple[int, float]], pnl_history: Iterable[tuple[int, float]]) -> pd.DataFrame:
    """Merge accountValueHistory and pnlHistory into a single timestamp-indexed frame."""
    av_df = pd.DataFrame(av_history, columns=["ts_ms", "account_value"])
    pnl_df = pd.DataFrame(pnl_history, columns=["ts_ms", "cum_pnl"])
    df = av_df.merge(pnl_df, on="ts_ms", how="inner")
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df = df.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    return df


def _apply_nav_floor(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where prior account value is too small to compute a meaningful return.

    Two-rule floor: absolute (>= $1k) and relative (>= 1% of median AV).
    """
    if df.empty:
        return df
    median_av = df["account_value"].median()
    floor = max(NAV_FLOOR_ABS_USD, NAV_FLOOR_FRAC_OF_MEDIAN * median_av)
    df["prior_av"] = df["account_value"].shift(1)
    keep = df["prior_av"].notna() & (df["prior_av"] >= floor)
    # Keep first row too so we have a starting marker
    keep.iloc[0] = True
    return df[keep].reset_index(drop=True)


PERIOD_RETURN_FLOOR = -0.9999  # cap single-period loss at -99.99% to avoid log(<=0)


def _compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Add period_return (flow-invariant trading return) and log_return columns.

    Caps single-period returns at PERIOD_RETURN_FLOOR so that fat-tail wipeouts
    don't push (1+r) ≤ 0 (which would break log1p and downstream products).
    """
    df["delta_pnl"] = df["cum_pnl"].diff()
    raw_period = df["delta_pnl"] / df["prior_av"]
    df["period_return"] = raw_period.clip(lower=PERIOD_RETURN_FLOOR)
    df["log_return"] = np.log1p(df["period_return"])
    return df


def _flow_contamination_check(df: pd.DataFrame, tolerance: float = 0.05) -> bool:
    """Return True when implied returns don't reconstruct the cum-PnL delta."""
    if df["period_return"].count() == 0:
        return False
    implied_pnl = (df["period_return"] * df["prior_av"]).sum()
    actual_pnl = df["cum_pnl"].iloc[-1] - df["cum_pnl"].iloc[0]
    if abs(actual_pnl) < 1.0:
        return False  # too small to evaluate meaningfully
    rel_err = abs(implied_pnl - actual_pnl) / abs(actual_pnl)
    return bool(rel_err > tolerance)


# ---------- individual metric helpers ---------------------------------------


def _drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown series from a per-period simple-return series (excludes first NaN)."""
    if returns.empty:
        return pd.Series(dtype=float)
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    running_max = equity.cummax()
    return (equity - running_max) / running_max


def _max_dd_duration_days(returns: pd.Series, timestamps: pd.Series) -> float:
    """Days from the peak preceding the deepest drawdown to its recovery (or last obs)."""
    if returns.empty:
        return 0.0
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max
    trough_idx = dd.idxmin()
    if pd.isna(trough_idx):
        return 0.0
    # Peak preceding the trough = last index where equity == running_max up to trough
    pre_trough = equity.loc[:trough_idx]
    peak_idx = (pre_trough == running_max.loc[:trough_idx]).iloc[::-1].idxmax()
    # Recovery: first index after trough where equity reaches the prior peak
    post = equity.loc[trough_idx:]
    recovered = post[post >= equity.loc[peak_idx]]
    end_idx = recovered.index[0] if len(recovered) else equity.index[-1]
    start_ts = timestamps.loc[peak_idx]
    end_ts = timestamps.loc[end_idx]
    return float((end_ts - start_ts).total_seconds() / 86_400)


def _longest_losing_streak(returns: pd.Series) -> int:
    """Longest run of consecutive negative-return periods."""
    longest = current = 0
    for r in returns.dropna():
        if r < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _linearity_r2(df: pd.DataFrame) -> float:
    """R² of log(equity_curve) regressed on elapsed days — smoothness measure."""
    rets = df["period_return"].dropna()
    if len(rets) < 3:
        return 0.0
    equity = (1.0 + rets).cumprod()
    log_eq = np.log(equity.clip(lower=1e-9))
    ts = df["timestamp"].loc[rets.index]
    days = (ts - ts.iloc[0]).dt.total_seconds() / 86_400.0
    if days.iloc[-1] <= 0:
        return 0.0
    x = days.to_numpy()
    y = log_eq.to_numpy()
    if np.allclose(y, y[0]):
        # Flat equity curve — trivially "linear" but uninformative; treat as 0.
        return 0.0
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _recent_full_sharpe_ratio(df: pd.DataFrame, recent_days: int = 30) -> float:
    """Ratio of recent-window Sharpe to full-history Sharpe. >1 strengthening, <1 deteriorating."""
    rets = df["period_return"].dropna()
    ts = df["timestamp"].loc[rets.index]
    if len(rets) < 6:
        return float("nan")
    cutoff = ts.iloc[-1] - pd.Timedelta(days=recent_days)
    recent_mask = ts >= cutoff
    if recent_mask.sum() < 3:
        return float("nan")
    full_sharpe = _annualized_sharpe(rets, df)
    recent_df = df.loc[rets.index[recent_mask]].copy()
    recent_df["period_return"] = rets[recent_mask]
    recent_sharpe = _annualized_sharpe(recent_df["period_return"], recent_df)
    if not math.isfinite(full_sharpe) or abs(full_sharpe) < 1e-9:
        return float("nan")
    return float(recent_sharpe / full_sharpe)


def _effective_periods_per_year(df: pd.DataFrame) -> float:
    """How many sample-periods occur per calendar year, given observed cadence."""
    rets = df["period_return"].dropna()
    if len(rets) < 2:
        return 0.0
    ts = df["timestamp"].loc[rets.index]
    span_days = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86_400.0
    if span_days <= 0:
        return 0.0
    return float(len(rets) * 365.25 / span_days)


def _annualized_vol(rets: pd.Series, periods_per_year: float) -> float:
    rets = rets.dropna()
    if len(rets) < 2 or periods_per_year <= 0:
        return float("nan")
    return float(rets.std(ddof=1) * math.sqrt(periods_per_year))


def _annualized_downside_vol(rets: pd.Series, periods_per_year: float) -> float:
    rets = rets.dropna()
    downside = rets.clip(upper=0.0)
    if len(downside) < 2 or periods_per_year <= 0:
        return float("nan")
    return float(downside.std(ddof=1) * math.sqrt(periods_per_year))


def _annualized_return(log_rets: pd.Series, periods_per_year: float) -> float:
    log_rets = log_rets.dropna()
    if len(log_rets) < 1 or periods_per_year <= 0:
        return float("nan")
    return float(log_rets.mean() * periods_per_year)


def _annualized_sharpe(period_rets: pd.Series, df: pd.DataFrame) -> float:
    ppy = _effective_periods_per_year(df)
    if ppy <= 0:
        return float("nan")
    log_rets = np.log1p(period_rets)
    ann_ret = _annualized_return(log_rets, ppy)
    ann_vol = _annualized_vol(period_rets, ppy)
    if not math.isfinite(ann_vol) or ann_vol < 1e-12:
        return float("nan")
    return float(ann_ret / ann_vol)


def _cagr(log_rets: pd.Series, obs_days: float) -> float:
    log_rets = log_rets.dropna()
    if len(log_rets) == 0 or obs_days <= 0:
        return float("nan")
    total_log_return = log_rets.sum()
    return float(math.exp(total_log_return * 365.25 / obs_days) - 1.0)


# ---------- main entry point ------------------------------------------------


def compute_metrics(details: VaultDetails, *, window: str = "allTime") -> VaultMetrics | None:
    """Compute the full metric set for one vault. Returns None if the window has too few samples."""
    if window not in details.portfolio:
        return None
    win = details.portfolio[window]
    if len(win.accountValueHistory) < 3 or len(win.pnlHistory) < 3:
        return None

    df = _to_dataframe(win.accountValueHistory, win.pnlHistory)
    df = _apply_nav_floor(df)
    if df["account_value"].count() < 3:
        return None

    df = _compute_returns(df)
    flow_warning = _flow_contamination_check(df)
    if flow_warning:
        log.info("flow-contamination warning: %s", details.vaultAddress)

    rets = df["period_return"].dropna()
    log_rets = df["log_return"].dropna()
    if len(rets) < 2:
        return None

    ts = df["timestamp"]
    obs_days = float((ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86_400.0)
    ppy = _effective_periods_per_year(df)

    ann_vol = _annualized_vol(rets, ppy)
    ann_down = _annualized_downside_vol(rets, ppy)
    ann_ret = _annualized_return(log_rets, ppy)
    sharpe = (ann_ret / ann_vol) if (ann_vol and math.isfinite(ann_vol) and ann_vol > 1e-12) else float("nan")
    sortino = (ann_ret / ann_down) if (ann_down and math.isfinite(ann_down) and ann_down > 1e-12) else float("nan")

    cagr = _cagr(log_rets, obs_days)
    dd_series = _drawdown_series(rets)
    max_dd = float(dd_series.min()) if not dd_series.empty else 0.0
    ulcer = float(math.sqrt((dd_series**2).mean())) if not dd_series.empty else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < -1e-9 else float("nan")
    mdd_duration = _max_dd_duration_days(rets, df["timestamp"])

    win_rate = float((rets > 0).mean())
    losing_streak = _longest_losing_streak(rets)
    skew = float(rets.skew()) if len(rets) >= 3 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        autocorr = float(rets.autocorr(lag=1)) if len(rets) >= 3 else float("nan")
    r2 = _linearity_r2(df)
    recent_full = _recent_full_sharpe_ratio(df)

    cum_pnl_usd = float(df["cum_pnl"].iloc[-1] - df["cum_pnl"].iloc[0])
    tvl = float(df["account_value"].iloc[-1])

    # Age computed from createTimeMillis if available; fall back to obs_days
    age_days = obs_days

    return VaultMetrics(
        vault_address=details.vaultAddress,
        name=details.name,
        leader=details.leader,
        is_hlp_family=details.is_hlp_family,
        tvl=tvl,
        age_days=age_days,
        leader_fraction=details.leaderFraction,
        leader_commission=details.leaderCommission,
        follower_count=details.follower_count,
        n_obs=int(len(rets)),
        obs_days=obs_days,
        effective_periods_per_year=ppy,
        cum_pnl_usd=cum_pnl_usd,
        cagr=cagr,
        mean_log_return=float(log_rets.mean()),
        api_apr=details.apr,
        vol_annualized=ann_vol,
        downside_vol_annualized=ann_down,
        max_drawdown=max_dd,
        max_drawdown_duration_days=mdd_duration,
        ulcer_index=ulcer,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        skewness=skew,
        lag1_autocorr=autocorr,
        win_rate=win_rate,
        longest_losing_streak=losing_streak,
        linearity_r_squared=r2,
        recent_full_sharpe_ratio=recent_full,
        flow_contamination_warning=flow_warning,
    )


def compute_metrics_with_age(
    details: VaultDetails,
    create_time_ms: int | None,
    *,
    window: str = "allTime",
    clearinghouse_raw: dict | None = None,
) -> VaultMetrics | None:
    """Same as compute_metrics, but overrides age_days using createTimeMillis (more accurate)
    and optionally fills in net/gross exposure ratios from a clearinghouseState response.
    """
    m = compute_metrics(details, window=window)
    if m is None:
        return None
    if clearinghouse_raw is not None:
        net_pct, gross_pct, pos_count = compute_exposure_ratios(clearinghouse_raw)
        m.net_exposure_pct = net_pct
        m.gross_exposure_pct = gross_pct
        m.position_count = pos_count
    if create_time_ms is None:
        return m
    now_ms = pd.Timestamp.utcnow().value // 1_000_000
    m.age_days = max(0.0, (now_ms - create_time_ms) / 86_400_000)
    return m
