"""Streamlit dashboard for the hl-vault POC.

Run:
    uv run streamlit run dashboard/app.py

Reads the same on-disk cache the CLI uses (data/vaults_summary.json + data/details/).
If the cache is empty, run `uv run hl-vault fetch` first.
"""
from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hl_vault.config import PRESETS, FilterGates, RiskProfile, ScoringWeights
from hl_vault.fetch import (
    DEFAULT_DATA_DIR,
    clearinghouse_freshness_map,
    details_freshness_map,
    drop_clearinghouse_not_in,
    drop_details_not_in,
    fetch_clearinghouse_batch,
    fetch_details_batch,
    fetch_summary,
)
from hl_vault.filters import distribution_summary, rank_with_profile
from hl_vault.metrics import VaultMetrics
from hl_vault.pipeline import (
    compute_all_metrics,
    eligible_addresses,
    load_details_from_cache,
    load_metrics,
    union_of_preset_survivors,
)

DATA_DIR = DEFAULT_DATA_DIR
# Refresh every active, non-HLP vault — let the gates do the culling, not the fetch.
# Smart refresh skips vaults whose cache is fresher than STALENESS_HOURS so we don't
# re-hammer the rate-limited API for data that hasn't changed.
REFRESH_MIN_TVL = 0.0
REFRESH_CONCURRENCY = 8  # bucket auto-tunes the rate — concurrency just sets parallel sockets
STALENESS_HOURS = 1.0

st.set_page_config(
    page_title="hl-vault — Hyperliquid vault ranker",
    layout="wide",
    page_icon="📊",
)


# ---------- data loading (cached at session level) -------------------------


@st.cache_data(show_spinner="Loading vault metrics from cache…")
def _load_all_metrics(data_dir_str: str, include_exposure: bool) -> list[VaultMetrics]:
    return load_metrics(
        min_tvl_for_prefilter=0.0,
        data_dir=Path(data_dir_str),
        include_exposure=include_exposure,
    )


@st.cache_data
def _load_universe_counts(data_dir_str: str) -> dict[str, int]:
    """Cheap counts of the Hyperliquid universe from the summary cache.

    Returns:
        total: every vault returned by stats-data.
        active: vaults with isClosed=false.
        active_non_hlp: active vaults excluding HLP parent + children.
    """
    from hl_vault.pipeline import load_summaries

    summaries = load_summaries(Path(data_dir_str))
    total = len(summaries)
    active = sum(1 for s in summaries if not s.summary.isClosed)
    active_non_hlp = sum(
        1
        for s in summaries
        if not s.summary.isClosed and s.summary.relationship.type == "normal"
    )
    return {"total": total, "active": active, "active_non_hlp": active_non_hlp}


def _refresh_cache() -> None:
    _load_all_metrics.clear()
    _load_universe_counts.clear()


# ---------- API refresh -----------------------------------------------------


def _smart_split_addrs(
    eligible: set[str],
    freshness: dict[str, int],
    now_ms: int,
    staleness_ms: int,
) -> tuple[list[str], list[str], int]:
    """Return (new_addrs, stale_addrs, fresh_count) for a given freshness map."""
    new_addrs = [a for a in eligible if a not in freshness]
    stale_addrs = [
        a for a in eligible
        if a in freshness and (now_ms - freshness[a]) > staleness_ms
    ]
    return new_addrs, stale_addrs, len(eligible) - len(new_addrs) - len(stale_addrs)


def _run_api_refresh(*, include_exposure: bool) -> dict:
    """Smart refresh: summary → drop disappeared → fetch new + stale only.

    When `include_exposure` is True, also runs the same smart-refresh dance for
    `clearinghouseState` (positions snapshot used for net/gross exposure ratios).

    Renders progress UI inline. Returns a dict with counts for the caller to summarize.
    """
    status = st.empty()
    bar = st.progress(0.0)
    staleness_ms = int(STALENESS_HOURS * 3600 * 1000)

    async def _do() -> dict:
        status.info("Step 1 — fetching vault summary list from `stats-data.hyperliquid.xyz`…")
        summaries = await fetch_summary(force=True, data_dir=DATA_DIR)
        eligible_pairs = eligible_addresses(
            summaries, min_tvl=REFRESH_MIN_TVL, exclude_hlp=True
        )
        eligible_set = {a.lower() for a, _ in eligible_pairs}

        status.info("Step 2 — pruning vaults that have disappeared from the API…")
        d_dropped = drop_details_not_in(DATA_DIR, eligible_set)
        ch_dropped = drop_clearinghouse_not_in(DATA_DIR, eligible_set) if include_exposure else 0

        now_ms = int(time.time() * 1000)
        d_freshness = details_freshness_map(DATA_DIR)
        d_new, d_stale, d_fresh = _smart_split_addrs(eligible_set, d_freshness, now_ms, staleness_ms)
        d_to_fetch = d_new + d_stale

        # --- Step 3: vault details ---
        d_total_stages = 2 if include_exposure else 1
        if d_to_fetch:
            status.info(
                f"Step 3a/{2 + d_total_stages - 1} — fetching **{len(d_to_fetch):,}** vault-detail "
                f"records ({len(d_new)} new + {len(d_stale)} stale; "
                f"{d_fresh} already fresh · {d_dropped} dropped)…"
            )

            def _cb_details(done: int, total_count: int) -> None:
                if not include_exposure:
                    bar.progress(done / total_count)
                else:
                    bar.progress(0.5 * done / total_count)
                status.info(
                    f"Step 3a — vault details: **{done} / {total_count}** "
                    f"(new={len(d_new)}, stale={len(d_stale)}, fresh={d_fresh})…"
                )

            details_ok = await fetch_details_batch(
                d_to_fetch,
                data_dir=DATA_DIR,
                force=True,
                concurrency=REFRESH_CONCURRENCY,
                show_progress=False,
                progress_callback=_cb_details,
            )
            d_fetched_ok = len(details_ok)
        else:
            d_fetched_ok = 0
            if not include_exposure:
                bar.progress(1.0)

        # --- Step 4: clearinghouse (optional, scoped to preset survivors) ---
        ch_new = ch_stale = []
        ch_fresh = ch_fetched_ok = 0
        targets: set[str] = set()
        if include_exposure:
            # Compute the small set of vaults worth fetching exposure for: the union
            # of survivors across the four built-in presets. Custom/loosened presets
            # may include vaults outside this set — those get a per-row "fetch missing
            # exposure" button in the dashboard.
            status.info("Step 3b — identifying vaults worth fetching exposure for…")
            details_for_targeting = load_details_from_cache(
                [a for a, _ in eligible_pairs], DATA_DIR
            )
            metrics_for_targeting = compute_all_metrics(eligible_pairs, details_for_targeting)
            targets = union_of_preset_survivors(metrics_for_targeting)

            ch_freshness = clearinghouse_freshness_map(DATA_DIR)
            ch_new, ch_stale, ch_fresh = _smart_split_addrs(
                targets, ch_freshness, now_ms, staleness_ms
            )
            ch_to_fetch = ch_new + ch_stale
            if ch_to_fetch:
                status.info(
                    f"Step 3b — fetching **{len(ch_to_fetch):,}** clearinghouse-state "
                    f"records for the {len(targets):,} preset-survivor vaults "
                    f"({len(ch_new)} new + {len(ch_stale)} stale; "
                    f"{ch_fresh} already fresh · {ch_dropped} dropped)…"
                )

                def _cb_ch(done: int, total_count: int) -> None:
                    bar.progress(0.5 + 0.5 * done / total_count)
                    status.info(
                        f"Step 3b — clearinghouse: **{done} / {total_count}** "
                        f"(new={len(ch_new)}, stale={len(ch_stale)}, fresh={ch_fresh})…"
                    )

                ch_results = await fetch_clearinghouse_batch(
                    ch_to_fetch,
                    data_dir=DATA_DIR,
                    force=True,
                    concurrency=REFRESH_CONCURRENCY,
                    show_progress=False,
                    progress_callback=_cb_ch,
                )
                ch_fetched_ok = len(ch_results)
            else:
                bar.progress(1.0)

        return {
            "n_summaries": len(summaries),
            "n_eligible": len(eligible_set),
            "details": {
                "n_new": len(d_new),
                "n_stale": len(d_stale),
                "n_fresh": d_fresh,
                "n_dropped": d_dropped,
                "n_fetched_ok": d_fetched_ok,
                "n_fetch_failed": len(d_to_fetch) - d_fetched_ok,
            },
            "clearinghouse": {
                "enabled": include_exposure,
                "n_targets": len(targets),
                "n_new": len(ch_new),
                "n_stale": len(ch_stale),
                "n_fresh": ch_fresh,
                "n_dropped": ch_dropped,
                "n_fetched_ok": ch_fetched_ok,
                "n_fetch_failed": len(ch_new) + len(ch_stale) - ch_fetched_ok,
            },
        }

    result = asyncio.run(_do())
    bar.progress(1.0)

    d = result["details"]
    ch = result["clearinghouse"]
    pieces = [
        f"✓ Refresh complete: **{result['n_eligible']:,}** eligible vaults",
        f"Details: {d['n_new']} new + {d['n_stale']} re-fetched + "
        f"{d['n_fresh']} fresh · {d['n_dropped']} dropped",
    ]
    if ch["enabled"]:
        pieces.append(
            f"Exposure (scoped to {ch['n_targets']:,} preset-survivor vaults): "
            f"{ch['n_new']} new + {ch['n_stale']} re-fetched + "
            f"{ch['n_fresh']} fresh · {ch['n_dropped']} dropped"
        )
    fails = d["n_fetch_failed"] + ch["n_fetch_failed"]
    if fails:
        pieces.append(f"⚠️ {fails} fetches failed — they'll retry on next refresh.")
    status.success(" · ".join(pieces))
    return result


# ---------- formatting helpers ---------------------------------------------


def _fmt_pct(x: float) -> str:
    return f"{x*100:.1f}%" if x == x else "—"


def _fmt_money(x: float) -> str:
    if x != x:
        return "—"
    if abs(x) >= 1_000_000:
        return f"${x/1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"${x/1_000:.0f}k"
    return f"${x:.0f}"


def _fmt_float(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}" if x == x else "—"


# ---------- sidebar: preset + custom gates + weights -----------------------


def _sidebar_controls() -> tuple[RiskProfile, list[str], list[str], bool, bool]:
    st.sidebar.header("Risk profile")
    preset_name = st.sidebar.radio(
        "Preset",
        options=[*PRESETS.keys(), "custom"],
        index=1 if "strict" in PRESETS else 0,
        help="Pick a built-in profile or build one with the sliders below.",
    )

    base = PRESETS["balanced"] if preset_name == "custom" else PRESETS[preset_name]

    st.sidebar.markdown(f"_{base.description}_")

    st.sidebar.subheader("Gates")
    custom_mode = preset_name == "custom" or st.sidebar.toggle(
        "Override gates", value=False, help="Adjust gates without leaving the preset's weight mix."
    )

    if custom_mode:
        gates = _gate_sliders(base.gates)
    else:
        gates = base.gates
        with st.sidebar.expander("Current gate values", expanded=False):
            st.json(_gates_to_dict(base.gates))

    st.sidebar.subheader("Composite weights")
    weight_override = st.sidebar.toggle("Override weights", value=(preset_name == "custom"))
    weights = _weight_sliders(base.weights) if weight_override else base.weights

    st.sidebar.subheader("Tag filters")
    all_tags = [
        "mm-like",
        "trend",
        "leader-aligned",
        "copy-farm",
        "smoothed-suspect",
        "fat-left-tail",
        "untested-downside",
        "deteriorating",
        "regime-shift",
        "young",
    ]
    include_tags = st.sidebar.multiselect("Require any of these tags", all_tags)
    exclude_tags = st.sidebar.multiselect(
        "Exclude any vault with these tags",
        all_tags,
        default=["untested-downside", "smoothed-suspect"]
        if preset_name in ("strict", "conservative")
        else [],
    )
    st.sidebar.caption("ℹ️ Tag meanings — see the **Tag definitions** expander in the main panel.")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Data")
    fetch_exposure = st.sidebar.checkbox(
        "Fetch exposure data",
        value=st.session_state.get("fetch_exposure", True),
        key="fetch_exposure",
        help=(
            "Include clearinghouseState (current positions) for each vault. Adds a "
            "second API pass and shows Net/Gross exposure ratios in the table. "
            "Uncheck if you're hitting rate limits or want a faster refresh."
        ),
    )
    refresh_api = st.sidebar.button(
        "🔄 Refresh",
        type="primary",
        use_container_width=True,
        help=(
            f"Re-fetches the vault summary from Hyperliquid, drops vaults that have "
            f"disappeared from the API, and re-downloads any vault whose cached data "
            f"is older than {STALENESS_HOURS:.0f}h. Always recomputes all metrics afterwards."
        ),
    )
    _render_last_refresh_caption()

    profile = RiskProfile(
        name=f"{preset_name}{'-custom' if custom_mode or weight_override else ''}",
        description=base.description,
        gates=gates,
        weights=weights,
    )
    return profile, include_tags, exclude_tags, refresh_api, fetch_exposure


def _render_last_refresh_caption() -> None:
    """Show the on-disk vaults_summary.json mtime so users can see how fresh the cache is."""
    summary_path = DATA_DIR / "vaults_summary.json"
    if not summary_path.exists():
        st.sidebar.caption("_no cached data yet — click Refresh to populate._")
        return
    mtime = datetime.fromtimestamp(summary_path.stat().st_mtime, tz=UTC)
    delta_sec = (datetime.now(tz=UTC) - mtime).total_seconds()
    if delta_sec < 60:
        ago = f"{int(delta_sec)}s ago"
    elif delta_sec < 3600:
        ago = f"{int(delta_sec / 60)}m ago"
    elif delta_sec < 86_400:
        ago = f"{delta_sec / 3600:.1f}h ago"
    else:
        ago = f"{delta_sec / 86_400:.1f}d ago"
    st.sidebar.caption(f"_Last cached: **{ago}** (UTC {mtime.strftime('%Y-%m-%d %H:%M')})_")


def _gates_to_dict(g: FilterGates) -> dict:
    return {
        "min_age_days": g.min_age_days,
        "min_tvl_usd": g.min_tvl_usd,
        "min_obs": g.min_obs,
        "exclude_closed": g.exclude_closed,
        "exclude_hlp_family": g.exclude_hlp_family,
        "min_sortino": g.min_sortino,
        "min_calmar": g.min_calmar,
        "min_sharpe": g.min_sharpe,
        "max_drawdown_floor": g.max_drawdown_floor,
        "require_positive_cagr": g.require_positive_cagr,
        "max_abs_autocorr": g.max_abs_autocorr,
        "min_skewness": g.min_skewness,
    }


def _gate_sliders(base: FilterGates) -> FilterGates:
    """Render gate sliders in the sidebar; return a new FilterGates."""
    col1, col2 = st.sidebar.columns(2)
    with col1:
        min_age = st.number_input(
            "Min age (days)",
            min_value=0,
            max_value=2000,
            value=int(base.min_age_days),
            step=10,
        )
        min_obs = st.number_input(
            "Min observations", min_value=5, max_value=200, value=int(base.min_obs), step=5
        )
        min_sortino = st.number_input(
            "Min Sortino",
            min_value=-5.0,
            max_value=20.0,
            value=float(base.min_sortino) if base.min_sortino is not None else 0.0,
            step=0.5,
            help="Set to 0 to disable",
        )
        min_skew = st.number_input(
            "Min skewness",
            min_value=-5.0,
            max_value=5.0,
            value=float(base.min_skewness) if base.min_skewness is not None else -5.0,
            step=0.1,
        )
    with col2:
        min_tvl = st.number_input(
            "Min TVL ($)",
            min_value=0,
            max_value=10_000_000,
            value=int(base.min_tvl_usd),
            step=10_000,
        )
        max_dd_pct = st.slider(
            "Max DD floor (%)",
            min_value=-100,
            max_value=0,
            value=int(base.max_drawdown_floor * 100) if base.max_drawdown_floor is not None else -100,
            step=5,
            help="Max DD must be ≥ this; -100 disables.",
        )
        max_autocorr = st.slider(
            "Max |autocorr|",
            min_value=0.0,
            max_value=1.0,
            value=float(base.max_abs_autocorr) if base.max_abs_autocorr is not None else 1.0,
            step=0.05,
        )
        require_pos = st.checkbox("Require positive CAGR", value=base.require_positive_cagr)
        exclude_hlp = st.checkbox("Exclude HLP family", value=base.exclude_hlp_family)

    return FilterGates(
        min_age_days=float(min_age),
        min_tvl_usd=float(min_tvl),
        min_obs=int(min_obs),
        exclude_closed=base.exclude_closed,
        exclude_hlp_family=bool(exclude_hlp),
        min_sortino=float(min_sortino) if min_sortino > 0 else None,
        min_calmar=base.min_calmar,
        min_sharpe=base.min_sharpe,
        max_drawdown_floor=(max_dd_pct / 100.0) if max_dd_pct > -100 else None,
        require_positive_cagr=bool(require_pos),
        max_abs_autocorr=float(max_autocorr) if max_autocorr < 1.0 else None,
        min_skewness=float(min_skew) if min_skew > -5.0 else None,
    )


def _weight_sliders(base: ScoringWeights) -> ScoringWeights:
    st.sidebar.caption("Weights need not sum to 1 — normalized internally.")
    return ScoringWeights(
        sortino=st.sidebar.slider("Sortino", 0.0, 1.0, base.sortino, 0.05),
        calmar=st.sidebar.slider("Calmar", 0.0, 1.0, base.calmar, 0.05),
        ulcer_inverted=st.sidebar.slider("Ulcer (inverted)", 0.0, 1.0, base.ulcer_inverted, 0.05),
        linearity_r_squared=st.sidebar.slider(
            "Linearity R²", 0.0, 1.0, base.linearity_r_squared, 0.05
        ),
        win_rate=st.sidebar.slider("Win rate", 0.0, 1.0, base.win_rate, 0.05),
        maturity_prior=st.sidebar.slider(
            "Maturity (log age × log TVL)", 0.0, 1.0, base.maturity_prior, 0.05
        ),
        leader_alignment=st.sidebar.slider(
            "Leader alignment", 0.0, 1.0, base.leader_alignment, 0.05
        ),
    )


# ---------- main views ------------------------------------------------------


# Per-tag explanations rendered in the main panel. Keep these in sync with the
# heuristics in src/hl_vault/categorize.py — if you edit one, edit the other.
TAG_DOCS: list[tuple[str, str, str, str]] = [
    (
        "mm-like",
        "Looks like market-making / delta-neutral.",
        "Very smooth equity curve, low realized vol, and positive serial correlation. Often legitimate, but the same signature also fits a vault marking positions to model.",
        "`linearity R² > 0.9` AND `annualized vol < 30%` AND `lag-1 autocorr > 0.3`",
    ),
    (
        "trend",
        "Looks like a trend-follower.",
        "Bursty PnL with a long left tail and a sub-50% win rate — wins are larger than losses but losses come more often. Performance is regime-dependent.",
        "`skewness < -0.5` AND `win rate < 50%` AND `annualized vol > 50%`",
    ),
    (
        "leader-aligned",
        "Operator has meaningful skin in the game.",
        "A large share of the vault equity is the leader's own capital — they eat their own cooking when the strategy underperforms.",
        "`leaderFraction > 20%`",
    ),
    (
        "copy-farm",
        "Large vault with a tiny leader stake.",
        "Most of the AUM is from followers chasing past performance; the leader has minimal personal downside. Often the operator earns the bulk of their P&L from the profit-share fee rather than from their own capital.",
        "`leaderFraction < 1%` AND `TVL > $1M`",
    ),
    (
        "smoothed-suspect",
        "Returns are suspiciously serially correlated.",
        "Lag-1 autocorrelation that high is rare in genuine returns — it usually means positions are being marked-to-model rather than to a live order book. Inflates Sharpe by roughly `1/√(1−ρ₁)`.",
        "`lag-1 autocorr > 0.5`",
    ),
    (
        "fat-left-tail",
        "Extreme negative skew — picking up pennies in front of a steamroller.",
        "Most days are small wins; a rare day is a catastrophic loss. Classic signature of short-vol or insurance-selling strategies. Sharpe looks great until it doesn't.",
        "`skewness < -2.0`",
    ),
    (
        "untested-downside",
        "Sortino is high only because the vault hasn't had a real drawdown yet.",
        "Either genuinely good risk management or simply a young vault in a favorable regime that hasn't been stressed. Treat the headline Sortino with skepticism until you see the curve survive a real shock.",
        "`Sortino > 20` AND `max DD > -2%` AND `age < 365 days`",
    ),
    (
        "deteriorating",
        "Recent 30-day Sharpe is materially worse than the long-run average.",
        "The strategy's edge is fading. Could be a temporary regime change or the start of a permanent decline — either way the historical metrics overstate the forward-looking expected return.",
        "`recent/full Sharpe ratio < 0.2`",
    ),
    (
        "regime-shift",
        "Recent Sharpe is dramatically better than the long-run average.",
        "Either the vault found a new genuine edge or it caught a lucky tailwind on a small sample. The historical metrics now *under*state recent performance, but extrapolation is risky.",
        "`recent/full Sharpe ratio > 5`",
    ),
    (
        "young",
        "Too short a track record for metric stability.",
        "Most statistical measures (Sharpe, Sortino, autocorr) need a meaningful sample to stabilize. Under 90 days the metrics are dominated by sample noise.",
        "`age < 90 days`",
    ),
]


def _render_tag_definitions() -> None:
    """Collapsible main-panel reference for what each tag means and when it fires."""
    with st.expander("🏷️ Tag definitions — click to expand", expanded=False):
        st.caption(
            "Tags are advisory labels attached to each vault by `src/hl_vault/categorize.py`. "
            "They never feed the composite score directly — they're for filtering and context. "
            "All thresholds below are heuristics, not laws."
        )
        for name, headline, detail, rule in TAG_DOCS:
            st.markdown(f"**`{name}`** — {headline}")
            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;{detail}", unsafe_allow_html=True)
            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;_Rule:_ {rule}", unsafe_allow_html=True)
            st.markdown("")  # spacing


# Per-component docs for the composite scoring panel. Keep in sync with
# _COMPONENT_EXTRACTORS in src/hl_vault/filters.py.
SCORE_COMPONENT_DOCS: list[tuple[str, str, str, str, str]] = [
    (
        "sortino",
        "Sortino ratio",
        "annualized excess return ÷ annualized **downside** vol",
        "Rewards upside without penalizing it as risk. Better than Sharpe for asymmetric return distributions, which crypto strategies usually are.",
        "higher is better",
    ),
    (
        "calmar",
        "Calmar ratio",
        "CAGR ÷ |max drawdown|",
        "Rewards return *per unit of worst-case loss*. Sortino captures average downside; Calmar captures the worst single drawdown — both matter and they don't always agree.",
        "higher is better",
    ),
    (
        "ulcer_inverted",
        "−Ulcer Index",
        "−√(mean(drawdown²))",
        "Captures the *depth × duration* of drawdowns, not just the worst point. A vault that spends 6 months 5% underwater is penalized more than one that briefly drops 5% and recovers next day. Sign-flipped so higher = better.",
        "higher is better (inverted)",
    ),
    (
        "linearity_r_squared",
        "Equity-curve linearity R²",
        "R² of ln(equity_curve) regressed on elapsed days",
        "How smooth the compounding looks. R²=1 is a perfect exponential line; R²=0 is noise. Smooth growth is preferable for capital allocation — but very high R² combined with positive autocorr is also the `smoothed-suspect` tag, so this lever has limits.",
        "higher is better",
    ),
    (
        "win_rate",
        "Daily-period win rate",
        "fraction of return-periods with positive PnL",
        "Mild contributor — a smooth consistent winner edges ahead of a bursty one with the same Sharpe. Capped at 5% weight so trend-followers with ~45% win rates aren't unduly penalized.",
        "higher is better",
    ),
    (
        "maturity_prior",
        "Maturity prior",
        "log(age_days) × log(TVL)",
        "Discounts young vaults and tiny vaults. A $50M vault running for 2 years has a much stronger prior than a $20k vault running for 90 days, even if their headline metrics look similar.",
        "higher is better (log-scaled)",
    ),
    (
        "leader_alignment",
        "Leader alignment",
        "leaderFraction (operator's share of total equity)",
        "Operators who eat their own cooking have more incentive to manage risk and less incentive to chase fee-driven growth. 0% = pure copy-trade farm; 100% = fully proprietary.",
        "higher is better",
    ),
]


def _render_scoring_explainer(profile: RiskProfile) -> None:
    """Collapsible main-panel explanation of the composite scoring formula.

    Renders the *current* preset's weights so the user sees the actual numbers
    being applied in this run, not abstract ones.
    """
    weights_map = {
        "sortino": profile.weights.sortino,
        "calmar": profile.weights.calmar,
        "ulcer_inverted": profile.weights.ulcer_inverted,
        "linearity_r_squared": profile.weights.linearity_r_squared,
        "win_rate": profile.weights.win_rate,
        "maturity_prior": profile.weights.maturity_prior,
        "leader_alignment": profile.weights.leader_alignment,
    }
    total_weight = sum(weights_map.values()) or 1.0

    with st.expander("🧮 Composite scoring formula — click to expand", expanded=False):
        st.markdown("**One-line summary:** every vault that survives the gates is scored by **winsorize → percentile-rank → weighted sum**. The score lives in `[0, 1]` and means *\"top X% of the surviving candidates on this weighted blend of metrics.\"*")

        st.markdown("##### Pipeline")
        st.markdown(
            "1. **Gate filter** drops vaults that fail any structural or quality threshold (see the preset's gates).\n"
            "2. **Winsorize** each surviving metric at `[p5, p95]` so a single outlier vault can't dominate the ranks.\n"
            "3. **Percentile-rank** each winsorized metric within the surviving set → `[0.0, 1.0]`.\n"
            "4. **Weighted sum** of the per-metric ranks, normalized by total weight."
        )

        st.markdown("##### Formula")
        st.latex(
            r"\text{score}(v) \;=\; \frac{1}{\sum_i w_i} \sum_i w_i \cdot \text{pctrank}_i\!\left(\text{winsor}_i(m_i(v))\right)"
        )
        st.caption(
            "where `m_i(v)` is the raw value of metric `i` for vault `v`, "
            "`winsor_i` clips to the [p5, p95] of metric `i` across the surviving set, "
            "and `pctrank_i` maps the winsorized value to its percentile within that set."
        )

        st.markdown(f"##### Component weights — current preset: `{profile.name}`")
        rows = []
        for key, label, definition, _rationale, direction in SCORE_COMPONENT_DOCS:
            w = weights_map[key]
            rows.append(
                {
                    "component": label,
                    "metric": definition,
                    "weight": w,
                    "weight %": f"{(w / total_weight * 100):.0f}%",
                    "direction": direction,
                }
            )
        weights_df = pd.DataFrame(rows)
        st.dataframe(
            weights_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "component": st.column_config.TextColumn("component", width="medium"),
                "metric": st.column_config.TextColumn("definition", width="large"),
                "weight": st.column_config.NumberColumn(format="%.2f", width="small"),
                "weight %": st.column_config.TextColumn("share", width="small"),
                "direction": st.column_config.TextColumn(width="small"),
            },
        )

        st.markdown("##### Why each component (and why not others)")
        for key, label, _definition, rationale, _direction in SCORE_COMPONENT_DOCS:
            st.markdown(f"**{label}** (`{key}`, weight {weights_map[key]:.2f}) — {rationale}")

        st.markdown("##### What's intentionally **not** in the composite")
        st.markdown(
            "- **Sharpe** — kept only as a *gate* (e.g. Conservative requires Sharpe > 2). Sortino + Calmar already cover risk-adjusted return with less assumption-baking.\n"
            "- **Pain Ratio** — collinear with Calmar + Ulcer at the candidate-set size we see; would just double-weight drawdown without adding information.\n"
            "- **Tail ratio (P95 / |P5|)** — noisy at N ≈ 40–90 observations per vault.\n"
            "- **Profit factor** — collinear with win rate at daily frequency.\n"
            "- **Lag-1 autocorrelation, skewness** — kept as *gates* (and as inputs to tags like `smoothed-suspect`, `fat-left-tail`) but not in the composite. They identify gameability, not quality."
        )

        st.markdown("##### Read the score carefully")
        st.warning(
            "Composite scores are **snapshot-relative**. A vault that scores 0.85 in a 7-vault Strict result is not directly comparable to one that scores 0.85 in a 103-vault Balanced result — the percentile is taken within the surviving set. Use the score to *rank within the current view*, not to compare across runs."
        )


def _render_vault_funnel(
    *,
    total_in_api: int,
    active_non_hlp: int,
    candidate_set: int,
    survived: int,
    rejections: dict[str, int],
) -> None:
    """Render the funnel from full Hyperliquid universe to gate-survivors."""
    cols = st.columns(4)
    cols[0].metric(
        "Hyperliquid total",
        f"{total_in_api:,}",
        help="Every vault returned by stats-data.hyperliquid.xyz (includes closed + HLP family).",
    )
    cols[1].metric(
        "Active · non-HLP",
        f"{active_non_hlp:,}",
        help="Excludes closed vaults and the HLP parent + children. This is the maximum universe we'd ever analyze.",
    )
    cols[2].metric(
        "Candidate set",
        f"{candidate_set:,}",
        help="After the preset's TVL pre-filter + your tag include/exclude choices. Quality gates haven't been applied yet.",
    )
    cols[3].metric(
        "Survived gates",
        f"{survived:,}",
        delta=f"{survived - candidate_set:+,}",
        delta_color="off",
        help="After all quality gates from the selected preset. These are what's shown in the ranked table.",
    )
    rej_str = (
        ", ".join(f"{k}={v}" for k, v in sorted(rejections.items(), key=lambda x: -x[1]))
        or "(none)"
    )
    st.caption(f"**Gate rejections:** {rej_str}")


def _render_distribution(metrics: list[VaultMetrics]) -> None:
    if not metrics:
        st.warning("No vaults in the current candidate set.")
        return
    df = distribution_summary(metrics)
    pct_metrics = {"cagr", "vol_annualized", "max_drawdown", "win_rate", "leader_fraction"}
    money_metrics = {"tvl"}

    def _fmt(name: str, col: str, v: float) -> str:
        if v != v:
            return "—"
        if col == "count":
            return f"{int(v)}"
        if name in money_metrics:
            return _fmt_money(v)
        if name in pct_metrics:
            return _fmt_pct(v)
        if name in ("age_days", "n_obs"):
            return f"{v:.0f}"
        return _fmt_float(v)

    formatted = pd.DataFrame(
        {
            col: [_fmt(name, col, df.loc[name, col]) for name in df.index]
            for col in ("count", "min", "10%", "50%", "90%", "max")
        },
        index=df.index,
    )
    st.dataframe(formatted, use_container_width=True)


VAULT_URL_TEMPLATE = "https://app.hyperliquid.xyz/vaults/{addr}"


def _render_missing_exposure_action(ranked) -> None:
    """When the current rank set includes vaults without cached exposure data, surface
    a button that triggers a quick on-demand fetch for just those vaults.

    The Refresh button only pre-fetches exposure for the union of built-in preset
    survivors. Custom presets (or loosened gates) can include vaults outside that
    union — this button is how the user fills in their exposure rows without
    re-fetching the full universe.
    """
    import math as _math

    missing = [
        r.metrics.vault_address.lower()
        for r in ranked
        if _math.isnan(r.metrics.net_exposure_pct)
    ]
    if not missing:
        return

    col1, col2 = st.columns([4, 1])
    with col1:
        st.info(
            f"📡 **{len(missing)} of {len(ranked)}** vaults in the current view "
            f"don't have exposure data cached yet (they're outside the pre-fetched "
            f"preset-survivor set). Click → to fetch just those, no full refresh needed."
        )
    with col2:
        if st.button(
            f"Fetch {len(missing)} missing",
            type="secondary",
            use_container_width=True,
            key="fetch_missing_exposure",
        ):
            with st.spinner(f"Fetching exposure for {len(missing)} vaults…"):
                bar = st.progress(0.0)

                def _cb(done: int, total: int) -> None:
                    bar.progress(done / total)

                asyncio.run(
                    fetch_clearinghouse_batch(
                        missing,
                        data_dir=DATA_DIR,
                        force=True,
                        concurrency=REFRESH_CONCURRENCY,
                        show_progress=False,
                        progress_callback=_cb,
                    )
                )
            _refresh_cache()
            st.toast(f"Fetched exposure for {len(missing)} vaults.", icon="✅")
            st.rerun()


_RANK_ROW_PX = 35
_RANK_HEADER_PX = 40
_RANK_MAX_PX = 900
_RANK_MIN_PX = 250


def _render_ranked_table(ranked, *, show_exposure: bool = False) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(ranked, start=1):
        m = r.metrics
        # Multiply fractions by 100 for display so column formats render as percent;
        # Streamlit NumberColumn's printf format doesn't auto-multiply.
        row = {
            "#": i,
            "score": r.composite_score,
            "name": m.name,
            "link": VAULT_URL_TEMPLATE.format(addr=m.vault_address),
            "CAGR %": m.cagr * 100,
            "maxDD %": m.max_drawdown * 100,
            "Sortino": m.sortino,
            "Calmar": m.calmar,
            "Ulcer": m.ulcer_index,
            "R²": m.linearity_r_squared,
            "autocorr": m.lag1_autocorr,
            "win %": m.win_rate * 100,
            "TVL $": m.tvl,
            "age d": m.age_days,
            "ldrFrac": m.leader_fraction,
        }
        if show_exposure:
            row["Net exp %"] = (
                m.net_exposure_pct * 100
                if m.net_exposure_pct == m.net_exposure_pct
                else None
            )
            row["Gross exp %"] = (
                m.gross_exposure_pct * 100
                if m.gross_exposure_pct == m.gross_exposure_pct
                else None
            )
        row["tags"] = ", ".join(m.tags)
        rows.append(row)
    if not rows:
        st.info("No vaults survived the current gates.")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Height scales with row count so a 7-vault Strict result doesn't leave
    # giant whitespace, while a 100-vault Balanced result shows enough rows
    # without forcing the page to grow.
    height = min(_RANK_MAX_PX, max(_RANK_MIN_PX, _RANK_HEADER_PX + len(rows) * _RANK_ROW_PX))
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=height,
        column_config={
            "#": st.column_config.NumberColumn(
                "#", format="%d", width="small", help="Position in current ranking."
            ),
            "score": st.column_config.ProgressColumn(
                "Composite", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "name": st.column_config.TextColumn("name", width="medium"),
            "link": st.column_config.LinkColumn(
                "open ↗",
                display_text="open ↗",
                width="small",
                help="Open this vault on app.hyperliquid.xyz in a new tab.",
            ),
            "CAGR %": st.column_config.NumberColumn(format="%.1f"),
            "maxDD %": st.column_config.NumberColumn(format="%.1f"),
            "win %": st.column_config.NumberColumn(format="%.0f"),
            "ldrFrac": st.column_config.NumberColumn(format="%.2f"),
            "Sortino": st.column_config.NumberColumn(format="%.2f"),
            "Calmar": st.column_config.NumberColumn(format="%.2f"),
            "Ulcer": st.column_config.NumberColumn(format="%.3f"),
            "R²": st.column_config.NumberColumn(format="%.2f"),
            "autocorr": st.column_config.NumberColumn(format="%.2f"),
            "TVL $": st.column_config.NumberColumn(format="$%.0f"),
            "age d": st.column_config.NumberColumn(format="%.0f"),
            "Net exp %": st.column_config.NumberColumn(
                format="%.0f",
                help="|Σ sign(szi)·positionValue| / accountValue — directional bet as % of capital. 0%=delta-neutral.",
            ),
            "Gross exp %": st.column_config.NumberColumn(
                format="%.0f",
                help="Σ positionValue / accountValue — effective gross leverage. 100%=1× leveraged, 500%=5×.",
            ),
        },
    )
    return df


def _render_vault_detail(metrics: list[VaultMetrics], *, show_exposure: bool = False) -> None:
    if not metrics:
        return
    options = sorted(metrics, key=lambda m: m.name.lower())
    labels = [f"{m.name}  ({m.vault_address[:10]}…)" for m in options]
    label_to_metric = {label: m for label, m in zip(labels, options, strict=True)}
    pick = st.selectbox("Vault", labels, key="vault_picker")
    m = label_to_metric[pick]

    cols = st.columns([2, 3])
    with cols[0]:
        st.markdown(f"### {m.name}")
        st.caption(f"address: `{m.vault_address}`")
        st.caption(f"leader: `{m.leader}`")
        st.markdown(
            f"[open on app.hyperliquid.xyz ↗]({VAULT_URL_TEMPLATE.format(addr=m.vault_address)})"
        )
        if m.tags:
            st.markdown(" ".join(f"`{t}`" for t in m.tags))
        else:
            st.caption("_no tags_")

        rows = [
            ("Age", f"{m.age_days:.0f} d"),
            ("Observations", f"{m.n_obs} ({m.obs_days:.0f}d span, {m.effective_periods_per_year:.1f}/yr)"),
            ("TVL", _fmt_money(m.tvl)),
            ("Leader fraction", f"{m.leader_fraction:.4f}"),
            ("Leader commission", _fmt_pct(m.leader_commission)),
            ("Followers", str(m.follower_count)),
            ("Cumulative PnL", _fmt_money(m.cum_pnl_usd)),
            ("CAGR", _fmt_pct(m.cagr)),
            ("API APR (recent)", _fmt_pct(m.api_apr)),
            ("Vol (annualized)", _fmt_pct(m.vol_annualized)),
            ("Downside vol", _fmt_pct(m.downside_vol_annualized)),
            ("Max drawdown", _fmt_pct(m.max_drawdown)),
            ("Max DD duration", f"{m.max_drawdown_duration_days:.0f} d"),
            ("Ulcer Index", _fmt_float(m.ulcer_index, 3)),
            ("Sharpe", _fmt_float(m.sharpe)),
            ("Sortino", _fmt_float(m.sortino)),
            ("Calmar", _fmt_float(m.calmar)),
            ("Skewness", _fmt_float(m.skewness)),
            ("Lag-1 autocorr", _fmt_float(m.lag1_autocorr)),
            ("Linearity R²", _fmt_float(m.linearity_r_squared, 3)),
            ("Win rate", _fmt_pct(m.win_rate)),
            ("Longest losing streak", str(m.longest_losing_streak)),
            ("Recent/full Sharpe", _fmt_float(m.recent_full_sharpe_ratio)),
        ]
        if show_exposure:
            rows.extend([
                ("Net exposure", _fmt_pct(m.net_exposure_pct)),
                ("Gross exposure", _fmt_pct(m.gross_exposure_pct)),
                ("Positions", str(m.position_count) if m.position_count else "—"),
            ])
        st.table(pd.DataFrame(rows, columns=["metric", "value"]).set_index("metric"))

    with cols[1]:
        _render_equity_curve(m)


def _render_equity_curve(m: VaultMetrics) -> None:
    """Pull the raw vaultDetails for this vault and plot equity + drawdown."""
    from hl_vault.fetch import load_cached_details
    from hl_vault.models import VaultDetails

    cached = load_cached_details(DATA_DIR)
    raw = cached.get(m.vault_address.lower())
    if raw is None:
        st.warning("no cached details for this vault — click Refresh.")
        return
    d = VaultDetails.model_validate(raw)
    win = d.portfolio.get("allTime")
    if win is None or not win.accountValueHistory:
        st.warning("no allTime history for this vault.")
        return

    ts = [pd.Timestamp(t, unit="ms", tz="UTC") for t, _ in win.accountValueHistory]
    av = [v for _, v in win.accountValueHistory]
    pnl = [v for _, v in win.pnlHistory] if win.pnlHistory else [0.0] * len(av)

    # Drawdown computation on flow-adjusted period returns
    period_rets = []
    prev_pnl = pnl[0]
    prev_av = av[0] if av[0] > 0 else 1.0
    for cpnl, cur_av in zip(pnl[1:], av[1:], strict=False):
        r = (cpnl - prev_pnl) / prev_av if prev_av > 1_000 else 0.0
        period_rets.append(max(r, -0.9999))
        prev_pnl = cpnl
        prev_av = cur_av if cur_av > 0 else prev_av
    equity = [1.0]
    for r in period_rets:
        equity.append(equity[-1] * (1.0 + r))
    running_max = [equity[0]]
    for e in equity[1:]:
        running_max.append(max(running_max[-1], e))
    dd = [(e - rm) / rm if rm > 0 else 0.0 for e, rm in zip(equity, running_max, strict=True)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=av,
            name="Account value ($)",
            line={"color": "#1f77b4", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=pnl,
            name="Cumulative PnL ($)",
            line={"color": "#2ca02c", "width": 1, "dash": "dot"},
            yaxis="y2",
        )
    )
    fig.update_layout(
        title="Account value & cumulative PnL (allTime)",
        height=320,
        margin={"l": 40, "r": 40, "t": 50, "b": 30},
        yaxis={"title": "Account value ($)"},
        yaxis2={"title": "Cum PnL ($)", "overlaying": "y", "side": "right"},
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(fig, use_container_width=True)

    dd_fig = go.Figure()
    dd_fig.add_trace(
        go.Scatter(
            x=ts,
            y=[d * 100 for d in dd],
            name="Drawdown (%)",
            fill="tozeroy",
            line={"color": "#d62728", "width": 1},
        )
    )
    dd_fig.update_layout(
        title=f"Flow-adjusted drawdown — max {_fmt_pct(min(dd))}",
        height=200,
        margin={"l": 40, "r": 40, "t": 40, "b": 30},
        yaxis={"title": "%"},
    )
    st.plotly_chart(dd_fig, use_container_width=True)


# ---------- entry point -----------------------------------------------------


def main() -> None:
    st.title("📊 hl-vault — Hyperliquid vault ranker")
    st.caption(
        "Snapshot-relative percentile scoring · "
        "Survivorship-biased (closed vaults vanish from the API) · "
        "Equity returns derived flow-aware from pnlHistory deltas, not raw NAV %"
    )

    profile, include_tags, exclude_tags, refresh_api, fetch_exposure = _sidebar_controls()

    # API refresh happens BEFORE the cache is read so the rest of the page
    # renders against the freshly downloaded data without an extra rerun.
    if refresh_api:
        _run_api_refresh(include_exposure=fetch_exposure)
        _refresh_cache()
        st.toast("Cache refreshed — re-running with new data.", icon="✅")

    if not DATA_DIR.exists() or not (DATA_DIR / "vaults_summary.json").exists():
        st.error(
            "No cached data found. Click **🔄 Refresh** in the sidebar to populate."
        )
        st.stop()

    all_metrics = _load_all_metrics(str(DATA_DIR), fetch_exposure)
    universe = _load_universe_counts(str(DATA_DIR))
    # Pre-filter by TVL gate so the rank ↔ pre-filter universes match exactly
    filtered = [m for m in all_metrics if m.tvl >= profile.gates.min_tvl_usd]
    if include_tags:
        filtered = [m for m in filtered if any(t in m.tags for t in include_tags)]
    if exclude_tags:
        filtered = [m for m in filtered if not any(t in m.tags for t in exclude_tags)]

    ranked, rejections = rank_with_profile(filtered, profile)

    st.subheader(f"Preset: `{profile.name}`")
    _render_vault_funnel(
        total_in_api=universe["total"],
        active_non_hlp=universe["active_non_hlp"],
        candidate_set=len(filtered),
        survived=len(ranked),
        rejections=rejections,
    )
    _render_scoring_explainer(profile)
    _render_tag_definitions()

    tabs = st.tabs(["🏆 Rankings", "📈 Distribution", "🔍 Per-vault"])

    with tabs[0]:
        st.caption(
            f"{len(ranked)} vaults ranked by composite percentile score. "
            "Sort any column. CAGR / DD / win rate are stored as fractions and displayed as percent."
        )
        if fetch_exposure:
            _render_missing_exposure_action(ranked)
        _render_ranked_table(ranked, show_exposure=fetch_exposure)

    with tabs[1]:
        st.caption(
            "Distribution stats across the current candidate set (after TVL pre-filter + tag filters, "
            "BEFORE quality gates). Use this to recalibrate gate thresholds."
        )
        _render_distribution(filtered)

    with tabs[2]:
        _render_vault_detail(filtered, show_exposure=fetch_exposure)


if __name__ == "__main__":
    main()
