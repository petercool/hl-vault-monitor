"""hl-vault CLI."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .categorize import tags_for
from .config import PRESETS
from .fetch import (
    DEFAULT_DATA_DIR,
    _summary_path,
    fetch_details_batch,
    fetch_summary,
    load_cached_details,
)
from .filters import (
    distribution_summary,
    rank_with_profile,
)
from .metrics import VaultMetrics, compute_metrics_with_age
from .models import VaultDetails
from .pipeline import (
    compute_all_metrics,
    eligible_addresses,
    load_details_from_cache,
    load_summaries,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Rank Hyperliquid vaults by risk-adjusted, consistent performance.",
)
console = Console()


def _format_pct(x: float) -> str:
    return f"{x*100:.1f}%" if x == x else "—"  # NaN check via x==x


def _format_money(x: float) -> str:
    if x != x:
        return "—"
    if abs(x) >= 1_000_000:
        return f"${x/1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"${x/1_000:.0f}k"
    return f"${x:.0f}"


def _format_float(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}" if x == x else "—"


_PCT_METRICS = {"cagr", "vol_annualized", "max_drawdown", "win_rate", "leader_fraction"}
_MONEY_METRICS = {"tvl"}
_INT_METRICS = {"age_days", "n_obs"}


def _format_stat(metric_name: str, col: str, v: float) -> str:
    """Format one cell of the distribution table given (metric_name, stat_col, value)."""
    if v != v:  # NaN
        return "—"
    if col == "count":
        return f"{int(v)}"
    if metric_name in _MONEY_METRICS:
        return _format_money(v)
    if metric_name in _PCT_METRICS:
        return _format_pct(v)
    if metric_name in _INT_METRICS:
        return f"{v:.0f}"
    return _format_float(v)


def _print_distribution(metrics: list[VaultMetrics], title: str) -> None:
    df = distribution_summary(metrics)
    if df.empty:
        console.print(f"[yellow]No data for {title}[/yellow]")
        return
    table = Table(title=f"{title}  (n={len(metrics)})", show_lines=False)
    table.add_column("metric", style="cyan")
    for col in ("count", "min", "10%", "50%", "90%", "max"):
        table.add_column(col, justify="right")
    for metric_name, row in df.iterrows():
        cells = [metric_name]
        for col in ("count", "min", "10%", "50%", "90%", "max"):
            cells.append(_format_stat(metric_name, col, row[col]))
        table.add_row(*cells)
    console.print(table)


# ---------- commands --------------------------------------------------------


@app.command()
def version() -> None:
    """Print package version."""
    from hl_vault import __version__

    typer.echo(__version__)


@app.command()
def fetch(
    force: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
    min_tvl: Annotated[float, typer.Option(help="TVL floor for the bulk-details fetch.")] = 10_000.0,
    concurrency: Annotated[int, typer.Option(help="Parallel vaultDetails requests.")] = 8,
    data_dir: Annotated[Path, typer.Option()] = DEFAULT_DATA_DIR,
) -> None:
    """Fetch vault summary + per-vault details into the on-disk cache."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    async def _run() -> None:
        summaries = await fetch_summary(data_dir=data_dir, force=force)
        console.print(f"summary: {len(summaries)} vaults total")
        eligible = eligible_addresses(summaries, min_tvl=min_tvl, exclude_hlp=True)
        console.print(
            f"eligible for details fetch (active, normal, TVL≥${min_tvl:,.0f}): {len(eligible)}"
        )
        await fetch_details_batch(
            [a for a, _ in eligible],
            data_dir=data_dir,
            force=force,
            concurrency=concurrency,
        )
        console.print(f"[green]done.[/green] cache at {data_dir.resolve()}")

    asyncio.run(_run())


@app.command()
def distribution(
    min_tvl: Annotated[float, typer.Option(help="TVL floor for the pre-filter.")] = 10_000.0,
    data_dir: Annotated[Path, typer.Option()] = DEFAULT_DATA_DIR,
) -> None:
    """Show metric distribution across the full pre-filter universe.

    Use this to inform tightening of the Balanced preset gates.
    """
    summaries = load_summaries(data_dir)
    eligible = eligible_addresses(summaries, min_tvl=min_tvl, exclude_hlp=True)
    details_map = load_details_from_cache([a for a, _ in eligible], data_dir)
    console.print(f"loaded {len(details_map)} cached details (of {len(eligible)} eligible)")
    metrics = compute_all_metrics(eligible, details_map)
    _print_distribution(metrics, "Pre-filter universe distribution")


@app.command()
def rank(
    preset: Annotated[str, typer.Option(help="Risk profile: conservative | balanced | aggressive")] = "balanced",
    top: Annotated[int, typer.Option(help="Number of vaults to show.")] = 20,
    min_tvl: Annotated[float, typer.Option(help="TVL floor for the pre-filter.")] = 10_000.0,
    include_tag: Annotated[list[str] | None, typer.Option("--include-tag", help="Only vaults with this tag.")] = None,
    exclude_tag: Annotated[list[str] | None, typer.Option("--exclude-tag", help="Drop vaults with this tag.")] = None,
    export: Annotated[Path | None, typer.Option(help="Optional CSV path to write the full ranked table.")] = None,
    data_dir: Annotated[Path, typer.Option()] = DEFAULT_DATA_DIR,
) -> None:
    """Rank filtered vaults by composite score."""
    if preset not in PRESETS:
        raise typer.BadParameter(f"unknown preset '{preset}'. options: {list(PRESETS)}")
    profile = PRESETS[preset]

    summaries = load_summaries(data_dir)
    eligible = eligible_addresses(
        summaries, min_tvl=min_tvl, exclude_hlp=profile.gates.exclude_hlp_family
    )
    details_map = load_details_from_cache([a for a, _ in eligible], data_dir)
    metrics = compute_all_metrics(eligible, details_map)

    if include_tag:
        metrics = [m for m in metrics if any(t in m.tags for t in include_tag)]
    if exclude_tag:
        metrics = [m for m in metrics if not any(t in m.tags for t in exclude_tag)]

    _print_distribution(metrics, f"Pre-gate distribution ({preset})")

    ranked, rejections = rank_with_profile(metrics, profile)

    rej_str = ", ".join(f"{k}={v}" for k, v in sorted(rejections.items(), key=lambda x: -x[1]))
    console.print(
        Panel(
            f"[bold]Preset:[/bold] {profile.name} — {profile.description}\n"
            f"[bold]Survived gates:[/bold] {len(ranked)} of {len(metrics)}\n"
            f"[bold]Rejections:[/bold] {rej_str or '(none)'}",
            title="Filtering",
            border_style="blue",
        )
    )

    table = Table(
        title=f"Top {min(top, len(ranked))} vaults — preset '{preset}'",
        show_lines=False,
        expand=True,
    )
    table.add_column("#", style="dim", justify="right", no_wrap=True)
    table.add_column("score", justify="right", style="bold green", no_wrap=True)
    table.add_column("name", overflow="fold", min_width=18, max_width=32)
    table.add_column("CAGR", justify="right", no_wrap=True)
    table.add_column("maxDD", justify="right", no_wrap=True)
    table.add_column("Sortino", justify="right", no_wrap=True)
    table.add_column("Calmar", justify="right", no_wrap=True)
    table.add_column("TVL", justify="right", no_wrap=True)
    table.add_column("age", justify="right", no_wrap=True)
    table.add_column("tags", style="magenta", overflow="fold")

    for i, r in enumerate(ranked[:top], start=1):
        m = r.metrics
        table.add_row(
            str(i),
            f"{r.composite_score:.3f}",
            m.name,
            _format_pct(m.cagr),
            _format_pct(m.max_drawdown),
            _format_float(m.sortino),
            _format_float(m.calmar),
            _format_money(m.tvl),
            f"{m.age_days:.0f}d",
            ",".join(m.tags),
        )
    console.print(table)

    console.print(
        Panel(
            "[dim]Scores are percentile ranks within the filtered candidate set — comparable within the snapshot, not across runs. "
            "Survivorship bias: closed/blown-up vaults are excluded by Hyperliquid before we see them.[/dim]",
            border_style="dim",
        )
    )

    if export is not None:
        import pandas as pd

        rows = []
        for r in ranked:
            row = r.metrics.as_dict()
            row["composite_score"] = r.composite_score
            row.update({f"rank_{k}": v for k, v in r.component_ranks.items()})
            row["tags"] = ",".join(r.metrics.tags)
            rows.append(row)
        pd.DataFrame(rows).to_csv(export, index=False)
        console.print(f"[green]wrote {len(rows)} rows to {export}[/green]")


@app.command()
def inspect(
    vault_address: str,
    data_dir: Annotated[Path, typer.Option()] = DEFAULT_DATA_DIR,
) -> None:
    """Show full metric breakdown for one vault."""
    addr = vault_address.lower()
    cached = load_cached_details(data_dir)
    if addr not in cached:
        raise typer.BadParameter(f"no cached details for {addr}; run `hl-vault fetch` first")
    d = VaultDetails.model_validate(cached[addr])

    # Try to pull createTimeMillis from the summary cache for accurate age
    create_ms = None
    summary_path = _summary_path(data_dir)
    if summary_path.exists():
        from .models import VaultSummary

        for e in json.loads(summary_path.read_text()):
            s = VaultSummary.model_validate(e)
            if s.summary.vaultAddress.lower() == addr:
                create_ms = s.summary.createTimeMillis
                break

    m = compute_metrics_with_age(d, create_ms)
    if m is None:
        console.print("[red]insufficient data to compute metrics[/red]")
        raise typer.Exit(1)
    m.tags = tags_for(m)

    console.print(
        Panel(
            f"[bold]{m.name}[/bold]\n"
            f"address: {m.vault_address}\n"
            f"leader:  {m.leader}\n"
            f"hlp_family: {m.is_hlp_family}    tags: [magenta]{','.join(m.tags) or '(none)'}[/magenta]",
            title="Vault",
            border_style="cyan",
        )
    )

    t = Table(show_header=False, box=None)
    t.add_column("k", style="cyan")
    t.add_column("v", justify="right")
    rows = [
        ("Age (days)", f"{m.age_days:.1f}"),
        ("Observations", f"{m.n_obs}  (over {m.obs_days:.0f}d, {m.effective_periods_per_year:.1f}/yr)"),
        ("TVL", _format_money(m.tvl)),
        ("Leader fraction", f"{m.leader_fraction:.4f}"),
        ("Leader commission", f"{m.leader_commission*100:.1f}%"),
        ("Followers", str(m.follower_count)),
        ("", ""),
        ("Cumulative PnL", _format_money(m.cum_pnl_usd)),
        ("CAGR", _format_pct(m.cagr)),
        ("API APR (recent)", _format_pct(m.api_apr)),
        ("Vol (annualized)", _format_pct(m.vol_annualized)),
        ("Downside vol", _format_pct(m.downside_vol_annualized)),
        ("Max drawdown", _format_pct(m.max_drawdown)),
        ("Max DD duration", f"{m.max_drawdown_duration_days:.0f}d"),
        ("Ulcer Index", _format_float(m.ulcer_index, 3)),
        ("", ""),
        ("Sharpe", _format_float(m.sharpe)),
        ("Sortino", _format_float(m.sortino)),
        ("Calmar", _format_float(m.calmar)),
        ("Skewness", _format_float(m.skewness)),
        ("Lag-1 autocorr", _format_float(m.lag1_autocorr)),
        ("Linearity R²", _format_float(m.linearity_r_squared, 3)),
        ("Win rate", _format_pct(m.win_rate)),
        ("Longest losing streak", str(m.longest_losing_streak)),
        ("Recent/full Sharpe", _format_float(m.recent_full_sharpe_ratio)),
        ("Flow-contam warning", str(m.flow_contamination_warning)),
    ]
    for k, v in rows:
        t.add_row(k, v)
    console.print(t)


if __name__ == "__main__":
    app()
