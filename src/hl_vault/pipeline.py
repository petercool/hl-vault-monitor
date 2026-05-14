"""Shared data-loading + scoring pipeline used by both the CLI and the dashboard.

Keeping this in its own module means the Streamlit app and the typer CLI never
diverge on filter logic or metric derivation — they both flow through the same
functions here.
"""
from __future__ import annotations

import json
from pathlib import Path

from .categorize import tags_for
from .config import PRESETS
from .fetch import (
    DEFAULT_DATA_DIR,
    _summary_path,
    load_cached_clearinghouse,
    load_cached_details,
)
from .filters import apply_gates
from .metrics import VaultMetrics, compute_metrics_with_age
from .models import VaultDetails, VaultSummary


def load_summaries(data_dir: Path = DEFAULT_DATA_DIR) -> list[VaultSummary]:
    """Read the cached vaults_summary.json and parse into pydantic models."""
    path = _summary_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"no cached summary at {path}; run `uv run hl-vault fetch` first"
        )
    raw = json.loads(path.read_text())
    return [VaultSummary.model_validate(e) for e in raw]


def eligible_addresses(
    summaries: list[VaultSummary], *, min_tvl: float, exclude_hlp: bool
) -> list[tuple[str, int]]:
    """Pre-filter summaries before loading per-vault details.

    Returns (vault_address, createTimeMillis) pairs.
    """
    out: list[tuple[str, int]] = []
    for s in summaries:
        if s.summary.isClosed:
            continue
        if exclude_hlp and s.summary.relationship.type in ("parent", "child"):
            continue
        if s.summary.tvl < min_tvl:
            continue
        out.append((s.summary.vaultAddress, s.summary.createTimeMillis))
    return out


def load_details_from_cache(
    addresses: list[str], data_dir: Path = DEFAULT_DATA_DIR
) -> dict[str, VaultDetails]:
    """Load cached vaultDetails from the parquet cache for the given addresses.

    Silently skips addresses not in the cache.
    """
    cached_raw = load_cached_details(data_dir)
    wanted = {a.lower() for a in addresses}
    out: dict[str, VaultDetails] = {}
    for addr in wanted:
        raw = cached_raw.get(addr)
        if raw is None:
            continue
        try:
            out[addr] = VaultDetails.model_validate(raw)
        except Exception:  # noqa: BLE001
            continue
    return out


def compute_all_metrics(
    addresses_with_age: list[tuple[str, int]],
    details_map: dict[str, VaultDetails],
    *,
    clearinghouse_map: dict[str, dict] | None = None,
) -> list[VaultMetrics]:
    """Run compute_metrics_with_age + tagging over the address set.

    `clearinghouse_map`, if provided, supplies per-address clearinghouseState raw
    dicts; vaults present in the map get their net/gross exposure ratios computed.
    Missing addresses still get all the time-series metrics, just with NaN exposure.
    """
    metrics: list[VaultMetrics] = []
    for addr, create_ms in addresses_with_age:
        d = details_map.get(addr.lower())
        if d is None:
            continue
        ch_raw = None if clearinghouse_map is None else clearinghouse_map.get(addr.lower())
        m = compute_metrics_with_age(d, create_ms, clearinghouse_raw=ch_raw)
        if m is None:
            continue
        m.tags = tags_for(m)
        metrics.append(m)
    return metrics


def load_metrics(
    *,
    min_tvl_for_prefilter: float = 0.0,
    exclude_hlp: bool = True,
    data_dir: Path = DEFAULT_DATA_DIR,
    include_exposure: bool = True,
) -> list[VaultMetrics]:
    """One-call load: summary → pre-filter → details (+ optional clearinghouse) → metrics → tags."""
    summaries = load_summaries(data_dir)
    eligible = eligible_addresses(
        summaries, min_tvl=min_tvl_for_prefilter, exclude_hlp=exclude_hlp
    )
    details_map = load_details_from_cache([a for a, _ in eligible], data_dir)
    clearinghouse_map = load_cached_clearinghouse(data_dir) if include_exposure else None
    return compute_all_metrics(eligible, details_map, clearinghouse_map=clearinghouse_map)


def union_of_preset_survivors(metrics: list[VaultMetrics]) -> set[str]:
    """Set of addresses that survive at least one built-in preset's gates.

    Most of the ~3,000 active vaults are dust that fail every preset's filters,
    so this typically returns 100–500 addresses — the ones actually worth showing
    in the table across the full preset matrix. Useful for scoping expensive
    secondary fetches (like clearinghouseState exposure) to "interesting" vaults
    only, instead of the entire eligible universe.
    """
    addrs: set[str] = set()
    for preset in PRESETS.values():
        survivors, _ = apply_gates(metrics, preset.gates)
        addrs.update(m.vault_address.lower() for m in survivors)
    return addrs
