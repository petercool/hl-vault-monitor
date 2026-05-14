"""High-level fetch orchestration backed by parquet caches for vault details + clearinghouseState."""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .client import HyperliquidClient
from .models import VaultDetails, VaultSummary

log = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")
DETAILS_PARQUET_NAME = "vault_details.parquet"
CLEARINGHOUSE_PARQUET_NAME = "vault_clearinghouse.parquet"
PARQUET_COLUMNS = ("vault_address", "raw_json", "fetched_at_ms")


def _summary_path(data_dir: Path) -> Path:
    return data_dir / "vaults_summary.json"


def _details_parquet_path(data_dir: Path) -> Path:
    return data_dir / DETAILS_PARQUET_NAME


def _clearinghouse_parquet_path(data_dir: Path) -> Path:
    return data_dir / CLEARINGHOUSE_PARQUET_NAME


def _ensure_dirs(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)


# ---------- generic parquet helpers ---------------------------------------


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in PARQUET_COLUMNS})


def _read_kv_parquet(path: Path) -> pd.DataFrame:
    """Return a `(vault_address, raw_json, fetched_at_ms)` DataFrame, empty if missing."""
    if not path.exists():
        return _empty_frame()
    df = pd.read_parquet(path)
    if not df.empty:
        df["vault_address"] = df["vault_address"].str.lower()
    return df


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write to a temp file then rename — avoids leaving a half-written parquet on crash."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(path)


def _merge_rows_into_kv_parquet(path: Path, new_rows: list[dict]) -> int:
    """Upsert `new_rows` (keyed by vault_address) into the parquet. Returns total row count."""
    if not new_rows:
        return _read_kv_parquet(path).shape[0]
    new_df = pd.DataFrame(new_rows, columns=list(PARQUET_COLUMNS))
    new_df["vault_address"] = new_df["vault_address"].str.lower()
    existing = _read_kv_parquet(path)
    if not existing.empty:
        existing = existing[~existing["vault_address"].isin(new_df["vault_address"])]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    _atomic_write_parquet(combined, path)
    return len(combined)


def _drop_kv_rows_not_in(path: Path, keep_addresses: set[str]) -> int:
    df = _read_kv_parquet(path)
    if df.empty:
        return 0
    keep_lower = {a.lower() for a in keep_addresses}
    keep_mask = df["vault_address"].isin(keep_lower)
    dropped = int((~keep_mask).sum())
    if dropped:
        _atomic_write_parquet(df[keep_mask].reset_index(drop=True), path)
    return dropped


def _kv_freshness_map(path: Path) -> dict[str, int]:
    df = _read_kv_parquet(path)
    if df.empty:
        return {}
    return dict(zip(df["vault_address"], df["fetched_at_ms"].astype(int), strict=False))


def _kv_load_raw(path: Path) -> dict[str, dict]:
    df = _read_kv_parquet(path)
    if df.empty:
        return {}
    return {row["vault_address"]: json.loads(row["raw_json"]) for _, row in df.iterrows()}


# ---------- vault details (parquet) ---------------------------------------


def read_details_parquet(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    _migrate_legacy_json_to_parquet_if_needed(data_dir)
    return _read_kv_parquet(_details_parquet_path(data_dir))


def merge_into_details_parquet(data_dir: Path, new_rows: list[dict]) -> int:
    _ensure_dirs(data_dir)
    return _merge_rows_into_kv_parquet(_details_parquet_path(data_dir), new_rows)


def drop_details_not_in(data_dir: Path, keep_addresses: set[str]) -> int:
    return _drop_kv_rows_not_in(_details_parquet_path(data_dir), keep_addresses)


def details_freshness_map(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, int]:
    return _kv_freshness_map(_details_parquet_path(data_dir))


def load_cached_details(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, dict]:
    _migrate_legacy_json_to_parquet_if_needed(data_dir)
    return _kv_load_raw(_details_parquet_path(data_dir))


def _migrate_legacy_json_to_parquet_if_needed(data_dir: Path) -> None:
    """One-shot: if the old `data/details/*.json` layout exists but no parquet does, migrate."""
    parquet_path = _details_parquet_path(data_dir)
    legacy_dir = data_dir / "details"
    if parquet_path.exists() or not legacy_dir.exists():
        return

    legacy_files = list(legacy_dir.glob("*.json"))
    if not legacy_files:
        return

    log.info("Migrating %d legacy JSON files into %s", len(legacy_files), parquet_path.name)
    rows: list[dict] = []
    for f in legacy_files:
        try:
            raw = json.loads(f.read_text())
            rows.append(
                {
                    "vault_address": f.stem.lower(),
                    "raw_json": json.dumps(raw),
                    "fetched_at_ms": int(f.stat().st_mtime * 1000),
                }
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("migration: skipped %s (%s)", f.name, exc)

    if rows:
        df = pd.DataFrame(rows, columns=list(PARQUET_COLUMNS))
        _atomic_write_parquet(df, parquet_path)
        log.info("Migrated %d vaults to parquet. Removing legacy directory.", len(rows))
        shutil.rmtree(legacy_dir, ignore_errors=True)


# ---------- vault clearinghouse state (parquet) ---------------------------


def merge_into_clearinghouse_parquet(data_dir: Path, new_rows: list[dict]) -> int:
    _ensure_dirs(data_dir)
    return _merge_rows_into_kv_parquet(_clearinghouse_parquet_path(data_dir), new_rows)


def drop_clearinghouse_not_in(data_dir: Path, keep_addresses: set[str]) -> int:
    return _drop_kv_rows_not_in(_clearinghouse_parquet_path(data_dir), keep_addresses)


def clearinghouse_freshness_map(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, int]:
    return _kv_freshness_map(_clearinghouse_parquet_path(data_dir))


def load_cached_clearinghouse(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, dict]:
    return _kv_load_raw(_clearinghouse_parquet_path(data_dir))


# ---------- summary fetch (unchanged: still JSON, single file) -------------


async def fetch_summary(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    force: bool = False,
    client: HyperliquidClient | None = None,
) -> list[VaultSummary]:
    """Fetch the vault summary list, caching the raw JSON on disk."""
    _ensure_dirs(data_dir)
    cache_path = _summary_path(data_dir)
    if cache_path.exists() and not force:
        raw = json.loads(cache_path.read_text())
    else:
        owns_client = client is None
        client = client or HyperliquidClient()
        try:
            raw = await client.fetch_vaults_summary()
        finally:
            if owns_client:
                await client.__aexit__(None, None, None)
        cache_path.write_text(json.dumps(raw))

    return [VaultSummary.model_validate(entry) for entry in raw]


# ---------- generic batch fetch -------------------------------------------


async def _fetch_batch(
    addresses: Iterable[str],
    *,
    fetch_one: Callable[[HyperliquidClient, str], Awaitable[dict]],
    merge_to_parquet: Callable[[list[dict]], int],
    progress_label: str,
    concurrency: int,
    client: HyperliquidClient | None,
    show_progress: bool,
    progress_callback: Callable[[int, int], None] | None,
    checkpoint_every: int,
) -> tuple[dict[str, dict], list[tuple[str, str]]]:
    """Run a batch of address-keyed fetches with cooperative concurrency + checkpointed writes."""
    addresses = [a.lower() for a in addresses]
    total = len(addresses)

    owns_client = client is None
    client = client or HyperliquidClient(concurrency=concurrency)

    results: dict[str, dict] = {}
    failures: list[tuple[str, str]] = []
    pending_rows: list[dict] = []
    rows_lock = asyncio.Lock()

    async def _flush_locked() -> None:
        if not pending_rows:
            return
        rows_to_write = list(pending_rows)
        pending_rows.clear()
        await asyncio.to_thread(merge_to_parquet, rows_to_write)

    async def _one(addr: str) -> None:
        try:
            raw = await fetch_one(client, addr)
            results[addr] = raw
            async with rows_lock:
                pending_rows.append(
                    {
                        "vault_address": addr,
                        "raw_json": json.dumps(raw),
                        "fetched_at_ms": int(time.time() * 1000),
                    }
                )
                if len(pending_rows) >= checkpoint_every:
                    await _flush_locked()
        except Exception as exc:  # noqa: BLE001
            failures.append((addr, str(exc)))
            log.warning("%s fetch failed for %s: %s", progress_label, addr, exc)

    completed = 0

    def _tick() -> None:
        nonlocal completed
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, total)

    try:
        if show_progress:
            with Progress(
                TextColumn(f"[bold blue]Fetching {progress_label}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("•"),
                TimeElapsedColumn(),
                TextColumn("•"),
                TimeRemainingColumn(),
            ) as progress:
                task = progress.add_task("fetch", total=total)

                async def _tracked(addr: str) -> None:
                    await _one(addr)
                    progress.advance(task)
                    _tick()

                await asyncio.gather(*(_tracked(a) for a in addresses))
        elif progress_callback is not None:

            async def _cb_tracked(addr: str) -> None:
                await _one(addr)
                _tick()

            await asyncio.gather(*(_cb_tracked(a) for a in addresses))
        else:
            await asyncio.gather(*(_one(a) for a in addresses))
    finally:
        if owns_client:
            await client.__aexit__(None, None, None)
        async with rows_lock:
            await _flush_locked()

    if failures:
        log.warning("%d / %d %s fetches failed", len(failures), total, progress_label)
    return results, failures


# ---------- public batch fetchers -----------------------------------------


async def fetch_details_batch(
    addresses: Iterable[str],
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    force: bool = False,
    concurrency: int = 4,
    client: HyperliquidClient | None = None,
    show_progress: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
    checkpoint_every: int = 100,
) -> dict[str, VaultDetails]:
    """Fetch many vaultDetails in parallel; merge results into the parquet cache."""
    _ensure_dirs(data_dir)
    addresses_lower = [a.lower() for a in addresses]

    # Hot-path: serve from cache if not forcing.
    if not force:
        cached = load_cached_details(data_dir)
        out: dict[str, VaultDetails] = {}
        misses: list[str] = []
        for addr in addresses_lower:
            raw = cached.get(addr)
            if raw is None:
                misses.append(addr)
                continue
            try:
                out[addr] = VaultDetails.model_validate(raw)
            except Exception as exc:  # noqa: BLE001 — fall back to refetch
                log.warning("cached details for %s failed validation, refetching: %s", addr, exc)
                misses.append(addr)
        if not misses:
            return out
        addresses_to_fetch = misses
    else:
        addresses_to_fetch = list(addresses_lower)
        out = {}

    raw_results, _failures = await _fetch_batch(
        addresses_to_fetch,
        fetch_one=lambda c, a: c.fetch_vault_details(a),
        merge_to_parquet=lambda rows: merge_into_details_parquet(data_dir, rows),
        progress_label="vault details",
        concurrency=concurrency,
        client=client,
        show_progress=show_progress,
        progress_callback=progress_callback,
        checkpoint_every=checkpoint_every,
    )
    for addr, raw in raw_results.items():
        try:
            out[addr] = VaultDetails.model_validate(raw)
        except Exception as exc:  # noqa: BLE001
            log.warning("freshly-fetched details for %s failed validation: %s", addr, exc)
    return out


async def fetch_clearinghouse_batch(
    addresses: Iterable[str],
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    force: bool = False,
    concurrency: int = 4,
    client: HyperliquidClient | None = None,
    show_progress: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
    checkpoint_every: int = 100,
) -> dict[str, dict[str, Any]]:
    """Fetch many clearinghouseState snapshots in parallel; merge into the parquet cache."""
    _ensure_dirs(data_dir)
    addresses_lower = [a.lower() for a in addresses]

    if not force:
        cached = load_cached_clearinghouse(data_dir)
        out: dict[str, dict] = {a: cached[a] for a in addresses_lower if a in cached}
        misses = [a for a in addresses_lower if a not in cached]
        if not misses:
            return out
        addresses_to_fetch = misses
    else:
        addresses_to_fetch = list(addresses_lower)
        out = {}

    raw_results, _failures = await _fetch_batch(
        addresses_to_fetch,
        fetch_one=lambda c, a: c.fetch_clearinghouse_state(a),
        merge_to_parquet=lambda rows: merge_into_clearinghouse_parquet(data_dir, rows),
        progress_label="clearinghouse states",
        concurrency=concurrency,
        client=client,
        show_progress=show_progress,
        progress_callback=progress_callback,
        checkpoint_every=checkpoint_every,
    )
    out.update(raw_results)
    return out
