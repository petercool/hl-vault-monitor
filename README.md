# hl-vault-monitor

Risk-adjusted, consistency-aware ranking of Hyperliquid trading vaults. Streamlit dashboard + CLI, backed by a local parquet cache.

Pulls every active non-HLP vault from Hyperliquid (~3,300), computes 20+ metrics from each equity curve, then ranks them by a configurable composite score. Optionally pulls live position data to surface net/gross exposure ratios.

---

## Quick start

```bash
uv sync                                       # install deps
uv run streamlit run dashboard/app.py         # launch the UI
```

Open the URL Streamlit prints. First visit: click the red **Refresh** button in the sidebar — the initial backfill takes ~5–15 minutes (rate-limited by the Hyperliquid API). Subsequent refreshes complete in seconds because the cache only re-fetches what's actually stale.

---

## For traders

### 1. Pick a preset

Each preset is a different risk profile — they share the same scoring formula but apply different filter gates.

| Preset | Min TVL | Min age | Min Sortino | Max DD floor | Best for |
|---|---|---|---|---|---|
| **Conservative** | $500k | 180d | 2.0 | −15% | Steady compounders only |
| **Strict** | $250k | 120d | 1.0 | −25% | Investable shortlist |
| **Balanced** *(default)* | $10k | 60d | — | — | Surveying the universe |
| **Aggressive** | $5k | 30d | — | — | Finding raw upside, gates off |
| **Custom** | adjustable | adjustable | adjustable | adjustable | Power-user tuning |

Each preset also defaults to excluding `untested-downside` and `smoothed-suspect` tags on the conservative side (see Tags below).

### 2. Read the rankings table

Each row shows one vault. Key columns:

| Column | Meaning |
|---|---|
| `#` | Position in the current ranking |
| `Composite` | Snapshot-relative percentile score, `0.000` to `1.000`. Higher is better |
| `name`, `open ↗` | Vault name + direct link to `app.hyperliquid.xyz` |
| `CAGR %` | Annualized return (geometric, flow-adjusted) |
| `maxDD %` | Worst peak-to-trough drawdown |
| `Sortino` | Annualized return ÷ downside vol |
| `Calmar` | CAGR ÷ \|max DD\| |
| `Ulcer` | √mean(drawdown²) — depth × duration of drawdowns |
| `R²` | Linearity of equity curve (0 = noisy, 1 = exponential) |
| `autocorr` | Lag-1 autocorrelation of returns; high values flag smoothed marks |
| `win %` | Fraction of return-periods that were positive |
| `TVL $` | Current account value |
| `age d` | Vault age in days |
| `ldrFrac` | Operator's share of vault equity (skin in the game) |
| `Net exp %` | \|directional bet\| / TVL — 0 = market-neutral |
| `Gross exp %` | Total notional / TVL — 100 = 1×, 500 = 5× leverage |
| `tags` | Advisory labels (see below) |

Click any column header to sort. Click **open ↗** to jump to the live Hyperliquid page.

### 3. Understand the composite score

For each filter-surviving vault, every metric is **winsorized at [p5, p95]**, then **percentile-ranked within the surviving set**, then a **weighted sum** is taken. Result is bounded `[0, 1]` and means "top X% of surviving candidates on this weighted blend."

Default weights (visible in the **Composite scoring formula** expander in the UI):

- Sortino 30% · Calmar 20% · Ulcer (inverted) 15% · Linearity R² 10% · Win rate 5% · Maturity prior 10% · Leader alignment 10%

**Important caveat:** scores are *snapshot-relative*. A 0.85 in Strict (~7 survivors) is **not** comparable to a 0.85 in Balanced (~100 survivors). Use scores to rank within the current view, not across runs.

### 4. Tag glossary

Tags are advisory labels — they never affect the score, but they help you filter or skip suspicious vaults.

| Tag | What it means |
|---|---|
| `leader-aligned` | Operator holds >20% of vault equity — incentives aligned |
| `young` | <90 days of history — metrics are noisy |
| `mm-like` | Smooth equity, low vol, high autocorr — MM/delta-neutral *or* marked-to-model |
| `trend` | Bursty PnL, fat left tail, sub-50% win rate — trend-follower signature |
| `copy-farm` | Large TVL, <1% leader stake — followers chasing past performance |
| `smoothed-suspect` | Lag-1 autocorr >0.5 — likely marked-to-model, inflates Sharpe |
| `fat-left-tail` | Skew < −2 — "picking up pennies in front of a steamroller" |
| `untested-downside` | Sortino >20 with no real drawdown — vault hasn't been stressed |
| `deteriorating` | Recent Sharpe < 20% of long-run — edge is fading |
| `regime-shift` | Recent Sharpe > 5× long-run — small-sample fluke or new edge |

Default exclusions for Strict and Conservative: `untested-downside`, `smoothed-suspect`.

### 5. Exposure data (optional)

When the **Fetch exposure data** checkbox is on (default), the dashboard pulls each vault's current position snapshot in a second pass. Two columns appear:

- **Net exp %** = `|Σ sign(szi)·positionValue| / accountValue` → directional bet
- **Gross exp %** = `Σ positionValue / accountValue` → effective leverage

**Optimization:** the second pass only fetches vaults that survive at least one built-in preset (~150–300 vs ~3,300). Custom-preset vaults outside that union show a **"Fetch N missing"** button that does a tiny just-in-time fetch.

If you hit rate-limit issues, **uncheck the box and Refresh** — the rest of the dashboard works exactly the same, just without exposure columns.

### 6. The Refresh flow

One button. Each click does:

1. Re-fetch the vault summary list (~10s, single bulk endpoint)
2. **Drop disappeared vaults** from cache (no stale rows)
3. Re-fetch vault details only for: **(a)** never-cached vaults, or **(b)** cache >1h old. Everything else is reused.
4. *(If toggle on)* Same smart logic for position snapshots, scoped to preset survivors

Status text shows the live breakdown: `new=X, stale=Y, fresh=Z, dropped=N` so you can see exactly what's being fetched.

### 7. Caveats

- **Survivorship bias.** The Hyperliquid API only returns currently-listed vaults; blown-up ones disappear. Every vault you see is a winner-so-far. The maturity prior weights age × TVL to partially mitigate.
- **Snapshot-relative scoring.** See §3 above.
- **Variable sampling cadence.** Hyperliquid samples old vault history at 5–14 day intervals, not daily. The annualization factor adjusts for the *observed* cadence per vault, not a fixed `√252` or `√365`.
- **Flow-adjusted returns.** Daily returns are derived from `Δcum_pnl / prior_AV` so deposit/withdrawal flows don't contaminate Sharpe. Naive `AV.pct_change()` would mix capital flows with trading P&L.
- **HLP excluded.** Hyperliquidity Provider (the protocol's own market-making vault) and its child vaults are filtered out — they're protocol mechanics, not strategies.
- **Adaptive rate limiting.** Client starts aggressive (8 calls/sec), halves on 429, slowly recovers on success. No tuning required.

---

## CLI

For scripted / batch use:

```bash
uv run hl-vault fetch                              # populate / top up cache
uv run hl-vault rank --preset strict --top 20     # print ranked table
uv run hl-vault rank --preset balanced --export rankings.csv
uv run hl-vault distribution                       # metric percentiles across the universe
uv run hl-vault inspect 0x<address>                # full per-vault breakdown
uv run hl-vault --help                             # all options
```

`hl-vault rank` accepts `--include-tag` and `--exclude-tag` (repeatable) for tag-based filtering.

---

## For developers

### Project layout

```
src/hl_vault/
├── client.py        # async httpx + AIMD-adaptive token bucket + tenacity retry
├── fetch.py         # parquet caches + smart batch fetchers (details + clearinghouse)
├── models.py        # Pydantic schemas for vault summary + details
├── metrics.py       # equity-curve → metric table; exposure ratios
├── categorize.py    # heuristic strategy tags
├── filters.py       # gate filters + winsorize/percentile/weighted-sum scoring
├── config.py        # preset definitions + scoring weights
├── pipeline.py      # shared pipeline (CLI + dashboard converge here)
└── cli.py           # typer CLI

dashboard/app.py     # Streamlit UI
tests/               # 21 tests — synthetic curves + real API fixtures
docs/
├── api-schema.md            # observed Hyperliquid response shapes + sampling notes
└── wallet-feasibility.md    # writeup on extending to trader wallets
```

### Architecture notes

- **Caches** live in `./data/` (gitignored), atomic writes:
  - `vaults_summary.json` — full summary list, refreshed every cycle
  - `vault_details.parquet` — address-keyed, columns `(vault_address, raw_json, fetched_at_ms)`
  - `vault_clearinghouse.parquet` — same shape, current positions
- **Smart refresh** is `drop_disappeared → skip_fresh → fetch_new_or_stale`, all keyed by `fetched_at_ms` per row. Default staleness: 1 hour.
- **AIMD rate limiter** (`AsyncTokenBucket`): multiplicative decrease on 429 (halve, floor 0.5/s), additive increase on sustained success (+0.25/s every 30 successes, cap 12/s). No need to know the real API limit upfront — it auto-tunes.
- **Scoring pipeline**: `winsorize [p5, p95] → percentile_rank → weighted_sum`. Bounded `[0, 1]`, robust to outliers.
- **Time-aware annualization** in `metrics.py`: `effective_periods_per_year = n_obs × 365.25 / observed_days_span`. Handles Hyperliquid's variable sampling cadence without assuming daily data.

### Extending

**Add a new metric:**
1. Add field to `VaultMetrics` dataclass in `metrics.py`
2. Compute it inside `compute_metrics()`
3. *(Optional)* expose it as a score component — add to `_COMPONENT_EXTRACTORS` in `filters.py` and a weight in `ScoringWeights` in `config.py`

**Add a new tag:** edit `categorize.tags_for(m)` — return a label when the condition matches.

**Add a new preset:** edit the `PRESETS` dict in `config.py` with a new `RiskProfile(gates=..., weights=...)`.

**Tweak rate-limit defaults:** see the constants at the top of `client.py` (`DEFAULT_INITIAL_RATE`, `DEFAULT_BURST`, `DEFAULT_MIN_RATE`, `DEFAULT_MAX_RATE`).

### Testing

```bash
uv run pytest -v                          # 21 tests; synthetic + fixture-based
uv run ruff check src dashboard tests
```

Test fixtures in `tests/fixtures/` are real captured Hyperliquid responses — use these for regression testing without hitting the live API.

### API endpoints

- `GET https://stats-data.hyperliquid.xyz/Mainnet/vaults` — full vault list (single ~14 MB bulk call)
- `POST https://api.hyperliquid.xyz/info` with body `{"type":"vaultDetails","vaultAddress":"0x..."}` — per-vault portfolio + leader fields
- `POST https://api.hyperliquid.xyz/info` with body `{"type":"clearinghouseState","user":"0x..."}` — per-vault current positions

See `docs/api-schema.md` for the observed response shapes, field-by-field notes, and sampling-cadence caveats.

---

## License

See [`LICENSE`](./LICENSE).
