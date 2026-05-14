# Hyperliquid API — Observed Schema (probed 2026-05-13)

## 1. `GET https://stats-data.hyperliquid.xyz/Mainnet/vaults`

Returns an array of vault summary objects. **9,452 total** vaults at probe time; **3,277 not closed**; only **1 parent (HLP)** and **7 child** vaults; the rest are user-led `normal` strategy vaults.

```json
{
  "apr": 0.0,                          // float — Hyperliquid-reported APR
  "pnls": [                            // [window_name, [stringified_floats]]
    ["day",     ["0.0", "0.0", ...]],  // sparkline only, not full series
    ["week",    [...]],
    ["month",   [...]],
    ["allTime", [...]]
  ],
  "summary": {
    "name": "Snipe Trading",
    "vaultAddress": "0x00043d...",
    "leader": "0x9ab020...",
    "tvl": "0.000016",                 // STRING — cast to float
    "isClosed": true,
    "relationship": { "type": "normal" | "parent" | "child" },
    "createTimeMillis": 1736422051357
  }
}
```

**Key observation**: `pnls` is a **short sparkline** (10–14 values per window), NOT the full equity-curve time series. For real metrics we must call `vaultDetails` per vault.

**Active-vault TVL distribution** (3,269 active `normal` vaults):
- p50: **$100** (the median user vault is dust)
- p75: $340
- p90: $4,879
- p99: $359,061
- max: $9.1M

**TVL filter calibration**:
- TVL ≥ $10k → 236 vaults (recommended starting filter — manageable bulk-fetch budget)
- TVL ≥ $100k → 66 vaults

## 2. `POST https://api.hyperliquid.xyz/info` body `{"type":"vaultDetails","vaultAddress":"0x..."}`

```json
{
  "name": "...",
  "vaultAddress": "0x...",
  "leader": "0x...",
  "description": "...",
  "apr": -0.067,                       // float, can be negative
  "isClosed": false,
  "leaderFraction": 0.057,             // fraction of vault equity owned by leader
  "leaderCommission": 0.10,            // 10% profit share
  "maxDistributable": 7811862.43,      // approx total assets
  "maxWithdrawable": 0.0,
  "allowDeposits": true,
  "alwaysCloseOnWithdraw": false,
  "relationship": {
    "type": "normal" | "parent" | "child",
    "data": { "childAddresses": ["0x...", ...] }   // present iff type == "parent"
  },
  "followers": [
    { "user": "0x...", "vaultEquity": "...", "pnl": "...", "allTimePnl": "...",
      "daysFollowing": 123, "vaultEntryTime": 1700000000000, "lockupUntil": ... }
  ],
  "followerState": "...",              // not relevant for our use
  "portfolio": [                       // list of [window_name, window_object]
    ["day",         { "accountValueHistory": [[ts_ms, "av_str"], ...],
                      "pnlHistory":         [[ts_ms, "cum_pnl_str"], ...],
                      "vlm": "..." }],
    ["week",        { ... }],
    ["month",       { ... }],
    ["allTime",     { ... }],
    ["perpDay",     { ... }],            // perp-only segment
    ["perpWeek",    { ... }],
    ["perpMonth",   { ... }],
    ["perpAllTime", { ... }]
  ]
}
```

### Sampling cadence (CRITICAL)

The portfolio windows are **adaptively sampled** to ~25–90 points each, regardless of the actual time span:

| Window | n samples | Time span | Median spacing |
|---|---|---|---|
| `day` | ~25 | 24 h | ~24 min |
| `week` | ~63 | 7 d | ~110 min |
| `month` | ~46 | 30 d | ~12 h |
| `allTime` | ~45–90 | vault lifetime | adaptive, **5–14 days** for mature vaults |

**Implication**: there is **no true daily-frequency series**. We compute returns per-sample and annualize using the actual observed sample frequency:

```
effective_periods_per_year = n_samples × 365.25 / observed_days_span
annualized_vol            = std(per_sample_returns) × √effective_periods_per_year
annualized_return         = mean(per_sample_log_returns) × effective_periods_per_year
```

This adjusts naturally for variable sample rates between vaults.

### Returns derivation (flow-aware)

The values in `accountValueHistory` mix trading P&L with deposits/withdrawals. To get clean trading returns:

```
trading_pnl_t      = cum_pnl_t - cum_pnl_{t-1}      # from pnlHistory
prior_capital_t    = av_{t-1}                        # from accountValueHistory
period_return_t    = trading_pnl_t / prior_capital_t
log_return_t       = ln(1 + period_return_t)
```

**Guards**:
- `prior_capital_t < $1k` OR `< 1% of median av` → drop the observation (vault was drained-then-refilled, returns explode).
- If `Σ (period_return_t × prior_capital_t) ≠ Δ cum_pnl` within tolerance, log a flow-contamination warning for that vault.

### `tvl` source

`vaultDetails` doesn't include a separate `tvl` field — use the latest `accountValueHistory` value. The stats-data summary also carries `tvl` (as a string) for the cheaper pre-filter step.

### HLP / Protocol vaults

- `relationship.type == "parent"`: the HLP main vault (currently exactly 1).
- `relationship.type == "child"`: HLP strategy children (currently 7).
- Filter both out — they're market-making, not user strategies.

### Rate limits

- No authentication required.
- `vaultDetails` is ~48–60 KB per response, ~300 ms latency cold.
- No rate-limit errors observed during probe; we'll use concurrency ≤ 8 with `tenacity` exponential backoff as a safety belt.

## Fixtures saved

- `tests/fixtures/vaults_summary_sample.json` — first 50 entries from stats-data
- `tests/fixtures/vault_details_hypergrowth.json` — user-led perp vault, ~252 days old
- `tests/fixtures/vault_details_hlp.json` — HLP parent, ~1,098 days old (3 years)
