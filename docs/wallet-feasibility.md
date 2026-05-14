# Trader-wallet ranking — feasibility note

This is **research output**, not implementation. Captures whether the same Sortino/Calmar/Ulcer ranking we apply to vaults can scale to **all Hyperliquid traders**, not just vault leaders.

## TL;DR

| Question | Answer |
|---|---|
| Can we enumerate every Hyperliquid wallet? | **No** — no public endpoint exposes the full ~1.5M-user roster. |
| Can we get per-wallet equity curves & metrics like we do for vaults? | **Yes** — `POST /info {portfolio: <wallet>}` works for arbitrary addresses, with the same `accountValueHistory` / `pnlHistory` shape as `vaultDetails`. |
| Can we run our `metrics.py` on those curves unchanged? | **Yes** — the same flow-aware derivation and observation-aware annualization work. |
| Is full-universe scanning practical? | **No** — at observed cadence (300 ms per call, 1.5M wallets) a single pass costs ~125 hours of API time even at 8× concurrency. |
| Is candidate-set scanning practical? | **Yes** — a few thousand wallets is a 5–10 minute job. |

## Why full enumeration is closed

Searched (2026-05-13):
- Official info endpoint (`https://api.hyperliquid.xyz/info`) exposes `leaderboard` only via the website route; no `topUsers` / `allUsers` JSON endpoint.
- Undocumented `stats-data.hyperliquid.xyz/Mainnet/...` exposes `/vaults`, `/total_users`, `/largest_users_by_usd_volume`, `/largest_user_trade_count` — only **rankings of top users by selected metric**, not exhaustive listings.
- The L1 node ([github.com/hyperliquid-dex/node](https://github.com/hyperliquid-dex/node)) lets you stream trade events, from which addresses can be extracted by replay — but it's a 1.4M-user enumeration cost amortized over months of history, not a one-shot lookup.

## Recommended POC approach (when we want it)

Reuse the same `client.py`, `metrics.py`, `categorize.py`, `filters.py` modules — only `fetch.py` needs a parallel `fetch_user_portfolio()` function. Candidate-set funnel:

1. **Vault leaders** (we already have these): `~240` addresses passing TVL ≥ $10k.
2. **Stats-data top traders**: `/Mainnet/largest_users_by_usd_volume` (top 1,000 or so) and `/Mainnet/largest_user_trade_count` (top 1,000 or so). Combined unique ≈ 1,500.
3. **External leaderboards** (optional, for cross-validation):
   - [hypertracker.io](https://hypertracker.io/) — claims 1.6M wallets pre-processed with PnL/ROI/win rate. Paid tiers $0–$1,999/mo with webhook delivery.
   - [Nansen Hyperliquid leaderboard](https://docs.nansen.ai/api/hyperliquid/hyperliquid-leaderboard) — paginated, filterable.
   - [ASXN HyperScreener](https://hyperscreener.asxn.xyz/) — UI-only, would require scraping.
4. **Apply same metrics + scoring**, plus wallet-specific filters:
   - Min equity (≥ $10k via `clearinghouseState.marginUsed`).
   - Min trade count (≥ 100 via `userFills` count).
   - Min trading days (≥ 60 via earliest fill timestamp).

Expected cost: **~5–10 minutes** for full pipeline on a 1,500-wallet candidate set at 8× concurrency.

## Difference from vault analysis (important)

- **No leader-alignment proxy**: there's no `leaderFraction` for individual wallets. Drop that weight from the composite, redistribute to Sortino / consistency.
- **No follower count, no commission**: drop those columns from the output table.
- **Portfolio reset risk**: an individual wallet can be funded/withdrawn arbitrarily and may run multiple strategies. Our flow-invariant return calculation still works, but interpretability suffers — a wallet flipping between "MM" and "trend" months could look smooth in aggregate while being two different strategies in series. Tag as "regime-shift" via the existing recent/full Sharpe ratio.
- **Survivorship bias is worse**: wallets that blew up don't appear in *any* current leaderboard, so the candidate set is even more biased toward winners than vaults.
- **Privacy / labeling**: addresses are pseudonymous. Cross-referencing labels (whale, smart-money, ENS) requires Nansen/Arkham — out of POC scope.

## Recommendation

When we want this:

1. Add `fetch.fetch_user_portfolio(address)` (calls `POST /info {type: "portfolio", user: addr}`).
2. Add `cli` command `rank-wallets [--source vault-leaders|stats-data|file <addrs.txt>]`.
3. Reuse the rest of the pipeline.

Until then, **stick with the vault ranking** — it's the cleanest dataset (named strategies, leader skin in game, defined fees) and the highest signal:noise per API call. Trader-wallet ranking is a strictly larger and noisier problem with the same analytical core.
