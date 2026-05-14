"""Pydantic models matching observed Hyperliquid API shapes.

Schema captured in docs/api-schema.md from a 2026-05-13 probe.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RelationshipType = Literal["normal", "parent", "child"]
PortfolioWindowName = Literal[
    "day", "week", "month", "allTime", "perpDay", "perpWeek", "perpMonth", "perpAllTime"
]


class Relationship(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: RelationshipType
    data: dict | None = None  # {"childAddresses": [...]} when type == "parent"


# ---------- stats-data summary -----------------------------------------------


class VaultSummaryCore(BaseModel):
    """The `summary` field inside each stats-data entry."""

    model_config = ConfigDict(extra="allow")
    name: str
    vaultAddress: str
    leader: str
    tvl: float
    isClosed: bool
    relationship: Relationship
    createTimeMillis: int

    @field_validator("tvl", mode="before")
    @classmethod
    def _parse_tvl(cls, v: object) -> float:
        return float(v) if v is not None else 0.0


class VaultSummary(BaseModel):
    """Top-level entry from `GET stats-data.hyperliquid.xyz/Mainnet/vaults`."""

    model_config = ConfigDict(extra="allow")
    apr: float
    pnls: list  # [[window, [stringified_floats]]] — sparkline only, not used for metrics
    summary: VaultSummaryCore


# ---------- vaultDetails -----------------------------------------------------


class PortfolioWindow(BaseModel):
    """One window inside the `portfolio` array."""

    model_config = ConfigDict(extra="allow")
    accountValueHistory: list[tuple[int, float]] = Field(default_factory=list)
    pnlHistory: list[tuple[int, float]] = Field(default_factory=list)
    vlm: float = 0.0

    @field_validator("accountValueHistory", "pnlHistory", mode="before")
    @classmethod
    def _parse_series(cls, v: object) -> list[tuple[int, float]]:
        if not isinstance(v, list):
            return []
        return [(int(ts), float(val)) for ts, val in v]

    @field_validator("vlm", mode="before")
    @classmethod
    def _parse_vlm(cls, v: object) -> float:
        return float(v) if v is not None else 0.0


class VaultDetails(BaseModel):
    """Full response from `POST /info {type: vaultDetails}`."""

    model_config = ConfigDict(extra="allow")
    name: str
    vaultAddress: str
    leader: str
    description: str = ""
    apr: float
    isClosed: bool
    leaderFraction: float
    leaderCommission: float
    relationship: Relationship
    portfolio: dict[PortfolioWindowName, PortfolioWindow]
    followers: list[dict] = Field(default_factory=list)
    maxDistributable: float = 0.0
    maxWithdrawable: float = 0.0
    allowDeposits: bool = True

    @field_validator("portfolio", mode="before")
    @classmethod
    def _portfolio_pairs_to_dict(cls, v: object) -> dict:
        """API returns `portfolio` as [[name, window], ...]; flatten to a dict."""
        if isinstance(v, list):
            return {name: window for name, window in v}
        return v  # type: ignore[return-value]

    @field_validator("leaderFraction", "leaderCommission", "apr", mode="before")
    @classmethod
    def _parse_float(cls, v: object) -> float:
        return float(v) if v is not None else 0.0

    @field_validator("maxDistributable", "maxWithdrawable", mode="before")
    @classmethod
    def _parse_float_str(cls, v: object) -> float:
        return float(v) if v is not None else 0.0

    @property
    def follower_count(self) -> int:
        return len(self.followers)

    @property
    def is_hlp_family(self) -> bool:
        """HLP parent or any of its child vaults — exclude from rankings."""
        return self.relationship.type in ("parent", "child")
