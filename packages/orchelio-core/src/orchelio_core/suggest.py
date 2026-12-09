""""Worth adding" on the wire: the shape of one suggestion the cloud sends and the daemon shows in `status`
(`GET /cloud/v1/pools/{pool}/models?installed=…`, contract §11.4).

Computing the gains needs the statistics tables, so that part lives where the tables are — on the cloud.
This module is only the type both sides agree on."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelGain:
    mid: str
    alias: str
    best_gain_pt: float
    where: str                       # "MATH/gen" etc. of the best gain
    beats: str | None                # alias of the installed model it beats there (None if nothing installed)
    per_slot: dict[str, float] = field(default_factory=dict)   # "CAT/fmt" → gain_pt (only positives)

    def to_json(self) -> dict:
        # `mid` travels too. `id` is the alias, which is what a client calls the model, but the
        # statistics key can differ (a commercial model's id carries its thinking effort:
        # claude-haiku-5-5 vs claude-haiku-5-5_medium). Without the mid the receiver cannot look the
        # model up in its own table, so it cannot tell whose model it is — and then it would suggest
        # `ollama pull` for a commercial one.
        return {"mid": self.mid, "id": self.alias, "best_gain_pt": self.best_gain_pt,
                "where": self.where, "beats": self.beats, "per_slot": dict(self.per_slot)}

    @classmethod
    def from_json(cls, d: dict) -> ModelGain:
        return cls(mid=d.get("mid") or d["id"], alias=d["id"], best_gain_pt=float(d["best_gain_pt"]),
                   where=str(d["where"]), beats=d.get("beats"), per_slot=dict(d.get("per_slot") or {}))
