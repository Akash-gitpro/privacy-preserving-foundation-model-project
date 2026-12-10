"""One record type for every step 6 warning, written to ``runs/events.jsonl`` like the fall alerts."""

from __future__ import annotations

from dataclasses import dataclass, field

UNSTEADY, BED_SIT_UP, BED_EXIT = "unsteady", "bed_sit_up", "bed_exit"


@dataclass
class RiskEvent:
    type: str  # unsteady | bed_sit_up | bed_exit
    key: int  # track id, or -1 for a zone-level event (bed exits are tracked per bed, not per id)
    t: float
    priority: str
    reason: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        extra = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.extra.items()}
        return {"kind": "warning", "type": self.type, "key": self.key, "t": self.t, "priority": self.priority,
                "reason": self.reason} | extra
