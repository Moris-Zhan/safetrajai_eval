"""Sequence naming: legacy `<camera> <place>_<timestamp>_<duration>_<segment>` -> `<camera>_<timestamp>_<duration>_<segment>`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_LEGACY_PATTERN = re.compile(
    r"^(?P<camera>[A-Za-z0-9-]+?)(?: (?P<place>.+?))?_(?P<timestamp>\d{14})_(?P<duration>\d+s)_(?P<segment>\d+)$"
)


@dataclass(frozen=True)
class SequenceName:
    legacy: str
    camera_id: str
    place: str
    timestamp: str
    duration: str
    segment: int

    @property
    def new(self) -> str:
        return f"{self.camera_id}_{self.timestamp}_{self.duration}_{self.segment}"


def parse_legacy_name(name: str) -> SequenceName:
    match = _LEGACY_PATTERN.match(name)
    if match is None:
        raise ValueError(f"sequence name does not match the expected pattern: {name!r}")
    return SequenceName(
        legacy=name,
        camera_id=match["camera"],
        place=match["place"] or "",
        timestamp=match["timestamp"],
        duration=match["duration"],
        segment=int(match["segment"]),
    )


def find_name_conflicts(names: Sequence[SequenceName]) -> dict[str, list[str]]:
    byNew: dict[str, list[str]] = {}
    for name in names:
        byNew.setdefault(name.new, []).append(name.legacy)
    return {new: legacies for new, legacies in byNew.items() if len(legacies) > 1}
