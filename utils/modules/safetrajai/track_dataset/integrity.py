"""Duplicate and data-leakage checks that only use stat() and byte-compare of size-colliding image pairs."""

from __future__ import annotations

import filecmp
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path

from safetrajai.track_dataset.naming import SequenceName

MAX_COMPARED_PAIRS = 500


@dataclass(frozen=True)
class DuplicateReport:
    files_listed: int
    shared_inode_pairs: list[tuple[str, str]] = field(default_factory=list)
    size_collision_pairs: int = 0
    compared_pairs: int = 0
    identical_pairs: list[tuple[str, str]] = field(default_factory=list)
    truncated: bool = False


@dataclass(frozen=True)
class PairCompareReport:
    pairs: int
    identical: int
    different: list[str] = field(default_factory=list)
    only_left: list[str] = field(default_factory=list)
    only_right: list[str] = field(default_factory=list)


def compare_image_pairs(leftDir: Path, rightDir: Path) -> PairCompareReport:
    left = {path.name: path for path in sorted(Path(leftDir).glob("*.jpg"))}
    right = {path.name: path for path in sorted(Path(rightDir).glob("*.jpg"))}
    common = sorted(set(left) & set(right))
    different = [name for name in common if not filecmp.cmp(left[name], right[name], shallow=False)]
    return PairCompareReport(len(common), len(common) - len(different), different, sorted(set(left) - set(right)), sorted(set(right) - set(left)))


def find_cross_sequence_duplicates(imageDirs: Mapping[str, Path]) -> DuplicateReport:
    entries: list[tuple[str, Path, int, int]] = []
    for sequence, directory in imageDirs.items():
        for path in sorted(Path(directory).glob("*.jpg")):
            stat = os.stat(path)
            entries.append((sequence, path, stat.st_size, stat.st_ino))

    byInode: dict[int, list[tuple[str, Path]]] = {}
    bySize: dict[int, list[tuple[str, Path]]] = {}
    for sequence, path, size, inode in entries:
        byInode.setdefault(inode, []).append((sequence, path))
        bySize.setdefault(size, []).append((sequence, path))

    sharedInode = [
        (str(a[1]), str(b[1]))
        for group in byInode.values()
        for a, b in combinations(group, 2)
        if a[0] != b[0]
    ]
    candidates = [(a[1], b[1]) for group in bySize.values() for a, b in combinations(group, 2) if a[0] != b[0]]
    toCompare = candidates[:MAX_COMPARED_PAIRS]
    identical = [(str(a), str(b)) for a, b in toCompare if filecmp.cmp(a, b, shallow=False)]
    return DuplicateReport(len(entries), sharedInode, len(candidates), len(toCompare), identical, len(candidates) > MAX_COMPARED_PAIRS)


def _start(name: SequenceName) -> datetime:
    return datetime.strptime(name.timestamp, "%Y%m%d%H%M%S")


def time_relations(names: Sequence[SequenceName], windowSeconds: float) -> list[dict[str, object]]:
    """Pairs of sequences from one camera whose recording start times are within windowSeconds (possible overlap)."""
    relations: list[dict[str, object]] = []
    for a, b in combinations(sorted(names, key=lambda n: n.new), 2):
        if a.camera_id != b.camera_id:
            continue
        gap = abs((_start(a) - _start(b)).total_seconds())
        if gap < windowSeconds:
            relations.append({"a": a.new, "b": b.new, "start_gap_s": gap, "same_recording": gap == 0})
    return relations


def split_leakage(splits: Mapping[str, Sequence[str]], names: Sequence[SequenceName], windowSeconds: float) -> dict[str, object]:
    byNew = {name.new: name for name in names}
    members = {split: set(seqs) for split, seqs in splits.items()}
    shared = sorted(members.get("tune", set()) & members.get("holdout", set()))
    crossRelations = [
        relation
        for relation in time_relations(list(byNew.values()), windowSeconds)
        if any(relation["a"] in members[s1] and relation["b"] in members[s2] for s1, s2 in (("tune", "holdout"), ("holdout", "tune")) if s1 in members and s2 in members)
    ]
    return {"shared_sequences": shared, "cross_split_time_relations": crossRelations}
