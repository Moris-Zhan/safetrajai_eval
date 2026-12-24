"""Pure logic of the train-label pilot review page (finetune-plan.md section 4.4), shared by the CVAT-side scripts
(cvat_client_venv: fetch_train_pilot.py, apply_train_pilot_review.py) and sync_train_pilot_review.py (track_eval),
so it imports neither cv2 nor cvat_sdk.

A shape is {"id", "label", "xyxy", "low_conf", "conf"} as fetched from CVAT; a final box is {"label", "xyxy",
"source" (CVAT shape id, None for a box drawn on the page), "conf"}. Labels are the 6 classes plus "ignore"
(painted gray at export, labeling rules section 2 in document/detection/guide.md); "delete" is a verdict only.
"""
from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

CLASSES = ("person", "car", "scooter", "small_truck", "bus", "truck")
IGNORE = "ignore"
DELETE = "delete"
VERDICTS = CLASSES + (IGNORE, DELETE)
DUPLICATE_IGNORE_IOU = 0.5
POSTCHECK_IOU = 0.7
KEEP_BOTH = frozenset({frozenset({"scooter", "person"})})  # rider rule, as safetrajai.detection.prefill
IDLE_CAP_S = 900.0


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def default_verdicts(shapes: Sequence[Mapping], auto_ignore: bool = True) -> dict[str, str]:
    """low_conf shapes default to ignore, or to delete when they duplicate a kept (not low_conf) shape; with
    auto_ignore False (a frame already edited by a person in CVAT) every shape keeps its current label."""
    kept = [s["xyxy"] for s in shapes if not s.get("low_conf")]
    verdicts = {}
    for index, item in enumerate(shapes):
        if not auto_ignore or not item.get("low_conf"):
            verdicts[str(index)] = item["label"]
        elif any(iou(item["xyxy"], other) >= DUPLICATE_IGNORE_IOU for other in kept):
            verdicts[str(index)] = DELETE
        else:
            verdicts[str(index)] = IGNORE
    return verdicts


def final_boxes(shapes: Sequence[Mapping], answer: Mapping, auto_ignore: bool = True) -> list[dict]:
    verdicts = {**default_verdicts(shapes, auto_ignore), **answer.get("boxes", {})}
    corrections = answer.get("corrections", {})
    result = []
    for index, item in enumerate(shapes):
        verdict = verdicts[str(index)]
        if verdict != DELETE:
            result.append({"label": verdict, "xyxy": list(corrections.get(str(index), item["xyxy"])),
                           "source": item["id"], "conf": item.get("conf")})
    result += [{"label": added["label"], "xyxy": list(added["xyxy"]), "source": None, "conf": None}
               for added in answer.get("added", [])]
    return result


def _confidence(box: Mapping) -> float:
    return 1.0 if box.get("conf") is None else box["conf"]  # drawn on the page = human, wins


def postcheck(boxes: Sequence[Mapping], iou_thresh: float = POSTCHECK_IOU,
              keep_both: frozenset = KEEP_BOTH) -> tuple[list[dict], list[tuple[int, int]]]:
    """Drop ignore boxes covering a label and same-label duplicates (lower confidence goes); return the kept boxes
    and the cross-class pairs (indices into them) a person must decide."""
    dropped = {index for index, box in enumerate(boxes) if box["label"] == IGNORE and any(
        other["label"] != IGNORE and iou(box["xyxy"], other["xyxy"]) >= iou_thresh for other in boxes)}
    order = sorted(range(len(boxes)), key=lambda index: -_confidence(boxes[index]))
    for position, index in enumerate(order):
        if index in dropped:
            continue
        for other in order[position + 1:]:
            if other not in dropped and boxes[other]["label"] == boxes[index]["label"] \
                    and iou(boxes[index]["xyxy"], boxes[other]["xyxy"]) >= iou_thresh:
                dropped.add(other)
    kept = [dict(box) for index, box in enumerate(boxes) if index not in dropped]
    conflicts = [(a, b) for a in range(len(kept)) for b in range(a + 1, len(kept))
                 if IGNORE not in (kept[a]["label"], kept[b]["label"]) and kept[a]["label"] != kept[b]["label"]
                 and frozenset({kept[a]["label"], kept[b]["label"]}) not in keep_both
                 and iou(kept[a]["xyxy"], kept[b]["xyxy"]) >= iou_thresh]
    return kept, conflicts


def resolve(boxes: Sequence[Mapping], conflicts: Sequence[tuple[int, int]], choices: Mapping[str, str]) -> list[dict]:
    """choices["a-b"] is "a" (keep the first), "b" (keep the second) or "both"; an unanswered pair keeps both."""
    dropped = set()
    for a, b in conflicts:
        choice = choices.get(f"{a}-{b}", "both")
        if choice == "a":
            dropped.add(b)
        elif choice == "b":
            dropped.add(a)
    return [dict(box) for index, box in enumerate(boxes) if index not in dropped]


def _moved(a: Sequence[float], b: Sequence[float]) -> bool:
    return any(abs(x - y) > 0.05 for x, y in zip(a, b))


def change_kinds(shapes: Sequence[Mapping], final: Sequence[Mapping]) -> dict[str, int]:
    by_source = {box["source"]: box for box in final if box["source"] is not None}
    kinds: Counter = Counter()
    for item in shapes:
        box = by_source.get(item["id"])
        if box is None:
            kinds["deleted"] += 1
        elif box["label"] == IGNORE and item["label"] != IGNORE:
            kinds["to_ignore"] += 1
        elif box["label"] != item["label"]:
            kinds["relabel"] += 1
        elif _moved(box["xyxy"], item["xyxy"]):
            kinds["moved"] += 1
        else:
            kinds["kept"] += 1
    for box in final:
        if box["source"] is None:
            kinds["added_ignore" if box["label"] == IGNORE else "added"] += 1
    return dict(kinds)


def same_shapes(a: Sequence[Mapping], b: Sequence[Mapping], tol: float = 0.05) -> bool:
    """Same labels and boxes up to tol px per coordinate, order ignored (snapshots keep 2 decimals)."""
    if len(a) != len(b):
        return False
    unmatched = list(b)
    for shape in a:
        match = next((other for other in unmatched if other["label"] == shape["label"]
                      and all(abs(float(x) - float(y)) <= tol for x, y in zip(shape["xyxy"], other["xyxy"]))), None)
        if match is None:
            return False
        unmatched.remove(match)
    return True


def frame_seconds(opened: float | None, done: float) -> float | None:
    if opened is None:
        return None
    return min(done - opened, IDLE_CAP_S)


def assisted_counts(answer: Mapping) -> dict[str, int]:
    """Suggested work in an answer: auto-added boxes kept as suggested or changed, and changes applied with the
    page's P key (manual_applied); a suggested box keeps its suggestion in "orig", and auto_suggested counts the
    suggestions, so the ones the person deleted are auto_added_rejected."""
    auto = [box for box in answer.get("added", []) if box.get("auto") == "auto" and box.get("orig")]
    kept = sum(box["orig"]["label"] == box["label"] and not _moved(box["orig"]["xyxy"], box["xyxy"]) for box in auto)
    return {"auto_added_kept": kept, "auto_added_changed": len(auto) - kept,
            "auto_added_rejected": max(0, int(answer.get("auto_suggested", 0)) - len(auto)),
            "manual_applied": int(answer.get("manual_applied", 0))}


def plan_sync(frames: Sequence[Mapping], answers: Mapping[str, Mapping], choices: Mapping[str, Mapping[str, str]],
              snapshot: str, synced: set, unchanged_since: Mapping[str, set] | None = None) -> dict:
    """What a sync writes to CVAT. frames come from the current snapshot (its file name is `snapshot`); an answer
    given against an older snapshot counts only for frames unchanged since then (unchanged_since[old] = frame
    numbers), otherwise it is stale. A done frame with an unanswered cross-class overlap waits in pending_overlaps."""
    final, pending, stale = [], {}, []
    for item in frames:
        frame_id = f"f{item['frame']}"
        answer = answers.get(frame_id)
        if item["frame"] in synced or not answer or not answer.get("done"):
            continue
        if answer.get("snapshot") != snapshot and item["frame"] not in (unchanged_since or {}).get(answer.get("snapshot"), set()):
            stale.append(frame_id)
            continue
        kept, conflicts = postcheck(final_boxes(item["shapes"], answer, auto_ignore=not item["edited"]))
        chosen = choices.get(frame_id, {})
        if any(f"{a}-{b}" not in chosen for a, b in conflicts):
            pending[frame_id] = [{"key": f"{a}-{b}", "a": {k: kept[a][k] for k in ("label", "xyxy")},
                                  "b": {k: kept[b][k] for k in ("label", "xyxy")}} for a, b in conflicts]
            continue
        boxes = resolve(kept, conflicts, chosen)
        final.append({"frame": item["frame"], "image": item["image"], "part": item["part"],
                      "edited_in_cvat": item["edited"], "boxes": boxes, "shapes": len(item["shapes"]),
                      "changes": change_kinds(item["shapes"], boxes), "assisted": assisted_counts(answer),
                      "seconds": frame_seconds(answer.get("opened"), answer["done_at"]) if answer.get("done_at") else None})
    return {"final": final, "pending_overlaps": pending, "stale": stale}


def part_stats(final: Sequence[Mapping]) -> dict:
    parts: dict = {}
    for item in final:
        part = parts.setdefault(item["part"], {"frames": 0, "shapes": 0, "changes": Counter(), "seconds": [], "assisted": Counter()})
        part["frames"] += 1
        part["shapes"] += item["shapes"]
        part["changes"].update(item["changes"])
        part["assisted"].update(item.get("assisted", {}))
        if item.get("seconds") is not None:
            part["seconds"].append(item["seconds"])
    stats = {}
    for name, part in parts.items():
        changed = sum(v for k, v in part["changes"].items() if k not in ("kept", "added", "added_ignore"))
        seconds = sorted(part["seconds"])
        middle = len(seconds) // 2
        stats[name] = {
            "frames": part["frames"], "shapes": part["shapes"], "changes": dict(part["changes"]), "assisted": dict(part["assisted"]),
            "correction_rate": round(changed / part["shapes"], 4) if part["shapes"] else None,
            "correction_rate_without_ignore": round((changed - part["changes"]["to_ignore"]) / part["shapes"], 4)
            if part["shapes"] else None,
            "median_seconds_per_frame": (seconds[middle] if len(seconds) % 2 else (seconds[middle - 1] + seconds[middle]) / 2)
            if seconds else None,
            "mean_seconds_per_frame": round(sum(seconds) / len(seconds), 1) if seconds else None}
    return stats


def replace_prefill(prefill: Mapping, new_frames: Sequence[Mapping], name: str, weights: str) -> dict:
    """prefill.json with the listed frames' boxes swapped for a temporary model's prefill (part active_prelabel)."""
    frames = [dict(frame) for frame in prefill["frames"]]
    for item in new_frames:
        frame = frames[item["frame"]]
        if frame["image"] != item["image"]:
            raise ValueError(f"frame {item['frame']}: {item['image']} is not {frame['image']}")
        frames[item["frame"]] = {**frame, "part": "active_prelabel", "boxes": list(item["boxes"]),
                                 "removed_overlaps": list(item["removed_overlaps"]), "prefill_source": name}
    history = list(prefill.get("prelabel", [])) + [{"name": name, "weights": weights,
                                                    "frames": sorted(item["frame"] for item in new_frames)}]
    return {**prefill, "frames": frames, "prelabel": history}
