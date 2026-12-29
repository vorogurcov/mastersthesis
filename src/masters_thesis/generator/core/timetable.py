"""Shared exam windows and group-specific days inside them."""

from __future__ import annotations

import hashlib


def preferred_offset(direction_id: str, group_index: int, subject_id: str, span: int) -> int:
    raw = f"{direction_id}|{group_index}|{subject_id}".encode()
    digest = hashlib.sha256(raw).hexdigest()
    return int(digest[:8], 16) % span


def assign_days(
    subject_ids: list[str],
    window: tuple[int, int],
    *,
    direction_id: str,
    group_index: int,
) -> dict[str, int]:
    """Place subjects on distinct local days inside ``window``."""

    start, end = window
    span = end - start + 1
    if len(subject_ids) > span:
        raise RuntimeError(
            f"window {window} cannot fit {len(subject_ids)} exams for {direction_id}"
        )
    ordered = sorted(
        subject_ids,
        key=lambda subject_id: (
            preferred_offset(direction_id, group_index, subject_id, span),
            subject_id,
        ),
    )
    used: set[int] = set()
    assigned: dict[str, int] = {}
    for subject_id in ordered:
        offset = preferred_offset(direction_id, group_index, subject_id, span)
        for step in range(span):
            day = start + (offset + step) % span
            if day not in used:
                used.add(day)
                assigned[subject_id] = day
                break
    return assigned
