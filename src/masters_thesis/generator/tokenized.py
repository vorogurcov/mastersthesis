"""Render a trajectory as the tokenized event stream of rule 3*.

Every event is one line of space-separated special tokens ``<|...|>``.  The
line starts with the event type token, followed by calendar factorization of
the event date (``year_rel``, ``month``, ``day``), the gap bin ``<|dt|>`` since
the previous event and the event payload tokens.

The enrollment date is the first day of September of the cohort year and is
the zero point for both ``year_rel`` and the first ``dt`` (which is therefore
``<|dt_0|>``).  For subsequent events ``dt`` is the number of days since the
previous event in the stream, so events of the same day carry ``<|dt_0|>``.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

from masters_thesis.generator.catalog import Settings, World, load_world
from masters_thesis.generator.models import (
    ACADEMIC_LEAVE,
    RISK_EXPULSION,
    RISK_GRADUATION,
    RISK_TRANSFER,
    EnrollmentPayload,
    Event,
    GradePayload,
    SpecializationPayload,
    Trajectory,
    TransferPayload,
)

_EVENT_TOKENS = {
    "enroll": "<|enroll|>",
    "exam": "<|exam|>",
    "specialization": "<|specialization|>",
    "transfer": "<|transfer|>",
    "academic_leave": "<|academic_leave|>",
    "expulsion": "<|expulsion|>",
    "graduation": "<|graduation|>",
    "university_transfer": "<|university_transfer|>",
}

_OUTCOME_TOKENS = {
    RISK_EXPULSION: _EVENT_TOKENS["expulsion"],
    RISK_GRADUATION: _EVENT_TOKENS["graduation"],
    RISK_TRANSFER: _EVENT_TOKENS["university_transfer"],
}

# Inclusive lower bound, inclusive upper bound (None = infinity).
_DT_BINS: tuple[tuple[int, int | None, str], ...] = (
    (0, 0, "<|dt_0|>"),
    (1, 1, "<|dt_1|>"),
    (2, 3, "<|dt_2_3|>"),
    (4, 7, "<|dt_4_7|>"),
    (8, 14, "<|dt_8_14|>"),
    (15, 30, "<|dt_15_30|>"),
    (31, 60, "<|dt_31_60|>"),
    (61, 90, "<|dt_61_90|>"),
    (91, 180, "<|dt_91_180|>"),
    (181, 365, "<|dt_181_365|>"),
    (366, None, "<|dt_366_plus|>"),
)

_AGE_BINS: tuple[tuple[int | None, int, str], ...] = (
    (None, 19, "<|age_17_19|>"),
    (20, 22, "<|age_20_22|>"),
    (23, 24, "<|age_23_24|>"),
    (25, None, "<|age_25_plus|>"),
)

_EGE_SCORE_BINS: tuple[tuple[int, str], ...] = (
    (98, "98_100"),
    (90, "90_97"),
    (80, "80_89"),
    (70, "70_79"),
    (60, "60_69"),
)

_STUDY_SEMESTERS = 8
_MAX_LEAVE_EXTRA_SLOTS = 2


def token_vocabulary(config_dir: Path | None = None) -> list[str]:
    """Return every special token the generator can emit, in stable order.

    The vocabulary expands catalog identifiers (regions, directions,
    specializations, exam subjects and teachers) and config-dependent value
    bins, so it can be used to extend a tokenizer's special tokens directly.
    """

    return _token_vocabulary(load_world(config_dir))


def _token_vocabulary(world: World) -> list[str]:
    catalog = world.catalog
    settings = world.settings
    tokens: list[str] = []
    seen: set[str] = set()

    def add(token: str) -> None:
        if token not in seen:
            seen.add(token)
            tokens.append(token)

    for token in _EVENT_TOKENS.values():
        add(token)
    for year in range(_max_relative_year(settings) + 1):
        add(f"<|year_rel_{year}|>")
    for month in range(1, 13):
        add(f"<|month_{month}|>")
    for day in range(1, 32):
        add(f"<|day_{day}|>")
    for _low, _high, token in _DT_BINS:
        add(token)

    add("<|sex_m|>")
    add("<|sex_f|>")
    for age in range(settings.age_min, settings.age_max + 1):
        add(age_token(age))
    for region_id in catalog.region_order:
        add(f"<|region_{region_id}|>")
    for direction_id in catalog.direction_order:
        add(f"<|direction_{direction_id}|>")
    for specialization_id in catalog.specializations:
        add(f"<|specialization_{specialization_id}|>")

    ege_subjects: list[str] = []
    for direction_id in catalog.direction_order:
        for requirement in catalog.directions[direction_id].ege:
            if requirement.subject_id not in ege_subjects:
                ege_subjects.append(requirement.subject_id)
    for subject_id in ege_subjects:
        add(f"<|ege_subject_{subject_id}|>")
    for score in range(settings.ege_min, settings.ege_max + 1):
        add(ege_score_token(score, settings.ege_min))

    planned_subjects: set[str] = set()
    for direction_id in catalog.direction_order:
        planned_subjects.update(catalog.subject_ids_of(direction_id))
    for subject_id in catalog.subjects:
        if subject_id in planned_subjects:
            add(f"<|exam_{subject_id}|>")
    parities = {
        "even" if year % 2 == 0 else "odd"
        for year in range(settings.cohort_min, settings.cohort_max + 1)
    }
    for teacher in catalog.teachers_by_id.values():
        if teacher.subject_id in planned_subjects and teacher.parity in parities:
            add(f"<|teacher_{teacher.id}|>")

    for attempt in (1, 2, 3):
        add(f"<|attempt_{attempt}|>")
    for grade in (2, 3, 4, 5):
        add(f"<|grade_{grade}|>")
    return tokens


def _max_relative_year(settings: Settings) -> int:
    max_slot = _STUDY_SEMESTERS - 1 + _MAX_LEAVE_EXTRA_SLOTS
    max_day = (
        max_slot * settings.semester_length
        + max(
            settings.exam_window[1] + settings.admin_lag_max,
            settings.admin_window[1],
        )
    )
    return max(
        (date(year, 9, 1) + timedelta(days=max_day)).year - year
        for year in range(settings.cohort_min, settings.cohort_max + 1)
    )


def to_tokenized_text(trajectory: Trajectory, world: World) -> str:
    """Return one tokenized line per event, with the outcome on the last line."""

    if not trajectory.events:
        raise ValueError("a trajectory must contain an enrollment event")
    enroll_date = trajectory.events[0].time
    if not hasattr(enroll_date, "year"):
        raise TypeError("event time must be a date")
    previous = enroll_date
    lines: list[str] = []
    for event in trajectory.events:
        tokens = _event_type_token(event)
        tokens.extend(_time_tokens(event.time, previous, enroll_date))
        tokens.extend(_payload_tokens(event, world))
        lines.append(" ".join(tokens))
        previous = event.time
    outcome_token = _OUTCOME_TOKENS.get(trajectory.outcome.risk)
    if outcome_token is None:
        raise ValueError(f"unknown risk {trajectory.outcome.risk}")
    outcome_tokens = [outcome_token]
    outcome_tokens.extend(_time_tokens(trajectory.outcome.time, previous, enroll_date))
    lines.append(" ".join(outcome_tokens))
    return "\n".join(lines)


def write_tokenized_csv(
    items: Sequence[Trajectory | str],
    path: Path,
    world: World | None = None,
) -> None:
    """Write ``student_id,text`` in UTF-8 for tokenized trajectories or strings."""

    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["student_id", "text"])
        for index, item in enumerate(items, start=1):
            if isinstance(item, str):
                writer.writerow([index, item])
                continue
            if world is None:
                raise ValueError("world is required to tokenize trajectories")
            writer.writerow([item.student_id, to_tokenized_text(item, world)])


def dt_token(days: int) -> str:
    """Map a non-negative day gap onto its ``<|dt_...|>`` bin token."""

    if days < 0:
        raise ValueError(f"negative time difference {days}")
    for low, high, token in _DT_BINS:
        if days >= low and (high is None or days <= high):
            return token
    raise RuntimeError(f"no dt bin for {days} days")


def age_token(age: int) -> str:
    for low, high, token in _AGE_BINS:
        if (low is None or age >= low) and (high is None or age <= high):
            return token
    raise ValueError(f"unknown age {age}")


def ege_score_token(score: int, ege_min: int) -> str:
    """Return the EGE score bin token; the lowest bin ends at 59."""

    for threshold, label in _EGE_SCORE_BINS:
        if score >= threshold:
            return f"<|ege_{label}|>"
    low = min(ege_min, 59)
    return f"<|ege_{low}_59|>"


def _event_type_token(event: Event) -> list[str]:
    payload = event.payload
    if event.kind == 1 and isinstance(payload, GradePayload):
        return [_EVENT_TOKENS["exam"]]
    if event.kind == 2 and isinstance(payload, EnrollmentPayload):
        return [_EVENT_TOKENS["enroll"]]
    if event.kind == 3 and isinstance(payload, SpecializationPayload):
        return [_EVENT_TOKENS["specialization"]]
    if event.kind == 4 and isinstance(payload, TransferPayload):
        if payload.destination == ACADEMIC_LEAVE:
            return [_EVENT_TOKENS["academic_leave"]]
        return [_EVENT_TOKENS["transfer"]]
    raise ValueError(f"unknown event kind {event.kind}")


def _time_tokens(event_date: date, previous: date, enroll_date: date) -> list[str]:
    return [
        f"<|year_rel_{event_date.year - enroll_date.year}|>",
        f"<|month_{event_date.month}|>",
        f"<|day_{event_date.day}|>",
        dt_token((event_date - previous).days),
    ]


def _payload_tokens(event: Event, world: World) -> list[str]:
    payload = event.payload
    if event.kind == 1 and isinstance(payload, GradePayload):
        if payload.subject_id not in world.catalog.subjects:
            raise ValueError(f"unknown subject {payload.subject_id}")
        if payload.teacher_id not in world.catalog.teachers_by_id:
            raise ValueError(f"unknown teacher {payload.teacher_id}")
        if payload.attempt not in (1, 2, 3):
            raise ValueError(f"unknown attempt {payload.attempt}")
        if payload.grade not in (2, 3, 4, 5):
            raise ValueError(f"unknown grade {payload.grade}")
        return [
            f"<|exam_{payload.subject_id}|>",
            f"<|teacher_{payload.teacher_id}|>",
            f"<|attempt_{payload.attempt}|>",
            f"<|grade_{payload.grade}|>",
        ]
    if event.kind == 2 and isinstance(payload, EnrollmentPayload):
        if payload.sex not in ("m", "f"):
            raise ValueError(f"unknown sex {payload.sex}")
        if payload.region_id not in world.catalog.regions:
            raise ValueError(f"unknown region {payload.region_id}")
        if payload.direction_id not in world.catalog.directions:
            raise ValueError(f"unknown direction {payload.direction_id}")
        tokens = [
            f"<|sex_{payload.sex}|>",
            age_token(payload.age),
            f"<|region_{payload.region_id}|>",
            f"<|direction_{payload.direction_id}|>",
        ]
        for score in payload.ege:
            if score.subject_id not in world.catalog.subjects:
                raise ValueError(f"unknown EGE subject {score.subject_id}")
            tokens.append(f"<|ege_subject_{score.subject_id}|>")
            tokens.append(ege_score_token(score.score, world.settings.ege_min))
        return tokens
    if event.kind == 3 and isinstance(payload, SpecializationPayload):
        if payload.specialization_id not in world.catalog.specializations:
            raise ValueError(f"unknown specialization {payload.specialization_id}")
        return [f"<|specialization_{payload.specialization_id}|>"]
    if event.kind == 4 and isinstance(payload, TransferPayload):
        if payload.destination == ACADEMIC_LEAVE:
            return []
        if payload.destination not in world.catalog.directions:
            raise ValueError(f"unknown direction {payload.destination}")
        return [f"<|direction_{payload.destination}|>"]
    raise ValueError(f"unknown event kind {event.kind}")
