"""Render a trajectory as the train.csv story.

The story uses a compact event grammar: one record per line, fields separated
by single spaces. Field order is fixed, so service words such as ``В ДНЕ`` or
``ПОПЫТКА`` are not needed.

    ЗАЧ <М|Ж> <регион> <возраст> <направление> ЕГЭ <балл> <предмет> ... <день>
    ЭКЗ <экзамен> <оценка> <ФИО> <день> <попытка>
    СПЕЦ <специализация> <день>
    ПЕР <направление> <день>
    АКАД <день>
    ОТЧ <день>
    ВЫП <день>
    УНИ <день>

``ЗАЧ`` opens the stream, ``ОТЧ``/``ВЫП``/``УНИ`` close it. The day is always
read from its fixed position: the last field, except for ``ЭКЗ``, where it is
followed by the attempt number. Short fixed codes keep the text compact for the
tokenizer without dropping any value.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from masters_thesis.generator.catalog import World
from masters_thesis.generator.models import (
    ACADEMIC_LEAVE,
    RISK_EXPULSION,
    RISK_GRADUATION,
    RISK_TRANSFER,
    EnrollmentPayload,
    Event,
    GradePayload,
    Outcome,
    SpecializationPayload,
    Trajectory,
    TransferPayload,
)

_ENROLL = "ЗАЧ"
_GRADE = "ЭКЗ"
_SPECIALIZATION = "СПЕЦ"
_TRANSFER = "ПЕР"
_ACADEMIC = "АКАД"
_EGE = "ЕГЭ"

_SEX = {"m": "М", "f": "Ж"}
_OUTCOME = {
    RISK_EXPULSION: "ОТЧ {time}",
    RISK_GRADUATION: "ВЫП {time}",
    RISK_TRANSFER: "УНИ {time}",
}


def to_text(trajectory: Trajectory, world: World) -> str:
    """Return one phrase per line, with the outcome on the last line."""

    lines = [_event_line(event, world) for event in trajectory.events]
    lines.append(_outcome_line(trajectory.outcome))
    return "\n".join(lines)


def write_train_csv(trajectories: Sequence[Trajectory], path: Path, world: World) -> None:
    """Write ``student_id,text`` in UTF-8. Newlines inside ``text`` stay in the cell."""

    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["student_id", "text"])
        for trajectory in trajectories:
            writer.writerow([trajectory.student_id, to_text(trajectory, world)])


def _event_line(event: Event, world: World) -> str:
    payload = event.payload
    if event.kind == 1 and isinstance(payload, GradePayload):
        return _grade_line(event.time, payload, world)
    if event.kind == 2 and isinstance(payload, EnrollmentPayload):
        return _enrollment_line(event.time, payload, world)
    if event.kind == 3 and isinstance(payload, SpecializationPayload):
        return _specialization_line(event.time, payload, world)
    if event.kind == 4 and isinstance(payload, TransferPayload):
        return _transfer_line(event.time, payload, world)
    raise ValueError(f"unknown event kind {event.kind}")


def _enrollment_line(time: int, payload: EnrollmentPayload, world: World) -> str:
    try:
        sex = _SEX[payload.sex]
    except KeyError as exc:
        raise ValueError(f"unknown sex {payload.sex}") from exc
    region = _name(world.catalog.regions, payload.region_id, "region")
    direction = _name(world.catalog.directions, payload.direction_id, "direction")
    ege = ", ".join(
        f"{score.score} {_name(world.catalog.subjects, score.subject_id, 'subject')}"
        for score in payload.ege
    )
    return f"{_ENROLL} {sex} {region} {payload.age} {direction} {_EGE} {ege} {time}"


def _grade_line(time: int, payload: GradePayload, world: World) -> str:
    subject = _name(world.catalog.subjects, payload.subject_id, "subject")
    try:
        teacher = world.catalog.teachers_by_id[payload.teacher_id]
    except KeyError as exc:
        raise ValueError(f"unknown teacher {payload.teacher_id}") from exc
    return f"{_GRADE} {subject} {payload.grade} {teacher.fio} {time} {payload.attempt}"


def _specialization_line(time: int, payload: SpecializationPayload, world: World) -> str:
    name = _name(world.catalog.specializations, payload.specialization_id, "specialization")
    return f"{_SPECIALIZATION} {name} {time}"


def _transfer_line(time: int, payload: TransferPayload, world: World) -> str:
    if payload.destination == ACADEMIC_LEAVE:
        return f"{_ACADEMIC} {time}"
    direction = _name(world.catalog.directions, payload.destination, "direction")
    return f"{_TRANSFER} {direction} {time}"


def _outcome_line(outcome: Outcome) -> str:
    try:
        template = _OUTCOME[outcome.risk]
    except KeyError as exc:
        raise ValueError(f"unknown risk {outcome.risk}") from exc
    return template.format(time=outcome.time)


def _name(mapping: dict, key: str, label: str) -> str:
    try:
        item = mapping[key]
    except KeyError as exc:
        raise ValueError(f"unknown {label} {key}") from exc
    return item.name
