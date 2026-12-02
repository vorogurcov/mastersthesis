"""Render a trajectory as the train.csv story."""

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

_SEX = {"m": "ПАРЕНЬ", "f": "ДЕВУШКА"}
_OUTCOME = {
    RISK_EXPULSION: "БЫЛ ОТЧИСЛЕН В ДНЕ {time}",
    RISK_GRADUATION: "УСПЕШНО ВЫПУСТИЛСЯ В ДНЕ {time}",
    RISK_TRANSFER: "ПЕРЕВЕЛСЯ В ДРУГОЙ УНИВЕРСИТЕТ В ДНЕ {time}",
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
        f"{score.score} БАЛЛОВ ПО {_name(world.catalog.subjects, score.subject_id, 'subject')}"
        for score in payload.ege
    )
    return (
        f"{sex} ИЗ {region} ВОЗРАСТОМ {payload.age} ЛЕТ ПОСТУПИЛ НА {direction} "
        f"С ОЦЕНКАМИ ЕГЭ {ege} В ДНЕ {time}"
    )


def _grade_line(time: int, payload: GradePayload, world: World) -> str:
    subject = _name(world.catalog.subjects, payload.subject_id, "subject")
    try:
        teacher = world.catalog.teachers_by_id[payload.teacher_id]
    except KeyError as exc:
        raise ValueError(f"unknown teacher {payload.teacher_id}") from exc
    return (
        f"ПОЛУЧИЛ ПО ЭКЗАМЕНУ {subject} ОЦЕНКУ {payload.grade} "
        f"У ПРЕПОДАВАТЕЛЯ {teacher.fio} В ДНЕ {time} ПОПЫТКА {payload.attempt}"
    )


def _specialization_line(time: int, payload: SpecializationPayload, world: World) -> str:
    name = _name(world.catalog.specializations, payload.specialization_id, "specialization")
    return f"ПОСТУПИЛ НА СПЕЦИАЛИЗАЦИЮ {name} В ДНЕ {time}"


def _transfer_line(time: int, payload: TransferPayload, world: World) -> str:
    if payload.destination == ACADEMIC_LEAVE:
        return f"ПЕРЕВЕЛСЯ В АКАДЕМ В ДНЕ {time}"
    direction = _name(world.catalog.directions, payload.destination, "direction")
    return f"ПЕРЕВЕЛСЯ НА НАПРАВЛЕНИЕ {direction} В ДНЕ {time}"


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
