"""Observable records and latent draws of one student trajectory."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

ACADEMIC_LEAVE = "academic_leave"

RISK_EXPULSION = 1
RISK_GRADUATION = 2
RISK_TRANSFER = 3

TYPE_QUITTER = 1
TYPE_UNLUCKY = 2
TYPE_AVERAGE = 3
TYPE_LAZY = 4
TYPE_PROBLEMS = 5
TYPE_DIRECTION = 6
TYPE_SPECIALIZATION = 7
TYPE_GENIUS = 8
TYPE_SMART = 9

SITUATION_TYPES = (
    TYPE_QUITTER,
    TYPE_UNLUCKY,
    TYPE_AVERAGE,
    TYPE_LAZY,
    TYPE_PROBLEMS,
    TYPE_DIRECTION,
    TYPE_SPECIALIZATION,
    TYPE_GENIUS,
    TYPE_SMART,
)


@dataclass(frozen=True, slots=True)
class GradePayload:
    subject_id: str
    teacher_id: str
    attempt: int
    grade: int


@dataclass(frozen=True, slots=True)
class EgeScore:
    subject_id: str
    score: int


@dataclass(frozen=True, slots=True)
class EnrollmentPayload:
    direction_id: str
    ege: tuple[EgeScore, ...]
    sex: str
    age: int
    region_id: str


@dataclass(frozen=True, slots=True)
class SpecializationPayload:
    specialization_id: str


@dataclass(frozen=True, slots=True)
class TransferPayload:
    """Internal move: another direction id, or ``academic_leave``."""

    destination: str


Payload = GradePayload | EnrollmentPayload | SpecializationPayload | TransferPayload


@dataclass(frozen=True, slots=True)
class Event:
    time: date
    kind: int
    payload: Payload


@dataclass(frozen=True, slots=True)
class Outcome:
    risk: int
    time: date


@dataclass(frozen=True, slots=True)
class Latents:
    situation_type: int
    ability: float
    group_id: str
    cohort_year: int
    slope: float | None = None
    leave_semester: int | None = None
    fatal_subject_id: str | None = None
    fatal_semester: int | None = None
    exit_after_semester: int | None = None
    post_spec_regime: str | None = None
    transfer_direction_id: str | None = None


@dataclass(frozen=True, slots=True)
class Trajectory:
    student_id: int
    events: tuple[Event, ...]
    outcome: Outcome
    latents: Latents
