"""Real-valued grade model and the integer mark stored on an event."""

from __future__ import annotations

from dataclasses import dataclass

from masters_thesis.generator.core.catalog import Settings

MODE_AVERAGE = "average"
MODE_LAZY = "lazy"
MODE_QUITTER = "quitter"
MODE_SMART = "smart"
MODE_MEDIOCRE = "mediocre"
MODE_GENIUS = "genius"


@dataclass(frozen=True, slots=True)
class Policy:
    mode: str
    ability: float
    slope: float = 0.0
    start: float = 0.0
    origin: int = 1
    protect: bool = False
    attempt1_only: bool = False
    fail_subject_id: str | None = None
    choose_fatal: bool = False


def bin_grade(real: float, thresholds: tuple[float, float, float]) -> int:
    low, mid, high = thresholds
    if real < low:
        return 2
    if real < mid:
        return 3
    if real < high:
        return 4
    return 5


def base_score(settings: Settings, policy: Policy, semester: int, *, profile: bool) -> float:
    ability = policy.ability
    if policy.mode == MODE_AVERAGE:
        if profile:
            intercept, coef = settings.average_profile
            return intercept + coef * ability
        return settings.average_common
    if policy.mode == MODE_LAZY:
        intercept, coef = settings.lazy_profile if profile else settings.lazy_common
        return intercept + coef * ability
    if policy.mode == MODE_QUITTER:
        return policy.start - policy.slope * (semester - policy.origin)
    if policy.mode == MODE_SMART:
        if profile:
            return settings.smart_profile_start - settings.smart_profile_slope * (semester - 1)
        return settings.smart_common
    if policy.mode == MODE_MEDIOCRE:
        return settings.mediocre_profile if profile else settings.mediocre_common
    raise RuntimeError(f"no base score for mode {policy.mode}")


def integer_grade(
    settings: Settings,
    policy: Policy,
    semester: int,
    *,
    profile: bool,
    teacher_kind: str,
    attempt: int,
    noise: float,
) -> int:
    if policy.fail_subject_id is not None and policy.mode == MODE_GENIUS:
        raise RuntimeError("genius exams are not failed")
    if policy.mode == MODE_GENIUS:
        return 5
    real = base_score(settings, policy, semester, profile=profile)
    real += settings.teacher_shift[teacher_kind]
    real += noise
    grade = bin_grade(real, settings.thresholds)
    if policy.protect and attempt >= 2 and grade < 3:
        return 3
    return grade
