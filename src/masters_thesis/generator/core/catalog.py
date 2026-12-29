"""JSON catalog and generator settings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from masters_thesis.generator.core.models import SITUATION_TYPES

CONFIG_FILES = (
    "institutes.json",
    "directions.json",
    "subjects.json",
    "curriculum.json",
    "specializations.json",
    "teachers.json",
    "regions.json",
    "generator.json",
)

TEACHER_KINDS = ("harsh", "normal", "generous")
PARITIES = ("even", "odd")
_FIO_RE = re.compile(r"^[А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+$")


class CatalogError(ValueError):
    """The config directory does not describe a usable university."""


@dataclass(frozen=True, slots=True)
class EgeRequirement:
    subject_id: str
    profile: bool


@dataclass(frozen=True, slots=True)
class Direction:
    id: str
    name: str
    institute_id: str
    ege: tuple[EgeRequirement, ...]


@dataclass(frozen=True, slots=True)
class Specialization:
    id: str
    name: str
    direction_id: str


@dataclass(frozen=True, slots=True)
class Subject:
    id: str
    name: str
    institute_id: str | None
    role: str


@dataclass(frozen=True, slots=True)
class Teacher:
    id: str
    name: str
    fio: str
    subject_id: str
    institute_id: str
    parity: str
    kind: str


@dataclass(frozen=True, slots=True)
class SemesterPlan:
    semester: int
    profile: tuple[str, ...]
    common: tuple[str, ...]
    shared_profile: tuple[str, ...]
    specialization_profile: dict[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class PlannedSubject:
    id: str
    profile: bool


@dataclass(frozen=True, slots=True)
class Region:
    id: str
    name: str
    smallness: float


@dataclass(frozen=True, slots=True)
class Settings:
    weights: dict[int, float]
    age_min: int
    age_max: int
    ege_min: int
    ege_max: int
    cohort_min: int
    cohort_max: int
    groups_per_direction: int
    admin_lag_min: int
    admin_lag_max: int
    max_ability_resamples: int
    semester_length: int
    exam_window: tuple[int, int]
    retake1_window: tuple[int, int]
    retake2_window: tuple[int, int]
    admin_window: tuple[int, int]
    leave_exam_window: tuple[int, int]
    thresholds: tuple[float, float, float]
    teacher_shift: dict[str, float]
    grade_noise_sigma: float
    russian_coef: float
    russian_profile_coef: float
    other_subject_coef: float
    age_coef: float
    region_coef: float
    ability_noise_sigma: float
    bands: dict[int, tuple[float, float]]
    type7_lazy_from: float
    average_profile: tuple[float, float]
    average_common: float
    lazy_profile: tuple[float, float]
    lazy_common: tuple[float, float]
    quitter_start: tuple[float, float]
    quitter_slope: tuple[float, float]
    problems_start: float
    problems_slope: tuple[float, float]
    smart_profile_start: float
    smart_profile_slope: float
    smart_common: float
    mediocre_profile: float
    mediocre_common: float
    post_spec_quitter_start: float
    post_spec_quitter_slope: tuple[float, float]
    post_spec_origin: int


@dataclass(frozen=True, slots=True)
class Catalog:
    institutes: dict[str, str]
    directions: dict[str, Direction]
    direction_order: tuple[str, ...]
    specializations: dict[str, Specialization]
    specs_by_direction: dict[str, tuple[str, ...]]
    subjects: dict[str, Subject]
    teachers_by_id: dict[str, Teacher]
    teachers_by_slot: dict[tuple[str, str], Teacher]
    plans: dict[str, dict[int, SemesterPlan]]
    regions: dict[str, Region]
    region_order: tuple[str, ...]

    def subjects_for(
        self,
        direction_id: str,
        semester: int,
        specialization_id: str | None,
    ) -> tuple[PlannedSubject, ...]:
        plan = self.plans[direction_id][semester]
        if semester <= 4:
            rows = [(subject_id, True) for subject_id in plan.profile]
            rows += [(subject_id, False) for subject_id in plan.common]
        else:
            if specialization_id is None:
                raise RuntimeError(f"semester {semester} requires a specialization")
            specific = plan.specialization_profile[specialization_id]
            rows = [(subject_id, True) for subject_id in plan.shared_profile]
            rows += [(subject_id, True) for subject_id in specific]
            rows += [(subject_id, False) for subject_id in plan.common]
        return tuple(PlannedSubject(subject_id, profile) for subject_id, profile in rows)

    def subject_ids_of(self, direction_id: str) -> frozenset[str]:
        found: set[str] = set()
        for plan in self.plans[direction_id].values():
            found.update(plan.profile)
            found.update(plan.common)
            found.update(plan.shared_profile)
            for subject_ids in plan.specialization_profile.values():
                found.update(subject_ids)
        return frozenset(found)

    def is_profile(self, direction_id: str, subject_id: str) -> bool:
        for plan in self.plans[direction_id].values():
            if subject_id in plan.common:
                return False
            if subject_id in plan.profile or subject_id in plan.shared_profile:
                return True
            for subject_ids in plan.specialization_profile.values():
                if subject_id in subject_ids:
                    return True
        raise KeyError(subject_id)

    def teacher_for(self, subject_id: str, cohort_year: int) -> Teacher:
        parity = "even" if cohort_year % 2 == 0 else "odd"
        return self.teachers_by_slot[(subject_id, parity)]


@dataclass(frozen=True, slots=True)
class World:
    catalog: Catalog
    settings: Settings


def default_config_dir() -> Path:
    return Path(__file__).resolve().parent / "config"


def load_world(config_dir: Path | None = None) -> World:
    directory = default_config_dir() if config_dir is None else Path(config_dir)
    raw = {name: _read_json(directory / name) for name in CONFIG_FILES}
    catalog = _parse_catalog(raw)
    settings = _parse_settings(raw["generator.json"])
    _validate_catalog(catalog)
    _validate_settings(settings)
    return World(catalog=catalog, settings=settings)


def _read_json(path: Path) -> object:
    if not path.is_file():
        raise CatalogError(f"missing config file {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CatalogError(f"{path.name}: {exc}") from exc


def _parse_catalog(raw: dict[str, object]) -> Catalog:
    institutes = {
        item["id"]: item["name"]
        for item in _as_list(raw["institutes.json"], "institutes")
    }
    directions: dict[str, Direction] = {}
    direction_order: list[str] = []
    for item in _as_list(raw["directions.json"], "directions"):
        ege = tuple(
            EgeRequirement(subject_id=req["subject_id"], profile=bool(req["profile"]))
            for req in item["ege"]
        )
        direction = Direction(
            id=item["id"],
            name=item["name"],
            institute_id=item["institute_id"],
            ege=ege,
        )
        if direction.id in directions:
            raise CatalogError(f"duplicate direction id {direction.id}")
        directions[direction.id] = direction
        direction_order.append(direction.id)

    specializations: dict[str, Specialization] = {}
    specs_by_direction: dict[str, list[str]] = {direction_id: [] for direction_id in directions}
    for item in _as_list(raw["specializations.json"], "specializations"):
        spec = Specialization(
            id=item["id"],
            name=item["name"],
            direction_id=item["direction_id"],
        )
        if spec.id in specializations:
            raise CatalogError(f"duplicate specialization id {spec.id}")
        specializations[spec.id] = spec
        specs_by_direction.setdefault(spec.direction_id, []).append(spec.id)

    subjects: dict[str, Subject] = {}
    for item in _as_list(raw["subjects.json"], "subjects"):
        subject = Subject(
            id=item["id"],
            name=item["name"],
            institute_id=item["institute_id"],
            role=item["role"],
        )
        if subject.id in subjects:
            raise CatalogError(f"duplicate subject id {subject.id}")
        subjects[subject.id] = subject

    teachers_by_id: dict[str, Teacher] = {}
    teachers_by_slot: dict[tuple[str, str], Teacher] = {}
    seen_fio: set[str] = set()
    for item in _as_list(raw["teachers.json"], "teachers"):
        fio = item["fio"]
        if not isinstance(fio, str) or _FIO_RE.fullmatch(fio) is None:
            raise CatalogError(f"teacher {item['id']} has a malformed fio")
        teacher = Teacher(
            id=item["id"],
            name=item["name"],
            fio=fio,
            subject_id=item["subject_id"],
            institute_id=item["institute_id"],
            parity=item["parity"],
            kind=item["kind"],
        )
        if teacher.id in teachers_by_id:
            previous = teachers_by_id[teacher.id]
            if previous.institute_id != teacher.institute_id:
                raise CatalogError(f"teacher pools overlap on {teacher.id}")
            raise CatalogError(f"duplicate teacher id {teacher.id}")
        if teacher.fio in seen_fio:
            raise CatalogError(f"duplicate teacher fio {teacher.fio}")
        seen_fio.add(teacher.fio)
        teachers_by_id[teacher.id] = teacher
        slot = (teacher.subject_id, teacher.parity)
        if slot in teachers_by_slot:
            raise CatalogError(f"duplicate teacher slot {slot}")
        teachers_by_slot[slot] = teacher

    plans: dict[str, dict[int, SemesterPlan]] = {}
    plan_root = raw["curriculum.json"]["plans"]
    for direction_id, body in plan_root.items():
        semester_plans: dict[int, SemesterPlan] = {}
        for item in body["semesters"]:
            spec_map = {
                spec_id: tuple(subject_ids)
                for spec_id, subject_ids in item.get("specialization_profile", {}).items()
            }
            plan = SemesterPlan(
                semester=int(item["semester"]),
                profile=tuple(item.get("profile", ())),
                common=tuple(item.get("common", ())),
                shared_profile=tuple(item.get("shared_profile", ())),
                specialization_profile=spec_map,
            )
            if plan.semester in semester_plans:
                raise CatalogError(f"duplicate semester {plan.semester} for {direction_id}")
            semester_plans[plan.semester] = plan
        plans[direction_id] = semester_plans

    regions: dict[str, Region] = {}
    region_order: list[str] = []
    for item in _as_list(raw["regions.json"], "regions"):
        region = Region(id=item["id"], name=item["name"], smallness=float(item["smallness"]))
        if region.id in regions:
            raise CatalogError(f"duplicate region id {region.id}")
        regions[region.id] = region
        region_order.append(region.id)

    return Catalog(
        institutes=institutes,
        directions=directions,
        direction_order=tuple(direction_order),
        specializations=specializations,
        specs_by_direction={key: tuple(value) for key, value in specs_by_direction.items()},
        subjects=subjects,
        teachers_by_id=teachers_by_id,
        teachers_by_slot=teachers_by_slot,
        plans=plans,
        regions=regions,
        region_order=tuple(region_order),
    )


def _parse_settings(raw: object) -> Settings:
    if not isinstance(raw, dict):
        raise CatalogError("generator.json must be an object")
    sampling = raw["sampling"]
    calendar = raw["calendar"]
    grades = raw["grades"]
    ability = raw["ability"]
    score = raw["score_model"]
    age_min, age_max = sampling["age"]
    ege_min, ege_max = sampling["ege"]
    cohort_min, cohort_max = sampling["cohort_year"]
    lag_min, lag_max = sampling["admin_lag_days"]
    weights = {int(key): float(value) for key, value in raw["weights"].items()}
    bands = {
        int(key): (float(value[0]), float(value[1])) for key, value in ability["bands"].items()
    }
    return Settings(
        weights=weights,
        age_min=int(age_min),
        age_max=int(age_max),
        ege_min=int(ege_min),
        ege_max=int(ege_max),
        cohort_min=int(cohort_min),
        cohort_max=int(cohort_max),
        groups_per_direction=int(sampling["groups_per_direction"]),
        admin_lag_min=int(lag_min),
        admin_lag_max=int(lag_max),
        max_ability_resamples=int(sampling["max_ability_resamples"]),
        semester_length=int(calendar["semester_length"]),
        exam_window=_pair(calendar["exam"]),
        retake1_window=_pair(calendar["retake_1"]),
        retake2_window=_pair(calendar["retake_2"]),
        admin_window=_pair(calendar["admin"]),
        leave_exam_window=_pair(calendar["leave_exam"]),
        thresholds=_triple(grades["thresholds"]),
        teacher_shift={key: float(value) for key, value in grades["teacher_shift"].items()},
        grade_noise_sigma=float(grades["noise_sigma"]),
        russian_coef=float(ability["russian_coef"]),
        russian_profile_coef=float(ability["russian_profile_coef"]),
        other_subject_coef=float(ability["other_subject_coef"]),
        age_coef=float(ability["age_coef"]),
        region_coef=float(ability["region_coef"]),
        ability_noise_sigma=float(ability["noise_sigma"]),
        bands=bands,
        type7_lazy_from=float(ability["type7_lazy_from"]),
        average_profile=_pair_f(score["average_profile"]),
        average_common=float(score["average_common"]),
        lazy_profile=_pair_f(score["lazy_profile"]),
        lazy_common=_pair_f(score["lazy_common"]),
        quitter_start=_pair_f(score["quitter_start"]),
        quitter_slope=_pair_f(score["quitter_slope"]),
        problems_start=float(score["problems_start"]),
        problems_slope=_pair_f(score["problems_slope"]),
        smart_profile_start=float(score["smart_profile_start"]),
        smart_profile_slope=float(score["smart_profile_slope"]),
        smart_common=float(score["smart_common"]),
        mediocre_profile=float(score["mediocre_profile"]),
        mediocre_common=float(score["mediocre_common"]),
        post_spec_quitter_start=float(score["post_spec_quitter_start"]),
        post_spec_quitter_slope=_pair_f(score["post_spec_quitter_slope"]),
        post_spec_origin=int(score["post_spec_origin"]),
    )


def _validate_catalog(catalog: Catalog) -> None:
    if not catalog.institutes:
        raise CatalogError("catalog has no institutes")
    if len(catalog.directions) < 2:
        raise CatalogError("catalog needs at least two directions so a student can transfer")
    if not catalog.regions:
        raise CatalogError("catalog has no regions")
    for direction in catalog.directions.values():
        if direction.institute_id not in catalog.institutes:
            raise CatalogError(f"direction {direction.id} points at an unknown institute")
        if len(direction.ege) != 3:
            raise CatalogError(f"direction {direction.id} must list 3 EGE subjects")
        russian = [item for item in direction.ege if item.subject_id == "russian"]
        if len(russian) != 1:
            raise CatalogError(f"direction {direction.id} must include russian exactly once")
        for item in direction.ege:
            subject = catalog.subjects.get(item.subject_id)
            if subject is None or subject.role != "ege":
                raise CatalogError(f"EGE subject {item.subject_id} is missing")
        spec_ids = catalog.specs_by_direction.get(direction.id, ())
        if not 2 <= len(spec_ids) <= 3:
            raise CatalogError(f"direction {direction.id} must have 2 or 3 specializations")
        for spec_id in spec_ids:
            spec = catalog.specializations[spec_id]
            if spec.direction_id != direction.id:
                raise CatalogError(f"specialization {spec_id} is filed under the wrong direction")

    for spec in catalog.specializations.values():
        if spec.direction_id not in catalog.directions:
            raise CatalogError(f"specialization {spec.id} points at an unknown direction")

    course_ids = set()
    for subject in catalog.subjects.values():
        if subject.role == "course":
            if subject.institute_id not in catalog.institutes:
                raise CatalogError(f"subject {subject.id} points at an unknown institute")
            course_ids.add(subject.id)
        elif subject.role == "ege":
            if subject.institute_id is not None:
                raise CatalogError(f"EGE subject {subject.id} must not belong to an institute")
        else:
            raise CatalogError(f"subject {subject.id} has unknown role {subject.role}")

    for subject_id in course_ids:
        subject = catalog.subjects[subject_id]
        for parity in PARITIES:
            teacher = catalog.teachers_by_slot.get((subject_id, parity))
            if teacher is None:
                raise CatalogError(f"subject {subject_id} has no {parity} teacher")
            if teacher.institute_id != subject.institute_id:
                raise CatalogError(
                    f"teacher {teacher.id} is outside the institute of {subject_id}"
                )
            if teacher.kind not in TEACHER_KINDS:
                raise CatalogError(f"teacher {teacher.id} has unknown kind {teacher.kind}")
            if teacher.parity not in PARITIES:
                raise CatalogError(f"teacher {teacher.id} has unknown parity")

    for teacher in catalog.teachers_by_id.values():
        subject = catalog.subjects.get(teacher.subject_id)
        if subject is None or subject.role != "course":
            raise CatalogError(f"teacher {teacher.id} is attached to a non-course subject")

    owner: dict[str, str] = {}
    kinds_by_institute: dict[str, set[str]] = {
        institute_id: set() for institute_id in catalog.institutes
    }
    for teacher in catalog.teachers_by_id.values():
        previous = owner.get(teacher.id)
        if previous is not None and previous != teacher.institute_id:
            raise CatalogError(f"teacher pools overlap on {teacher.id}")
        owner[teacher.id] = teacher.institute_id
        kinds_by_institute[teacher.institute_id].add(teacher.kind)
    for institute_id, kinds in kinds_by_institute.items():
        if set(TEACHER_KINDS) - kinds:
            raise CatalogError(f"institute {institute_id} is missing a teacher kind")

    if set(catalog.plans) != set(catalog.directions):
        raise CatalogError("curriculum plans must match the direction list")

    subject_semester: dict[str, int] = {}
    commons: set[str] = set()
    profile_like: set[str] = set()
    for direction_id, direction in catalog.directions.items():
        semester_plans = catalog.plans[direction_id]
        if set(semester_plans) != set(range(1, 9)):
            raise CatalogError(f"direction {direction_id} must cover semesters 1..8")
        spec_ids = set(catalog.specs_by_direction[direction_id])
        for semester, plan in semester_plans.items():
            _check_semester_shape(direction_id, plan, spec_ids)
            rows = (
                [(subject_id, False) for subject_id in plan.common]
                + [(subject_id, True) for subject_id in plan.profile]
                + [(subject_id, True) for subject_id in plan.shared_profile]
            )
            for subject_ids in plan.specialization_profile.values():
                rows += [(subject_id, True) for subject_id in subject_ids]
            for subject_id, is_profile in rows:
                subject = catalog.subjects.get(subject_id)
                if subject is None or subject.role != "course":
                    raise CatalogError(f"plan uses unknown subject {subject_id}")
                if subject.institute_id != direction.institute_id:
                    raise CatalogError(
                        f"subject {subject_id} is outside the institute of {direction_id}"
                    )
                previous = subject_semester.get(subject_id)
                if previous is not None and previous != semester:
                    raise CatalogError(f"subject {subject_id} is reused in another semester")
                subject_semester[subject_id] = semester
                if is_profile:
                    profile_like.add(subject_id)
                else:
                    commons.add(subject_id)
            if len(set(subject_id for subject_id, _ in rows)) != len(rows):
                raise CatalogError(f"{direction_id} semester {semester} repeats a subject")

    if commons & profile_like:
        raise CatalogError("a common subject is also listed as a profile subject")

    by_institute: dict[str, list[str]] = {}
    for direction in catalog.directions.values():
        by_institute.setdefault(direction.institute_id, []).append(direction.id)
    for institute_id, direction_ids in by_institute.items():
        for semester in range(1, 9):
            common_rows = [
                catalog.plans[direction_id][semester].common for direction_id in direction_ids
            ]
            if any(row != common_rows[0] for row in common_rows):
                raise CatalogError(
                    f"common subjects differ inside {institute_id} in semester {semester}"
                )


def _check_semester_shape(direction_id: str, plan: SemesterPlan, spec_ids: set[str]) -> None:
    if plan.semester <= 4:
        if len(plan.profile) != 4 or len(plan.common) != 2:
            raise CatalogError(
                f"{direction_id} semester {plan.semester} must have 4 profile and 2 common exams"
            )
        if plan.shared_profile or plan.specialization_profile:
            raise CatalogError(
                f"{direction_id} semester {plan.semester} must not name specializations"
            )
        return
    if len(plan.shared_profile) != 2 or len(plan.common) != 1 or plan.profile:
        raise CatalogError(
            f"{direction_id} semester {plan.semester} must have 2 shared profile exams and 1 common"
        )
    if set(plan.specialization_profile) != spec_ids:
        raise CatalogError(
            f"{direction_id} semester {plan.semester} must list every specialization"
        )
    seen: list[frozenset[str]] = []
    for spec_id, subject_ids in plan.specialization_profile.items():
        if len(subject_ids) != 2:
            raise CatalogError(f"{spec_id} semester {plan.semester} must have 2 exams")
        row = frozenset(subject_ids)
        if row in seen:
            raise CatalogError(
                f"{direction_id} reuses specialization exams in semester {plan.semester}"
            )
        seen.append(row)


def _validate_settings(settings: Settings) -> None:
    if set(settings.weights) != set(SITUATION_TYPES):
        raise CatalogError("weights must cover situation types 1..9")
    if any(weight <= 0 for weight in settings.weights.values()):
        raise CatalogError("situation weights must be positive")
    if set(settings.bands) != set(SITUATION_TYPES):
        raise CatalogError("ability bands must cover situation types 1..9")
    for situation_type, (low, high) in settings.bands.items():
        if low > high:
            raise CatalogError(f"ability band {situation_type} is inverted")
    low, high = settings.bands[7]
    if not low <= settings.type7_lazy_from <= high:
        raise CatalogError("type7_lazy_from must lie inside the band of situation 7")
    if settings.age_min > settings.age_max or settings.ege_min > settings.ege_max:
        raise CatalogError("sampling bounds are inverted")
    if settings.cohort_min > settings.cohort_max:
        raise CatalogError("cohort years are inverted")
    if settings.groups_per_direction < 1:
        raise CatalogError("groups_per_direction must be positive")
    if settings.admin_lag_min < 1 or settings.admin_lag_min > settings.admin_lag_max:
        raise CatalogError("admin lag must be a positive range")
    if settings.max_ability_resamples < 1:
        raise CatalogError("max_ability_resamples must be positive")
    windows = (
        settings.exam_window,
        settings.retake1_window,
        settings.retake2_window,
        settings.admin_window,
        settings.leave_exam_window,
    )
    for window in windows:
        _validate_window(window, settings.semester_length)
    if settings.exam_window[1] >= settings.retake1_window[0]:
        raise CatalogError("exam window must end before the first retake window")
    if settings.retake1_window[1] >= settings.retake2_window[0]:
        raise CatalogError("retake windows must not overlap")
    if settings.retake2_window[1] >= settings.admin_window[0]:
        raise CatalogError("the second retake window must end before the admin gap")
    if settings.leave_exam_window[1] >= settings.retake1_window[0]:
        raise CatalogError("the leave exam window must end before retakes")
    if settings.leave_exam_window[0] < settings.exam_window[0]:
        raise CatalogError("the leave exam window must sit inside the exam window")
    if min(_span(settings.exam_window), _span(settings.leave_exam_window)) < 6:
        raise CatalogError("exam windows must fit 6 subjects")
    if min(_span(settings.retake1_window), _span(settings.retake2_window)) < 6:
        raise CatalogError("retake windows must fit 6 subjects")
    low, mid, high = settings.thresholds
    if not low < mid < high:
        raise CatalogError("grade thresholds must be strictly increasing")
    if set(settings.teacher_shift) != set(TEACHER_KINDS):
        raise CatalogError("teacher shifts must define harsh, normal and generous")
    if settings.grade_noise_sigma < 0 or settings.ability_noise_sigma < 0:
        raise CatalogError("noise sigma must be non-negative")
    if settings.problems_slope[0] > settings.problems_slope[1]:
        raise CatalogError("problems slope range is inverted")
    if settings.post_spec_origin < 1:
        raise CatalogError("post_spec_origin must be a semester index")


def _validate_window(window: tuple[int, int], semester_length: int) -> None:
    start, end = window
    if semester_length <= 0 or not 0 <= start <= end < semester_length:
        raise CatalogError(f"window {window} does not fit a semester of {semester_length} days")


def _span(window: tuple[int, int]) -> int:
    return window[1] - window[0] + 1


def _as_list(raw: object, key: str) -> list:
    if not isinstance(raw, dict) or not isinstance(raw.get(key), list):
        raise CatalogError(f"expected a list at {key}")
    return raw[key]


def _pair(value: object) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise CatalogError("expected a pair of integers")
    return int(value[0]), int(value[1])


def _pair_f(value: object) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise CatalogError("expected a pair of numbers")
    return float(value[0]), float(value[1])


def _triple(value: object) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise CatalogError("expected three grade thresholds")
    return float(value[0]), float(value[1]), float(value[2])
