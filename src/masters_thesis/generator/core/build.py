"""Build one full trajectory from a sampled situation type."""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, replace
from datetime import date, timedelta

from masters_thesis.generator.core.ability import (
    Covariates,
    lerp,
    norm_in,
    pick_semester,
)
from masters_thesis.generator.core.catalog import Catalog, PlannedSubject, World
from masters_thesis.generator.core.models import (
    ACADEMIC_LEAVE,
    RISK_EXPULSION,
    RISK_GRADUATION,
    RISK_TRANSFER,
    TYPE_AVERAGE,
    TYPE_DIRECTION,
    TYPE_GENIUS,
    TYPE_LAZY,
    TYPE_PROBLEMS,
    TYPE_QUITTER,
    TYPE_SMART,
    TYPE_SPECIALIZATION,
    TYPE_UNLUCKY,
    EgeScore,
    EnrollmentPayload,
    Event,
    GradePayload,
    Latents,
    Outcome,
    SpecializationPayload,
    Trajectory,
    TransferPayload,
)
from masters_thesis.generator.core.scoring import (
    MODE_AVERAGE,
    MODE_GENIUS,
    MODE_LAZY,
    MODE_MEDIOCRE,
    MODE_QUITTER,
    MODE_SMART,
    Policy,
    integer_grade,
)
from masters_thesis.generator.core.timetable import assign_days


@dataclass
class Scenario:
    base_mode: str
    slope: float | None = None
    start: float = 0.0
    leave_semester: int | None = None
    transfer_after: int | None = None
    transfer_direction_id: str | None = None
    exit_after: int | None = None
    fatal_semester: int | None = None
    post_mode: str | None = None
    post_slope: float = 0.0
    post_start: float = 0.0
    post_origin: int = 5
    must_expel: bool = False


@dataclass
class SemesterResult:
    slot: int
    expelled: bool
    failures: list[PlannedSubject]
    max_attempt1_local: int


class Builder:
    def __init__(
        self,
        world: World,
        rng: random.Random,
        student_id: int,
        situation_type: int,
        direction_id: str,
        covariates: Covariates,
    ) -> None:
        self.world = world
        self.catalog: Catalog = world.catalog
        self.settings = world.settings
        self.rng = rng
        self.student_id = student_id
        self.situation_type = situation_type
        self.enroll_date = date(covariates.cohort_year, 9, 1)
        self.direction_id = direction_id
        self.original_direction = direction_id
        self.covariates = covariates
        self.ability = covariates.ability
        self.events: list[Event] = []
        self.outcome: Outcome | None = None
        self.next_slot = 0
        self.closed_slot: dict[int, int] = {}
        self.spec_id: str | None = None
        self.spec_done = False
        self.transferred = False
        self.transfer_day: int | None = None
        self.last_spec_time: int | None = None
        self.latent_fatal_subject_id: str | None = None

    def build(self) -> Trajectory:
        self._enroll()
        scenario = self._scenario()
        self._study(scenario)
        if self.outcome is None:
            raise RuntimeError(f"student {self.student_id} finished without an outcome")
        kept = [event for event in self.events if event.time <= self.outcome.time]
        kept.sort(key=lambda event: event.time)
        return Trajectory(
            student_id=self.student_id,
            events=tuple(kept),
            outcome=self.outcome,
            latents=self._latents(scenario),
        )

    def _study(self, scenario: Scenario) -> None:
        for semester in range(1, 9):
            if scenario.fatal_semester is not None and semester > scenario.fatal_semester:
                break
            policy = self._policy(semester, scenario)
            window = (
                self.settings.leave_exam_window
                if scenario.leave_semester == semester
                else self.settings.exam_window
            )
            result = self._run_semester(
                semester,
                policy,
                window,
                force_last_profile=scenario.must_expel and semester == 8,
            )
            if result.expelled:
                return
            if scenario.fatal_semester == semester:
                raise RuntimeError("the fatal exam did not expel the student")
            if scenario.leave_semester == semester:
                self._academic_leave(semester, result)
            if scenario.transfer_after == semester:
                self._transfer(scenario)
                if semester >= 4:
                    self._specialize(on_transfer=True)
            elif semester == 4 and not self.spec_done:
                self._specialize(on_transfer=False, reserve_for_exit=scenario.exit_after == 4)
            if scenario.exit_after == semester:
                self._exit_university(semester)
                return
        if scenario.must_expel:
            raise RuntimeError("an expulsion trajectory reached the end of semester 8")
        self._graduate()

    def _scenario(self) -> Scenario:
        situation = self.situation_type
        band = self.settings.bands[situation]
        ability = self.ability
        if situation == TYPE_QUITTER:
            return Scenario(
                base_mode=MODE_QUITTER,
                slope=self._at_ability(band, self.settings.quitter_slope),
                start=self._at_ability(band, self.settings.quitter_start),
                must_expel=True,
            )
        if situation == TYPE_UNLUCKY:
            return Scenario(
                base_mode=MODE_MEDIOCRE,
                fatal_semester=pick_semester(ability, band, 1, 8, higher_earlier=False),
            )
        if situation == TYPE_AVERAGE:
            return Scenario(base_mode=MODE_AVERAGE)
        if situation == TYPE_LAZY:
            return Scenario(base_mode=MODE_LAZY)
        if situation == TYPE_PROBLEMS:
            low, high = self.settings.problems_slope
            return Scenario(
                base_mode=MODE_QUITTER,
                slope=self.rng.uniform(low, high),
                start=self.settings.problems_start,
                leave_semester=self.rng.randint(1, 4),
            )
        if situation == TYPE_DIRECTION:
            others = [
                direction_id
                for direction_id in self.catalog.direction_order
                if direction_id != self.direction_id
            ]
            return Scenario(
                base_mode=MODE_LAZY,
                transfer_after=pick_semester(ability, band, 2, 6, higher_earlier=True),
                transfer_direction_id=self.rng.choice(others),
            )
        if situation == TYPE_SPECIALIZATION:
            if ability >= self.settings.type7_lazy_from:
                return Scenario(base_mode=MODE_AVERAGE, post_mode=MODE_LAZY)
            sub_band = (band[0], self.settings.type7_lazy_from)
            slope = lerp(
                self.settings.post_spec_quitter_slope[0],
                self.settings.post_spec_quitter_slope[1],
                norm_in(ability, sub_band[0], sub_band[1]),
            )
            return Scenario(
                base_mode=MODE_AVERAGE,
                slope=slope,
                post_mode=MODE_QUITTER,
                post_slope=slope,
                post_start=self.settings.post_spec_quitter_start,
                post_origin=self.settings.post_spec_origin,
                must_expel=True,
            )
        if situation == TYPE_GENIUS:
            return Scenario(
                base_mode=MODE_GENIUS,
                exit_after=pick_semester(ability, band, 1, 6, higher_earlier=True),
            )
        if situation == TYPE_SMART:
            return Scenario(
                base_mode=MODE_SMART,
                slope=self.settings.smart_profile_slope,
                exit_after=pick_semester(ability, band, 1, 6, higher_earlier=True),
            )
        raise RuntimeError(f"unknown situation type {situation}")

    def _policy(self, semester: int, scenario: Scenario) -> Policy:
        ability = self.ability
        if scenario.fatal_semester is not None:
            if semester < scenario.fatal_semester:
                return Policy(MODE_MEDIOCRE, ability, protect=True)
            if semester == scenario.fatal_semester:
                return Policy(MODE_MEDIOCRE, ability, protect=True, choose_fatal=True)
            raise RuntimeError("policy requested after the fatal semester")
        if (
            self.transferred
            and scenario.transfer_after is not None
            and semester > scenario.transfer_after
        ):
            return Policy(MODE_AVERAGE, ability, protect=True)
        if self.spec_done and semester >= 5 and scenario.post_mode is not None:
            if scenario.post_mode == MODE_QUITTER:
                return Policy(
                    MODE_QUITTER,
                    ability,
                    slope=scenario.post_slope,
                    start=scenario.post_start,
                    origin=scenario.post_origin,
                    protect=False,
                )
            return Policy(MODE_LAZY, ability, protect=True)
        if scenario.leave_semester is not None and semester > scenario.leave_semester:
            return Policy(MODE_AVERAGE, ability, protect=True)
        if scenario.leave_semester == semester:
            return Policy(
                MODE_QUITTER,
                ability,
                slope=scenario.slope or 0.0,
                start=scenario.start,
                protect=False,
                attempt1_only=True,
            )
        if scenario.leave_semester is not None and semester < scenario.leave_semester:
            return Policy(
                MODE_QUITTER,
                ability,
                slope=scenario.slope or 0.0,
                start=scenario.start,
                protect=True,
            )
        return self._base_policy(scenario)

    def _base_policy(self, scenario: Scenario) -> Policy:
        ability = self.ability
        if scenario.base_mode == MODE_QUITTER:
            return Policy(
                MODE_QUITTER,
                ability,
                slope=scenario.slope or 0.0,
                start=scenario.start,
                protect=False,
            )
        if scenario.base_mode == MODE_GENIUS:
            return Policy(MODE_GENIUS, ability, protect=True)
        if scenario.base_mode == MODE_SMART:
            return Policy(MODE_SMART, ability, protect=True)
        if scenario.base_mode == MODE_LAZY:
            return Policy(MODE_LAZY, ability, protect=True)
        if scenario.base_mode == MODE_AVERAGE:
            return Policy(MODE_AVERAGE, ability, protect=True)
        raise RuntimeError(f"unsupported base mode {scenario.base_mode}")

    def _run_semester(
        self,
        semester: int,
        policy: Policy,
        exam_window: tuple[int, int],
        *,
        force_last_profile: bool,
    ) -> SemesterResult:
        subjects = list(
            self.catalog.subjects_for(self.direction_id, semester, self.spec_id)
        )
        slot = self.next_slot
        self.next_slot += 1
        self.closed_slot[semester] = slot
        if policy.choose_fatal:
            profile = [subject for subject in subjects if subject.profile]
            chosen = self.rng.choice(profile)
            self.latent_fatal_subject_id = chosen.id
            policy = replace(policy, fail_subject_id=chosen.id)
        subject_ids = [subject.id for subject in subjects]
        exam_days = self._place(subject_ids, exam_window)
        retake1_days = self._place(subject_ids, self.settings.retake1_window)
        retake2_days = self._place(subject_ids, self.settings.retake2_window)
        days = {1: exam_days, 2: retake1_days, 3: retake2_days}
        ordered = sorted(subjects, key=lambda subject: exam_days[subject.id])
        if force_last_profile:
            profile = [subject for subject in ordered if subject.profile]
            policy = replace(policy, fail_subject_id=profile[-1].id)
        by_id = {subject.id: subject for subject in subjects}
        # Attempts are interleaved by day. A third failure stops the semester,
        # so an exam scheduled after that day is not written.
        queue: list[tuple[int, str, int]] = [
            (exam_days[subject.id], subject.id, 1) for subject in subjects
        ]
        heapq.heapify(queue)
        failures: list[PlannedSubject] = []
        while queue:
            local, subject_id, attempt = heapq.heappop(queue)
            subject = by_id[subject_id]
            teacher = self.catalog.teacher_for(subject.id, self.covariates.cohort_year)
            moment = slot * self.settings.semester_length + local
            grade = self._grade(subject, policy, semester, attempt, teacher.kind)
            self.events.append(
                Event(
                    self._date(moment),
                    1,
                    GradePayload(
                        subject_id=subject.id,
                        teacher_id=teacher.id,
                        attempt=attempt,
                        grade=grade,
                    ),
                )
            )
            if grade >= 3:
                continue
            if policy.attempt1_only:
                failures.append(subject)
                continue
            if attempt == 3:
                self.outcome = Outcome(
                    RISK_EXPULSION, self._date(moment + self._lag())
                )
                return SemesterResult(slot, True, failures, max(exam_days.values()))
            heapq.heappush(queue, (days[attempt + 1][subject.id], subject.id, attempt + 1))
        return SemesterResult(slot, False, failures, max(exam_days.values()))

    def _grade(
        self,
        subject: PlannedSubject,
        policy: Policy,
        semester: int,
        attempt: int,
        teacher_kind: str,
    ) -> int:
        if policy.fail_subject_id == subject.id:
            return 2
        noise = 0.0
        if policy.mode != MODE_GENIUS:
            noise = self.rng.gauss(0.0, self.settings.grade_noise_sigma)
        return integer_grade(
            self.settings,
            policy,
            semester,
            profile=subject.profile,
            teacher_kind=teacher_kind,
            attempt=attempt,
            noise=noise,
        )

    def _academic_leave(self, semester: int, result: SemesterResult) -> None:
        # Attempt 1 uses the early part of the exam window, so the admin stamp
        # sits after those exams and before the retake window.
        leave_local = result.max_attempt1_local + 1
        if leave_local >= self.settings.retake1_window[0]:
            raise RuntimeError("academic leave collided with the retake window")
        leave_time = self._date(result.slot * self.settings.semester_length + leave_local)
        self.events.append(Event(leave_time, 4, TransferPayload(ACADEMIC_LEAVE)))
        return_slot = result.slot + 2 if result.slot % 2 == 0 else result.slot + 1
        if result.failures:
            self._catch_up(return_slot, semester, result.failures)
            self.closed_slot[semester] = return_slot
            self.next_slot = return_slot + 1
        else:
            self.next_slot = return_slot

    def _catch_up(self, slot: int, semester: int, failures: list[PlannedSubject]) -> None:
        policy = Policy(MODE_AVERAGE, self.ability, protect=True)
        subject_ids = [subject.id for subject in failures]
        days = self._place(subject_ids, self.settings.exam_window)
        for subject in sorted(failures, key=lambda item: days[item.id]):
            teacher = self.catalog.teacher_for(subject.id, self.covariates.cohort_year)
            grade = self._grade(subject, policy, semester, 2, teacher.kind)
            moment = slot * self.settings.semester_length + days[subject.id]
            self.events.append(
                Event(
                    self._date(moment),
                    1,
                    GradePayload(
                        subject_id=subject.id,
                        teacher_id=teacher.id,
                        attempt=2,
                        grade=grade,
                    ),
                )
            )

    def _transfer(self, scenario: Scenario) -> None:
        if scenario.transfer_direction_id is None or scenario.transfer_after is None:
            raise RuntimeError("internal transfer is missing a destination")
        day = self._admin_day(self.closed_slot[scenario.transfer_after])
        self.events.append(
            Event(self._date(day), 4, TransferPayload(scenario.transfer_direction_id))
        )
        self.transfer_day = day
        self.direction_id = scenario.transfer_direction_id
        self.transferred = True
        self.spec_id = None
        self.spec_done = False

    def _specialize(self, *, on_transfer: bool, reserve_for_exit: bool = False) -> None:
        options = self.catalog.specs_by_direction[self.direction_id]
        spec_id = self.rng.choice(options)
        if on_transfer:
            if self.transfer_day is None:
                raise RuntimeError("specialization on transfer day without a transfer")
            day = self.transfer_day
        else:
            start, end = self.settings.admin_window
            if reserve_for_exit:
                end = max(start, end - 4)
            base = self.closed_slot[4] * self.settings.semester_length
            day = base + self.rng.randint(start, end)
        self.events.append(Event(self._date(day), 3, SpecializationPayload(spec_id)))
        self.spec_id = spec_id
        self.spec_done = True
        self.last_spec_time = day

    def _exit_university(self, semester: int) -> None:
        slot = self.closed_slot[semester]
        base = slot * self.settings.semester_length
        start, end = self.settings.admin_window
        earliest = base + start
        latest = base + end
        if self.last_spec_time is not None and earliest <= self.last_spec_time <= latest:
            earliest = self.last_spec_time + 1
        if earliest > latest:
            raise RuntimeError("no admin day left after specialization")
        self.outcome = Outcome(
            RISK_TRANSFER, self._date(self.rng.randint(earliest, latest))
        )

    def _graduate(self) -> None:
        last_exam = max(event.time for event in self.events if event.kind == 1)
        self.outcome = Outcome(
            RISK_GRADUATION, last_exam + timedelta(days=self._lag())
        )

    def _enroll(self) -> None:
        payload = EnrollmentPayload(
            direction_id=self.direction_id,
            ege=tuple(EgeScore(subject_id, score) for subject_id, score in self.covariates.ege),
            sex=self.covariates.sex,
            age=self.covariates.age,
            region_id=self.covariates.region_id,
        )
        self.events.append(Event(self.enroll_date, 2, payload))

    def _latents(self, scenario: Scenario) -> Latents:
        exit_after = scenario.exit_after
        if exit_after is None:
            exit_after = scenario.transfer_after
        return Latents(
            situation_type=self.situation_type,
            ability=self.ability,
            group_id=f"{self.original_direction}_g{self.covariates.group_index}",
            cohort_year=self.covariates.cohort_year,
            slope=scenario.slope,
            leave_semester=scenario.leave_semester,
            fatal_subject_id=self.latent_fatal_subject_id,
            fatal_semester=scenario.fatal_semester,
            exit_after_semester=exit_after,
            post_spec_regime=scenario.post_mode,
            transfer_direction_id=scenario.transfer_direction_id,
        )

    def _date(self, day: int) -> date:
        return self.enroll_date + timedelta(days=day)

    def _place(self, subject_ids: list[str], window: tuple[int, int]) -> dict[str, int]:
        return assign_days(
            subject_ids,
            window,
            direction_id=self.direction_id,
            group_index=self.covariates.group_index,
        )

    def _admin_day(self, slot: int) -> int:
        start, end = self.settings.admin_window
        return slot * self.settings.semester_length + self.rng.randint(start, end)

    def _lag(self) -> int:
        return self.rng.randint(self.settings.admin_lag_min, self.settings.admin_lag_max)

    def _at_ability(self, band: tuple[float, float], pair: tuple[float, float]) -> float:
        return lerp(pair[0], pair[1], norm_in(self.ability, band[0], band[1]))
