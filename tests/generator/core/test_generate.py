import random
import unittest
from collections import defaultdict
from datetime import date

from masters_thesis.generator import ACADEMIC_LEAVE, StudentGenerator
from masters_thesis.generator.core.models import GradePayload


def slot_of(trajectory, moment):
    enroll_date = trajectory.events[0].time
    return (moment - enroll_date).days // 150


def local_day_of(trajectory, moment):
    enroll_date = trajectory.events[0].time
    return (moment - enroll_date).days % 150


def grade_events(trajectory):
    events = []
    for event in trajectory.events:
        if event.kind != 1:
            continue
        if not isinstance(event.payload, GradePayload):
            raise AssertionError("grade event has the wrong payload")
        events.append(event)
    return events


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = StudentGenerator()
        cls.world = cls.generator.world

    def test_stream_shape_and_terminal_attempt(self):
        rng = random.Random(4)
        seen_parity = set()
        for situation in range(1, 10):
            for index in range(6):
                trajectory = self.generator.generate_one(index, rng, situation_type=situation)
                self._assert_shape(trajectory)
                for event in grade_events(trajectory):
                    if event.payload.teacher_id.endswith("__even"):
                        seen_parity.add("even")
                    if event.payload.teacher_id.endswith("__odd"):
                        seen_parity.add("odd")
        self.assertEqual(seen_parity, {"even", "odd"})

    def test_graduating_student_has_the_planned_exam_counts(self):
        trajectory = self.generator.generate_one(
            1,
            random.Random(5),
            situation_type=3,
            direction_id="pmi",
        )
        self.assertEqual(trajectory.outcome.risk, 2)
        self.assertEqual(_spec_ids(trajectory), [_only_spec(trajectory)])
        counts = defaultdict(list)
        for event in grade_events(trajectory):
            if event.payload.attempt != 1:
                continue
            slot = slot_of(trajectory, event.time)
            counts[slot].append(local_day_of(trajectory, event.time))
        for semester in range(1, 5):
            days = counts[semester - 1]
            self.assertEqual(len(days), 6)
            self.assertEqual(len(days), len(set(days)))
            self.assertTrue(all(100 <= day <= 119 for day in days))
        for semester in range(5, 9):
            days = counts[semester - 1]
            self.assertEqual(len(days), 5)
            self.assertEqual(len(days), len(set(days)))

    def test_institute_commons_appear_for_both_directions(self):
        common = self.world.catalog.plans["pmi"][1].common[0]
        for direction_id in ("pmi", "ivt"):
            trajectory = self.generator.generate_one(
                1,
                random.Random(6),
                situation_type=3,
                direction_id=direction_id,
            )
            subjects = {event.payload.subject_id for event in grade_events(trajectory)}
            self.assertIn(common, subjects)

    def test_specialization_pool_is_the_whole_direction_list(self):
        for situation in (3, 7):
            for direction_id, spec_ids in self.world.catalog.specs_by_direction.items():
                seen = set()
                rng = random.Random(situation * 100 + len(direction_id))
                for index in range(50):
                    trajectory = self.generator.generate_one(
                        index,
                        rng,
                        situation_type=situation,
                        direction_id=direction_id,
                    )
                    seen.add(_only_spec(trajectory))
                self.assertEqual(seen, set(spec_ids))

    def test_genius_grades_and_specialization_window(self):
        rng = random.Random(8)
        for index in range(40):
            trajectory = self.generator.generate_one(index, rng, situation_type=8)
            self.assertEqual(trajectory.outcome.risk, 3)
            self.assertTrue(all(event.payload.grade == 5 for event in grade_events(trajectory)))
            exit_after = trajectory.latents.exit_after_semester
            self.assertEqual(len(_spec_ids(trajectory)), 1 if exit_after >= 4 else 0)
            self._assert_shape(trajectory)

    def test_unlucky_expulsion_follows_ability_and_the_spec_window(self):
        rng = random.Random(2)
        pairs = []
        saw_early = saw_late = False
        for index in range(160):
            trajectory = self.generator.generate_one(index, rng, situation_type=2)
            fatal = trajectory.latents.fatal_semester
            pairs.append((trajectory.latents.ability, fatal))
            has_spec = bool(_spec_ids(trajectory))
            if fatal <= 4:
                self.assertFalse(has_spec)
                saw_early = True
            else:
                self.assertTrue(has_spec)
                saw_late = True
            self._assert_third_failure_is_last(trajectory)
        ordered = [semester for _, semester in sorted(pairs)]
        self.assertEqual(ordered, sorted(ordered))
        self.assertLess(min(ordered), max(ordered))
        self.assertTrue(saw_early and saw_late)

    def test_academic_leave_keeps_passed_subjects(self):
        rng = random.Random(5)
        saw_retake = False
        saw_fall = saw_spring = False
        for index in range(30):
            trajectory = self.generator.generate_one(index, rng, situation_type=5)
            self.assertEqual(trajectory.outcome.risk, 2)
            self.assertEqual(len(_spec_ids(trajectory)), 1)
            leaves = [
                event
                for event in trajectory.events
                if event.kind == 4 and event.payload.destination == ACADEMIC_LEAVE
            ]
            self.assertEqual(len(leaves), 1)
            leave = leaves[0]
            if slot_of(trajectory, leave.time) % 2 == 0:
                saw_fall = True
            else:
                saw_spring = True
            grouped = defaultdict(list)
            for event in grade_events(trajectory):
                grouped[event.payload.subject_id].append(event)
            for events in grouped.values():
                before = [event for event in events if event.time < leave.time]
                after = [event for event in events if event.time > leave.time]
                if not before:
                    continue
                last = before[-1]
                if last.payload.grade >= 3:
                    self.assertEqual(after, [])
                else:
                    saw_retake = True
                    self.assertEqual(len(after), 1)
                    self.assertEqual(after[0].payload.attempt, last.payload.attempt + 1)
                    self.assertGreaterEqual(after[0].payload.grade, 3)
            next_grades = [event for event in grade_events(trajectory) if event.time > leave.time]
            self.assertTrue(next_grades)
            leave_slot = slot_of(trajectory, leave.time)
            next_slot = slot_of(trajectory, min(event.time for event in next_grades))
            expected = leave_slot + (2 if leave_slot % 2 == 0 else 1)
            self.assertGreaterEqual(next_slot, expected)
            self.assertFalse(any(event.payload.attempt >= 3 for event in grade_events(trajectory)))
        self.assertTrue(saw_retake and saw_fall and saw_spring)

    def test_direction_transfer_switches_the_plan(self):
        rng = random.Random(6)
        seen = set()
        for index in range(80):
            trajectory = self.generator.generate_one(index, rng, situation_type=6)
            seen.add(trajectory.latents.exit_after_semester)
            self.assertEqual(trajectory.outcome.risk, 2)
            transfer = next(
                event
                for event in trajectory.events
                if event.kind == 4 and event.payload.destination != ACADEMIC_LEAVE
            )
            new_direction = trajectory.latents.transfer_direction_id
            old_direction = trajectory.events[0].payload.direction_id
            self.assertEqual(transfer.payload.destination, new_direction)
            allowed = self.world.catalog.subject_ids_of(new_direction)
            for event in grade_events(trajectory):
                if event.time > transfer.time:
                    self.assertIn(event.payload.subject_id, allowed)
            for event in trajectory.events:
                if event.kind != 3:
                    continue
                spec_direction = self.world.catalog.specializations[
                    event.payload.specialization_id
                ].direction_id
                if event.time >= transfer.time:
                    self.assertEqual(spec_direction, new_direction)
                else:
                    self.assertEqual(spec_direction, old_direction)
            exit_after = trajectory.latents.exit_after_semester
            self.assertEqual(len(_spec_ids(trajectory)), 2 if exit_after >= 5 else 1)
        self.assertTrue({2, 3, 4, 5, 6} <= seen)

    def test_smart_quitter_scores_five_on_common_subjects(self):
        rng = random.Random(9)
        for index in range(20):
            trajectory = self.generator.generate_one(index, rng, situation_type=9)
            self.assertEqual(trajectory.outcome.risk, 3)
            direction_id = trajectory.events[0].payload.direction_id
            for event in grade_events(trajectory):
                if self.world.catalog.is_profile(direction_id, event.payload.subject_id):
                    continue
                self.assertEqual(event.payload.grade, 5)

    def _assert_shape(self, trajectory):
        self.assertEqual(trajectory.events[0].kind, 2)
        self.assertEqual(
            trajectory.events[0].time,
            date(trajectory.latents.cohort_year, 9, 1),
        )
        self.assertEqual(len(trajectory.events[0].payload.ege), 3)
        times = [event.time for event in trajectory.events]
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(event.time <= trajectory.outcome.time for event in trajectory.events))
        self.assertIn(trajectory.outcome.risk, (1, 2, 3))
        grades = grade_events(trajectory)
        self.assertTrue(grades)
        for event in grades:
            self.assertIn(event.payload.grade, (2, 3, 4, 5))
            self.assertIn(event.payload.attempt, (1, 2, 3))
        if trajectory.outcome.risk == 1:
            self._assert_third_failure_is_last(trajectory)
        else:
            self.assertFalse(any(event.payload.attempt >= 3 for event in grades))

    def _assert_third_failure_is_last(self, trajectory):
        grades = grade_events(trajectory)
        failures = [
            event
            for event in grades
            if event.payload.attempt == 3 and event.payload.grade == 2
        ]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].time, max(event.time for event in grades))


def _spec_ids(trajectory):
    return [
        event.payload.specialization_id
        for event in trajectory.events
        if event.kind == 3
    ]


def _only_spec(trajectory):
    specs = _spec_ids(trajectory)
    if len(specs) != 1:
        raise AssertionError(specs)
    return specs[0]
