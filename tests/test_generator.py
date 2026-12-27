import json
import random
import shutil
import tempfile
import unittest
from collections import defaultdict
from datetime import date
from pathlib import Path

from masters_thesis.generator import (
    ACADEMIC_LEAVE,
    CatalogError,
    generate,
    generate_one,
    load_world,
)
from masters_thesis.generator.ability import ability_value, pick_semester
from masters_thesis.generator.catalog import default_config_dir
from masters_thesis.generator.models import GradePayload
from masters_thesis.generator.scoring import (
    MODE_AVERAGE,
    MODE_GENIUS,
    MODE_SMART,
    Policy,
    integer_grade,
)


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


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = load_world()

    def test_default_catalog_shares_institute_commons(self):
        catalog = self.world.catalog
        for semester in range(1, 9):
            pmi = catalog.plans["pmi"][semester].common
            ivt = catalog.plans["ivt"][semester].common
            ling = catalog.plans["ling"][semester].common
            self.assertEqual(pmi, ivt)
            self.assertNotEqual(pmi, ling)
            self.assertGreater(len(pmi), 0)

    def test_weights_make_genius_the_smallest_group(self):
        weights = self.world.settings.weights
        self.assertEqual(sum(weights.values()), 100)
        others = min(weight for situation, weight in weights.items() if situation != 8)
        self.assertLess(weights[8], others)

    def test_overlapping_teacher_pools_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp)
            shutil.copytree(default_config_dir(), config, dirs_exist_ok=True)
            path = config / "teachers.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            duplicate = dict(raw["teachers"][0])
            duplicate["institute_id"] = "hum" if duplicate["institute_id"] == "cs" else "cs"
            raw["teachers"].append(duplicate)
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(CatalogError) as caught:
                load_world(config)
        self.assertIn("overlap", str(caught.exception))


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_world().settings

    def test_thresholds_and_teacher_shift(self):
        settings = self.settings
        policy = Policy(MODE_AVERAGE, ability=0.7)
        normal = integer_grade(
            settings, policy, 1, profile=False, teacher_kind="normal", attempt=1, noise=0.0
        )
        harsh = integer_grade(
            settings, policy, 1, profile=False, teacher_kind="harsh", attempt=1, noise=0.0
        )
        generous = integer_grade(
            settings, policy, 1, profile=False, teacher_kind="generous", attempt=1, noise=0.0
        )
        self.assertEqual(normal, 5)
        self.assertEqual(harsh, 4)
        self.assertEqual(generous, 5)
        genius = integer_grade(
            settings,
            Policy(MODE_GENIUS, ability=0.1),
            1,
            profile=True,
            teacher_kind="harsh",
            attempt=1,
            noise=0.0,
        )
        self.assertEqual(genius, 5)

    def test_smart_quitter_keeps_a_five_on_common_subjects(self):
        policy = Policy(MODE_SMART, ability=1.1)
        for kind in ("harsh", "normal", "generous"):
            for noise in (-0.2, 0.0, 0.2):
                grade = integer_grade(
                    self.settings,
                    policy,
                    6,
                    profile=False,
                    teacher_kind=kind,
                    attempt=1,
                    noise=noise,
                )
                self.assertEqual(grade, 5)

    def test_ability_responds_to_scores_age_and_city(self):
        settings = self.settings
        base = dict(
            russian=0.7,
            russian_profile=False,
            other_squares=(0.5, 0.5),
            age=20,
            smallness=0.0,
            settings=settings,
            noise=0.0,
        )
        self.assertGreater(ability_value(**{**base, "russian": 0.95}), ability_value(**base))
        self.assertGreater(
            ability_value(**{**base, "other_squares": (0.9, 0.9)}),
            ability_value(**base),
        )
        self.assertGreater(
            ability_value(**{**base, "russian_profile": True}),
            ability_value(**base),
        )
        self.assertGreater(ability_value(**base), ability_value(**{**base, "age": 25}))
        self.assertGreater(ability_value(**{**base, "smallness": 1.0}), ability_value(**base))

    def test_semester_window_follows_ability(self):
        band = (0.0, 1.0)
        self.assertEqual(pick_semester(1.0, band, 1, 6, higher_earlier=True), 1)
        self.assertEqual(pick_semester(0.0, band, 1, 6, higher_earlier=True), 6)
        self.assertEqual(pick_semester(0.0, band, 1, 8, higher_earlier=False), 1)
        self.assertEqual(pick_semester(1.0, band, 1, 8, higher_earlier=False), 8)
        self.assertLess(
            pick_semester(0.8, band, 2, 6, higher_earlier=True),
            pick_semester(0.2, band, 2, 6, higher_earlier=True),
        )


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = load_world()

    def test_generate_is_reproducible_and_rejects_a_negative_count(self):
        self.assertEqual(generate(6, seed=11), generate(6, seed=11))
        self.assertNotEqual(generate(6, seed=11), generate(6, seed=12))
        self.assertEqual(generate(0, seed=1), [])
        with self.assertRaises(ValueError):
            generate(-1, seed=1)

    def test_stream_shape_and_terminal_attempt(self):
        rng = random.Random(4)
        seen_parity = set()
        for situation in range(1, 10):
            for index in range(6):
                trajectory = generate_one(index, rng, self.world, situation_type=situation)
                self._assert_shape(trajectory)
                for event in grade_events(trajectory):
                    if event.payload.teacher_id.endswith("__even"):
                        seen_parity.add("even")
                    if event.payload.teacher_id.endswith("__odd"):
                        seen_parity.add("odd")
        self.assertEqual(seen_parity, {"even", "odd"})

    def test_graduating_student_has_the_planned_exam_counts(self):
        trajectory = generate_one(
            1,
            random.Random(5),
            self.world,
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
            trajectory = generate_one(
                1,
                random.Random(6),
                self.world,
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
                    trajectory = generate_one(
                        index,
                        rng,
                        self.world,
                        situation_type=situation,
                        direction_id=direction_id,
                    )
                    seen.add(_only_spec(trajectory))
                self.assertEqual(seen, set(spec_ids))

    def test_genius_grades_and_specialization_window(self):
        rng = random.Random(8)
        for index in range(40):
            trajectory = generate_one(index, rng, self.world, situation_type=8)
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
            trajectory = generate_one(index, rng, self.world, situation_type=2)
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
            trajectory = generate_one(index, rng, self.world, situation_type=5)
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
            trajectory = generate_one(index, rng, self.world, situation_type=6)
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
            trajectory = generate_one(index, rng, self.world, situation_type=9)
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


if __name__ == "__main__":
    unittest.main()
