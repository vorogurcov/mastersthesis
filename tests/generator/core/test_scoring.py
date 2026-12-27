import unittest

from masters_thesis.generator import StudentGenerator
from masters_thesis.generator.core.scoring import (
    MODE_AVERAGE,
    MODE_GENIUS,
    MODE_SMART,
    Policy,
    integer_grade,
)


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = StudentGenerator().world.settings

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
