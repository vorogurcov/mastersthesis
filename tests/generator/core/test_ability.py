import unittest

from masters_thesis.generator import StudentGenerator
from masters_thesis.generator.core.ability import ability_value, pick_semester


class AbilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = StudentGenerator().world.settings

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
        self.assertGreater(
            ability_value(**{**base, "smallness": 1.0}),
            ability_value(**base),
        )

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
