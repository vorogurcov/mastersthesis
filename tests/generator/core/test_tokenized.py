import random
import re
import unittest

from masters_thesis.generator import StudentGenerator


class TokenVocabularyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = StudentGenerator()
        cls.world = cls.generator.world
        cls.vocabulary = cls.generator.token_vocabulary()

    def test_vocabulary_is_unique_and_contains_format_tokens(self):
        self.assertIsInstance(self.vocabulary, list)
        self.assertEqual(len(self.vocabulary), len(set(self.vocabulary)))
        for token in (
            "<|enroll|>",
            "<|exam|>",
            "<|specialization|>",
            "<|transfer|>",
            "<|academic_leave|>",
            "<|expulsion|>",
            "<|graduation|>",
            "<|university_transfer|>",
            "<|year_rel_0|>",
            "<|year_rel_4|>",
            "<|month_12|>",
            "<|day_31|>",
            "<|dt_0|>",
            "<|dt_366_plus|>",
            "<|sex_m|>",
            "<|sex_f|>",
            "<|age_17_19|>",
            "<|age_25_plus|>",
            "<|ege_55_59|>",
            "<|attempt_1|>",
            "<|grade_2|>",
            "<|grade_5|>",
        ):
            with self.subTest(token=token):
                self.assertIn(token, self.vocabulary)
        self.assertNotIn("<|year_rel_5|>", self.vocabulary)

    def test_vocabulary_expands_catalog_identifiers(self):
        catalog = self.world.catalog
        for region_id in catalog.region_order:
            self.assertIn(f"<|region_{region_id}|>", self.vocabulary)
        for direction_id in catalog.direction_order:
            self.assertIn(f"<|direction_{direction_id}|>", self.vocabulary)
        for specialization_id in catalog.specializations:
            self.assertIn(f"<|specialization_{specialization_id}|>", self.vocabulary)
        for teacher_id in catalog.teachers_by_id:
            self.assertIn(f"<|teacher_{teacher_id}|>", self.vocabulary)
        for direction in catalog.directions.values():
            for requirement in direction.ege:
                self.assertIn(
                    f"<|ege_subject_{requirement.subject_id}|>", self.vocabulary
                )
        for direction_id in catalog.direction_order:
            for subject_id in catalog.subject_ids_of(direction_id):
                self.assertIn(f"<|exam_{subject_id}|>", self.vocabulary)

    def test_tokenized_text_is_concatenated_without_separators(self):
        trajectory = self.generator.generate(1, seed=1)[0]
        text = self.generator.to_tokenized_text(trajectory)
        tokens = re.findall(r"<\|[^|]+\|>", text)
        self.assertEqual("".join(tokens), text)
        for separator in (" ", ",", "\n"):
            self.assertNotIn(separator, text)

    def test_every_generated_token_is_in_the_vocabulary(self):
        rng = random.Random(4)
        known = set(self.vocabulary)
        for situation in range(1, 10):
            for index in range(10):
                trajectory = self.generator.generate_one(
                    index, rng, situation_type=situation
                )
                text = self.generator.to_tokenized_text(trajectory)
                for token in re.findall(r"<\|[^|]+\|>", text):
                    self.assertIn(token, known)
