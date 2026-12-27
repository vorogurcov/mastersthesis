import json
import shutil
import tempfile
import unittest
from pathlib import Path

from masters_thesis.generator import CatalogError, StudentGenerator
from masters_thesis.generator.core.catalog import default_config_dir


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = StudentGenerator()
        cls.world = cls.generator.world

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
                StudentGenerator(config)
        self.assertIn("overlap", str(caught.exception))


class TeacherFioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = StudentGenerator()
        cls.world = cls.generator.world

    def test_every_teacher_has_a_unique_three_word_fio(self):
        teachers = list(self.world.catalog.teachers_by_id.values())
        self.assertEqual(len(teachers), 304)
        fios = [teacher.fio for teacher in teachers]
        self.assertEqual(len(set(fios)), 304)
        for teacher in teachers:
            surname, _given, patronymic = teacher.fio.split()
            self.assertRegex(teacher.fio, r"^[А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+$")
            if patronymic.endswith("на"):
                self.assertTrue(surname.endswith("а"))
            else:
                self.assertTrue(patronymic.endswith("вич"))
                self.assertFalse(surname.endswith("а"))
        groups = [
            [teacher for teacher in teachers if teacher.kind == "harsh"],
            [teacher for teacher in teachers if teacher.kind == "generous"],
            [teacher for teacher in teachers if teacher.parity == "even"],
            [teacher for teacher in teachers if teacher.parity == "odd"],
        ]
        for group in groups:
            genders = {
                "f" if teacher.fio.split()[2].endswith("на") else "m" for teacher in group
            }
            self.assertEqual(genders, {"f", "m"})

    def test_duplicate_fio_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp)
            shutil.copytree(default_config_dir(), config, dirs_exist_ok=True)
            path = config / "teachers.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["teachers"][1]["fio"] = raw["teachers"][0]["fio"]
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(CatalogError) as caught:
                StudentGenerator(config)
        self.assertIn("fio", str(caught.exception))
