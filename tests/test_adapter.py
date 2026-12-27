import csv
import json
import shutil
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from masters_thesis.generator import (
    ACADEMIC_LEAVE,
    RISK_EXPULSION,
    RISK_GRADUATION,
    RISK_TRANSFER,
    CatalogError,
    load_world,
    to_text,
    write_train_csv,
)
from masters_thesis.generator.catalog import default_config_dir
from masters_thesis.generator.models import (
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


ENROLL_DATE = date(2020, 9, 1)
EXAM_DATE = ENROLL_DATE + timedelta(days=120)
SPEC_DATE = ENROLL_DATE + timedelta(days=640)
LEAVE_DATE = ENROLL_DATE + timedelta(days=700)
TRANSFER_DATE = ENROLL_DATE + timedelta(days=710)


def trajectory(outcome: Outcome) -> Trajectory:
    return Trajectory(
        student_id=1,
        events=(
            Event(
                time=ENROLL_DATE,
                kind=2,
                payload=EnrollmentPayload(
                    direction_id="pmi",
                    ege=(
                        EgeScore("russian", 91),
                        EgeScore("math", 85),
                        EgeScore("informatics", 77),
                    ),
                    sex="f",
                    age=18,
                    region_id="spb",
                ),
            ),
            Event(
                time=EXAM_DATE,
                kind=1,
                payload=GradePayload(
                    subject_id="cs_s1_c1",
                    teacher_id="cs_s1_c1__even",
                    attempt=2,
                    grade=4,
                ),
            ),
            Event(
                time=SPEC_DATE,
                kind=3,
                payload=SpecializationPayload("pmi_sys"),
            ),
            Event(
                time=LEAVE_DATE,
                kind=4,
                payload=TransferPayload(ACADEMIC_LEAVE),
            ),
            Event(
                time=TRANSFER_DATE,
                kind=4,
                payload=TransferPayload("ivt"),
            ),
        ),
        outcome=outcome,
        latents=Latents(
            situation_type=1,
            ability=0.5,
            group_id="pmi_g0",
            cohort_year=2020,
        ),
    )


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = load_world()

    def test_story_uses_the_template(self):
        outcomes = (
            (
                RISK_EXPULSION,
                ENROLL_DATE + timedelta(days=800),
                f"ОТЧ {(ENROLL_DATE + timedelta(days=800)).isoformat()}",
            ),
            (
                RISK_GRADUATION,
                ENROLL_DATE + timedelta(days=900),
                f"ВЫП {(ENROLL_DATE + timedelta(days=900)).isoformat()}",
            ),
            (
                RISK_TRANSFER,
                ENROLL_DATE + timedelta(days=1000),
                f"УНИ {(ENROLL_DATE + timedelta(days=1000)).isoformat()}",
            ),
        )
        catalog = self.world.catalog
        fio = catalog.teachers_by_id["cs_s1_c1__even"].fio
        body = "\n".join(
            (
                "ЗАЧ Ж Санкт-Петербург 18 Прикладная математика и информатика "
                f"ЕГЭ 91 Русский язык, 85 Математика, 77 Информатика "
                f"{ENROLL_DATE.isoformat()}",
                f"ЭКЗ История 4 {fio} {EXAM_DATE.isoformat()} 2",
                f"СПЕЦ Системное программирование {SPEC_DATE.isoformat()}",
                f"АКАД {LEAVE_DATE.isoformat()}",
                f"ПЕР Информатика и вычислительная техника {TRANSFER_DATE.isoformat()}",
            )
        )
        for risk, time, ending in outcomes:
            with self.subTest(risk=risk):
                text = to_text(trajectory(Outcome(risk, time)), self.world)
                self.assertEqual(text, f"{body}\n{ending}")
        # The compact grammar has no service phrases left to trim later.
        text = to_text(
            trajectory(Outcome(RISK_EXPULSION, ENROLL_DATE + timedelta(days=800))),
            self.world,
        )
        for legacy in (
            "СПИСОК ЗАЧИСЛЕНИЯ",
            "ПОЛНЫЙ ТЕКСТ",
            "В ДНЕ",
            "БАЛЛОВ ПО",
            "ПОЛУЧИЛ ПО ЭКЗАМЕНУ",
            "У ПРЕПОДАВАТЕЛЯ",
            "ПОПЫТКА",
            "ПОСТУПИЛ НА",
            "ПЕРЕВЕЛСЯ",
            "БЫЛ ОТЧИСЛЕН",
            "УСПЕШНО ВЫПУСТИЛСЯ",
        ):
            with self.subTest(legacy=legacy):
                self.assertNotIn(legacy, text)

    def test_train_csv_keeps_newlines_inside_the_text_cell(self):
        student = trajectory(Outcome(RISK_EXPULSION, ENROLL_DATE + timedelta(days=800)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.csv"
            write_train_csv([student], path, self.world)
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["student_id", "text"])
        self.assertEqual(rows[1][0], "1")
        self.assertEqual(rows[1][1], to_text(student, self.world))
        self.assertIn("\n", rows[1][1])


class TeacherFioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = load_world()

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
                load_world(config)
        self.assertIn("fio", str(caught.exception))
