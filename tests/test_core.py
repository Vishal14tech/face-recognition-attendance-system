import unittest
from datetime import datetime, time

from attendance_system.core import (
    LabelMap,
    Student,
    decide_match,
    make_attendance_record,
)


class CoreTests(unittest.TestCase):
    def test_student_requires_consent(self):
        with self.assertRaises(ValueError):
            Student("STU001", "Test Student", "Computer Science").validate()

    def test_student_validation_normalises_spaces(self):
        student = Student(
            "STU001",
            "  Test   Student ",
            " Computer   Science ",
            " CSE-A ",
            consent_given=True,
        ).validate()
        self.assertEqual(student.name, "Test Student")
        self.assertEqual(student.department, "Computer Science")

    def test_invalid_person_id_rejected(self):
        with self.assertRaises(ValueError):
            Student("bad id!", "Test Student", "CS", consent_given=True).validate()

    def test_label_mapping_is_stable(self):
        label_map = LabelMap.from_person_ids(["STU002", "STU001", "STU002"])
        self.assertEqual(label_map.label_to_person, {0: "STU001", 1: "STU002"})
        self.assertEqual(label_map.person_for_label(1), "STU002")
        self.assertEqual(label_map.label_for_person("STU001"), 0)

    def test_threshold_accepts_close_match(self):
        label_map = LabelMap.from_person_ids(["STU001"])
        decision = decide_match(0, 42.5, label_map, threshold=70)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.person_id, "STU001")

    def test_threshold_rejects_unknown_distance(self):
        label_map = LabelMap.from_person_ids(["STU001"])
        decision = decide_match(0, 95.0, label_map, threshold=70)
        self.assertFalse(decision.accepted)
        self.assertIsNone(decision.person_id)

    def test_unenrolled_label_rejected(self):
        decision = decide_match(99, 10.0, LabelMap.from_person_ids(["STU001"]))
        self.assertFalse(decision.accepted)

    def test_late_status(self):
        record = make_attendance_record(
            "STU001",
            session="Morning",
            marked_at=datetime(2026, 12, 20, 9, 20),
            late_after=time(9, 15),
        )
        self.assertEqual(record.status, "Late")
        self.assertEqual(record.attendance_date, "2026-12-20")


if __name__ == "__main__":
    unittest.main()
