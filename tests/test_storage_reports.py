import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from attendance_system.core import Student, make_attendance_record
from attendance_system.reports import (
    absent_students,
    attendance_dataframe,
    daily_summary,
    export_csv,
    export_excel,
    person_summary,
    students_dataframe,
)
from attendance_system.storage import AttendanceStore


class StorageReportTests(unittest.TestCase):
    def setUp(self):
        self.store = AttendanceStore(":memory:")
        self.store.add_student(
            Student("STU001", "Aarav Sharma", "Computer Science", "CSE-A", True)
        )
        self.store.add_student(
            Student("STU002", "Meera Patel", "Computer Science", "CSE-A", True)
        )

    def tearDown(self):
        self.store.close()

    def test_duplicate_attendance_prevented_same_session(self):
        record = make_attendance_record(
            "STU001",
            session="Morning",
            marked_at=datetime(2026, 12, 20, 9, 2),
        )
        self.assertTrue(self.store.mark_attendance(record))
        self.assertFalse(self.store.mark_attendance(record))
        self.assertEqual(len(self.store.list_attendance()), 1)

    def test_same_person_can_mark_different_session(self):
        morning = make_attendance_record(
            "STU001", "Morning", datetime(2026, 12, 20, 9, 2)
        )
        afternoon = make_attendance_record(
            "STU001", "Afternoon", datetime(2026, 12, 20, 14, 2)
        )
        self.assertTrue(self.store.mark_attendance(morning))
        self.assertTrue(self.store.mark_attendance(afternoon))

    def test_unknown_student_cannot_mark(self):
        record = make_attendance_record(
            "STU999", "Morning", datetime(2026, 12, 20, 9, 2)
        )
        with self.assertRaises(ValueError):
            self.store.mark_attendance(record)

    def test_reports_and_absentees(self):
        self.store.mark_attendance(
            make_attendance_record("STU001", "Morning", datetime(2026, 12, 20, 9, 2))
        )
        students = students_dataframe(
            [student.to_dict() for student in self.store.list_students()]
        )
        attendance = attendance_dataframe(self.store.list_attendance())
        self.assertEqual(int(daily_summary(attendance).iloc[0]["total_marked"]), 1)
        summary = person_summary(attendance, students)
        self.assertEqual(
            int(summary.loc[summary["person_id"] == "STU002", "days_present"].iloc[0]),
            0,
        )
        absentees = absent_students(students, attendance, "2026-12-20", "Morning")
        self.assertEqual(absentees["person_id"].tolist(), ["STU002"])

    def test_csv_and_excel_exports(self):
        self.store.mark_attendance(
            make_attendance_record("STU001", "Morning", datetime(2026, 12, 20, 9, 2))
        )
        students = students_dataframe(
            [student.to_dict() for student in self.store.list_students()]
        )
        attendance = attendance_dataframe(self.store.list_attendance())
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = export_csv(attendance, Path(temp_dir) / "attendance.csv")
            excel_path = export_excel(
                attendance, Path(temp_dir) / "attendance.xlsx", students
            )
            self.assertTrue(csv_path.exists())
            self.assertGreater(csv_path.stat().st_size, 0)
            self.assertTrue(excel_path.exists())
            self.assertGreater(excel_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
