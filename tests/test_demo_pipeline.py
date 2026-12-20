import tempfile
import unittest
from pathlib import Path

from attendance_system.reports import attendance_dataframe, daily_summary
from attendance_system.storage import AttendanceStore
from cli import cmd_init_demo
from generate_sample_data import generate_demo_patterns


class DemoPipelineTests(unittest.TestCase):
    def test_demo_patterns_are_generated_without_real_faces(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = generate_demo_patterns(Path(temp_dir))
            self.assertEqual(len(paths), 6)
            self.assertTrue(all(path.exists() for path in paths))

    def test_init_demo_seeds_fictional_records_and_skips_duplicates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "attendance.db"
            args = type("Args", (), {"db": str(db_path)})()
            self.assertEqual(cmd_init_demo(args), 0)
            self.assertEqual(cmd_init_demo(args), 0)
            with AttendanceStore(db_path) as store:
                self.assertEqual(len(store.list_students()), 6)
                attendance = attendance_dataframe(store.list_attendance())
            self.assertEqual(len(attendance), 14)
            self.assertEqual(int(daily_summary(attendance)["total_marked"].sum()), 14)


if __name__ == "__main__":
    unittest.main()
