"""SQLite storage for students and attendance records."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

from .core import AttendanceRecord, Student


class AttendanceStore:
    def __init__(self, db_path: str | Path = "data/attendance.db"):
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(db_path))
        self.connection.row_factory = sqlite3.Row
        self.initialise()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "AttendanceStore":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def initialise(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                person_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                class_name TEXT NOT NULL DEFAULT '',
                consent_given INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL REFERENCES students(person_id),
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                session TEXT NOT NULL DEFAULT 'General',
                status TEXT NOT NULL DEFAULT 'Present',
                source TEXT NOT NULL DEFAULT 'face-recognition',
                recognition_distance REAL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(person_id, attendance_date, session)
            );

            CREATE INDEX IF NOT EXISTS idx_attendance_date
                ON attendance(attendance_date, session);
            """
        )
        self.connection.commit()

    def add_student(self, student: Student, replace: bool = False) -> Student:
        student = student.validate()
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        try:
            self.connection.execute(
                f"""
                {verb} INTO students
                    (person_id, name, department, class_name, consent_given)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    student.person_id,
                    student.name,
                    student.department,
                    student.class_name,
                    int(student.consent_given),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Student ID already exists: {student.person_id}") from exc
        self.connection.commit()
        return student

    def add_students(self, students: Iterable[Student], replace: bool = False) -> int:
        count = 0
        for student in students:
            self.add_student(student, replace=replace)
            count += 1
        return count

    def get_student(self, person_id: str) -> Student | None:
        row = self.connection.execute(
            "SELECT * FROM students WHERE person_id = ?", (person_id,)
        ).fetchone()
        return self._student_from_row(row) if row else None

    def list_students(self) -> list[Student]:
        rows = self.connection.execute(
            "SELECT * FROM students ORDER BY department, name, person_id"
        ).fetchall()
        return [self._student_from_row(row) for row in rows]

    def mark_attendance(self, record: AttendanceRecord) -> bool:
        """Insert attendance. Return False when it is a duplicate."""
        record = record.validate()
        if self.get_student(record.person_id) is None:
            raise ValueError(f"Unknown student ID: {record.person_id}")
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO attendance
                (person_id, attendance_date, attendance_time, session, status,
                 source, recognition_distance)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.person_id,
                record.attendance_date,
                record.attendance_time,
                record.session,
                record.status,
                record.source,
                record.recognition_distance,
            ),
        )
        self.connection.commit()
        return cursor.rowcount == 1

    def list_attendance(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        session: str | None = None,
    ) -> list[dict]:
        query = """
            SELECT
                a.person_id,
                s.name,
                s.department,
                s.class_name,
                a.attendance_date,
                a.attendance_time,
                a.session,
                a.status,
                a.source,
                a.recognition_distance
            FROM attendance a
            JOIN students s ON s.person_id = a.person_id
            WHERE 1 = 1
        """
        params: list[str] = []
        if start_date:
            query += " AND a.attendance_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND a.attendance_date <= ?"
            params.append(end_date)
        if session:
            query += " AND a.session = ?"
            params.append(session)
        query += " ORDER BY a.attendance_date, a.session, a.attendance_time, s.name"
        rows = self.connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _student_from_row(row: sqlite3.Row) -> Student:
        return Student(
            person_id=row["person_id"],
            name=row["name"],
            department=row["department"],
            class_name=row["class_name"],
            consent_given=bool(row["consent_given"]),
        )
