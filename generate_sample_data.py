"""Generate fictional sample students/attendance and abstract demo patterns.

The generated pattern images are not faces and must not be used to claim face
recognition accuracy. They only demonstrate file handling and the data pipeline.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

STUDENTS = [
    ["STU001", "Aarav Sharma", "Computer Science", "CSE-A", "true"],
    ["STU002", "Meera Patel", "Computer Science", "CSE-A", "true"],
    ["STU003", "Rohan Verma", "Data Science", "DS-B", "true"],
    ["STU004", "Sana Khan", "Data Science", "DS-B", "true"],
    ["STU005", "Kabir Singh", "Electronics", "ECE-A", "true"],
    ["STU006", "Isha Nair", "Electronics", "ECE-A", "true"],
]

ATTENDANCE = [
    ["STU001", "Aarav Sharma", "Computer Science", "CSE-A", "2026-12-14", "09:02:00", "Morning", "Present", "demo", ""],
    ["STU002", "Meera Patel", "Computer Science", "CSE-A", "2026-12-14", "09:05:00", "Morning", "Present", "demo", ""],
    ["STU003", "Rohan Verma", "Data Science", "DS-B", "2026-12-14", "09:18:00", "Morning", "Late", "demo", ""],
    ["STU004", "Sana Khan", "Data Science", "DS-B", "2026-12-14", "09:04:00", "Morning", "Present", "demo", ""],
    ["STU005", "Kabir Singh", "Electronics", "ECE-A", "2026-12-14", "09:07:00", "Morning", "Present", "demo", ""],
    ["STU001", "Aarav Sharma", "Computer Science", "CSE-A", "2026-12-15", "09:01:00", "Morning", "Present", "demo", ""],
    ["STU002", "Meera Patel", "Computer Science", "CSE-A", "2026-12-15", "09:03:00", "Morning", "Present", "demo", ""],
    ["STU003", "Rohan Verma", "Data Science", "DS-B", "2026-12-15", "09:06:00", "Morning", "Present", "demo", ""],
    ["STU005", "Kabir Singh", "Electronics", "ECE-A", "2026-12-15", "09:16:00", "Morning", "Late", "demo", ""],
    ["STU006", "Isha Nair", "Electronics", "ECE-A", "2026-12-15", "09:08:00", "Morning", "Present", "demo", ""],
    ["STU001", "Aarav Sharma", "Computer Science", "CSE-A", "2026-12-16", "09:04:00", "Morning", "Present", "demo", ""],
    ["STU003", "Rohan Verma", "Data Science", "DS-B", "2026-12-16", "09:02:00", "Morning", "Present", "demo", ""],
    ["STU004", "Sana Khan", "Data Science", "DS-B", "2026-12-16", "09:05:00", "Morning", "Present", "demo", ""],
    ["STU006", "Isha Nair", "Electronics", "ECE-A", "2026-12-16", "09:03:00", "Morning", "Present", "demo", ""],
]


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def generate_demo_patterns(output_dir: Path | None = None) -> list[Path]:
    """Create abstract non-face patterns for pipeline/file-handling tests."""
    output_dir = output_dir or DATA_DIR / "demo_patterns"
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    paths: list[Path] = []
    try:
        import cv2
    except ImportError:
        cv2 = None

    for index, student in enumerate(STUDENTS):
        image = np.full((200, 200), 235, dtype=np.uint8)
        # Abstract geometric pattern, intentionally not a face.
        for stripe in range(0, 200, 20):
            value = int(60 + ((index * 37 + stripe) % 140))
            image[:, stripe : stripe + 10] = value
        noise = rng.integers(0, 18, size=image.shape, dtype=np.uint8)
        image = np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)
        path = output_dir / f"{student[0]}_pattern.png"
        if cv2 is not None:
            cv2.imwrite(str(path), image)
        else:
            # Minimal fallback: save array bytes with a .npy suffix instead.
            path = output_dir / f"{student[0]}_pattern.npy"
            np.save(path, image)
        paths.append(path)
    return paths


def main() -> None:
    write_csv(
        DATA_DIR / "sample_students.csv",
        ["person_id", "name", "department", "class_name", "consent_given"],
        STUDENTS,
    )
    write_csv(
        DATA_DIR / "sample_attendance.csv",
        [
            "person_id",
            "name",
            "department",
            "class_name",
            "attendance_date",
            "attendance_time",
            "session",
            "status",
            "source",
            "recognition_distance",
        ],
        ATTENDANCE,
    )
    patterns = generate_demo_patterns()
    print(f"Wrote {len(STUDENTS)} fictional students")
    print(f"Wrote {len(ATTENDANCE)} fictional attendance records")
    print(f"Generated {len(patterns)} abstract demo patterns (not faces)")


if __name__ == "__main__":
    main()
