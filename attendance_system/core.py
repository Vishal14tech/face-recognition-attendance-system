"""Core domain logic, independent of OpenCV, Streamlit and storage."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Iterable, Mapping

PERSON_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,31}$")
DEFAULT_DISTANCE_THRESHOLD = 70.0


@dataclass(frozen=True)
class Student:
    person_id: str
    name: str
    department: str
    class_name: str = ""
    consent_given: bool = False

    def validate(self) -> "Student":
        person_id = self.person_id.strip()
        name = " ".join(self.name.strip().split())
        department = " ".join(self.department.strip().split())
        class_name = " ".join(self.class_name.strip().split())
        if not PERSON_ID_PATTERN.fullmatch(person_id):
            raise ValueError(
                "person_id must be 2-32 characters using letters, numbers, '-' or '_'."
            )
        if len(name) < 2:
            raise ValueError("name must contain at least 2 characters.")
        if len(department) < 2:
            raise ValueError("department/class group must contain at least 2 characters.")
        if not self.consent_given:
            raise ValueError(
                "Consent is required before enrolling a person for face recognition."
            )
        return Student(person_id, name, department, class_name, True)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AttendanceRecord:
    person_id: str
    attendance_date: str
    attendance_time: str
    session: str = "General"
    status: str = "Present"
    source: str = "face-recognition"
    recognition_distance: float | None = None

    def validate(self) -> "AttendanceRecord":
        if not PERSON_ID_PATTERN.fullmatch(self.person_id.strip()):
            raise ValueError("Invalid person_id in attendance record.")
        # Raises ValueError for invalid ISO dates/times.
        date.fromisoformat(self.attendance_date)
        time.fromisoformat(self.attendance_time)
        session = " ".join(self.session.strip().split()) or "General"
        status = self.status.strip().title()
        if status not in {"Present", "Late"}:
            raise ValueError("status must be Present or Late.")
        if self.recognition_distance is not None and self.recognition_distance < 0:
            raise ValueError("recognition_distance cannot be negative.")
        return AttendanceRecord(
            person_id=self.person_id.strip(),
            attendance_date=self.attendance_date,
            attendance_time=self.attendance_time,
            session=session,
            status=status,
            source=self.source.strip() or "face-recognition",
            recognition_distance=self.recognition_distance,
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MatchDecision:
    accepted: bool
    person_id: str | None
    distance: float | None
    reason: str


class LabelMap:
    """Maps OpenCV integer labels to stable person IDs."""

    def __init__(self, label_to_person: Mapping[int, str] | None = None):
        self.label_to_person = {
            int(label): str(person_id)
            for label, person_id in (label_to_person or {}).items()
        }
        self.person_to_label = {
            person_id: label for label, person_id in self.label_to_person.items()
        }

    @classmethod
    def from_person_ids(cls, person_ids: Iterable[str]) -> "LabelMap":
        unique_sorted = sorted({str(person_id).strip() for person_id in person_ids if str(person_id).strip()})
        return cls({index: person_id for index, person_id in enumerate(unique_sorted)})

    def person_for_label(self, label: int) -> str | None:
        return self.label_to_person.get(int(label))

    def label_for_person(self, person_id: str) -> int | None:
        return self.person_to_label.get(person_id)

    def to_dict(self) -> dict[str, str]:
        return {str(label): person for label, person in sorted(self.label_to_person.items())}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LabelMap":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({int(label): person for label, person in data.items()})


def decide_match(
    label: int | None,
    distance: float | None,
    label_map: LabelMap,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> MatchDecision:
    """Accept an LBPH prediction only when label and distance are trustworthy.

    LBPH returns a distance: lower is a closer match. It is not a probability
    or a percentage confidence score.
    """
    if threshold <= 0:
        raise ValueError("threshold must be greater than zero.")
    if label is None or distance is None:
        return MatchDecision(False, None, distance, "No face prediction was available.")
    person_id = label_map.person_for_label(label)
    if person_id is None:
        return MatchDecision(False, None, float(distance), "Predicted label is not enrolled.")
    if float(distance) > threshold:
        return MatchDecision(
            False,
            None,
            float(distance),
            f"Distance {float(distance):.2f} is above threshold {threshold:.2f}; treated as unknown.",
        )
    return MatchDecision(True, person_id, float(distance), "Accepted enrolled face match.")


def attendance_status_for_time(
    marked_at: datetime,
    late_after: time | None = None,
) -> str:
    if late_after is not None and marked_at.time() > late_after:
        return "Late"
    return "Present"


def make_attendance_record(
    person_id: str,
    session: str = "General",
    marked_at: datetime | None = None,
    late_after: time | None = None,
    source: str = "face-recognition",
    recognition_distance: float | None = None,
) -> AttendanceRecord:
    marked_at = marked_at or datetime.now()
    return AttendanceRecord(
        person_id=person_id,
        attendance_date=marked_at.date().isoformat(),
        attendance_time=marked_at.time().replace(microsecond=0).isoformat(),
        session=session,
        status=attendance_status_for_time(marked_at, late_after),
        source=source,
        recognition_distance=recognition_distance,
    ).validate()
