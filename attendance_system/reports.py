"""Pandas-based attendance summaries and exports."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

ATTENDANCE_COLUMNS = [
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
]
STUDENT_COLUMNS = ["person_id", "name", "department", "class_name", "consent_given"]


def attendance_dataframe(records: Iterable[Mapping]) -> pd.DataFrame:
    frame = pd.DataFrame(list(records))
    for column in ATTENDANCE_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.Series(dtype="object")
    frame = frame[ATTENDANCE_COLUMNS].copy()
    if not frame.empty:
        frame["attendance_date"] = pd.to_datetime(frame["attendance_date"]).dt.date.astype(str)
        frame = frame.sort_values(
            ["attendance_date", "session", "attendance_time", "name"]
        ).reset_index(drop=True)
    return frame


def students_dataframe(students: Iterable[Mapping]) -> pd.DataFrame:
    frame = pd.DataFrame(list(students))
    for column in STUDENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.Series(dtype="object")
    return frame[STUDENT_COLUMNS].sort_values(["department", "name"]).reset_index(drop=True)


def filter_period(
    frame: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    result = frame.copy()
    if start_date:
        result = result[result["attendance_date"] >= start_date]
    if end_date:
        result = result[result["attendance_date"] <= end_date]
    return result.reset_index(drop=True)


def daily_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=["attendance_date", "session", "present_count", "late_count", "total_marked"]
        )
    summary = (
        frame.groupby(["attendance_date", "session"], as_index=False)
        .agg(
            present_count=("status", lambda values: int((values == "Present").sum())),
            late_count=("status", lambda values: int((values == "Late").sum())),
            total_marked=("person_id", "nunique"),
        )
        .sort_values(["attendance_date", "session"])
        .reset_index(drop=True)
    )
    return summary


def person_summary(frame: pd.DataFrame, students: pd.DataFrame | None = None) -> pd.DataFrame:
    if frame.empty:
        columns = ["person_id", "name", "department", "days_present", "late_count"]
        if students is not None and not students.empty:
            result = students[["person_id", "name", "department"]].copy()
            result["days_present"] = 0
            result["late_count"] = 0
            return result.sort_values(["department", "name"]).reset_index(drop=True)
        return pd.DataFrame(columns=columns)

    summary = (
        frame.groupby(["person_id", "name", "department"], as_index=False)
        .agg(
            days_present=("attendance_date", "nunique"),
            late_count=("status", lambda values: int((values == "Late").sum())),
        )
        .sort_values(["department", "name"])
        .reset_index(drop=True)
    )
    if students is not None and not students.empty:
        base = students[["person_id", "name", "department"]].drop_duplicates()
        summary = base.merge(
            summary.drop(columns=["name", "department"]),
            on="person_id",
            how="left",
        )
        summary[["days_present", "late_count"]] = summary[
            ["days_present", "late_count"]
        ].fillna(0).astype(int)
        summary = summary.sort_values(["department", "name"]).reset_index(drop=True)
    return summary


def department_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=["department", "attendance_date", "present_count", "late_count"]
        )
    return (
        frame.groupby(["department", "attendance_date"], as_index=False)
        .agg(
            present_count=("status", lambda values: int((values == "Present").sum())),
            late_count=("status", lambda values: int((values == "Late").sum())),
        )
        .sort_values(["attendance_date", "department"])
        .reset_index(drop=True)
    )


def absent_students(
    students: pd.DataFrame,
    frame: pd.DataFrame,
    attendance_date: str,
    session: str = "General",
) -> pd.DataFrame:
    if students.empty:
        return students.copy()
    present_ids = set(
        frame.loc[
            (frame["attendance_date"] == attendance_date) & (frame["session"] == session),
            "person_id",
        ]
    ) if not frame.empty else set()
    return students.loc[~students["person_id"].isin(present_ids)].reset_index(drop=True)


def export_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def export_excel(
    attendance: pd.DataFrame,
    path: str | Path,
    students: pd.DataFrame | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        attendance.to_excel(writer, sheet_name="Attendance", index=False)
        daily_summary(attendance).to_excel(writer, sheet_name="Daily Summary", index=False)
        person_summary(attendance, students).to_excel(
            writer, sheet_name="Person Summary", index=False
        )
        department_summary(attendance).to_excel(
            writer, sheet_name="Department Summary", index=False
        )
        if students is not None:
            students.to_excel(writer, sheet_name="Students", index=False)
    return path


def dataframe_to_excel_bytes(
    attendance: pd.DataFrame,
    students: pd.DataFrame | None = None,
) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        attendance.to_excel(writer, sheet_name="Attendance", index=False)
        daily_summary(attendance).to_excel(writer, sheet_name="Daily Summary", index=False)
        person_summary(attendance, students).to_excel(
            writer, sheet_name="Person Summary", index=False
        )
    return buffer.getvalue()
