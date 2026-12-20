"""Streamlit dashboard for attendance records and reports.

Webcam enrolment/recognition is handled by cli.py because browser webcam
behaviour varies by device and browser. This dashboard stays focused on
local records, registration metadata, reporting and exports.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from attendance_system.core import Student
from attendance_system.reports import (
    absent_students,
    attendance_dataframe,
    daily_summary,
    dataframe_to_excel_bytes,
    department_summary,
    person_summary,
    students_dataframe,
)
from attendance_system.storage import AttendanceStore

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("ATTENDANCE_DB", BASE_DIR / "data" / "attendance.db"))
SAMPLE_STUDENTS = BASE_DIR / "data" / "sample_students.csv"
SAMPLE_ATTENDANCE = BASE_DIR / "data" / "sample_attendance.csv"

st.set_page_config(
    page_title="Face Recognition Attendance",
    page_icon="🎓",
    layout="wide",
)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    if DB_PATH.exists():
        with AttendanceStore(DB_PATH) as store:
            students = students_dataframe(
                [student.to_dict() for student in store.list_students()]
            )
            attendance = attendance_dataframe(store.list_attendance())
        if not students.empty:
            return students, attendance, False
    students = students_dataframe(pd.read_csv(SAMPLE_STUDENTS).to_dict("records"))
    attendance = attendance_dataframe(pd.read_csv(SAMPLE_ATTENDANCE).to_dict("records"))
    return students, attendance, True


students, attendance, using_sample = load_data()

st.title("🎓 Face Recognition Attendance System")
st.caption(
    "Local, consent-based attendance records and reports. "
    "Face capture and recognition run through the CLI on the same computer."
)
if using_sample:
    st.info(
        "Showing fictional sample data. Run `python cli.py init-demo` or register "
        "real consented users to create a local database."
    )

with st.sidebar:
    st.header("Filters")
    departments = ["All"] + sorted(students["department"].dropna().unique().tolist())
    selected_department = st.selectbox("Department", departments)
    sessions = ["All"] + sorted(attendance["session"].dropna().unique().tolist())
    selected_session = st.selectbox("Session", sessions)
    if attendance.empty:
        start_date = end_date = date.today()
    else:
        dates = pd.to_datetime(attendance["attendance_date"]).dt.date
        start_date = st.date_input("Start date", value=dates.min())
        end_date = st.date_input("End date", value=dates.max())

filtered = attendance.copy()
if selected_department != "All":
    filtered = filtered[filtered["department"] == selected_department]
if selected_session != "All":
    filtered = filtered[filtered["session"] == selected_session]
filtered = filtered[
    (filtered["attendance_date"] >= start_date.isoformat())
    & (filtered["attendance_date"] <= end_date.isoformat())
].reset_index(drop=True)

filtered_students = students.copy()
if selected_department != "All":
    filtered_students = filtered_students[
        filtered_students["department"] == selected_department
    ]

present_count = int((filtered["status"] == "Present").sum()) if not filtered.empty else 0
late_count = int((filtered["status"] == "Late").sum()) if not filtered.empty else 0
unique_people = int(filtered["person_id"].nunique()) if not filtered.empty else 0

metric_columns = st.columns(4)
metric_columns[0].metric("Registered people", len(filtered_students))
metric_columns[1].metric("People marked", unique_people)
metric_columns[2].metric("Present records", present_count)
metric_columns[3].metric("Late records", late_count)

overview_tab, people_tab, register_tab, privacy_tab = st.tabs(
    ["Overview", "People & absentees", "Register person", "Privacy"]
)

with overview_tab:
    st.subheader("Daily attendance")
    daily = daily_summary(filtered)
    if daily.empty:
        st.warning("No attendance records match the selected filters.")
    else:
        chart_data = daily.set_index("attendance_date")[["present_count", "late_count"]]
        st.bar_chart(chart_data)
        st.dataframe(daily, use_container_width=True, hide_index=True)

    st.subheader("Attendance records")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    download_columns = st.columns(2)
    download_columns[0].download_button(
        "Download filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="attendance_report.csv",
        mime="text/csv",
    )
    download_columns[1].download_button(
        "Download Excel report",
        data=dataframe_to_excel_bytes(filtered, filtered_students),
        file_name="attendance_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Department summary")
    st.dataframe(department_summary(filtered), use_container_width=True, hide_index=True)

with people_tab:
    st.subheader("Attendance by person")
    st.dataframe(
        person_summary(filtered, filtered_students),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Absent list")
    absent_date = st.date_input("Absentee date", value=end_date, key="absent_date")
    absent_session_options = sorted(attendance["session"].dropna().unique().tolist()) or ["General"]
    absent_session = st.selectbox("Absentee session", absent_session_options)
    absentees = absent_students(
        filtered_students,
        attendance,
        absent_date.isoformat(),
        absent_session,
    )
    if absentees.empty:
        st.success("Everyone in the selected group is marked for this date/session.")
    else:
        st.dataframe(absentees, use_container_width=True, hide_index=True)

with register_tab:
    st.subheader("Register a consented person")
    st.write(
        "This form saves only ID, name, department/class and consent status. "
        "Capture or import face images afterwards with the CLI."
    )
    with st.form("register_person"):
        person_id = st.text_input("Person ID", placeholder="STU007")
        name = st.text_input("Full name")
        department = st.text_input("Department", placeholder="Computer Science")
        class_name = st.text_input("Class/group (optional)", placeholder="CSE-A")
        consent = st.checkbox(
            "This person has given informed consent for local face-recognition enrolment."
        )
        submitted = st.form_submit_button("Register")
    if submitted:
        try:
            student = Student(person_id, name, department, class_name, consent).validate()
            with AttendanceStore(DB_PATH) as store:
                store.add_student(student)
            (BASE_DIR / "data" / "enrolled" / student.person_id).mkdir(
                parents=True, exist_ok=True
            )
            st.success(
                f"Registered {student.name}. Next run: "
                f"`python cli.py capture --person-id {student.person_id} --count 30`"
            )
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

with privacy_tab:
    st.subheader("Privacy-first by design")
    st.markdown(
        """
        - Enrol only people who have given informed consent for this purpose.
        - Photos, trained model, labels and attendance database stay on the local computer.
        - Unknown faces are shown as unknown and are not marked.
        - Do not upload enrolled photos or model files to GitHub or cloud storage.
        - Delete a person's enrolment images and retrain the model when consent is withdrawn.
        - Keep attendance records only for the period required by your institution.
        """
    )
    st.code(
        "python cli.py register --person-id STU007 --name \"Student Name\" "
        "--department \"Computer Science\" --consent\n"
        "python cli.py capture --person-id STU007 --count 30\n"
        "python cli.py train\n"
        "python cli.py mark-webcam --session Morning --late-after 09:15:00",
        language="bash",
    )
