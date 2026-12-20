"""Command-line interface for enrolment, training, attendance and reports."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, time
from pathlib import Path

from attendance_system.core import Student, make_attendance_record
from attendance_system.reports import (
    attendance_dataframe,
    export_csv,
    export_excel,
    filter_period,
    students_dataframe,
)
from attendance_system.storage import AttendanceStore
from attendance_system.vision import (
    VisionDependencyError,
    iter_image_files,
    load_recognizer,
    predict_faces,
    require_cv2,
    save_face_crops_from_image,
    train_recognizer,
)
from generate_sample_data import ATTENDANCE, STUDENTS, generate_demo_patterns

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB = BASE_DIR / "data" / "attendance.db"
DEFAULT_ENROLLED = BASE_DIR / "data" / "enrolled"
DEFAULT_MODEL = BASE_DIR / "models" / "lbph_model.yml"
DEFAULT_LABELS = BASE_DIR / "models" / "labels.json"


def parse_late_after(value: str | None) -> time | None:
    return time.fromisoformat(value) if value else None


def cmd_init_demo(args: argparse.Namespace) -> int:
    with AttendanceStore(args.db) as store:
        for row in STUDENTS:
            store.add_student(
                Student(row[0], row[1], row[2], row[3], consent_given=True),
                replace=True,
            )
        inserted = 0
        duplicates = 0
        for row in ATTENDANCE:
            marked_at = datetime.fromisoformat(f"{row[4]}T{row[5]}")
            record = make_attendance_record(
                person_id=row[0],
                session=row[6],
                marked_at=marked_at,
                source="demo",
            )
            # Preserve the fictional sample status exactly.
            record = record.__class__(
                person_id=record.person_id,
                attendance_date=record.attendance_date,
                attendance_time=record.attendance_time,
                session=record.session,
                status=row[7],
                source="demo",
            )
            if store.mark_attendance(record):
                inserted += 1
            else:
                duplicates += 1
    patterns = generate_demo_patterns(BASE_DIR / "data" / "demo_patterns")
    print(f"Demo database ready: {args.db}")
    print(f"Fictional students: {len(STUDENTS)}")
    print(f"Attendance inserted: {inserted}; duplicates skipped: {duplicates}")
    print(f"Abstract demo patterns generated: {len(patterns)} (not faces)")
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    if not args.consent:
        raise SystemExit(
            "Registration stopped: add --consent only after the person has given "
            "informed consent for local face-recognition enrolment."
        )
    student = Student(
        person_id=args.person_id,
        name=args.name,
        department=args.department,
        class_name=args.class_name,
        consent_given=True,
    )
    with AttendanceStore(args.db) as store:
        store.add_student(student, replace=args.replace)
    person_dir = Path(args.enrolled_dir) / student.person_id
    person_dir.mkdir(parents=True, exist_ok=True)
    print(f"Registered {student.person_id} - {student.name}")
    print(f"Enrolment image folder: {person_dir}")
    return 0


def ensure_registered(store: AttendanceStore, person_id: str) -> Student:
    student = store.get_student(person_id)
    if student is None:
        raise SystemExit(f"Student {person_id} is not registered. Run register first.")
    if not student.consent_given:
        raise SystemExit(f"Student {person_id} has no recorded consent. Enrolment stopped.")
    return student


def cmd_import_images(args: argparse.Namespace) -> int:
    cv2 = require_cv2()
    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Source folder does not exist: {source}")
    with AttendanceStore(args.db) as store:
        ensure_registered(store, args.person_id)
    output_dir = Path(args.enrolled_dir) / args.person_id
    existing = len(list(iter_image_files(output_dir))) if output_dir.exists() else 0
    saved_total = 0
    skipped = 0
    for image_path in iter_image_files(source):
        image = cv2.imread(str(image_path))
        if image is None:
            skipped += 1
            continue
        saved = save_face_crops_from_image(
            image,
            output_dir,
            prefix=args.person_id,
            start_index=existing + saved_total + 1,
        )
        if saved:
            saved_total += len(saved)
        else:
            skipped += 1
            print(f"No frontal face detected, skipped: {image_path.name}")
    print(f"Saved {saved_total} face crop(s) for {args.person_id}; skipped {skipped} image(s).")
    print("Review the crops locally and delete any wrong-person images before training.")
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    cv2 = require_cv2()
    with AttendanceStore(args.db) as store:
        student = ensure_registered(store, args.person_id)
    output_dir = Path(args.enrolled_dir) / args.person_id
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(iter_image_files(output_dir)))
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam. Check camera permission and camera index.")
    print(f"Capturing enrolment images for {student.name}. Press Q to stop.")
    print("Only capture with the person's informed consent, in good light, facing the camera.")
    saved = 0
    last_saved_at = 0.0
    try:
        while saved < args.count:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Webcam frame could not be read.")
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if now - last_saved_at >= 0.7:
                crops = save_face_crops_from_image(
                    frame,
                    output_dir,
                    prefix=args.person_id,
                    start_index=existing + saved + 1,
                )
                if crops:
                    saved += len(crops)
                    last_saved_at = now
                    print(f"Saved {saved}/{args.count}")
            cv2.imshow("Enrolment capture - press Q to stop", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Capture complete: {saved} face crop(s) saved in {output_dir}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    result = train_recognizer(args.enrolled_dir, args.model, args.labels)
    print("Training complete")
    print(f"People enrolled: {result['people']}")
    print(f"Training face crops: {result['training_faces']}")
    print(f"Model: {result['model_path']}")
    print(f"Labels: {result['labels_path']}")
    print("Model and labels are local biometric data; they are gitignored. Do not upload them.")
    return 0


def mark_predictions(store: AttendanceStore, predictions, args) -> tuple[int, int, int]:
    inserted = duplicates = unknown = 0
    for prediction in predictions:
        decision = prediction.decision
        if not decision.accepted or decision.person_id is None:
            unknown += 1
            print(f"Unknown face not marked. {decision.reason}")
            continue
        student = store.get_student(decision.person_id)
        if student is None:
            unknown += 1
            print(f"Recognised label {decision.person_id} is not in the student database.")
            continue
        record = make_attendance_record(
            person_id=decision.person_id,
            session=args.session,
            late_after=parse_late_after(args.late_after),
            recognition_distance=decision.distance,
        )
        if store.mark_attendance(record):
            inserted += 1
            print(
                f"Marked {student.person_id} - {student.name} "
                f"({record.status}, distance {decision.distance:.2f})"
            )
        else:
            duplicates += 1
            print(f"Already marked today for session '{args.session}': {student.name}")
    return inserted, duplicates, unknown


def cmd_mark_image(args: argparse.Namespace) -> int:
    cv2 = require_cv2()
    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    recognizer, label_map = load_recognizer(args.model, args.labels)
    predictions = predict_faces(image, recognizer, label_map, threshold=args.threshold)
    if not predictions:
        print("No frontal face detected. Attendance not marked.")
        return 0
    with AttendanceStore(args.db) as store:
        inserted, duplicates, unknown = mark_predictions(store, predictions, args)
    print(f"Done. Marked: {inserted}; duplicates: {duplicates}; unknown: {unknown}")
    return 0


def cmd_mark_webcam(args: argparse.Namespace) -> int:
    cv2 = require_cv2()
    recognizer, label_map = load_recognizer(args.model, args.labels)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam. Check camera permission and camera index.")
    print("Attendance camera started. Press Q to stop. Unknown faces are not marked.")
    try:
        with AttendanceStore(args.db) as store:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("Webcam frame could not be read.")
                predictions = predict_faces(
                    frame, recognizer, label_map, threshold=args.threshold
                )
                for prediction in predictions:
                    x, y, width, height = prediction.box
                    decision = prediction.decision
                    label = decision.person_id if decision.accepted else "Unknown"
                    colour = (0, 180, 0) if decision.accepted else (0, 0, 220)
                    cv2.rectangle(frame, (x, y), (x + width, y + height), colour, 2)
                    cv2.putText(
                        frame,
                        f"{label} ({prediction.distance:.1f})",
                        (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        colour,
                        2,
                    )
                if predictions:
                    mark_predictions(store, predictions, args)
                cv2.imshow("Face recognition attendance - press Q to stop", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    with AttendanceStore(args.db) as store:
        students = students_dataframe([student.to_dict() for student in store.list_students()])
        attendance = attendance_dataframe(
            store.list_attendance(args.start_date, args.end_date, args.session)
        )
    attendance = filter_period(attendance, args.start_date, args.end_date)
    print(f"Registered students: {len(students)}")
    print(f"Attendance records: {len(attendance)}")
    if attendance.empty:
        print("No attendance records found for the selected period.")
    else:
        print(attendance.to_string(index=False))
    if args.csv:
        print(f"CSV exported: {export_csv(attendance, args.csv)}")
    if args.excel:
        print(f"Excel exported: {export_excel(attendance, args.excel, students)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Privacy-first local face recognition attendance system"
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite database path")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("init-demo", help="Create fictional demo students and attendance")
    demo.set_defaults(func=cmd_init_demo)

    register = subparsers.add_parser("register", help="Register a consented student/employee")
    register.add_argument("--person-id", required=True)
    register.add_argument("--name", required=True)
    register.add_argument("--department", required=True)
    register.add_argument("--class-name", default="")
    register.add_argument("--enrolled-dir", default=str(DEFAULT_ENROLLED))
    register.add_argument("--replace", action="store_true")
    register.add_argument(
        "--consent",
        action="store_true",
        help="Confirm informed consent was obtained for local enrolment",
    )
    register.set_defaults(func=cmd_register)

    import_images = subparsers.add_parser(
        "import-images", help="Detect and save face crops from a local image folder"
    )
    import_images.add_argument("--person-id", required=True)
    import_images.add_argument("--source", required=True)
    import_images.add_argument("--enrolled-dir", default=str(DEFAULT_ENROLLED))
    import_images.set_defaults(func=cmd_import_images)

    capture = subparsers.add_parser("capture", help="Capture enrolment face crops from webcam")
    capture.add_argument("--person-id", required=True)
    capture.add_argument("--count", type=int, default=30)
    capture.add_argument("--camera", type=int, default=0)
    capture.add_argument("--enrolled-dir", default=str(DEFAULT_ENROLLED))
    capture.set_defaults(func=cmd_capture)

    train = subparsers.add_parser("train", help="Train local LBPH recognizer")
    train.add_argument("--enrolled-dir", default=str(DEFAULT_ENROLLED))
    train.add_argument("--model", default=str(DEFAULT_MODEL))
    train.add_argument("--labels", default=str(DEFAULT_LABELS))
    train.set_defaults(func=cmd_train)

    for name, func, help_text in [
        ("mark-image", cmd_mark_image, "Mark attendance from one local image"),
        ("mark-webcam", cmd_mark_webcam, "Mark attendance from webcam"),
    ]:
        mark = subparsers.add_parser(name, help=help_text)
        if name == "mark-image":
            mark.add_argument("--image", required=True)
        else:
            mark.add_argument("--camera", type=int, default=0)
        mark.add_argument("--session", default="General")
        mark.add_argument("--late-after", help="HH:MM:SS; later marks become Late")
        mark.add_argument("--threshold", type=float, default=70.0)
        mark.add_argument("--model", default=str(DEFAULT_MODEL))
        mark.add_argument("--labels", default=str(DEFAULT_LABELS))
        mark.set_defaults(func=func)

    report = subparsers.add_parser("report", help="Show/export attendance report")
    report.add_argument("--start-date")
    report.add_argument("--end-date")
    report.add_argument("--session")
    report.add_argument("--csv")
    report.add_argument("--excel")
    report.set_defaults(func=cmd_report)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, VisionDependencyError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
