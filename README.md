# Face Recognition Attendance System

A privacy-first, local face recognition attendance project built with **Python, OpenCV, Pandas, SQLite and Streamlit**.

It enrols only consented students/employees, trains a local OpenCV LBPH recognizer, marks attendance from a webcam or supplied image, prevents duplicate attendance for the same person/date/session, and produces daily, person-wise and department-wise reports with CSV/Excel export.

> **Privacy note:** This repository contains no real personal photos. Enrolled face images, the trained model, label mapping and attendance database are local-only and gitignored. Do not upload them to GitHub or cloud storage.

## Screenshots

### Dashboard overview

![Dashboard overview](docs/screenshots/dashboard-overview.png)

### People and absentees

![People and absentees](docs/screenshots/people-and-absentees.png)

### Privacy guidance

![Privacy guidance](docs/screenshots/privacy-guidance.png)

The screenshots use fictional sample data: 6 students and 14 attendance records.

## Problem

Manual attendance is slow and error-prone. Basic face-recognition demos often ignore consent, duplicate marking, unknown faces, reporting, and the risk of uploading biometric data.

This project focuses on a responsible local workflow:

1. Register a person only after informed consent.
2. Capture or import enrolment images locally.
3. Train a local LBPH model.
4. Mark attendance only when the recognition distance is within a threshold.
5. Treat unknown or low-confidence faces as unknown.
6. Prevent duplicate attendance for the same date and session.
7. Review and export attendance reports.

## Features

- Student/employee registration with ID, name, department and class/group
- Consent check before registration/enrolment
- Webcam enrolment capture
- Import enrolment images from a local folder
- OpenCV Haar cascade frontal-face detection
- OpenCV LBPH face recognition from `opencv-contrib-python`
- Graceful error message if OpenCV contrib/LBPH is unavailable
- Attendance marking from webcam or a supplied image
- Configurable LBPH distance threshold; unknown faces are not marked
- Duplicate prevention by person + date + session
- Present/Late status using a configurable late-after time
- SQLite attendance storage
- Streamlit dashboard for filters, metrics, charts, absentees and registration metadata
- Daily, person-wise and department-wise summaries
- CSV and Excel export using Pandas/OpenPyXL
- Fictional sample students and attendance records
- Synthetic abstract demo patterns for pipeline testing, with no real faces
- Automated tests for validation, label mapping, threshold decisions, duplicate prevention, reports, exports and demo seeding

## How it works

```text
Register consented person
        ↓
Capture/import face images locally
        ↓
Detect and crop faces with Haar cascade
        ↓
Train LBPH recognizer + label mapping
        ↓
Webcam/image → detect face → LBPH prediction
        ↓
Distance within threshold?
   ├─ No  → Unknown, attendance not marked
   └─ Yes → Check duplicate → Save attendance in SQLite
        ↓
Streamlit dashboard + CSV/Excel reports
```

LBPH returns a **distance**, not a probability. Lower distance means a closer match. The default threshold is `70`, but it must be tested and tuned with consented users, the actual camera, lighting and enrolment quality before relying on it.

## Technology

- Python
- OpenCV contrib (`opencv-contrib-python`) — Haar cascade + LBPH
- NumPy
- Pandas
- SQLite
- Streamlit
- OpenPyXL

## Project structure

```text
face-recognition-attendance-system/
├── app.py                         # Streamlit dashboard
├── cli.py                         # Enrolment, training, marking, reports
├── generate_sample_data.py        # Fictional sample data + abstract patterns
├── requirements.txt
├── attendance_system/
│   ├── core.py                    # Validation, label map, threshold logic
│   ├── storage.py                 # SQLite storage + duplicate prevention
│   ├── reports.py                 # Pandas summaries and exports
│   └── vision.py                  # OpenCV detection + LBPH training/prediction
├── data/
│   ├── sample_students.csv        # Fictional students
│   └── sample_attendance.csv      # Fictional attendance
├── docs/
│   ├── PRIVACY.md
│   └── screenshots/
└── tests/
    ├── test_core.py
    ├── test_storage_reports.py
    └── test_demo_pipeline.py
```

Local-only folders created during use:

```text
data/enrolled/<person_id>/   # Enrolled face crops, gitignored
data/attendance.db           # SQLite database, gitignored
models/lbph_model.yml        # Trained model, gitignored
models/labels.json           # Label mapping, gitignored
```

## Setup

### Windows

```powershell
git clone <your-repository-url>
cd face-recognition-attendance-system
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
git clone <your-repository-url>
cd face-recognition-attendance-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Try the fictional demo

Create fictional students, attendance records and abstract demo patterns:

```bash
python cli.py init-demo
```

Start the dashboard:

```bash
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal, usually `http://localhost:8501`.

The abstract demo patterns are **not faces**. They only test file handling and the data pipeline; they do not prove real face-recognition accuracy.

## Register and enrol a real person

Only do this after the person gives informed consent for local face-recognition enrolment. Read [docs/PRIVACY.md](docs/PRIVACY.md) first.

### 1. Register

```bash
python cli.py register \
  --person-id STU007 \
  --name "Student Name" \
  --department "Computer Science" \
  --class-name "CSE-A" \
  --consent
```

### 2. Capture enrolment images from webcam

```bash
python cli.py capture --person-id STU007 --count 30
```

Capture guidance:

- Use good, even lighting.
- Face the camera directly.
- Capture slight natural variations in angle and expression.
- Avoid other people in the frame.
- Review saved crops locally and delete wrong or poor-quality images.

### Or import images from a folder

```bash
python cli.py import-images --person-id STU007 --source path/to/local/images
```

Only import images of the registered, consented person. The importer saves detected frontal-face crops and skips images where no frontal face is detected.

### 3. Train the local recognizer

```bash
python cli.py train
```

This creates local model and label files under `models/`. They are biometric data and must not be committed or shared.

## Mark attendance

### From webcam

```bash
python cli.py mark-webcam --session Morning --late-after 09:15:00
```

Press `Q` to stop. Unknown faces are displayed as unknown and are not marked. A person cannot be marked twice for the same date and session.

### From a supplied image

```bash
python cli.py mark-image --image path/to/local/photo.jpg --session Morning --late-after 09:15:00
```

### Adjust the recognition threshold

```bash
python cli.py mark-webcam --session Morning --threshold 60
```

A lower threshold is stricter and may reject genuine users. A higher threshold accepts more matches but increases false-accept risk. Tune carefully with consented test users and human review.

## Reports and export

Show attendance in the terminal:

```bash
python cli.py report
```

Filter by date/session and export CSV/Excel:

```bash
python cli.py report \
  --start-date 2026-12-14 \
  --end-date 2026-12-16 \
  --session Morning \
  --csv exports/attendance.csv \
  --excel exports/attendance.xlsx
```

The Excel report includes Attendance, Daily Summary, Person Summary, Department Summary and Students sheets.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Privacy and consent

- Enrol only people who have given informed consent for this specific purpose.
- Keep photos, model, labels and database on the local computer.
- Do not use this project for public surveillance or identifying strangers.
- Offer a non-biometric alternative where institutional policy or law requires it.
- Delete enrolment images and retrain the model when consent is withdrawn.
- Keep attendance records only for the required retention period.
- Restrict access to the computer/account storing the data.

See [docs/PRIVACY.md](docs/PRIVACY.md) for fuller guidance.

## Limitations

- Haar cascade detection works best for frontal faces in good lighting.
- LBPH is explainable and lightweight, but it is less robust than modern deep-learning face embeddings.
- Glasses, masks, pose, ageing, camera quality and similar-looking people can cause errors.
- No accuracy claim is made in this repository. Real performance must be measured with consented users in the target environment.
- Liveness/anti-spoofing is not included; a printed photo or screen image may fool a basic system.
- The Streamlit dashboard is for records/reports. Webcam capture and recognition use the CLI because browser webcam behaviour varies.
- Human review should be available for disputed attendance.

## Future improvements

- Add liveness detection / anti-spoofing checks
- Evaluate modern face embeddings with a privacy review
- Add role-based dashboard login for local administrators
- Add consent-withdrawal and data-deletion commands
- Add attendance correction workflow with audit history
- Add timetable/session management
- Add model/threshold evaluation reports using consented test data
- Package as a desktop app for easier classroom use

## What I learned

- How face detection, face cropping and LBPH recognition fit together
- Why recognition distance and threshold selection matter
- How to separate core logic, storage, reporting and computer-vision code
- How SQLite constraints can prevent duplicate attendance
- How Pandas can turn raw attendance records into useful reports
- Why consent, local storage and data retention are part of system design, not optional extras

## Author

**Vishal Yadav**

Manufacturing ERP & Digital Operations | SAP ERP, Python Automation, Data & AI

- LinkedIn: https://www.linkedin.com/in/vishal-yadav2403031590171
- GitHub: https://github.com/Vishal14tech
- LeetCode: https://leetcode.com/u/Vishal14_tech/
