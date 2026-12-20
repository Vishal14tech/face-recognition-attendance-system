# Privacy and Consent Guidance

This project is designed for a small, local, consent-based attendance use case,
such as a classroom or lab demonstration. It is not designed for public
surveillance or identifying strangers.

## Before enrolment

- Explain what images will be captured, why they are needed, where they will
  be stored, who can access them, and how long they will be kept.
- Enrol only people who give informed consent for this specific purpose.
- Offer a non-biometric attendance alternative where required by institutional
  policy or law.
- Do not enrol minors or employees/students under pressure without following
  the applicable institutional and legal process.

## Storage

- Enrolled face crops are stored locally under `data/enrolled/<person_id>/`.
- The LBPH model and label mapping are stored locally under `models/`.
- Attendance is stored locally in SQLite under `data/attendance.db`.
- These paths are gitignored. Do not upload them to GitHub, cloud drives, or
  public file-sharing services.
- Restrict access to the computer/account that stores the data and use disk
  encryption where available.

## Retention and withdrawal

- Keep face images and the trained model only while the person remains
  enrolled for the stated purpose.
- If consent is withdrawn, delete that person's enrolment folder, remove or
  update their registration as required, and retrain the model.
- Keep attendance records only for the period required by the institution.
- When the project/demo ends, securely delete enrolment images, model files,
  labels, and local databases that are no longer needed.

## Recognition limits

- Unknown faces are not marked, but no face-recognition system is perfect.
- Lighting, camera quality, pose, glasses, masks, ageing, and similar-looking
  people can cause false accepts or false rejects.
- A human should review disputed attendance records.
- LBPH distance is not a probability and should be tuned/tested with consented
  users in the actual environment before relying on it.
