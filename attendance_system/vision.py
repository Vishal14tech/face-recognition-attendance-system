"""OpenCV face detection and LBPH recognition helpers.

The recognizer is deliberately local and enrolment-based. It should only be
used with people who have given informed consent for this specific purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .core import DEFAULT_DISTANCE_THRESHOLD, LabelMap, MatchDecision, decide_match

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FACE_SIZE = (200, 200)


class VisionDependencyError(RuntimeError):
    """Raised when OpenCV or its contrib LBPH module is unavailable."""


@dataclass(frozen=True)
class FacePrediction:
    box: tuple[int, int, int, int]
    label: int | None
    distance: float | None
    decision: MatchDecision


def require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise VisionDependencyError(
            "OpenCV is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return cv2


def require_lbph():
    cv2 = require_cv2()
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise VisionDependencyError(
            "OpenCV LBPH is unavailable. Install opencv-contrib-python, not only "
            "opencv-python: pip install opencv-contrib-python"
        )
    return cv2


def load_cascade(cascade_path: str | Path | None = None):
    cv2 = require_cv2()
    path = (
        Path(cascade_path)
        if cascade_path
        else Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise VisionDependencyError(f"Could not load Haar cascade: {path}")
    return cascade


def to_gray(image: np.ndarray) -> np.ndarray:
    cv2 = require_cv2()
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_faces(
    image: np.ndarray,
    cascade=None,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (60, 60),
) -> list[tuple[int, int, int, int]]:
    gray = to_gray(image)
    cascade = cascade or load_cascade()
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    return [tuple(int(value) for value in box) for box in faces]


def crop_face(gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    cv2 = require_cv2()
    x, y, width, height = box
    x = max(0, x)
    y = max(0, y)
    crop = gray[y : y + height, x : x + width]
    if crop.size == 0:
        raise ValueError("Face crop is empty.")
    crop = cv2.resize(crop, FACE_SIZE)
    return cv2.equalizeHist(crop)


def extract_face_crops(image: np.ndarray, cascade=None) -> list[np.ndarray]:
    gray = to_gray(image)
    return [crop_face(gray, box) for box in detect_faces(image, cascade=cascade)]


def iter_image_files(folder: str | Path) -> Iterable[Path]:
    folder = Path(folder)
    return sorted(
        path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def collect_training_data(enrolled_dir: str | Path) -> tuple[list[np.ndarray], np.ndarray, LabelMap]:
    """Collect face crops from data/enrolled/<person_id>/*.jpg.

    Enrolment images may already be cropped faces. If Haar detection finds no
    face in an image, the whole grayscale image is used as a fallback so that
    tightly cropped enrolment photos can still be trained.
    """
    cv2 = require_lbph()
    enrolled_dir = Path(enrolled_dir)
    if not enrolled_dir.exists():
        raise FileNotFoundError(f"Enrolled image folder does not exist: {enrolled_dir}")

    person_dirs = sorted(path for path in enrolled_dir.iterdir() if path.is_dir())
    if not person_dirs:
        raise ValueError("No enrolled person folders found. Register and capture images first.")

    label_map = LabelMap.from_person_ids(path.name for path in person_dirs)
    cascade = load_cascade()
    faces: list[np.ndarray] = []
    labels: list[int] = []

    for person_dir in person_dirs:
        label = label_map.label_for_person(person_dir.name)
        assert label is not None
        image_files = list(iter_image_files(person_dir))
        if not image_files:
            raise ValueError(f"No enrolment images found for {person_dir.name}.")
        for image_path in image_files:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            crops = extract_face_crops(image, cascade=cascade)
            if not crops:
                gray = to_gray(image)
                crops = [cv2.equalizeHist(cv2.resize(gray, FACE_SIZE))]
            for crop in crops:
                faces.append(crop)
                labels.append(label)

    if len(set(labels)) < 1 or not faces:
        raise ValueError("No usable face images were found for training.")
    return faces, np.array(labels, dtype=np.int32), label_map


def train_recognizer(
    enrolled_dir: str | Path,
    model_path: str | Path,
    labels_path: str | Path,
) -> dict:
    cv2 = require_lbph()
    faces, labels, label_map = collect_training_data(enrolled_dir)
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8,
    )
    recognizer.train(faces, labels)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    recognizer.write(str(model_path))
    label_map.save(labels_path)
    return {
        "people": len(label_map.label_to_person),
        "training_faces": len(faces),
        "model_path": str(model_path),
        "labels_path": str(labels_path),
    }


def load_recognizer(model_path: str | Path, labels_path: str | Path):
    cv2 = require_lbph()
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}. Run the train command first.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(model_path))
    return recognizer, LabelMap.load(labels_path)


def predict_faces(
    image: np.ndarray,
    recognizer,
    label_map: LabelMap,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    cascade=None,
) -> list[FacePrediction]:
    gray = to_gray(image)
    predictions: list[FacePrediction] = []
    for box in detect_faces(image, cascade=cascade):
        crop = crop_face(gray, box)
        label, distance = recognizer.predict(crop)
        decision = decide_match(int(label), float(distance), label_map, threshold)
        predictions.append(
            FacePrediction(
                box=box,
                label=int(label),
                distance=float(distance),
                decision=decision,
            )
        )
    return predictions


def save_face_crops_from_image(
    image: np.ndarray,
    output_dir: str | Path,
    prefix: str,
    start_index: int = 1,
    cascade=None,
) -> list[Path]:
    cv2 = require_cv2()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for offset, crop in enumerate(extract_face_crops(image, cascade=cascade)):
        path = output_dir / f"{prefix}_{start_index + offset:03d}.jpg"
        if cv2.imwrite(str(path), crop):
            saved.append(path)
    return saved
