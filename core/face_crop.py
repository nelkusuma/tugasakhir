"""Deteksi wajah (MediaPipe FaceLandmarker, Tasks API) dan crop.

Fungsi crop_with_margin meniru persis get_face_crop di notebook 01 supaya
input model sama dengan saat training.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config


@dataclass
class FaceBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def as_int_tuple(self):
        return int(self.x_min), int(self.y_min), int(self.x_max), int(self.y_max)


class FaceDetector:
    def __init__(self, model_path=None):
        self.model_path = str(model_path or config.LANDMARKER)
        self._landmarker = None

    def load(self):
        import mediapipe as mp  # impor di sini supaya halaman lain tidak ikut berat
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        return self

    def detect(self, frame_bgr: np.ndarray) -> FaceBox | None:
        """Kotak dari seluruh landmark wajah (piksel), atau None jika tidak ada wajah."""
        if self._landmarker is None:
            self.load()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        lms = result.face_landmarks[0]
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        return FaceBox(min(xs), min(ys), max(xs), max(ys))


def crop_with_margin(frame_bgr: np.ndarray, box: FaceBox, margin_ratio: float, size: tuple[int, int]):
    """Crop dengan margin lalu resize (INTER_AREA). Sama dengan get_face_crop di notebook 01.

    Return gambar BGR berukuran `size`, atau None jika kotak tidak valid.
    """
    h, w = frame_bgr.shape[:2]
    mx = (box.x_max - box.x_min) * margin_ratio
    my = (box.y_max - box.y_min) * margin_ratio
    x1 = max(0, int(box.x_min - mx))
    y1 = max(0, int(box.y_min - my))
    x2 = min(w, int(box.x_max + mx))
    y2 = min(h, int(box.y_max + my))
    if x2 <= x1 or y2 <= y1:
        return None
    face = frame_bgr[y1:y2, x1:x2]
    return cv2.resize(face, size, interpolation=cv2.INTER_AREA)
