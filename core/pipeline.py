"""Pipeline absensi: kamera -> MediaPipe -> liveness (MiniFASNet/CDCN/fusi) -> gerbang -> FaceNet -> keputusan.

process() hanya menghasilkan kandidat keputusan. Pencatatan ke database dan logika
konfirmasi beberapa frame dilakukan oleh pemanggil (halaman Absensi).
"""
from __future__ import annotations

import time

import numpy as np

from . import config
from .face_crop import FaceDetector, crop_with_margin
from .identity import FaceEmbedder
from .liveness import LivenessModel
from .matching import best_match


class AbsensiPipeline:
    def __init__(self):
        self.detector = FaceDetector()
        self.liveness = LivenessModel()
        self.embedder = FaceEmbedder()
        self.load_times: dict[str, float] = {}

    def load(self, liveness: bool = True, identity: bool = True):
        t0 = time.perf_counter()
        self.detector.load()
        self.load_times["mediapipe"] = time.perf_counter() - t0
        if liveness:
            self.liveness.load()
            self.load_times.update(self.liveness.load_times)
        if identity:
            t0 = time.perf_counter()
            self.embedder.load()
            self.load_times["facenet"] = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------------ absensi
    def process(self, frame_bgr: np.ndarray, mode: str = "fusi", gallery=None,
                identity_threshold: float | None = None) -> dict:
        """Proses satu frame. Status: no_face | spoof | live_unknown | live_known."""
        thr = config.IDENTITY_THRESHOLD if identity_threshold is None else identity_threshold
        res = {"status": "no_face", "bbox": None, "liveness": None, "user_id": None,
               "identity_score": None, "t_detect_ms": 0.0, "t_liveness_ms": 0.0,
               "t_identity_ms": 0.0, "t_total_ms": 0.0}
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        box = self.detector.detect(frame_bgr)
        res["t_detect_ms"] = (time.perf_counter() - t0) * 1000
        if box is None:
            res["t_total_ms"] = (time.perf_counter() - t_start) * 1000
            return res
        res["bbox"] = box.as_int_tuple()

        crop256 = crop_with_margin(frame_bgr, box, config.CROP_MARGIN, config.CROP_SIZE)
        if crop256 is None:
            res["t_total_ms"] = (time.perf_counter() - t_start) * 1000
            return res

        t0 = time.perf_counter()
        res["liveness"] = self.liveness.predict(crop256, mode=mode)
        res["t_liveness_ms"] = (time.perf_counter() - t0) * 1000

        if not res["liveness"]["is_live"]:
            res["status"] = "spoof"
            res["t_total_ms"] = (time.perf_counter() - t_start) * 1000
            return res

        t0 = time.perf_counter()
        crop_face = crop_with_margin(frame_bgr, box, config.FACENET_MARGIN, config.FACENET_INPUT)
        emb = self.embedder.embed(crop_face)
        matrix, user_ids, _info = gallery if gallery is not None else (np.zeros((0, 512)), [], {})
        uid, sim = best_match(emb, matrix, user_ids, thr)
        res["t_identity_ms"] = (time.perf_counter() - t0) * 1000
        res["identity_score"] = sim
        res["user_id"] = uid
        res["status"] = "live_known" if uid is not None else "live_unknown"
        res["t_total_ms"] = (time.perf_counter() - t_start) * 1000
        return res

    # ------------------------------------------------------------------ registrasi
    def embedding_for_registration(self, frame_bgr: np.ndarray):
        """Embedding wajah dari satu foto. Return (vektor atau None, pesan)."""
        box = self.detector.detect(frame_bgr)
        if box is None:
            return None, "Wajah tidak terdeteksi"
        crop_face = crop_with_margin(frame_bgr, box, config.FACENET_MARGIN, config.FACENET_INPUT)
        if crop_face is None:
            return None, "Kotak wajah tidak valid"
        return self.embedder.embed(crop_face), "OK"
