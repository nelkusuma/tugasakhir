"""Thread pemroses: kamera tetap lancar sementara frame dianalisis di latar belakang.

Hanya thread ini yang menjalankan torch/MediaPipe; thread utama (Streamlit) hanya
mengirim frame dan membaca hasil lewat queue.
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np


class ProcessingWorker(threading.Thread):
    def __init__(self, pipeline, mode: str, gallery, identity_threshold: float):
        super().__init__(daemon=True)
        self.pipeline = pipeline
        self.mode = mode
        self.gallery = gallery
        self.identity_threshold = identity_threshold
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._busy = False
        self._stop_evt = threading.Event()
        self._results: queue.Queue = queue.Queue()

    def submit(self, frame: np.ndarray) -> bool:
        """Kirim frame jika worker sedang menganggur. Return True kalau diterima."""
        with self._lock:
            if self._busy or self._frame is not None:
                return False
            self._frame = frame.copy()
            self._busy = True
            return True

    def poll(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    def stop(self):
        self._stop_evt.set()

    def run(self):
        while not self._stop_evt.is_set():
            with self._lock:
                frame, self._frame = self._frame, None
            if frame is None:
                time.sleep(0.02)
                continue
            try:
                res = self.pipeline.process(frame, mode=self.mode, gallery=self.gallery,
                                            identity_threshold=self.identity_threshold)
            except Exception as e:  # jangan matikan thread karena satu frame error
                res = {"status": "error", "error": f"{type(e).__name__}: {e}", "bbox": None, "t_total_ms": 0.0}
            self._results.put(res)
            with self._lock:
                self._busy = False
