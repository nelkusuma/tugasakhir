"""Identitas: FaceNet (facenet-pytorch, InceptionResnetV1 pretrained VGGFace2).

Bobot diunduh otomatis saat pertama kali dipakai (butuh internet, sekitar 100 MB).
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config
from .matching import l2_normalize


class FaceEmbedder:
    def __init__(self, torch_threads: int | None = None):
        self.torch_threads = torch_threads or config.TORCH_THREADS
        self.model = None

    def load(self):
        import torch
        from facenet_pytorch import InceptionResnetV1

        self._torch = torch
        torch.set_num_threads(self.torch_threads)
        self.model = InceptionResnetV1(pretrained="vggface2").eval()
        return self

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        """Embedding 512 dimensi ter-L2-normalisasi dari crop wajah BGR."""
        if self.model is None:
            self.load()
        img = cv2.resize(face_bgr, config.FACENET_INPUT, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = (rgb - 127.5) / 128.0                                    # fixed_image_standardization
        t = self._torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
        with self._torch.inference_mode():
            emb = self.model(t)[0].numpy()
        return l2_normalize(emb)
