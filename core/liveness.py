"""Liveness: MiniFASNet (Ensemble V1SE + V2) + CDCN + fusi skor.

Preprocessing sama dengan notebook training:
  MiniFASNet : crop 256 -> resize 80x80 (INTER_AREA), BGR, dibagi 255, softmax kelas 1 = P(live)
  CDCN       : crop 256x256, BGR, (x - 127.5) / 128, skor = rata-rata peta kedalaman 32x32
"""
from __future__ import annotations

import time
from collections import OrderedDict

import cv2
import numpy as np

from . import config
from .fusion import decide_fusion, normalize_cdcn


def _strip_module(sd):
    if next(iter(sd)).startswith("module."):
        return OrderedDict((k[7:], v) for k, v in sd.items())
    return sd


class LivenessModel:
    def __init__(self, params: dict | None = None, torch_threads: int | None = None):
        self.params = params
        self.torch_threads = torch_threads or config.TORCH_THREADS
        self.loaded = False
        self.load_times: dict[str, float] = {}

    # ------------------------------------------------------------------ memuat model
    def load(self):
        import torch
        import torch.nn as nn

        from vendor.cdcn.CDCNs import CDCN, Conv2d_cd
        from vendor.silentface.MiniFASNet import MiniFASNetV1SE, MiniFASNetV2
        from vendor.silentface.utility import get_kernel

        self._torch = torch
        torch.set_num_threads(self.torch_threads)
        if self.params is None:
            self.params = config.load_fusion_params()

        def build_mfn(model_fn, ckpt):
            t0 = time.perf_counter()
            model = model_fn(conv6_kernel=get_kernel(*config.MFN_INPUT), num_classes=3)
            model.prob = nn.Linear(model.prob.in_features, 2, bias=False)   # head biner seperti di notebook 02
            sd = _strip_module(torch.load(ckpt, map_location="cpu"))
            model.load_state_dict(sd)
            return model.eval(), time.perf_counter() - t0

        self.m_v1se, self.load_times["minifasnet_v1se"] = build_mfn(MiniFASNetV1SE, config.CKPT_V1SE)
        self.m_v2, self.load_times["minifasnet_v2"] = build_mfn(MiniFASNetV2, config.CKPT_V2)

        t0 = time.perf_counter()
        cdcn = CDCN(basic_conv=Conv2d_cd, theta=config.CDCN_THETA)
        cdcn.load_state_dict(_strip_module(torch.load(config.CKPT_CDCN, map_location="cpu")))
        self.m_cdcn = cdcn.eval()
        self.load_times["cdcn"] = time.perf_counter() - t0
        self.loaded = True
        return self

    # ------------------------------------------------------------------ inferensi
    def _mfn_tensor(self, crop256_bgr: np.ndarray):
        img = cv2.resize(crop256_bgr, config.MFN_INPUT, interpolation=cv2.INTER_AREA)
        x = self._torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        return x

    def _cdcn_tensor(self, crop256_bgr: np.ndarray):
        img = crop256_bgr
        if img.shape[:2] != config.CROP_SIZE[::-1]:
            img = cv2.resize(img, config.CROP_SIZE, interpolation=cv2.INTER_AREA)
        x = (img.astype(np.float32) - 127.5) / 128.0
        return self._torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)

    def score_minifasnet(self, crop256_bgr):
        torch = self._torch
        x = self._mfn_tensor(crop256_bgr)
        with torch.inference_mode():
            p1 = torch.softmax(self.m_v1se(x), dim=1)[0, 1].item()
            p2 = torch.softmax(self.m_v2(x), dim=1)[0, 1].item()
        return p1, p2, (p1 + p2) / 2.0

    def score_cdcn(self, crop256_bgr):
        x = self._cdcn_tensor(crop256_bgr)
        with self._torch.inference_mode():
            depth = self.m_cdcn(x)[0]          # (1, 32, 32)
        return float(depth.mean().item())

    def predict(self, crop256_bgr: np.ndarray, mode: str = "fusi") -> dict:
        """Hitung skor liveness. mode: 'fusi' | 'minifasnet' | 'cdcn'."""
        if not self.loaded:
            self.load()
        out = {"mode": mode, "s_v1se": None, "s_v2": None, "s_mfn": None, "s_cdcn": None,
               "s_cdcn_norm": None, "s_final": None, "threshold": None, "is_live": False,
               "t_mfn_ms": 0.0, "t_cdcn_ms": 0.0}

        if mode in ("fusi", "minifasnet"):
            t0 = time.perf_counter()
            out["s_v1se"], out["s_v2"], out["s_mfn"] = self.score_minifasnet(crop256_bgr)
            out["t_mfn_ms"] = (time.perf_counter() - t0) * 1000
        if mode in ("fusi", "cdcn"):
            t0 = time.perf_counter()
            out["s_cdcn"] = self.score_cdcn(crop256_bgr)
            out["t_cdcn_ms"] = (time.perf_counter() - t0) * 1000

        if mode == "fusi":
            out.update(decide_fusion(out["s_mfn"], out["s_cdcn"], self.params))
        elif mode == "minifasnet":
            out.update(s_final=out["s_mfn"], threshold=config.MFN_THRESHOLD, is_live=out["s_mfn"] >= config.MFN_THRESHOLD)
        elif mode == "cdcn":
            out["s_cdcn_norm"] = normalize_cdcn(out["s_cdcn"], self.params["cdcn_normalization"])
            out.update(s_final=out["s_cdcn"], threshold=config.CDCN_THRESHOLD, is_live=out["s_cdcn"] >= config.CDCN_THRESHOLD)
        else:
            raise ValueError(f"mode tidak dikenal: {mode}")
        return out
