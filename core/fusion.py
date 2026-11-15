"""Normalisasi skor CDCN dan fusi skor (murni numpy, tanpa torch -> mudah dites)."""
from __future__ import annotations

import numpy as np


def normalize_cdcn(score: float, norm: dict) -> float:
    """Ubah skor CDCN mentah ke skala 0-1 sesuai parameter dari fusion_params.json."""
    kind = norm.get("kind")
    if kind == "minmax":
        lo, hi = float(norm["lo"]), float(norm["hi"])
        return float(np.clip((score - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
    if kind == "platt":
        a, b = float(norm["a"]), float(norm["b"])
        return float(1.0 / (1.0 + np.exp(-(a * score + b))))
    raise ValueError(f"Jenis normalisasi tidak dikenal: {kind}")


def fuse(s_mfn: float, s_cdcn_norm: float, w1: float) -> float:
    """S_final = w1 * S_MFN + (1 - w1) * S_CDCN_norm."""
    return float(w1 * s_mfn + (1.0 - w1) * s_cdcn_norm)


def decide_fusion(s_mfn: float, s_cdcn_raw: float, params: dict) -> dict:
    """Terapkan aturan keputusan fusi dari fusion_params.json."""
    s_norm = normalize_cdcn(s_cdcn_raw, params["cdcn_normalization"])
    s_final = fuse(s_mfn, s_norm, params["w1_minifasnet"])
    thr = float(params["decision_threshold"])
    return {"s_cdcn_norm": s_norm, "s_final": s_final, "threshold": thr, "is_live": s_final >= thr}
