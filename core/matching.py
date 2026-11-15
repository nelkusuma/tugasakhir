"""Pencocokan embedding wajah (murni numpy)."""
from __future__ import annotations

import numpy as np


def best_match(query: np.ndarray, gallery: np.ndarray, user_ids: list[int], threshold: float):
    """Cari pengguna dengan cosine similarity tertinggi.

    query   : (D,) embedding ter-L2-normalisasi
    gallery : (N, D) embedding ter-L2-normalisasi
    user_ids: panjang N, pemilik tiap baris gallery
    Return (user_id atau None, skor_tertinggi). user_id None jika skor < threshold atau galeri kosong.
    """
    if gallery is None or len(gallery) == 0:
        return None, 0.0
    sims = gallery @ query
    per_user: dict[int, float] = {}
    for uid, s in zip(user_ids, sims):
        if uid not in per_user or s > per_user[uid]:
            per_user[uid] = float(s)
    best_uid = max(per_user, key=per_user.get)
    best = per_user[best_uid]
    return (best_uid if best >= threshold else None), best


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
