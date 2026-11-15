"""Konfigurasi path dan parameter sistem.

Nilai dapat diubah lewat environment variable (ABSENSI_MODELS_DIR, ABSENSI_DATA_DIR)
atau langsung di file ini. Parameter fusi dibaca dari models/fusion_params_60-20-20.json
(hasil notebook 05_fusion).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("ABSENSI_MODELS_DIR", ROOT / "models"))
DATA_DIR = Path(os.environ.get("ABSENSI_DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "absensi.db"

# --- file model (unduh dari Google Drive, lihat models/README.md) ---
CKPT_V1SE = MODELS_DIR / "minifasnet_v1se_finetuned.pth"
CKPT_V2 = MODELS_DIR / "minifasnet_v2_finetuned.pth"
CKPT_CDCN = MODELS_DIR / "cdcn_best_60-20-20.pth"
FUSION_PARAMS = MODELS_DIR / "fusion_params_60-20-20.json"
LANDMARKER = MODELS_DIR / "face_landmarker.task"

# --- preprocessing: HARUS sama dengan saat training (notebook 01, 02, 04) ---
CROP_SIZE = (256, 256)        # crop wajah untuk liveness
CROP_MARGIN = 0.35            # margin di sekeliling kotak landmark
MFN_INPUT = (80, 80)          # input MiniFASNet
CDCN_THETA = 0.7

# --- FaceNet (identitas) ---
FACENET_INPUT = (160, 160)
FACENET_MARGIN = 0.10         # crop lebih ketat daripada crop liveness

# --- ambang dan perilaku (sebagian bisa diubah di halaman Absensi) ---
MFN_THRESHOLD = 0.5           # mode "minifasnet"
CDCN_THRESHOLD = 0.112        # ambang EER validasi CDCN (notebook 04); hanya untuk mode "cdcn"
IDENTITY_THRESHOLD = 0.60     # cosine similarity FaceNet; PERLU dikalibrasi dengan data sendiri
CONFIRM_FRAMES = 2            # jumlah frame berturut-turut dikenali sebelum absensi dicatat
COOLDOWN_S = 10.0             # jeda sebelum orang yang sama dinilai lagi
PROCESS_INTERVAL_S = 1.0      # jarak minimal antar pemrosesan frame
TORCH_THREADS = 2
CAMERA_INDEX = 0

MODES = ("fusi", "minifasnet", "cdcn")


def load_fusion_params(path: Path | None = None) -> dict:
    p = Path(path) if path else FUSION_PARAMS
    if not p.exists():
        raise FileNotFoundError(
            f"File parameter fusi tidak ditemukan: {p}. "
            "Salin fusion_params_60-20-20.json dari Google Drive ke folder models/."
        )
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def missing_model_files() -> list[str]:
    """Daftar file model yang belum ada di folder models/."""
    need = [CKPT_V1SE, CKPT_V2, CKPT_CDCN, FUSION_PARAMS, LANDMARKER]
    return [p.name for p in need if not p.exists()]
