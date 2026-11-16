"""
Halaman About: alur sistem (stepper visual), tabel model dan parameter
(semua nilai dibaca dari config.load_fusion_params() dan config.*),
keterbatasan, dan kredit/lisensi.
"""
from __future__ import annotations

import platform

import streamlit as st

from app.ui.components import inject_css, render_system_stepper
from core import config

# ─── Injeksi CSS & judul ────────────────────────────────────────────────────
inject_css()
st.title(":material/info: About")

st.markdown(
    "**Sistem absensi wajah berbasis FaceNet dengan anti-spoofing "
    "MiniFASNet dan CDCN (real-time).**  \n"
    "Skripsi Informatika, Universitas Kristen Krida Wacana (UKRIDA)."
)

# ─── Alur sistem (stepper visual) ────────────────────────────────────────────
st.subheader(":material/account_tree: Alur Sistem")
render_system_stepper([
    "Kamera",
    "FaceLandmarker\n(MediaPipe)",
    "MiniFASNet\n+ CDCN",
    "Fusi Skor",
    "FaceNet\n(Identitas)",
    "Database\n(SQLite)",
])
st.caption(
    "kamera → MediaPipe FaceLandmarker → MiniFASNet (Ensemble V1SE + V2) → CDCN → "
    "fusi skor (*weighted sum*) → gerbang live/spoof → FaceNet → catatan absensi."
)

# ─── Parameter model & konfigurasi ───────────────────────────────────────────
st.subheader(":material/tune: Parameter Aktif")

try:
    p = config.load_fusion_params()
    param_data = {
        "Parameter": [
            "Bobot MiniFASNet (w1)",
            "Bobot CDCN (w2)",
            "Normalisasi skor CDCN",
            "Ambang keputusan fusi",
            "Split pelatihan",
            "Ambang kemiripan wajah (FaceNet, cosine)",
            "Konfirmasi (frame berturut-turut)",
            "Jeda analisis default (detik)",
            "Jeda cooldown default (detik)",
            "Ukuran crop liveness",
            "Ukuran input MiniFASNet",
            "Ukuran input FaceNet",
        ],
        "Nilai": [
            p.get("w1_minifasnet",    "—"),
            p.get("w2_cdcn",          "—"),
            p.get("cdcn_normalization","—"),
            p.get("decision_threshold","—"),
            p.get("split",            "—"),
            config.IDENTITY_THRESHOLD,
            config.CONFIRM_FRAMES,
            config.PROCESS_INTERVAL_S,
            config.COOLDOWN_S,
            f"{config.CROP_SIZE[0]}×{config.CROP_SIZE[1]} px",
            f"{config.MFN_INPUT[0]}×{config.MFN_INPUT[1]} px",
            f"{config.FACENET_INPUT[0]}×{config.FACENET_INPUT[1]} px",
        ],
    }
    # Tampilkan tabel parameter via markdown table (bebas dependensi pyarrow)
    lines = ["| Parameter | Nilai |", "| :--- | :--- |"]
    for k, v in zip(param_data["Parameter"], param_data["Nilai"]):
        lines.append(f"| {k} | {v} |")
    st.markdown("\n".join(lines))
except FileNotFoundError as e:
    st.warning(str(e))
    st.write(
        f"Ambang kemiripan wajah (FaceNet, cosine): **{config.IDENTITY_THRESHOLD}** · "
        f"Konfirmasi: **{config.CONFIRM_FRAMES}** frame"
    )

# ─── Keterbatasan ─────────────────────────────────────────────────────────────
st.subheader(":material/warning: Keterbatasan")
st.markdown("""
- Model anti-spoofing dilatih dari rekaman satu perangkat (satu HP dan satu laptop) dan
  serangan *replay*; performa di kamera lain dapat berbeda.
- Yang disimpan hanya *embedding* wajah (512-dimensi), bukan foto asli.
- Ambang kemiripan wajah (`IDENTITY_THRESHOLD`) perlu dikalibrasi ulang dengan data sendiri.
""")

# ─── Kredit & lisensi ─────────────────────────────────────────────────────────
st.subheader(":material/copyright: Kredit & Lisensi")
st.markdown("""
| Komponen | Lisensi |
|----------|---------|
| Silent-Face-Anti-Spoofing (MiniFASNet) | Apache 2.0 |
| CDCN — Yu et al., CVPR 2020 | Penelitian (lihat `vendor/cdcn/LICENSE-CDCN.txt`) |
| facenet-pytorch | MIT |
| MediaPipe | Apache 2.0 |
| Streamlit | Apache 2.0 |
""")

st.caption(f"Python {platform.python_version()} · {platform.platform()}")
