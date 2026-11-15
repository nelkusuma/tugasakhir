"""About: ringkasan sistem dan parameter yang dipakai."""
import platform

import streamlit as st

from core import config

st.title("ℹ️ About")
st.markdown("""
**Sistem absensi wajah berbasis FaceNet dengan anti-spoofing MiniFASNet dan CDCN (real-time).**
Skripsi Informatika, Universitas Kristen Krida Wacana (UKRIDA).

**Alur:** kamera → MediaPipe FaceLandmarker → MiniFASNet (Ensemble V1SE + V2) → CDCN →
fusi skor (*weighted sum*) → gerbang live/spoof → FaceNet (verifikasi identitas) → catatan absensi.
""")

st.subheader("Parameter aktif")
try:
    p = config.load_fusion_params()
    st.json({
        "bobot MiniFASNet (w1)": p["w1_minifasnet"], "bobot CDCN (w2)": p["w2_cdcn"],
        "normalisasi skor CDCN": p["cdcn_normalization"], "ambang keputusan fusi": p["decision_threshold"],
        "split pelatihan": p["split"],
    })
except FileNotFoundError as e:
    st.warning(str(e))
st.write(f"Ambang kemiripan wajah (FaceNet, cosine): **{config.IDENTITY_THRESHOLD}** (perlu dikalibrasi) · "
         f"Konfirmasi: **{config.CONFIRM_FRAMES}** frame berturut-turut")

st.subheader("Catatan")
st.markdown("""
- Model anti-spoofing dilatih dari rekaman satu perangkat (satu HP dan satu laptop) dan serangan *replay*;
  performa di kamera lain dapat berbeda.
- Yang disimpan hanya *embedding* wajah, bukan foto.
- Kode pihak ketiga: Silent-Face-Anti-Spoofing (Apache 2.0), CDCN (Yu et al., CVPR 2020, penelitian), facenet-pytorch (MIT).
""")
st.caption(f"Python {platform.python_version()} · {platform.platform()}")
