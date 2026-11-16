"""Aplikasi absensi wajah (Streamlit). Jalankan dari folder proyek:

    streamlit run app/main.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="Absensi Wajah",
    page_icon=":material/face:",
    layout="wide",
)

pages = [
    st.Page("views/absensi.py",  title="Absensi",          icon=":material/photo_camera:", default=True),
    st.Page("views/register.py", title="Register Wajah",   icon=":material/person_add:"),
    st.Page("views/history.py",  title="History",          icon=":material/history:"),
    st.Page("views/kalender.py", title="Kalender Absensi", icon=":material/calendar_month:"),
    st.Page("views/about.py",    title="About",            icon=":material/info:"),
]

pg = st.navigation(pages)

# Footer sidebar — ditampilkan di bawah menu navigasi
with st.sidebar:
    st.markdown("---")
    st.caption(":material/school: Skripsi Informatika · UKRIDA 2026")

pg.run()
