"""Aplikasi absensi wajah (Streamlit). Jalankan dari folder proyek:

    streamlit run app/main.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Absensi Wajah", page_icon="📷", layout="wide")

pages = [
    st.Page("views/absensi.py", title="Absensi", icon="📷", default=True),
    st.Page("views/register.py", title="Register Wajah", icon="🧑"),
    st.Page("views/history.py", title="History", icon="🗂️"),
    st.Page("views/kalender.py", title="Kalender Absensi", icon="📅"),
    st.Page("views/about.py", title="About", icon="ℹ️"),
]
st.navigation(pages).run()
