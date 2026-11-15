"""Objek yang dipakai bersama antar halaman (model dimuat sekali per proses)."""
import streamlit as st

from core.pipeline import AbsensiPipeline


@st.cache_resource(show_spinner="Memuat model (pertama kali bisa beberapa menit di laptop ini)...")
def get_pipeline() -> AbsensiPipeline:
    return AbsensiPipeline().load()
