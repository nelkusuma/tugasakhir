"""History: semua percobaan absensi (termasuk spoof dan tidak dikenal)."""
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from core import db

st.title("🗂️ History")
st.caption("Semua percobaan: hadir, sudah absen, ditolak karena spoof, dan live tetapi tidak dikenal.")

labels = db.STATUS_LABELS
c1, c2 = st.columns([2, 3])
sel = c1.multiselect("Status", list(labels), default=list(labels), format_func=lambda s: labels[s])
rng = c2.date_input("Rentang tanggal", value=(date.today() - timedelta(days=30), date.today()))
d_from, d_to = (rng if isinstance(rng, tuple) and len(rng) == 2 else (None, None))

rows = db.list_attempts(statuses=sel or None,
                        date_from=d_from.isoformat() if d_from else None,
                        date_to=d_to.isoformat() if d_to else None)
if not rows:
    st.info("Belum ada data untuk filter ini.")
else:
    df = pd.DataFrame(rows)
    df["status"] = df["status"].map(labels).fillna(df["status"])
    counts = df["status"].value_counts()
    cols = st.columns(max(1, len(counts)))
    for col, (name, n) in zip(cols, counts.items()):
        col.metric(name, int(n))
    st.dataframe(df.rename(columns={
        "waktu": "Waktu", "status": "Status", "nim": "NIM", "nama": "Nama",
        "identity_score": "Skor identitas", "liveness_score": "Skor liveness",
        "s_mfn": "S_MFN", "s_cdcn": "S_CDCN (mentah)", "latency_ms": "Latensi (ms)", "mode": "Mode"}).drop(columns=["id"]),
        width="stretch", hide_index=True)
    st.download_button("Unduh CSV", df.to_csv(index=False).encode("utf-8"), "history_absensi.csv", "text/csv")

with st.expander("Hapus semua history"):
    st.warning("Ini menghapus seluruh riwayat percobaan (kalender absensi tidak terpengaruh).")
    if st.checkbox("Saya yakin") and st.button("Hapus semua history"):
        db.clear_attempts()
        st.rerun()
