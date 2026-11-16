"""
Halaman History: semua percobaan absensi dengan filter, kartu ringkasan,
badge status berwarna (via pandas Styler), dan ekspor CSV.

Perbaikan bug: jika pengguna hanya memilih satu tanggal di date_input,
tampilkan pesan jelas dan gunakan hari itu sebagai rentang satu hari.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from app.ui.components import inject_css
from core import db

# ─── Injeksi CSS & judul ────────────────────────────────────────────────────
inject_css()
st.title(":material/history: History")
st.caption("Semua percobaan: hadir, sudah absen, ditolak karena spoof, dan live tetapi tidak dikenal.")

# ─── Filter ─────────────────────────────────────────────────────────────────
labels = db.STATUS_LABELS
fc1, fc2, fc3 = st.columns([2, 2, 1])
sel = fc1.multiselect(
    "Status",
    list(labels),
    default=list(labels),
    format_func=lambda s: labels[s],
)
rng = fc2.date_input(
    "Rentang tanggal",
    value=(date.today() - timedelta(days=30), date.today()),
)

# ── Validasi rentang tanggal (fix bug satu tanggal) ──────────────────────────
d_from = d_to = None
if isinstance(rng, (tuple, list)):
    if len(rng) == 2:
        d_from, d_to = rng[0], rng[1]
    elif len(rng) == 1:
        fc2.caption("\u26a0\ufe0f Pilih juga tanggal akhir. Menampilkan satu hari.")
        d_from = d_to = rng[0]
    # len == 0: biarkan None → tidak filter tanggal
elif isinstance(rng, date):
    d_from = d_to = rng

if fc3.button(":material/refresh: Reset", width="stretch"):
    st.rerun()

# ─── Ambil data ──────────────────────────────────────────────────────────────
rows = db.list_attempts(
    statuses=sel or None,
    date_from=d_from.isoformat() if d_from else None,
    date_to=d_to.isoformat()     if d_to   else None,
)

if not rows:
    st.info("Belum ada data untuk filter ini.")
    st.stop()

df_all = pd.DataFrame(rows)
df_all["status_label"] = df_all["status"].map(labels).fillna(df_all["status"])

# ─── Kartu ringkasan (4 metrik) ──────────────────────────────────────────────
total   = len(df_all)
hadir   = int((df_all["status"] == "hadir").sum())
spoof   = int((df_all["status"] == "spoof").sum())
unknown = int((df_all["status"] == "tidak_dikenal").sum())
sudah   = int((df_all["status"] == "sudah_absen").sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric(":material/groups: Total",        total)
m2.metric(":material/check_circle: Hadir",  hadir)
m3.metric(":material/block: Spoof",         spoof)
m4.metric(":material/help: Tidak Dikenal",  unknown)

st.divider()

# ─── Paginasi (200 baris per halaman) ────────────────────────────────────────
PAGE_SIZE = 200
total_rows = len(df_all)
if total_rows > PAGE_SIZE:
    total_pages = (total_rows + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.selectbox(
        f"Halaman ({total_rows} baris total)",
        range(1, total_pages + 1),
        format_func=lambda p: f"Hal. {p} / {total_pages}",
    )
    df_page = df_all.iloc[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
else:
    df_page = df_all

# ─── Tabel dengan badge berwarna via pandas Styler ───────────────────────────
_STATUS_STYLE: dict[str, str] = {
    labels["hadir"]:          "background-color:rgba(52,168,83,.14);color:#2E7D32",
    labels["sudah_absen"]:    "background-color:rgba(26,115,232,.12);color:#1558B0",
    labels["spoof"]:          "background-color:rgba(234,67,53,.13);color:#B31412",
    labels["tidak_dikenal"]:  "background-color:rgba(249,171,0,.13);color:#7A4A00",
}


def _style_status_col(val: str) -> str:
    return _STATUS_STYLE.get(val, "")


import html as _html

df_display = df_page.rename(columns={
    "waktu":          "Waktu",
    "status_label":   "Status",
    "nim":            "NIM",
    "nama":           "Nama",
    "identity_score": "Skor Identitas",
    "liveness_score": "Skor Liveness",
    "s_mfn":          "S_MFN",
    "s_cdcn":         "S_CDCN",
    "latency_ms":     "Latensi (ms)",
    "mode":           "Mode",
}).drop(columns=["id", "status"], errors="ignore")

def _render_table():
    try:
        styled = df_display.style.map(_style_status_col, subset=["Status"])
        st.dataframe(
            styled,
            width="stretch",
            hide_index=True,
        )
    except (ImportError, Exception):
        # Fallback jika pyarrow di environment bentrok dengan NumPy 1.x
        ths = "".join(f"<th>{_html.escape(str(col))}</th>" for col in df_display.columns)
        trs = []
        for _, row in df_display.iterrows():
            tds = []
            for col in df_display.columns:
                val = row[col]
                if pd.isna(val):
                    td_str = "\u2014"
                elif isinstance(val, float):
                    td_str = f"{val:.2f}"
                else:
                    td_str = str(val)
                
                safe_val = _html.escape(td_str)
                if col == "Status":
                    # Berikan warna badge per status
                    bg_color = _STATUS_STYLE.get(str(val), "")
                    style_attr = f' style="{bg_color}; padding: 3px 8px; border-radius: 4px; font-weight: 600;"' if bg_color else ""
                    tds.append(f'<td><span{style_attr}>{safe_val}</span></td>')
                else:
                    tds.append(f"<td>{safe_val}</td>")
            trs.append(f"<tr>{''.join(tds)}</tr>")

        html_table = (
            '<div class="history-table-wrapper">'
            f'<table class="history-table"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'
            '</div>'
        )
        st.html(html_table)

_render_table()

# ─── Unduh & hapus ───────────────────────────────────────────────────────────
dl_col, del_col = st.columns([1, 1])
dl_col.download_button(
    ":material/download: Unduh CSV",
    df_all.to_csv(index=False).encode("utf-8"),
    "history_absensi.csv",
    "text/csv",
    width="stretch",
)

with del_col.expander(":material/delete_forever: Hapus semua history"):
    st.warning("Menghapus seluruh riwayat percobaan (kalender absensi tidak terpengaruh).")
    if st.checkbox("Saya yakin") and st.button("Hapus Semua", type="primary"):
        db.clear_attempts()
        st.rerun()
