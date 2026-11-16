"""
Halaman Kalender Absensi: navigasi bulan prev/next, sel tanggal rapi
dengan highlight hari ini via CSS .st-key-cal_today*, dan detail harian
dengan hapus via st.dialog.
"""
from __future__ import annotations

import calendar
from datetime import date

import streamlit as st

from app.ui.components import inject_css
from core import db

# ─── Injeksi CSS & judul ────────────────────────────────────────────────────
inject_css()
st.title(":material/calendar_month: Kalender Absensi")

# ─── Session state ───────────────────────────────────────────────────────────
ss    = st.session_state
today = date.today()
ss.setdefault("cal_year",     today.year)
ss.setdefault("cal_month",    today.month)
ss.setdefault("cal_selected", today.isoformat())

# ─── Dialog hapus absensi ────────────────────────────────────────────────────
@st.dialog("Konfirmasi Hapus Absensi")
def _hapus_absensi(record: dict, tanggal: str) -> None:
    st.warning(
        f"Hapus absensi **{record['nama']}** ({record['nim']}) pada {tanggal}? "
        "Tindakan ini tidak dapat dibatalkan."
    )
    col_y, col_n = st.columns(2)
    if col_y.button(":material/delete: Ya, Hapus", type="primary", width="stretch"):
        db.delete_attendance(record["id"])
        st.rerun()
    if col_n.button("Batal", width="stretch"):
        st.rerun()


# ─── Filter mahasiswa ────────────────────────────────────────────────────────
users     = db.list_users()
user_opts = {0: "Semua mahasiswa", **{u["id"]: f"{u['nama']} ({u['nim']})" for u in users}}
uid       = st.selectbox("Mahasiswa", list(user_opts), format_func=lambda k: user_opts[k])
uid_filter = uid or None

# ─── Navigasi bulan (prev / next) ───────────────────────────────────────────
_BULAN_ID = [
    "", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]

col_prev, col_title, col_next = st.columns([1, 5, 1])

if col_prev.button(":material/chevron_left:", width="stretch", key="cal_prev"):
    ss.cal_month -= 1
    if ss.cal_month < 1:
        ss.cal_month = 12
        ss.cal_year -= 1
    st.rerun()

col_title.markdown(
    f"### {_BULAN_ID[int(ss.cal_month)]} {int(ss.cal_year)}",
    unsafe_allow_html=False,
)

if col_next.button(":material/chevron_right:", width="stretch", key="cal_next"):
    ss.cal_month += 1
    if ss.cal_month > 12:
        ss.cal_month = 1
        ss.cal_year += 1
    st.rerun()

# ─── Kepala hari ─────────────────────────────────────────────────────────────
st.caption("Angka di tombol = jumlah yang hadir pada hari itu. Klik tanggal untuk detail.")
hdr_cols = st.columns(7)
for col_h, nama_h in zip(hdr_cols, ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]):
    col_h.markdown(f"**{nama_h}**")

# ─── Grid kalender ───────────────────────────────────────────────────────────
year  = int(ss.cal_year)
month = int(ss.cal_month)
counts = db.attendance_counts_in_month(year, month, uid_filter)

for week in calendar.Calendar(firstweekday=0).monthdayscalendar(year, month):
    week_cols = st.columns(7)
    for col_w, d in zip(week_cols, week):
        if d == 0:
            continue
        iso   = f"{year:04d}-{month:02d}-{d:02d}"
        n     = counts.get(iso, 0)
        label = f"{d}" + (f" · {n}" if n else "")

        # Gunakan key terstruktur:
        #   "cal_today_..." → CSS selector [class*="st-key-cal_today"] memberi border biru
        #   "cal_day_..."   → tombol biasa
        is_today    = iso == today.isoformat()
        is_selected = iso == ss.cal_selected
        key = (
            f"cal_today_{iso.replace('-','_')}_{uid}"
            if is_today
            else f"cal_day_{iso.replace('-','_')}_{uid}"
        )

        if col_w.button(
            label,
            key=key,
            width="stretch",
            type="primary" if is_selected else "secondary",
        ):
            ss.cal_selected = iso
            st.rerun()

# ─── Detail tanggal yang dipilih ─────────────────────────────────────────────
st.divider()
sel = ss.cal_selected
st.subheader(f":material/event: Detail {sel}")

rows_det = db.attendance_on_date(sel, uid_filter)
if not rows_det:
    st.info("Tidak ada absensi pada tanggal ini.")
else:
    for r in rows_det:
        with st.container(border=True):
            col_a, col_b, col_c, col_d = st.columns([3, 2, 3, 1])
            col_a.markdown(f"**{r['nama']}**  \n{r['nim']}")
            col_b.write(r["waktu"].split(" ")[1] if " " in r["waktu"] else r["waktu"])
            s_id = "—" if r["identity_score"] is None else f"{r['identity_score']:.2f}"
            s_lv = "—" if r["liveness_score"]  is None else f"{r['liveness_score']:.2f}"
            col_c.caption(f"identitas {s_id} · liveness {s_lv} · mode {r['mode'] or '—'}")
            if col_d.button(
                ":material/delete:",
                key=f"del_att_{r['id']}",
                help="Hapus catatan ini",
            ):
                _hapus_absensi(r, sel)
