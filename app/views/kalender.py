"""Kalender absensi: lihat kehadiran per tanggal, detail, dan hapus."""
import calendar
from datetime import date

import streamlit as st

from core import db

st.title("📅 Kalender Absensi")

ss = st.session_state
today = date.today()
users = db.list_users()
user_opts = {0: "Semua mahasiswa", **{u["id"]: f"{u['nama']} ({u['nim']})" for u in users}}

c1, c2, c3 = st.columns([1, 1, 2])
year = c1.number_input("Tahun", 2020, 2100, today.year, 1)
month = c2.selectbox("Bulan", list(range(1, 13)), index=today.month - 1,
                     format_func=lambda m: calendar.month_name[m])
uid = c3.selectbox("Mahasiswa", list(user_opts), format_func=lambda k: user_opts[k])
uid_filter = uid or None

counts = db.attendance_counts_in_month(int(year), int(month), uid_filter)
ss.setdefault("cal_selected", today.isoformat())

st.caption("Angka di kotak = jumlah yang hadir pada hari itu. Klik tanggal untuk melihat detail.")
hdr = st.columns(7)
for col, name in zip(hdr, ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]):
    col.markdown(f"**{name}**")
for w, week in enumerate(calendar.Calendar(firstweekday=0).monthdayscalendar(int(year), int(month))):
    cols = st.columns(7)
    for i, d in enumerate(week):
        if d == 0:
            continue
        iso = f"{int(year):04d}-{int(month):02d}-{d:02d}"
        n = counts.get(iso, 0)
        label = f"{d} · {n}" if n else f"{d}"
        if cols[i].button(label, key=f"day_{iso}_{uid}", width="stretch",
                          type="primary" if ss.cal_selected == iso else "secondary"):
            ss.cal_selected = iso
            st.rerun()

st.divider()
sel = ss.cal_selected
st.subheader(f"Detail {sel}")
rows = db.attendance_on_date(sel, uid_filter)
if not rows:
    st.info("Tidak ada absensi pada tanggal ini.")
for r in rows:
    a, b, c, d = st.columns([3, 2, 3, 1])
    a.write(f"**{r['nama']}**  \n{r['nim']}")
    b.write(r["waktu"].split(" ")[1])
    s_id = "-" if r["identity_score"] is None else f"{r['identity_score']:.2f}"
    s_lv = "-" if r["liveness_score"] is None else f"{r['liveness_score']:.2f}"
    c.caption(f"identitas {s_id} · liveness {s_lv} · mode {r['mode'] or '-'}")
    if d.button("🗑", key=f"delatt_{r['id']}", help="Hapus catatan ini"):
        ss.confirm_delete_att = r["id"]
    if ss.get("confirm_delete_att") == r["id"]:
        st.warning(f"Hapus absensi {r['nama']} pada {sel}?")
        y, n = st.columns(2)
        if y.button("Ya, hapus", key=f"yes_att_{r['id']}"):
            db.delete_attendance(r["id"])
            ss.confirm_delete_att = None
            st.rerun()
        if n.button("Batal", key=f"no_att_{r['id']}"):
            ss.confirm_delete_att = None
            st.rerun()
