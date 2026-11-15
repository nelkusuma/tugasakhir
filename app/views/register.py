"""Register wajah: ambil beberapa foto, simpan embedding (bukan foto)."""
import cv2
import numpy as np
import streamlit as st

from app.shared import get_pipeline
from core import config, db

st.title("🧑 Register Wajah")
st.caption("Yang disimpan hanya embedding wajah (deretan angka), bukan fotonya. "
           "Pastikan mahasiswa sudah memberi persetujuan.")

missing = config.missing_model_files()
if missing:
    st.error("File model belum lengkap di folder `models/`: " + ", ".join(missing))
    st.stop()

ss = st.session_state
ss.setdefault("reg_photos", [])        # list of bytes
ss.setdefault("cam_counter", 0)


def decode(b: bytes):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


col_form, col_users = st.columns([3, 2])
with col_form:
    nim = st.text_input("NIM")
    nama = st.text_input("Nama lengkap")
    st.write(f"Foto terkumpul: **{len(ss.reg_photos)}** (disarankan 5–10, variasi pose dan cahaya)")

    tab_cam, tab_up = st.tabs(["Kamera", "Unggah foto"])
    with tab_cam:
        shot = st.camera_input("Ambil foto", key=f"cam_{ss.cam_counter}")
        if shot is not None:
            ss.reg_photos.append(shot.getvalue())
            ss.cam_counter += 1
            st.rerun()
    with tab_up:
        files = st.file_uploader("Pilih beberapa foto", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if files and st.button("Tambahkan foto yang dipilih"):
            ss.reg_photos.extend(f.getvalue() for f in files)
            st.rerun()

    if ss.reg_photos:
        st.image([cv2.cvtColor(decode(b), cv2.COLOR_BGR2RGB) for b in ss.reg_photos[-8:]], width=110)
    c1, c2 = st.columns(2)
    if c1.button("Kosongkan foto"):
        ss.reg_photos = []
        st.rerun()

    if c2.button("Simpan pendaftaran", type="primary"):
        if not nim.strip() or not nama.strip():
            st.error("NIM dan nama wajib diisi.")
        elif len(ss.reg_photos) < 3:
            st.error("Minimal 3 foto.")
        else:
            pipe = get_pipeline()
            vecs, notes = [], []
            with st.spinner("Menghitung embedding..."):
                for i, b in enumerate(ss.reg_photos, 1):
                    v, msg = pipe.embedding_for_registration(decode(b))
                    if v is None:
                        notes.append(f"Foto {i}: {msg}")
                    else:
                        vecs.append(v)
            if notes:
                st.warning("Dilewati: " + "; ".join(notes))
            if len(vecs) < 3:
                st.error("Terlalu sedikit foto dengan wajah terdeteksi (butuh minimal 3). Coba ambil ulang.")
            else:
                sims = [float(vecs[i] @ vecs[j]) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
                try:
                    db.add_user(nim, nama, vecs)
                    st.success(f"{nama} ({nim}) terdaftar dengan {len(vecs)} embedding.")
                    st.caption(f"Kemiripan antar foto sendiri: min {min(sims):.2f}, rata-rata {np.mean(sims):.2f} "
                               f"(ambang saat ini {config.IDENTITY_THRESHOLD:.2f}). Kalau min jauh di bawah ambang, ambil foto lebih seragam.")
                    ss.reg_photos = []
                except ValueError as e:
                    st.error(str(e))

with col_users:
    st.subheader("Terdaftar")
    users = db.list_users()
    if not users:
        st.info("Belum ada mahasiswa terdaftar.")
    for u in users:
        a, b = st.columns([4, 1])
        a.write(f"**{u['nama']}**  \n{u['nim']} · {u['n_embeddings']} embedding")
        if b.button("🗑", key=f"deluser_{u['id']}", help="Hapus mahasiswa beserta absensinya"):
            ss.confirm_delete_user = u["id"]
        if ss.get("confirm_delete_user") == u["id"]:
            st.warning(f"Hapus {u['nama']} beserta seluruh absensinya?")
            y, n = st.columns(2)
            if y.button("Ya, hapus", key=f"yes_{u['id']}"):
                db.delete_user(u["id"])
                ss.confirm_delete_user = None
                st.rerun()
            if n.button("Batal", key=f"no_{u['id']}"):
                ss.confirm_delete_user = None
                st.rerun()
