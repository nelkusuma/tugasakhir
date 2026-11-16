"""
Halaman Register Wajah: alur pendaftaran 3 langkah dan manajemen/edit mahasiswa.

Fitur:
  • Pendaftaran baru: Data Diri -> Ambil Foto (kamera/unggah) -> Simpan
  • Edit mahasiswa: ubah Nama & NIM, tambah foto baru, hapus foto/embedding
    (dengan validasi batas minimal 3 foto).
  • Konfirmasi hapus via st.dialog.
"""
from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from app.shared import get_pipeline
from app.ui.components import inject_css, render_stepper
from app.ui.db_helper import (
    add_user_embeddings,
    delete_embedding,
    get_user_by_id,
    get_user_embeddings_meta,
    update_user_info,
)
from core import config, db

# ─── Injeksi CSS & judul ────────────────────────────────────────────────────
inject_css()
st.title(":material/person_add: Register Wajah")
st.caption(
    "Yang disimpan hanya embedding wajah (deretan angka), bukan fotonya. "
    "Pastikan mahasiswa sudah memberi persetujuan."
)

# ─── Cek kelengkapan model ──────────────────────────────────────────────────
missing = config.missing_model_files()
if missing:
    st.error("File model belum lengkap: " + ", ".join(missing))
    st.stop()

# ─── Session state ───────────────────────────────────────────────────────────
ss = st.session_state
ss.setdefault("reg_step",         1)
ss.setdefault("reg_nim",          "")    # nilai NIM tersimpan (non-widget)
ss.setdefault("reg_nama",         "")    # nilai Nama tersimpan (non-widget)
ss.setdefault("reg_photos",       [])    # list[bytes]
ss.setdefault("cam_counter",      0)
ss.setdefault("edit_user_id",     None)  # ID user yang sedang diedit
ss.setdefault("edit_new_photos",  [])    # list[bytes] foto baru saat edit
ss.setdefault("edit_cam_counter", 0)


def decode(b: bytes):
    """Decode bytes JPEG/PNG ke array BGR OpenCV."""
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


# ─── Dialog hapus mahasiswa ──────────────────────────────────────────────────
@st.dialog("Konfirmasi Hapus Mahasiswa")
def _hapus_dialog(user: dict) -> None:
    st.warning(
        f"Hapus **{user['nama']}** ({user['nim']}) "
        "beserta seluruh absensinya? Tindakan ini tidak dapat dibatalkan."
    )
    col_y, col_n = st.columns(2)
    if col_y.button(":material/delete: Ya, Hapus", type="primary", width="stretch"):
        db.delete_user(user["id"])
        if ss.get("edit_user_id") == user["id"]:
            ss.edit_user_id = None
        st.rerun()
    if col_n.button("Batal", width="stretch"):
        st.rerun()


# ─── Layout dua kolom ────────────────────────────────────────────────────────
col_form, col_users = st.columns([3, 2])

# ════════════════════════════════════════════════════════════════════════════════
#  Kolom kiri: form pendaftaran atau form edit
# ════════════════════════════════════════════════════════════════════════════════
with col_form:
    # Tampilkan pesan status (jika ada)
    if ss.get("reg_saved_msg"):
        st.success(ss.reg_saved_msg)
        del ss["reg_saved_msg"]

    # ─────────────────────────────────────────────────────────────────────────
    #  MODE A: EDIT MAHASISWA
    # ─────────────────────────────────────────────────────────────────────────
    if ss.edit_user_id is not None:
        u = get_user_by_id(ss.edit_user_id)
        if not u:
            st.error("Mahasiswa tidak ditemukan.")
            ss.edit_user_id = None
            st.rerun()

        st.subheader(f":material/edit: Edit Data — {u['nama']}")
        if st.button(":material/arrow_back: Kembali ke Pendaftaran Baru", width="stretch"):
            ss.edit_user_id = None
            ss.edit_new_photos = []
            st.rerun()

        edit_nim = st.text_input("NIM *", value=u["nim"], key=f"edit_nim_{u['id']}")
        edit_nama = st.text_input("Nama lengkap *", value=u["nama"], key=f"edit_nama_{u['id']}")

        embs = get_user_embeddings_meta(u["id"])
        n_existing = len(embs)
        n_new = len(ss.edit_new_photos)
        total_photos = n_existing + n_new

        st.markdown("---")
        st.write(
            f"**Embedding Wajah Terdaftar:** `{n_existing}` tersimpan "
            f"+ `{n_new}` foto baru = **`{total_photos}` total** (minimal 3)"
        )

        if total_photos <= 3:
            st.caption(":material/info: Minimal 3 foto wajah diperlukan. Hapus embedding dinonaktifkan kecuali Anda menambahkan foto baru.")

        # Daftar embedding yang sudah ada di DB
        if embs:
            with st.expander(f":material/fingerprint: Kelola {n_existing} Embedding Tersimpan", expanded=True):
                for idx, em in enumerate(embs, 1):
                    c_txt, c_btn = st.columns([4, 1])
                    c_txt.caption(f"Embedding #{idx} (tercatat: {em['created_at']})")
                    can_del = total_photos > 3
                    if c_btn.button(
                        ":material/delete:",
                        key=f"del_emb_{em['id']}",
                        disabled=not can_del,
                        help="Hapus embedding ini" if can_del else "Tidak bisa dihapus (minimal 3 foto/embedding)",
                    ):
                        delete_embedding(em["id"])
                        st.rerun()

        # Tambah foto baru untuk mahasiswa ini
        st.markdown("**Tambah Foto Baru:**")
        tab_cam_e, tab_up_e = st.tabs([":material/camera_alt: Kamera", ":material/upload: Unggah"])
        with tab_cam_e:
            shot_e = st.camera_input("Ambil foto tambahan", key=f"cam_edit_{ss.edit_cam_counter}")
            if shot_e is not None:
                ss.edit_new_photos.append(shot_e.getvalue())
                ss.edit_cam_counter += 1
                st.rerun()
        with tab_up_e:
            files_e = st.file_uploader(
                "Pilih beberapa foto tambahan",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="upload_edit_photos",
            )
            if files_e and st.button(":material/add_photo_alternate: Tambahkan foto baru", width="stretch"):
                ss.edit_new_photos.extend(f.getvalue() for f in files_e)
                st.rerun()

        # Grid thumbnail foto baru
        if ss.edit_new_photos:
            st.write(f"Foto baru yang belum disimpan ({len(ss.edit_new_photos)} foto):")
            show_e = ss.edit_new_photos[-8:]
            rows_e = [show_e[i:i+4] for i in range(0, len(show_e), 4)]
            for r_e in rows_e:
                cols_r = st.columns(len(r_e))
                for c_e, b_e in zip(cols_r, r_e):
                    img_e = decode(b_e)
                    c_e.image(cv2.cvtColor(img_e, cv2.COLOR_BGR2RGB), use_container_width=True)

            if st.button(":material/delete_sweep: Batalkan Semua Foto Baru", width="stretch"):
                ss.edit_new_photos = []
                st.rerun()

        st.markdown("---")
        # Tombol Simpan Perubahan
        if st.button(":material/save: Simpan Perubahan", type="primary", width="stretch"):
            if not edit_nim.strip() or not edit_nama.strip():
                st.error("NIM dan nama wajib diisi.")
            elif total_photos < 3:
                st.error(f"Total foto/embedding masih kurang dari 3 (saat ini {total_photos}). Tambahkan foto baru.")
            else:
                try:
                    # Update nama dan NIM
                    update_user_info(u["id"], edit_nim, edit_nama)

                    # Jika ada foto baru, hitung embedding dan simpan
                    if ss.edit_new_photos:
                        pipe = get_pipeline()
                        new_vecs, notes_e = [], []
                        with st.spinner("Menghitung embedding foto baru..."):
                            for i, b in enumerate(ss.edit_new_photos, 1):
                                v, msg = pipe.embedding_for_registration(decode(b))
                                if v is None:
                                    notes_e.append(f"Foto {i}: {msg}")
                                else:
                                    new_vecs.append(v)
                        if notes_e:
                            st.warning("Beberapa foto baru dilewati: " + "; ".join(notes_e))
                        if new_vecs:
                            add_user_embeddings(u["id"], new_vecs)

                    ss.reg_saved_msg = f"✓ Data **{edit_nama} ({edit_nim})** berhasil diperbarui."
                    ss.edit_new_photos = []
                    ss.edit_user_id = None
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

    # ─────────────────────────────────────────────────────────────────────────
    #  MODE B: PENDAFTARAN BARU (3 LANGKAH)
    # ─────────────────────────────────────────────────────────────────────────
    else:
        _STEPS = ["Data Diri", "Ambil Foto", "Simpan"]
        render_stepper(_STEPS, ss.reg_step - 1)

        # ── Langkah 1: Data Diri ─────────────────────────────────────────────
        if ss.reg_step == 1:
            st.subheader("Langkah 1 — Data Diri")
            nim_val = st.text_input("NIM *", value=ss.reg_nim, placeholder="Contoh: 412023001")
            nama_val = st.text_input("Nama lengkap *", value=ss.reg_nama, placeholder="Contoh: Budi Santoso")

            if st.button(":material/arrow_forward: Lanjut", type="primary", width="stretch"):
                if not nim_val.strip() or not nama_val.strip():
                    st.error("NIM dan nama wajib diisi.")
                else:
                    ss.reg_nim = nim_val.strip()
                    ss.reg_nama = nama_val.strip()
                    ss.reg_step = 2
                    st.rerun()

        # ── Langkah 2: Ambil Foto ────────────────────────────────────────────
        elif ss.reg_step == 2:
            st.subheader("Langkah 2 — Ambil Foto")
            st.info(f"Mendaftarkan: **{ss.reg_nama}** ({ss.reg_nim})")

            TARGET = 8
            n_foto = len(ss.reg_photos)
            st.progress(
                min(n_foto / TARGET, 1.0),
                text=f"{n_foto} foto terkumpul (disarankan {TARGET}, minimal 3)",
            )

            tab_cam, tab_up = st.tabs([":material/camera_alt: Kamera", ":material/upload: Unggah"])
            with tab_cam:
                shot = st.camera_input("Ambil foto wajah", key=f"cam_{ss.cam_counter}")
                if shot is not None:
                    ss.reg_photos.append(shot.getvalue())
                    ss.cam_counter += 1
                    st.rerun()
            with tab_up:
                files = st.file_uploader(
                    "Pilih beberapa foto",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key="upload_reg",
                )
                if files and st.button(":material/add_photo_alternate: Tambahkan foto", width="stretch"):
                    ss.reg_photos.extend(f.getvalue() for f in files)
                    st.rerun()

            if ss.reg_photos:
                st.write(f"**Foto terbaru ({min(n_foto, 8)} ditampilkan):**")
                show = ss.reg_photos[-8:]
                rows_thumb = [show[i:i+4] for i in range(0, len(show), 4)]
                for row in rows_thumb:
                    cols_th = st.columns(len(row))
                    for col_th, b in zip(cols_th, row):
                        img = decode(b)
                        col_th.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

            col_a, col_b, col_c = st.columns([1, 1, 2])
            if col_a.button(":material/arrow_back: Kembali", width="stretch"):
                ss.reg_step = 1
                st.rerun()
            if col_b.button(":material/delete_sweep: Kosongkan", width="stretch"):
                ss.reg_photos = []
                st.rerun()
            can_proceed = n_foto >= 3
            if col_c.button(
                ":material/arrow_forward: Lanjut ke Simpan",
                type="primary",
                width="stretch",
                disabled=not can_proceed,
            ):
                ss.reg_step = 3
                st.rerun()
            if not can_proceed:
                st.caption(f"Minimal 3 foto diperlukan (saat ini {n_foto}).")

        # ── Langkah 3: Konfirmasi & Simpan ──────────────────────────────────
        elif ss.reg_step == 3:
            st.subheader("Langkah 3 — Konfirmasi & Simpan")
            st.info(
                f"Siap mendaftar **{ss.reg_nama}** ({ss.reg_nim}) "
                f"dengan **{len(ss.reg_photos)}** foto."
            )

            if ss.reg_photos:
                show3 = ss.reg_photos[:6]
                cols3 = st.columns(len(show3))
                for c3, b in zip(cols3, show3):
                    img3 = decode(b)
                    c3.image(cv2.cvtColor(img3, cv2.COLOR_BGR2RGB), use_container_width=True)

            col_back, col_save = st.columns([1, 2])
            if col_back.button(":material/arrow_back: Ubah Foto", width="stretch"):
                ss.reg_step = 2
                st.rerun()

            if col_save.button(
                ":material/save: Konfirmasi & Simpan",
                type="primary",
                width="stretch",
            ):
                pipe = get_pipeline()
                vecs: list = []
                notes: list[str] = []
                with st.spinner("Menghitung embedding wajah..."):
                    for i, b in enumerate(ss.reg_photos, 1):
                        v, msg = pipe.embedding_for_registration(decode(b))
                        if v is None:
                            notes.append(f"Foto {i}: {msg}")
                        else:
                            vecs.append(v)

                if notes:
                    st.warning("Foto dilewati: " + "; ".join(notes))

                if len(vecs) < 3:
                    st.error(
                        f"Hanya {len(vecs)} foto wajah valid terdeteksi (butuh >= 3). "
                        "Kembali ke langkah sebelumnya untuk tambah foto."
                    )
                else:
                    try:
                        sims = [
                            float(vecs[i] @ vecs[j])
                            for i in range(len(vecs))
                            for j in range(i + 1, len(vecs))
                        ]
                        _nama, _nim = ss.reg_nama, ss.reg_nim
                        db.add_user(ss.reg_nim, ss.reg_nama, vecs)

                        ss.reg_saved_msg = (
                            f"✓ **{_nama} ({_nim})** terdaftar dengan {len(vecs)} embedding. "
                            f"Kemiripan antar foto: min {min(sims):.2f}, "
                            f"rata-rata {np.mean(sims):.2f} "
                            f"(ambang identitas {config.IDENTITY_THRESHOLD:.2f})"
                        )
                        ss.reg_step = 1
                        ss.reg_nim = ""
                        ss.reg_nama = ""
                        ss.reg_photos = []
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))

# ════════════════════════════════════════════════════════════════════════════════
#  Kolom kanan: daftar mahasiswa terdaftar
# ════════════════════════════════════════════════════════════════════════════════
with col_users:
    st.subheader(":material/group: Mahasiswa Terdaftar")
    users = db.list_users()
    if not users:
        st.info("Belum ada mahasiswa terdaftar.")
    else:
        for u in users:
            is_active_edit = ss.get("edit_user_id") == u["id"]
            with st.container(border=True):
                col_info, col_act = st.columns([4, 2])
                col_info.markdown(
                    f"**{u['nama']}**  \n"
                    f"{u['nim']} · {u['n_embeddings']} embedding"
                )
                c_edit, c_del = col_act.columns(2)
                if c_edit.button(
                    ":material/edit:",
                    key=f"edit_btn_{u['id']}",
                    type="primary" if is_active_edit else "secondary",
                    help=f"Edit {u['nama']}",
                ):
                    ss.edit_user_id = u["id"]
                    ss.edit_new_photos = []
                    st.rerun()

                if c_del.button(
                    ":material/delete:",
                    key=f"del_{u['id']}",
                    help=f"Hapus {u['nama']}",
                ):
                    _hapus_dialog(u)
