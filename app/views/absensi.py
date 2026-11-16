"""
Halaman Absensi: kamera, pemindaian wajah real-time, dan log terminal.

Alur utama:
  Idle → tekan Mulai → st.status loading → loop kamera → tekan Berhenti → Idle

Pola inti TIDAK diubah:
  frame ASLI → worker.submit() → worker.poll() → decider.handle()
  Hanya salinan frame yang di-resize untuk pratinjau st.image.
"""
from __future__ import annotations

import html as _html
import os
import time
from datetime import datetime

import cv2
import streamlit as st

from app.shared import get_pipeline
from app.ui.components import (
    EVENT_LEVEL,
    chip_html,
    inject_css,
    log_panel_html,
    render_ready_card,
    result_card_html,
)
from core import config, db
from core.decider import AttendanceDecider
from core.worker import ProcessingWorker

# ─── Injeksi CSS & judul ────────────────────────────────────────────────────
inject_css()
st.title(":material/photo_camera: Absensi")

# ─── Cek kelengkapan model ──────────────────────────────────────────────────
missing = config.missing_model_files()
if missing:
    st.error(
        "File model belum lengkap di folder `models/`: "
        + ", ".join(missing)
        + ". Lihat `models/README.md` untuk cara mengunduhnya."
    )
    st.stop()

# ─── Session state ───────────────────────────────────────────────────────────
ss = st.session_state
ss.setdefault("running",     False)
ss.setdefault("log_lines",   [])     # list[dict]: {level, time, msg}
ss.setdefault("last_event",  "no_face")
ss.setdefault("last_result", None)

# Migrasi format log lama (list[str]) ke format baru (list[dict])
if ss.log_lines and isinstance(ss.log_lines[0], str):
    ss.log_lines = []

# ─── Pengaturan (popover kecil) ──────────────────────────────────────────────
with st.popover(":material/settings: Pengaturan"):
    c1, c2 = st.columns(2)
    mode = c1.selectbox(
        "Mode liveness", config.MODES, index=0,
        help="fusi = MiniFASNet + CDCN (arsitektur final). Mode lain untuk perbandingan.",
        key="set_mode",
    )
    quality = c2.selectbox(
        "Kualitas pratinjau",
        ["Hemat (320 px, 4 FPS)", "Seimbang (480 px, 5 FPS)", "Tajam (640 px, 10 FPS)"],
        index=1,
        help="Hemat mengurangi beban CPU; pratinjau tetap terpisah dari analisis.",
        key="set_quality",
    )
    c3, c4 = st.columns(2)
    interval = c3.number_input(
        "Jeda antar analisis (detik)", 0.5, 10.0, config.PROCESS_INTERVAL_S, 0.5,
        key="set_interval",
    )
    cam_index = c4.number_input(
        "Indeks kamera", 0, 5, config.CAMERA_INDEX, 1,
        key="set_cam_index",
    )
    c5, c6, c7 = st.columns(3)
    id_thr = c5.number_input(
        "Ambang kemiripan", 0.0, 1.0, config.IDENTITY_THRESHOLD, 0.01,
        help="Cosine similarity FaceNet. Perlu dikalibrasi dengan data sendiri.",
        key="set_id_thr",
    )
    confirm_n = c6.number_input(
        "Konfirmasi (frame)", 1, 5, config.CONFIRM_FRAMES, 1,
        key="set_confirm_n",
    )
    cooldown = c7.number_input(
        "Jeda orang sama (detik)", 0.0, 60.0, config.COOLDOWN_S, 1.0,
        key="set_cooldown",
    )

# ─── Peta preset kualitas pratinjau ─────────────────────────────────────────
_QUALITY_MAP: dict[str, tuple[int, float]] = {
    "Hemat (320 px, 4 FPS)":    (320, 1.0 / 4),
    "Seimbang (480 px, 5 FPS)": (480, 1.0 / 5),
    "Tajam (640 px, 10 FPS)":   (640, 1.0 / 10),
}


# ─── Fungsi tambah entri log ─────────────────────────────────────────────────
def add_log(msg: str, level: str = "info") -> None:
    """Tambah entri ke ss.log_lines. Teks di-escape HTML di sini."""
    ss.log_lines.append({
        "level": level,
        "time":  datetime.now().strftime("%H:%M:%S"),
        "msg":   _html.escape(msg),   # escape sekali di sini, bukan di render
    })
    ss.log_lines = ss.log_lines[-300:]


# ─── Loop kamera utama ──────────────────────────────────────────────────────
def run_loop() -> None:
    """
    Fase 1 (st.status): muat model → buka kamera → siap.
    Fase 2 (while): baca frame → submit ke worker → render pratinjau.

    PENTING:
      • Frame ASLI dikirim ke worker.submit() — tidak pernah yang sudah di-resize.
      • Hanya salinan display yang di-resize dan dikirim ke st.image.
      • Tidak ada st.rerun() di antara buka kamera dan mulai loop.
      • try/finally menjamin worker.stop() dan cap.release() selalu dipanggil.
    """
    # Baca pengaturan dari session state (tersimpan via key= di popover)
    _mode      = ss.get("set_mode",      config.MODES[0])
    _interval  = float(ss.get("set_interval",  config.PROCESS_INTERVAL_S))
    _cam_idx   = int(ss.get("set_cam_index",   config.CAMERA_INDEX))
    _id_thr    = float(ss.get("set_id_thr",    config.IDENTITY_THRESHOLD))
    _confirm_n = int(ss.get("set_confirm_n",   config.CONFIRM_FRAMES))
    _cooldown  = float(ss.get("set_cooldown",  config.COOLDOWN_S))
    _quality   = ss.get("set_quality", "Seimbang (480 px, 5 FPS)")
    preview_w, frame_interval = _QUALITY_MAP.get(_quality, (480, 0.20))

    # ── Fase 1: pemuatan bertahap via st.status ──────────────────────────────
    with st.status("Mempersiapkan absensi\u2026", expanded=True) as status_obj:
        status_obj.write(":material/model_training: Memuat model\u2026")
        pipeline = get_pipeline()

        status_obj.write(":material/videocam: Membuka kamera\u2026")
        cap = (
            cv2.VideoCapture(_cam_idx, cv2.CAP_DSHOW)
            if os.name == "nt"
            else cv2.VideoCapture(_cam_idx)
        )
        if not cap.isOpened():
            add_log("kamera tidak bisa dibuka", "error")
            status_obj.update(label="Gagal membuka kamera", state="error")
            ss.running = False
            return

        gallery = db.load_gallery()
        if not gallery[1]:
            add_log("peringatan: belum ada wajah terdaftar (menu Register Wajah)", "warn")

        worker  = ProcessingWorker(pipeline, _mode, gallery, _id_thr)
        worker.start()
        decider = AttendanceDecider(_mode, _confirm_n, _cooldown, gallery[2])
        add_log(
            f"mulai | mode={_mode} | jeda={_interval:.1f}s"
            f" | galeri={len(set(gallery[1]))} orang | {_quality}",
            "info",
        )
        status_obj.update(
            label=":material/check_circle: Kamera aktif, memindai\u2026",
            state="complete",
        )

    # ── Fase 2: layout kamera + log ──────────────────────────────────────────
    col_video, col_log = st.columns([3, 2])

    with col_video:
        # Container dengan CSS scan-pulse (.st-key-cam_live img)
        with st.container(key="cam_live"):
            frame_slot = st.empty()
        chip_slot   = st.empty()
        result_slot = st.empty()

    with col_log:
        st.caption(":material/terminal: Log")
        log_slot = st.empty()

    # Render log awal (dari sesi sebelumnya atau pesan pemuatan)
    log_slot.markdown(log_panel_html(ss.log_lines), unsafe_allow_html=True)

    last_submit = last_render = 0.0
    last_bbox   = None
    last_label  = ""

    try:
        while ss.running:
            ok, frame = cap.read()
            if not ok:
                add_log("gagal membaca kamera", "error")
                break

            now = time.time()

            # ── Kirim frame ASLI ke worker (bukan yang di-resize) ────────────
            if now - last_submit >= _interval and worker.submit(frame):
                last_submit = now

            # ── Proses hasil dari worker ──────────────────────────────────────
            for res in worker.poll():
                out   = decider.handle(res)
                level = EVENT_LEVEL.get(out["event"], "info")
                if out["log"]:
                    add_log(out["log"], level)

                ss.last_event = out["event"]

                # Simpan detail untuk result card
                uid = res.get("user_id")
                who = gallery[2].get(uid, {}) if uid else {}
                lv  = res.get("liveness") or {}
                ss.last_result = {
                    "event":          out["event"],
                    "nama":           who.get("nama"),
                    "nim":            who.get("nim"),
                    "liveness_score": lv.get("s_final"),
                    "identity_score": res.get("identity_score"),
                    "latency_ms":     res.get("t_total_ms"),
                }

                # Update label bbox
                last_bbox  = res.get("bbox")
                last_label = {
                    "spoof":        "SPOOF",
                    "live_unknown": "LIVE ?",
                    "live_known":   "LIVE",
                    "no_face":      "",
                    "error":        "ERR",
                }.get(res["status"], "")
                if lv.get("s_final") is not None and last_label:
                    last_label += f" {lv['s_final']:.2f}"

            # ── Render pratinjau (throttle ke FPS target) ─────────────────────
            if now - last_render >= frame_interval:
                # Buat salinan untuk tampilan; frame asli tidak diubah
                disp = frame.copy()
                if last_bbox:
                    x1, y1, x2, y2 = last_bbox
                    color = (0, 0, 200) if last_label.startswith("SPOOF") else (0, 180, 0)
                    cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        disp, last_label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                    )

                # Resize HANYA salinan display — bukan frame asli
                h, w = disp.shape[:2]
                if w > preview_w:
                    disp = cv2.resize(
                        disp, (preview_w, int(h * preview_w / w)),
                        interpolation=cv2.INTER_LINEAR,
                    )

                frame_slot.image(
                    cv2.cvtColor(disp, cv2.COLOR_BGR2RGB),
                    width=preview_w,
                    output_format="JPEG",
                )
                chip_slot.markdown(chip_html(ss.last_event), unsafe_allow_html=True)
                if ss.last_result:
                    result_slot.markdown(
                        result_card_html(ss.last_result), unsafe_allow_html=True
                    )
                log_slot.markdown(log_panel_html(ss.log_lines), unsafe_allow_html=True)
                last_render = now

            time.sleep(0.05)   # ~20 Hz loop max; render throttle ke FPS target

    finally:
        worker.stop()
        cap.release()
        add_log("berhenti", "info")


# ─── Render utama ────────────────────────────────────────────────────────────
if ss.running:
    # Tombol Berhenti (merah) — ditampilkan sebelum run_loop
    berhenti = st.button(
        ":material/stop_circle: Berhenti",
        width="stretch",
    )
    if berhenti:
        ss.running = False

    # Jalankan loop hanya jika masih running (tombol belum ditekan di run ini)
    if ss.running:
        run_loop()

else:
    # State idle: kartu "Siap Memindai"
    render_ready_card()

    # Log sesi sebelumnya (jika ada)
    if ss.log_lines:
        with st.expander(":material/history: Log sesi sebelumnya"):
            st.markdown(log_panel_html(ss.log_lines), unsafe_allow_html=True)

    # Tombol Mulai (biru, lebar penuh)
    if st.button(
        ":material/play_circle: Mulai Absensi",
        type="primary",
        width="stretch",
    ):
        ss.running = True
        st.rerun()
