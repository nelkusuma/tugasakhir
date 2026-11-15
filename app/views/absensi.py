"""Halaman utama: kamera, tombol Mulai absensi, dan log seperti terminal."""
import os
import sys
import time
from datetime import datetime

import cv2
import streamlit as st

from app.shared import get_pipeline
from core import config, db
from core.decider import AttendanceDecider
from core.worker import ProcessingWorker

st.title("📷 Absensi")

missing = config.missing_model_files()
if missing:
    st.error("File model belum lengkap di folder `models/`: " + ", ".join(missing) +
             ". Lihat `models/README.md` untuk cara mengunduhnya.")
    st.stop()

ss = st.session_state
ss.setdefault("running", False)
ss.setdefault("log_lines", [])

with st.expander("Pengaturan", expanded=False):
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Mode liveness", config.MODES, index=0,
                        help="fusi = MiniFASNet + CDCN (arsitektur final). Mode lain untuk pembanding.")
    interval = c2.number_input("Jeda antar analisis (detik)", 0.5, 10.0, config.PROCESS_INTERVAL_S, 0.5)
    cam_index = c3.number_input("Indeks kamera", 0, 5, config.CAMERA_INDEX, 1)
    c4, c5, c6 = st.columns(3)
    id_thr = c4.number_input("Ambang kemiripan wajah", 0.0, 1.0, config.IDENTITY_THRESHOLD, 0.01,
                             help="Cosine similarity FaceNet. Perlu dikalibrasi dengan data sendiri.")
    confirm_n = c5.number_input("Konfirmasi (frame berturut-turut)", 1, 5, config.CONFIRM_FRAMES, 1)
    cooldown = c6.number_input("Jeda orang yang sama (detik)", 0.0, 60.0, config.COOLDOWN_S, 1.0)

col_video, col_log = st.columns([3, 2])
with col_video:
    frame_slot = st.empty()
    status_slot = st.empty()
with col_log:
    st.caption("Log")
    log_slot = st.empty()

b1, b2, _ = st.columns([1, 1, 4])
start = b1.button("▶ Mulai absensi", type="primary", width="stretch")
stop = b2.button("■ Stop", width="stretch")
if start:
    ss.running = True
if stop:
    ss.running = False


def log(msg: str):
    ss.log_lines.append(f"[{datetime.now():%H:%M:%S}] {msg}")
    ss.log_lines = ss.log_lines[-300:]
    log_slot.code("\n".join(ss.log_lines[-18:]) or "(belum ada aktivitas)", language="text")


def banner(kind: str, text: str):
    {"ok": status_slot.success, "bad": status_slot.error, "info": status_slot.info,
     "warn": status_slot.warning}[kind](text)


log_slot.code("\n".join(ss.log_lines[-18:]) or "(belum ada aktivitas)", language="text")


def run_loop():
    pipeline = get_pipeline()
    gallery = db.load_gallery()
    if len(gallery[1]) == 0:
        log("peringatan: belum ada wajah terdaftar (menu Register Wajah)")
    worker = ProcessingWorker(pipeline, mode, gallery, id_thr)
    worker.start()

    cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        log("kamera tidak bisa dibuka")
        banner("bad", "Kamera tidak bisa dibuka. Cek indeks kamera di Pengaturan.")
        ss.running = False
        worker.stop()
        return
    log(f"mulai | mode={mode} | jeda={interval:.1f}s | galeri={len(set(gallery[1]))} orang")
    decider = AttendanceDecider(mode, confirm_n, cooldown, gallery[2])
    last_submit, last_bbox, last_label = 0.0, None, ""
    try:
        while ss.running:
            ok, frame = cap.read()
            if not ok:
                log("gagal membaca kamera")
                break
            now = time.time()
            if now - last_submit >= interval and worker.submit(frame):
                last_submit = now
            for res in worker.poll():
                out = decider.handle(res)
                if out["log"]:
                    log(out["log"])
                if out["banner"]:
                    banner(*out["banner"])
                last_bbox = res.get("bbox")
                lv = res.get("liveness") or {}
                last_label = {"spoof": "SPOOF", "live_unknown": "LIVE ?", "live_known": "LIVE",
                              "no_face": "", "error": "ERR"}.get(res["status"], "")
                if lv.get("s_final") is not None and last_label:
                    last_label += f" {lv['s_final']:.2f}"
            disp = frame
            if last_bbox:
                x1, y1, x2, y2 = last_bbox
                color = (0, 0, 255) if last_label.startswith("SPOOF") else (0, 200, 0)
                cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                cv2.putText(disp, last_label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            frame_slot.image(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
            time.sleep(0.03)
    finally:
        worker.stop()
        cap.release()
        log("berhenti")


if ss.running:
    run_loop()
else:
    frame_slot.info("Tekan **Mulai absensi** untuk menyalakan kamera. Model dimuat saat pertama kali dijalankan.")
