"""
Komponen UI reusable untuk aplikasi absensi wajah.

Konvensi:
  • Fungsi yang mengembalikan string HTML  → nama *_html()
  • Fungsi yang langsung memanggil st.*   → nama render_*() / inject_*()
Semua teks dinamis di-escape dengan html.escape() sebelum masuk HTML.
"""
from __future__ import annotations

import html as _html
from pathlib import Path

import streamlit as st

_CSS_PATH = Path(__file__).parent / "style.css"

# ─── Peta chip status ────────────────────────────────────────────────────────
# key  = event dari AttendanceDecider.handle()["event"]
# val  = (label_tampil, kelas_CSS)
_CHIP_MAP: dict[str, tuple[str, str]] = {
    "hadir":       ("Terverifikasi",    "chip-ok"),
    "sudah_absen": ("Sudah Absen",      "chip-info"),
    "spoof":       ("Ditolak: Spoof",   "chip-spoof"),
    "error":       ("Error",            "chip-error"),
    "unknown":     ("Tidak Dikenal",    "chip-warn"),
    "cooldown":    ("Jeda",             "chip-neutral"),
    "pending":     ("Memindai\u2026",   "chip-info"),
    "no_face":     ("Tidak Ada Wajah",  "chip-neutral"),
}

# ─── Level log per event ──────────────────────────────────────────────────────
# Dipakai di absensi.py: level diambil dari event, bukan dari parsing teks.
EVENT_LEVEL: dict[str, str] = {
    "hadir":       "ok",
    "sudah_absen": "info",
    "spoof":       "spoof",
    "error":       "error",
    "unknown":     "warn",
    "cooldown":    "info",
    "pending":     "info",
    "no_face":     "info",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  CSS
# ═══════════════════════════════════════════════════════════════════════════════

def inject_css() -> None:
    """Inject CSS global dari style.css ke halaman (satu kali per render)."""
    if not _CSS_PATH.exists():
        return
    css = _CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  HTML helpers (kembalikan string, bukan langsung render)
# ═══════════════════════════════════════════════════════════════════════════════

def chip_html(event: str) -> str:
    """HTML chip status berwarna berdasarkan event dari AttendanceDecider."""
    label, css_cls = _CHIP_MAP.get(event, ("Memindai\u2026", "chip-info"))
    safe = _html.escape(label)
    return (
        f'<div style="margin:4px 0">'
        f'<span class="status-chip {css_cls}">{safe}</span>'
        f'</div>'
    )


def result_card_html(r: dict) -> str:
    """HTML kartu hasil terakhir: nama, NIM, skor liveness, kemiripan, latensi."""
    if not r:
        return ""
    nama = _html.escape(r.get("nama") or "\u2014")
    nim  = _html.escape(r.get("nim")  or "\u2014")
    lv   = (f"{r['liveness_score']:.2f}"  if r.get("liveness_score")  is not None else "\u2014")
    ids  = (f"{r['identity_score']:.2f}"  if r.get("identity_score")   is not None else "\u2014")
    lat  = (f"{r['latency_ms']:.0f}\u202fms" if r.get("latency_ms")   is not None else "\u2014")
    return (
        '<div class="result-card">'
        f'  <strong>{nama}</strong>'
        f'  <span style="opacity:.7"> \u00b7 {nim}</span>'
        '  <div class="result-score-row">'
        f'    <span>Liveness: <strong>{lv}</strong></span>'
        f'    <span>Kemiripan: <strong>{ids}</strong></span>'
        f'    <span>Latensi: <strong>{lat}</strong></span>'
        '  </div>'
        '</div>'
    )


def log_panel_html(entries: list[dict]) -> str:
    """
    HTML log panel dengan auto-scroll via CSS flex column-reverse.

    entries: list[dict] dengan kunci "level", "time", "msg" (msg sudah di-escape).
    Item di-render dari terbaru ke terlama (terbaru = anak pertama DOM).
    CSS column-reverse membalik tampilan sehingga terbaru ada di bawah,
    dan overflow-anchor berada di bawah → scroll otomatis ke entri terbaru.
    """
    _LEVEL_CLS = {
        "ok":    "log-ok",
        "info":  "log-info",
        "warn":  "log-warn",
        "error": "log-error",
        "spoof": "log-spoof",
    }
    if not entries:
        return (
            '<div class="log-panel"><div class="log-inner">'
            '<div class="log-entry log-info">(belum ada aktivitas)</div>'
            '</div></div>'
        )
    rows = ""
    for e in reversed(entries):               # terbaru pertama → tampil di bawah
        cls  = _LEVEL_CLS.get(e.get("level", "info"), "log-info")
        t    = _html.escape(e.get("time", ""))
        msg  = e.get("msg", "")               # sudah di-escape saat add_log
        rows += f'<div class="log-entry {cls}">[{t}] {msg}</div>\n'
    return (
        f'<div class="log-panel"><div class="log-inner">{rows}</div></div>'
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Komponen langsung (memanggil st.*)
# ═══════════════════════════════════════════════════════════════════════════════

def render_ready_card() -> None:
    """Kartu 'Siap Memindai' di halaman Absensi (state idle)."""
    st.markdown(
        '<div class="ready-card">'
        '  <div class="ready-title">\U0001f4f8\u00a0 Siap Memindai</div>'
        '  <div class="ready-hint">'
        '    Tekan <strong>Mulai Absensi</strong> untuk menyalakan kamera.<br>'
        '    Pastikan wajah menghadap langsung ke kamera dalam pencahayaan yang cukup.'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_stepper(steps: list[str], current: int) -> None:
    """
    Stepper horizontal untuk alur multi-langkah (mis. Register).

    steps  : daftar label langkah.
    current: indeks langkah aktif (0-based).
    Langkah sebelumnya ditandai ✓ (done), langkah aktif diberi latar biru.
    """
    items = ""
    for i, label in enumerate(steps):
        if i > 0:
            line_cls = "step-line done" if i <= current else "step-line"
            items += f'<div class="{line_cls}"></div>'
        if i < current:
            circle_cls, circle_lbl = "step-circle done", "\u2713"
        elif i == current:
            circle_cls, circle_lbl = "step-circle active", str(i + 1)
        else:
            circle_cls, circle_lbl = "step-circle", str(i + 1)
        safe_lbl = _html.escape(label)
        items += (
            f'<div class="step-item">'
            f'  <div class="{circle_cls}">{circle_lbl}</div>'
            f'  <div class="step-label">{safe_lbl}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="stepper">{items}</div>', unsafe_allow_html=True)


def render_system_stepper(steps: list[str]) -> None:
    """
    Stepper alur sistem (halaman About): semua langkah ditandai selesai (done).
    """
    items = ""
    for i, label in enumerate(steps):
        if i > 0:
            items += '<div class="step-line done"></div>'
        safe_lbl = _html.escape(label)
        items += (
            f'<div class="step-item">'
            f'  <div class="step-circle done">{i + 1}</div>'
            f'  <div class="step-label">{safe_lbl}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="stepper">{items}</div>', unsafe_allow_html=True)
