"""Keputusan absensi dari hasil pipeline: konfirmasi beberapa frame, jeda, dan pencatatan ke database.

Dipisah dari halaman Streamlit supaya bisa dites tanpa kamera dan model.
"""
from __future__ import annotations

import time

from . import db


def _fmt(v, d=2):
    return "-" if v is None else f"{v:.{d}f}"


class AttendanceDecider:
    def __init__(self, mode: str, confirm_n: int, cooldown_s: float, gallery_info: dict, clock=time.time):
        self.mode = mode
        self.confirm_n = int(confirm_n)
        self.cooldown_s = float(cooldown_s)
        self.info = gallery_info
        self.clock = clock
        self.streak_uid = None
        self.streak_n = 0
        self.cooldown: dict[int, float] = {}
        self._last_event = None

    def _reset(self):
        self.streak_uid, self.streak_n = None, 0

    def handle(self, res: dict) -> dict:
        """Return {"log": str atau None, "banner": (kind, text) atau None, "event": str}.

        log None = tidak perlu ditulis ke log (mis. "tidak ada wajah" yang berulang).
        """
        out = self._handle(res)
        if out["event"] == "no_face" and self._last_event == "no_face":
            out["log"] = None
        self._last_event = out["event"]
        return out

    def _handle(self, res: dict) -> dict:
        st = res["status"]
        lv = res.get("liveness") or {}
        lat = res.get("t_total_ms")
        common = dict(liveness_score=lv.get("s_final"), s_mfn=lv.get("s_mfn"), s_cdcn=lv.get("s_cdcn"),
                      latency_ms=lat, mode=self.mode)

        if st == "error":
            return {"event": "error", "log": f"[ERROR] {res.get('error')}",
                    "banner": ("warn", "Terjadi error saat memproses frame (lihat log).")}
        if st == "no_face":
            self._reset()
            return {"event": "no_face", "log": f"tidak ada wajah | {_fmt(lat, 0)} ms",
                    "banner": ("info", "Arahkan wajah ke kamera.")}
        if st == "spoof":
            self._reset()
            db.record_attempt("spoof", **common)
            return {"event": "spoof",
                    "log": f"[SPOOF] skor={_fmt(lv.get('s_final'))} (ambang {_fmt(lv.get('threshold'))}) | {_fmt(lat, 0)} ms",
                    "banner": ("bad", "Terdeteksi spoof (bukan wajah asli). Absensi ditolak.")}
        if st == "live_unknown":
            self._reset()
            db.record_attempt("tidak_dikenal", identity_score=res.get("identity_score"), **common)
            return {"event": "unknown",
                    "log": f"live (skor={_fmt(lv.get('s_final'))}) | wajah tidak dikenal (sim={_fmt(res.get('identity_score'))}) | {_fmt(lat, 0)} ms",
                    "banner": ("warn", "Wajah asli, tetapi belum terdaftar / tidak dikenali.")}

        # live_known
        uid = res["user_id"]
        who = self.info.get(uid, {"nim": "?", "nama": "?"})
        now = self.clock()
        if self.cooldown.get(uid, 0) > now:
            return {"event": "cooldown", "log": f"{who['nama']}: dalam jeda ({self.cooldown[uid] - now:.0f} dtk)", "banner": None}
        self.streak_n = self.streak_n + 1 if self.streak_uid == uid else 1
        self.streak_uid = uid
        log = (f"live (skor={_fmt(lv.get('s_final'))}) | {who['nama']} sim={_fmt(res.get('identity_score'))} "
               f"| konfirmasi {self.streak_n}/{self.confirm_n} | {_fmt(lat, 0)} ms")
        if self.streak_n < self.confirm_n:
            return {"event": "pending", "log": log, "banner": None}

        created, tgl = db.record_attendance(uid, res.get("identity_score"), lv.get("s_final"), self.mode)
        db.record_attempt("hadir" if created else "sudah_absen", user_id=uid,
                          identity_score=res.get("identity_score"), **common)
        self._reset()
        self.cooldown[uid] = now + self.cooldown_s
        if created:
            return {"event": "hadir", "log": f"[HADIR] {who['nama']} ({who['nim']}) tercatat {tgl}",
                    "banner": ("ok", f"✅ {who['nama']} ({who['nim']}) berhasil absen.")}
        return {"event": "sudah_absen", "log": f"[INFO] {who['nama']} sudah absen hari ini",
                "banner": ("info", f"{who['nama']} sudah absen hari ini.")}
