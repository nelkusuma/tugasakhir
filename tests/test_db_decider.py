from datetime import datetime

import numpy as np
import pytest

from core import config, db
from core.decider import AttendanceDecider


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()


def vec(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def test_user_dan_galeri():
    uid = db.add_user("412023001", "Budi", [vec(1), vec(2)])
    with pytest.raises(ValueError):
        db.add_user("412023001", "Lain", [vec(3)])
    mat, ids, info = db.load_gallery()
    assert mat.shape == (2, 512) and ids == [uid, uid] and info[uid]["nama"] == "Budi"
    assert np.allclose(mat[0], vec(1))
    assert db.list_users()[0]["n_embeddings"] == 2


def test_absensi_satu_per_hari_dan_kalender():
    uid = db.add_user("1", "Budi", [vec(1)])
    created, tgl = db.record_attendance(uid, 0.8, 0.9, "fusi", when=datetime(2026, 11, 3, 8, 0, 0))
    again, _ = db.record_attendance(uid, 0.8, 0.9, "fusi", when=datetime(2026, 11, 3, 9, 0, 0))
    db.record_attendance(uid, 0.8, 0.9, "fusi", when=datetime(2026, 11, 5, 8, 0, 0))
    assert created and not again
    assert db.attendance_counts_in_month(2026, 11) == {"2026-11-03": 1, "2026-11-05": 1}
    rows = db.attendance_on_date("2026-11-03")
    assert len(rows) == 1 and rows[0]["nama"] == "Budi"
    db.delete_attendance(rows[0]["id"])
    assert db.attendance_on_date("2026-11-03") == []


def test_hapus_user_menghapus_absensi_tapi_history_tetap():
    uid = db.add_user("1", "Budi", [vec(1)])
    db.record_attendance(uid, when=datetime(2026, 11, 3))
    db.record_attempt("hadir", user_id=uid)
    db.delete_user(uid)
    assert db.attendance_counts_in_month(2026, 11) == {}
    rows = db.list_attempts()
    assert len(rows) == 1 and rows[0]["nama"] is None      # user_id jadi NULL, riwayat tetap


def test_filter_history():
    db.record_attempt("spoof")
    db.record_attempt("tidak_dikenal")
    assert len(db.list_attempts(statuses=["spoof"])) == 1
    db.clear_attempts()
    assert db.list_attempts() == []


def make_known(uid, sim=0.8):
    return {"status": "live_known", "user_id": uid, "identity_score": sim, "t_total_ms": 900.0,
            "liveness": {"s_final": 0.7, "threshold": 0.46, "s_mfn": 0.9, "s_cdcn": 0.1}}


def test_decider_konfirmasi_dan_cooldown():
    uid = db.add_user("1", "Budi", [vec(1)])
    t = {"now": 1000.0}
    d = AttendanceDecider("fusi", 2, 10.0, {uid: {"nim": "1", "nama": "Budi"}}, clock=lambda: t["now"])
    assert d.handle(make_known(uid))["event"] == "pending"
    out = d.handle(make_known(uid))
    assert out["event"] == "hadir" and out["banner"][0] == "ok"
    t["now"] += 3
    assert d.handle(make_known(uid))["event"] == "cooldown"
    t["now"] += 20
    d.handle(make_known(uid))
    assert d.handle(make_known(uid))["event"] == "sudah_absen"       # hari yang sama
    statuses = [r["status"] for r in db.list_attempts()]
    assert statuses.count("hadir") == 1 and statuses.count("sudah_absen") == 1


def test_decider_spoof_dan_reset_streak():
    uid = db.add_user("1", "Budi", [vec(1)])
    d = AttendanceDecider("fusi", 2, 10.0, {uid: {"nim": "1", "nama": "Budi"}}, clock=lambda: 1.0)
    d.handle(make_known(uid))
    spoof = d.handle({"status": "spoof", "t_total_ms": 800, "liveness": {"s_final": 0.1, "threshold": 0.46}})
    assert spoof["event"] == "spoof" and spoof["banner"][0] == "bad"
    assert d.handle(make_known(uid))["event"] == "pending"            # streak mulai dari 1 lagi
    assert db.attendance_on_date(datetime.now().strftime("%Y-%m-%d")) == []
    assert d.handle({"status": "no_face", "t_total_ms": 50})["event"] == "no_face"
    unk = d.handle({"status": "live_unknown", "identity_score": 0.3, "t_total_ms": 700,
                    "liveness": {"s_final": 0.7, "threshold": 0.46}})
    assert unk["event"] == "unknown"
    assert d.handle({"status": "error", "error": "x"})["event"] == "error"


def test_log_no_face_tidak_berulang():
    d = AttendanceDecider("fusi", 2, 10.0, {}, clock=lambda: 1.0)
    first = d.handle({"status": "no_face", "t_total_ms": 30})
    second = d.handle({"status": "no_face", "t_total_ms": 30})
    assert first["log"] and second["log"] is None and second["banner"] is not None
