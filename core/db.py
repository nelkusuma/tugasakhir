"""Penyimpanan SQLite: pengguna, embedding wajah, absensi, dan riwayat percobaan.

Yang disimpan hanya embedding (bukan foto). File database ada di data/absensi.db
dan TIDAK boleh di-commit ke GitHub (sudah diabaikan di .gitignore).
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nim TEXT UNIQUE NOT NULL,
    nama TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    vec BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    tanggal TEXT NOT NULL,
    waktu TEXT NOT NULL,
    identity_score REAL,
    liveness_score REAL,
    mode TEXT,
    UNIQUE(user_id, tanggal)
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    waktu TEXT NOT NULL,
    status TEXT NOT NULL,
    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    identity_score REAL,
    liveness_score REAL,
    s_mfn REAL,
    s_cdcn REAL,
    latency_ms REAL,
    mode TEXT
);
"""

STATUS_LABELS = {
    "hadir": "Hadir (tercatat)",
    "sudah_absen": "Sudah absen hari ini",
    "spoof": "Ditolak: spoof",
    "tidak_dikenal": "Live, identitas tidak dikenal",
}


def now_str(dt: datetime | None = None) -> str:
    return (dt or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def _conn():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with _conn() as con:
        con.executescript(SCHEMA)


# ------------------------------------------------------------------ pengguna
def add_user(nim: str, nama: str, vectors) -> int:
    nim, nama = nim.strip(), nama.strip()
    if not nim or not nama:
        raise ValueError("NIM dan nama wajib diisi.")
    if len(vectors) == 0:
        raise ValueError("Minimal satu embedding wajah diperlukan.")
    init_db()
    with _conn() as con:
        try:
            cur = con.execute("INSERT INTO users (nim, nama, created_at) VALUES (?, ?, ?)", (nim, nama, now_str()))
        except sqlite3.IntegrityError as e:
            raise ValueError(f"NIM {nim} sudah terdaftar.") from e
        uid = cur.lastrowid
        for v in vectors:
            con.execute("INSERT INTO embeddings (user_id, vec, created_at) VALUES (?, ?, ?)",
                        (uid, np.asarray(v, dtype=np.float32).tobytes(), now_str()))
    return uid


def list_users() -> list[dict]:
    init_db()
    with _conn() as con:
        rows = con.execute(
            """SELECT u.id, u.nim, u.nama, u.created_at, COUNT(e.id) AS n_embeddings
               FROM users u LEFT JOIN embeddings e ON e.user_id = u.id
               GROUP BY u.id ORDER BY u.nama"""
        ).fetchall()
    return [dict(r) for r in rows]


def delete_user(user_id: int):
    with _conn() as con:
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))


def load_gallery():
    """Return (matrix (N, D) float32, user_ids list[int], info dict[id -> {nim, nama}])."""
    init_db()
    with _conn() as con:
        emb = con.execute("SELECT user_id, vec FROM embeddings").fetchall()
        users = con.execute("SELECT id, nim, nama FROM users").fetchall()
    info = {r["id"]: {"nim": r["nim"], "nama": r["nama"]} for r in users}
    if not emb:
        return np.zeros((0, 512), dtype=np.float32), [], info
    mat = np.stack([np.frombuffer(r["vec"], dtype=np.float32) for r in emb])
    return mat, [r["user_id"] for r in emb], info


# ------------------------------------------------------------------ absensi
def record_attendance(user_id: int, identity_score=None, liveness_score=None, mode=None, when: datetime | None = None):
    """Catat absensi (satu per pengguna per hari). Return (dibuat: bool, tanggal)."""
    init_db()
    when = when or datetime.now()
    tanggal = when.strftime("%Y-%m-%d")
    with _conn() as con:
        try:
            con.execute(
                "INSERT INTO attendance (user_id, tanggal, waktu, identity_score, liveness_score, mode) VALUES (?,?,?,?,?,?)",
                (user_id, tanggal, now_str(when), identity_score, liveness_score, mode),
            )
            return True, tanggal
        except sqlite3.IntegrityError:
            return False, tanggal


def attendance_counts_in_month(year: int, month: int, user_id: int | None = None) -> dict[str, int]:
    init_db()
    prefix = f"{year:04d}-{month:02d}-"
    q = "SELECT tanggal, COUNT(*) AS n FROM attendance WHERE tanggal LIKE ?"
    args: list = [prefix + "%"]
    if user_id:
        q += " AND user_id = ?"
        args.append(user_id)
    q += " GROUP BY tanggal"
    with _conn() as con:
        rows = con.execute(q, args).fetchall()
    return {r["tanggal"]: r["n"] for r in rows}


def attendance_on_date(tanggal: str, user_id: int | None = None) -> list[dict]:
    init_db()
    q = """SELECT a.id, a.tanggal, a.waktu, a.identity_score, a.liveness_score, a.mode, u.nim, u.nama
           FROM attendance a JOIN users u ON u.id = a.user_id WHERE a.tanggal = ?"""
    args: list = [tanggal]
    if user_id:
        q += " AND a.user_id = ?"
        args.append(user_id)
    q += " ORDER BY a.waktu"
    with _conn() as con:
        return [dict(r) for r in con.execute(q, args).fetchall()]


def delete_attendance(att_id: int):
    with _conn() as con:
        con.execute("DELETE FROM attendance WHERE id = ?", (att_id,))


# ------------------------------------------------------------------ riwayat percobaan
def record_attempt(status: str, user_id=None, identity_score=None, liveness_score=None,
                   s_mfn=None, s_cdcn=None, latency_ms=None, mode=None, when: datetime | None = None) -> int:
    init_db()
    with _conn() as con:
        cur = con.execute(
            """INSERT INTO attempts (waktu, status, user_id, identity_score, liveness_score, s_mfn, s_cdcn, latency_ms, mode)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (now_str(when), status, user_id, identity_score, liveness_score, s_mfn, s_cdcn, latency_ms, mode),
        )
        return cur.lastrowid


def list_attempts(statuses: list[str] | None = None, date_from: str | None = None,
                  date_to: str | None = None, limit: int = 2000) -> list[dict]:
    init_db()
    q = """SELECT t.id, t.waktu, t.status, u.nim, u.nama, t.identity_score, t.liveness_score,
                  t.s_mfn, t.s_cdcn, t.latency_ms, t.mode
           FROM attempts t LEFT JOIN users u ON u.id = t.user_id WHERE 1=1"""
    args: list = []
    if statuses:
        q += f" AND t.status IN ({','.join('?' * len(statuses))})"
        args += statuses
    if date_from:
        q += " AND t.waktu >= ?"
        args.append(date_from + " 00:00:00")
    if date_to:
        q += " AND t.waktu <= ?"
        args.append(date_to + " 23:59:59")
    q += " ORDER BY t.waktu DESC LIMIT ?"
    args.append(limit)
    with _conn() as con:
        return [dict(r) for r in con.execute(q, args).fetchall()]


def clear_attempts():
    with _conn() as con:
        con.execute("DELETE FROM attempts")
