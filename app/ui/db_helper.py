"""
Helper database untuk operasi manajemen pengguna di UI (Edit User & Embedding).
Memanfaatkan connection manager resmi dari core.db tanpa mengubah core.
"""
from __future__ import annotations

import sqlite3
import numpy as np

from core import db


def get_user_by_id(user_id: int) -> dict | None:
    """Ambil data satu pengguna berdasarkan ID."""
    db.init_db()
    with db._conn() as con:
        row = con.execute(
            "SELECT id, nim, nama, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None


def get_user_embeddings_meta(user_id: int) -> list[dict]:
    """Ambil daftar ID dan waktu pembuatan embedding pengguna."""
    db.init_db()
    with db._conn() as con:
        rows = con.execute(
            "SELECT id, created_at FROM embeddings WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def update_user_info(user_id: int, nim: str, nama: str) -> None:
    """Perbarui NIM dan Nama mahasiswa."""
    nim, nama = nim.strip(), nama.strip()
    if not nim or not nama:
        raise ValueError("NIM dan nama wajib diisi.")
    db.init_db()
    with db._conn() as con:
        try:
            con.execute(
                "UPDATE users SET nim = ?, nama = ? WHERE id = ?",
                (nim, nama, user_id),
            )
        except sqlite3.IntegrityError as e:
            raise ValueError(f"NIM {nim} sudah digunakan oleh mahasiswa lain.") from e


def delete_embedding(embedding_id: int) -> None:
    """Hapus satu embedding spesifik berdasarkan ID."""
    db.init_db()
    with db._conn() as con:
        con.execute("DELETE FROM embeddings WHERE id = ?", (embedding_id,))


def add_user_embeddings(user_id: int, vectors: list) -> None:
    """Tambahkan daftar embedding baru untuk pengguna."""
    if not vectors:
        return
    db.init_db()
    with db._conn() as con:
        now = db.now_str()
        for v in vectors:
            con.execute(
                "INSERT INTO embeddings (user_id, vec, created_at) VALUES (?, ?, ?)",
                (user_id, np.asarray(v, dtype=np.float32).tobytes(), now),
            )
