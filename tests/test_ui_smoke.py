"""
Smoke test UI: verifikasi bahwa semua 5 halaman dapat di-render
tanpa exception menggunakan streamlit.testing.v1.AppTest.

• DB sementara per-test via env ABSENSI_DATA_DIR (monkeypatch).
• Path absolut ke file halaman (bukan relatif).
• Tidak mengubah tes yang sudah ada di test_db_decider.py, dsb.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Pastikan ROOT ada di sys.path saat AppTest menjalankan file halaman
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402


# ─── Fixture: DB sementara per test ──────────────────────────────────────────
@pytest.fixture(autouse=True)
def _tmp_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Set ABSENSI_DATA_DIR ke folder sementara agar tidak menyentuh data nyata."""
    monkeypatch.setenv("ABSENSI_DATA_DIR", str(tmp_path))


def _run(rel_path: str, timeout: int = 25) -> AppTest:
    """Buat dan jalankan AppTest dari path halaman yang diberikan."""
    abs_path = str(ROOT / "app" / rel_path)
    at = AppTest.from_file(abs_path, default_timeout=timeout)
    at.run()
    return at


# ─── Smoke tests ─────────────────────────────────────────────────────────────

def test_smoke_absensi() -> None:
    """
    Halaman Absensi harus render tanpa exception.
    Jika model tidak ada, st.stop() dipanggil (at.stop menjadi True) — itu OK.
    """
    at = _run("views/absensi.py")
    assert not at.exception, f"Exception di halaman Absensi: {at.exception}"


def test_smoke_register() -> None:
    """
    Halaman Register harus render tanpa exception.
    Jika model tidak ada, st.stop() dipanggil — itu OK.
    """
    at = _run("views/register.py")
    assert not at.exception, f"Exception di halaman Register: {at.exception}"


def test_smoke_history() -> None:
    """Halaman History harus render tanpa exception, DB kosong."""
    at = _run("views/history.py")
    assert not at.exception, f"Exception di halaman History: {at.exception}"


def test_smoke_kalender() -> None:
    """Halaman Kalender harus render tanpa exception, DB kosong."""
    at = _run("views/kalender.py")
    assert not at.exception, f"Exception di halaman Kalender: {at.exception}"


def test_smoke_about() -> None:
    """
    Halaman About harus render tanpa exception.
    Jika fusion_params.json tidak ada, st.warning ditampilkan — itu OK.
    """
    at = _run("views/about.py")
    assert not at.exception, f"Exception di halaman About: {at.exception}"


def test_edit_user_db_helpers() -> None:
    """Uji helper database untuk fitur edit mahasiswa (NIM, Nama, Embedding)."""
    import numpy as np
    from core import db
    from app.ui.db_helper import (
        get_user_by_id,
        get_user_embeddings_meta,
        update_user_info,
        delete_embedding,
        add_user_embeddings,
    )

    # Tambah user awal dengan 4 embedding
    v = [np.random.randn(512).astype(np.float32) for _ in range(4)]
    uid = db.add_user("412023099", "Mahasiswa Uji", v)

    # Cek get_user_by_id
    u = get_user_by_id(uid)
    assert u is not None and u["nama"] == "Mahasiswa Uji" and u["nim"] == "412023099"

    # Cek update_user_info
    update_user_info(uid, "412023100", "Mahasiswa Baru")
    u_updated = get_user_by_id(uid)
    assert u_updated["nama"] == "Mahasiswa Baru" and u_updated["nim"] == "412023100"

    # Cek metadata embedding
    embs = get_user_embeddings_meta(uid)
    assert len(embs) == 4

    # Hapus 1 embedding
    delete_embedding(embs[0]["id"])
    assert len(get_user_embeddings_meta(uid)) == 3

    # Tambah 2 embedding baru
    v_new = [np.random.randn(512).astype(np.float32) for _ in range(2)]
    add_user_embeddings(uid, v_new)
    assert len(get_user_embeddings_meta(uid)) == 5

