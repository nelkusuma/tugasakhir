# Absensi Wajah: FaceNet + Anti-Spoofing MiniFASNet dan CDCN (real-time)

Skripsi Informatika UKRIDA. Alur sistem:
kamera → MediaPipe FaceLandmarker → MiniFASNet (Ensemble V1SE + V2) → CDCN → fusi skor → gerbang live/spoof → FaceNet → catatan absensi.

## Struktur
```
app/        aplikasi Streamlit (main.py + views: Absensi, Register, History, Kalender, About)
core/       logika: config, face_crop, liveness, fusion, identity, matching, db, pipeline, worker, decider
vendor/     kode MiniFASNet dan CDCN (lihat vendor/NOTICE.md)
scripts/    check_env.py, benchmark.py
models/     file model (tidak masuk GitHub, lihat models/README.md)
data/       database SQLite lokal (tidak masuk GitHub)
tests/      pengujian logika (tanpa kamera/model)
```

## Persiapan (Windows, VS Code)
Jalankan di terminal VS Code (Terminal → New Terminal, pilih **Command Prompt**) dari folder proyek:
```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Lalu di VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → pilih `.venv`.

1. Salin file model ke `models/` (lihat `models/README.md`).
2. `python scripts/check_env.py --camera` (cek paket, file model, kamera).
3. `python scripts/benchmark.py --camera 0` (ukur latensi tiap modul di laptop ini).
4. `python -m pytest -q` (opsional, uji logika).
5. `streamlit run app/main.py`

## Git
```
git add .
git commit -m "pesan singkat"
git push
```
`models/*.pth`, `models/*.task`, dan `data/` sengaja tidak ikut (ukuran besar dan data biometrik).

## Pemecahan masalah
- **Proses berhenti tiba-tiba saat `import torch` / "illegal instruction"**: CPU tidak mendukung build PyTorch ini. Kabari, kita cari alternatif (mis. ONNX Runtime).
- **`mediapipe` error `solutions`**: proyek ini memakai Tasks API (`FaceLandmarker`), bukan API lama.
- **`ImportError` numpy 2**: pastikan versi sesuai `requirements.txt` (numpy 1.26.4).
- **Kamera tidak terbuka**: ubah indeks kamera di halaman Absensi → Pengaturan, tutup aplikasi lain yang memakai kamera.
- **Pertama kali lambat**: model dimuat dan bobot FaceNet diunduh sekali.

## Catatan penting
- Parameter fusi (bobot, normalisasi, ambang) dibaca dari `models/fusion_params_60-20-20.json`.
- Ambang kemiripan wajah (FaceNet) belum dikalibrasi: lihat kemiripan antar foto saat registrasi dan sesuaikan di halaman Absensi → Pengaturan.
- Model anti-spoofing dilatih dari satu perangkat perekam; performa di webcam bisa berbeda.
