"""Benchmark latensi tiap modul pipeline di perangkat ini.

Contoh:
    python scripts/benchmark.py --camera 0          # frame nyata dari webcam (disarankan)
    python scripts/benchmark.py --image foto.jpg    # dari file gambar
    python scripts/benchmark.py                     # frame sintetis (deteksi wajah tidak representatif)

Hasil: tabel di layar + file CSV/JSON di folder benchmark_results/ (untuk BAB IV: latensi dan FPS,
sertakan spesifikasi perangkat).
"""
import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402


def measure(fn, runs, warmup=2):
    for _ in range(warmup):
        fn()
    ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t0) * 1000)
    return ms


def stats(ms):
    s = sorted(ms)
    return {"n": len(ms), "mean_ms": statistics.mean(ms), "median_ms": statistics.median(ms),
            "p95_ms": s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], "min_ms": s[0], "max_ms": s[-1]}


def rss_mb():
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return None


def get_frame(args):
    import cv2

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Gambar tidak bisa dibaca: {args.image}")
        return img, f"file {args.image}"
    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit("Kamera tidak bisa dibuka.")
        frame = None
        for _ in range(15):          # beri waktu kamera menyesuaikan eksposur
            ok, f = cap.read()
            if ok:
                frame = f
            time.sleep(0.05)
        cap.release()
        if frame is None:
            raise SystemExit("Gagal membaca frame dari kamera.")
        return frame, f"kamera {args.camera}"
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), "sintetis (acak)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--image", type=str, default=None)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--threads", type=int, default=config.TORCH_THREADS)
    args = ap.parse_args()

    import cv2
    import torch

    torch.set_num_threads(args.threads)
    info = {"waktu": datetime.now().isoformat(timespec="seconds"), "os": platform.platform(),
            "cpu": platform.processor(), "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "runs": args.runs}
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
    except Exception:
        pass
    print("Perangkat:", json.dumps(info, ensure_ascii=False), flush=True)

    frame, src = get_frame(args)
    info["sumber_frame"] = src
    print(f"Sumber frame: {src} {frame.shape[1]}x{frame.shape[0]}", flush=True)

    rows, loads = [], {}

    def add(name, ms):
        r = {"modul": name, **stats(ms)}
        rows.append(r)
        print(f"  {name:34s} mean {r['mean_ms']:9.1f} ms | median {r['median_ms']:9.1f} | p95 {r['p95_ms']:9.1f}", flush=True)

    # ---------------- MediaPipe
    crop256 = None
    try:
        from core.face_crop import FaceDetector, crop_with_margin

        t0 = time.perf_counter()
        det = FaceDetector().load()
        loads["mediapipe"] = time.perf_counter() - t0
        box = det.detect(frame)
        print(f"MediaPipe dimuat {loads['mediapipe']:.1f} s | wajah terdeteksi: {box is not None}", flush=True)
        add("MediaPipe FaceLandmarker (deteksi)", measure(lambda: det.detect(frame), args.runs))
        if box is not None:
            crop256 = crop_with_margin(frame, box, config.CROP_MARGIN, config.CROP_SIZE)
    except Exception as e:
        print("  [lewati MediaPipe]", type(e).__name__, e)
    if crop256 is None:
        print("  Catatan: wajah tidak terdeteksi, dipakai crop tengah (latensi model tidak terpengaruh isi gambar).")
        h, w = frame.shape[:2]
        s = min(h, w)
        crop256 = cv2.resize(frame[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2], config.CROP_SIZE)

    # ---------------- Liveness
    try:
        from core.liveness import LivenessModel

        lm = LivenessModel(torch_threads=args.threads).load()
        loads.update(lm.load_times)
        print("Model liveness dimuat:", {k: round(v, 1) for k, v in lm.load_times.items()}, flush=True)
        add("MiniFASNet V1SE + V2 (ensemble)", measure(lambda: lm.score_minifasnet(crop256), args.runs))
        add("CDCN (256x256)", measure(lambda: lm.score_cdcn(crop256), args.runs))
        add("Fusi lengkap (MFN + CDCN + keputusan)", measure(lambda: lm.predict(crop256, "fusi"), args.runs))
    except Exception as e:
        print("  [lewati liveness]", type(e).__name__, e)

    # ---------------- FaceNet
    try:
        from core.identity import FaceEmbedder

        t0 = time.perf_counter()
        emb = FaceEmbedder(torch_threads=args.threads).load()
        loads["facenet"] = time.perf_counter() - t0
        print(f"FaceNet dimuat {loads['facenet']:.1f} s", flush=True)
        face160 = cv2.resize(crop256, config.FACENET_INPUT)
        add("FaceNet (embedding 160x160)", measure(lambda: emb.embed(face160), args.runs))
    except Exception as e:
        print("  [lewati FaceNet]", type(e).__name__, e)

    # ---------------- ringkasan
    by = {r["modul"]: r["mean_ms"] for r in rows}
    parts = [by.get("MediaPipe FaceLandmarker (deteksi)"), by.get("Fusi lengkap (MFN + CDCN + keputusan)"),
             by.get("FaceNet (embedding 160x160)")]
    if all(p is not None for p in parts):
        total = sum(parts)
        print(f"\nPerkiraan 1 frame penuh (deteksi + fusi + FaceNet): {total:.0f} ms  ->  {1000 / total:.2f} FPS", flush=True)
        info["frame_penuh_ms"] = total
        info["fps_perkiraan"] = 1000 / total
    info["rss_mb"] = rss_mb()
    info["waktu_muat_s"] = {k: round(v, 2) for k, v in loads.items()}

    out_dir = ROOT / "benchmark_results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(out_dir / f"benchmark_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["modul", "n", "mean_ms", "median_ms", "p95_ms", "min_ms", "max_ms"])
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / f"benchmark_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"Disimpan: benchmark_results/benchmark_{stamp}.csv dan .json", flush=True)


if __name__ == "__main__":
    main()
