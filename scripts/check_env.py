"""Cek lingkungan: versi Python, paket, file model, (opsional) kamera.

Jalankan dari folder proyek:   python scripts/check_env.py [--camera]

Kalau proses berhenti mendadak tanpa pesan error (mis. "illegal instruction") tepat
setelah baris "torch", CPU laptop tidak didukung build PyTorch ini -> kabari saat konsultasi.
"""
import argparse
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def show(label, ok, extra=""):
    print(f"[{'OK' if ok else '!!'}] {label} {extra}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", action="store_true", help="uji pembukaan kamera")
    ap.add_argument("--camera-index", type=int, default=0)
    args = ap.parse_args()

    v = sys.version_info
    show("Python", (3, 10) <= (v.major, v.minor) <= (3, 12), f"{platform.python_version()} (disarankan 3.11)")
    print(f"    OS: {platform.platform()} | CPU: {platform.processor()}", flush=True)

    for mod, hint in [("numpy", ""), ("cv2", ""), ("PIL", ""), ("pandas", ""), ("streamlit", ""),
                      ("mediapipe", ""), ("psutil", "")]:
        try:
            m = importlib.import_module(mod)
            show(mod, True, getattr(m, "__version__", ""))
            if mod == "numpy" and int(m.__version__.split(".")[0]) >= 2:
                show("numpy < 2 dibutuhkan facenet-pytorch", False, f"(terpasang {m.__version__})")
        except Exception as e:
            show(mod, False, f"-> {type(e).__name__}: {e}")

    print("    memuat torch ... (kalau berhenti di sini tanpa pesan, lihat catatan di atas file ini)", flush=True)
    try:
        import torch

        show("torch", True, f"{torch.__version__} | threads={torch.get_num_threads()}")
        a = torch.randn(64, 64)
        _ = a @ a
        show("operasi torch sederhana", True)
        import torchvision

        show("torchvision", True, torchvision.__version__)
    except Exception as e:
        show("torch/torchvision", False, f"-> {type(e).__name__}: {e}")

    try:
        import facenet_pytorch

        show("facenet_pytorch", True, getattr(facenet_pytorch, "__version__", ""))
    except Exception as e:
        show("facenet_pytorch", False, f"-> {type(e).__name__}: {e}")

    try:
        from mediapipe.tasks.python import vision  # noqa: F401

        show("mediapipe Tasks API (FaceLandmarker)", hasattr(vision, "FaceLandmarker"))
    except Exception as e:
        show("mediapipe Tasks API", False, f"-> {type(e).__name__}: {e}")

    from core import config

    missing = config.missing_model_files()
    if missing:
        show("file model di models/", False, "belum ada: " + ", ".join(missing))
    else:
        show("file model di models/", True, "lengkap")

    if args.camera:
        import cv2

        cap = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera_index)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        show(f"kamera index {args.camera_index}", ok, f"{frame.shape[1]}x{frame.shape[0]}" if ok else "(tidak bisa dibuka)")


if __name__ == "__main__":
    main()
