"""crop_with_margin harus identik dengan get_face_crop di notebook 01 (kunci kesesuaian preprocessing)."""
import cv2
import numpy as np

from core.face_crop import FaceBox, crop_with_margin


def notebook_get_face_crop(frame_bgr, landmarks_xy_norm, margin_ratio, size):
    # salinan logika get_face_crop (notebook 01) dengan landmark yang diberikan
    h, w = frame_bgr.shape[:2]
    xs = [x * w for x, _ in landmarks_xy_norm]
    ys = [y * h for _, y in landmarks_xy_norm]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    mx = (x_max - x_min) * margin_ratio
    my = (y_max - y_min) * margin_ratio
    x1 = max(0, int(x_min - mx)); y1 = max(0, int(y_min - my))
    x2 = min(w, int(x_max + mx)); y2 = min(h, int(y_max + my))
    if x2 <= x1 or y2 <= y1:
        return None
    return cv2.resize(frame_bgr[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA)


def test_identik_dengan_notebook():
    rng = np.random.default_rng(0)
    for trial in range(20):
        h, w = int(rng.integers(300, 800)), int(rng.integers(300, 1100))
        frame = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        pts = [(float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8))) for _ in range(468)]
        xs = [x * w for x, _ in pts]; ys = [y * h for _, y in pts]
        box = FaceBox(min(xs), min(ys), max(xs), max(ys))
        for margin, size in [(0.35, (256, 256)), (0.10, (160, 160))]:
            a = notebook_get_face_crop(frame, pts, margin, size)
            b = crop_with_margin(frame, box, margin, size)
            assert a.shape == b.shape == (size[1], size[0], 3)
            assert np.array_equal(a, b)


def test_kotak_tidak_valid():
    frame = np.zeros((100, 100, 3), np.uint8)
    assert crop_with_margin(frame, FaceBox(50, 50, 50, 50), 0.0, (64, 64)) is None
