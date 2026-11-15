import json

import numpy as np

from core.fusion import decide_fusion, fuse, normalize_cdcn
from core.matching import best_match, l2_normalize

PARAMS = {
    "w1_minifasnet": 0.15, "w2_cdcn": 0.85, "decision_threshold": 0.46278503731132675,
    "cdcn_normalization": {"kind": "minmax", "lo": 0.0, "hi": 0.25489974},
}


def test_minmax_normalisasi_dan_potong():
    n = PARAMS["cdcn_normalization"]
    assert normalize_cdcn(0.0, n) == 0.0
    assert abs(normalize_cdcn(0.112, n) - 0.112 / 0.25489974) < 1e-9
    assert normalize_cdcn(5.0, n) == 1.0        # dipotong ke 1
    assert normalize_cdcn(-1.0, n) == 0.0       # dipotong ke 0


def test_platt():
    n = {"kind": "platt", "a": 74.71133675272844, "b": -7.758527224742649}
    assert normalize_cdcn(0.05, n) < 0.05 and normalize_cdcn(0.2, n) > 0.99


def test_contoh_di_penjelasan():
    # S_MFN = 0.90, S_CDCN_norm = 0.60 -> 0.15*0.90 + 0.85*0.60 = 0.645
    assert abs(fuse(0.90, 0.60, 0.15) - 0.645) < 1e-9


def test_keputusan_fusi():
    live = decide_fusion(0.95, 0.20, PARAMS)
    spoof = decide_fusion(0.05, 0.01, PARAMS)
    assert live["is_live"] and not spoof["is_live"]
    assert live["threshold"] == PARAMS["decision_threshold"]


def test_params_json_valid():
    # struktur sama dengan fusion_params_60-20-20.json hasil notebook 05
    s = json.dumps(PARAMS)
    assert json.loads(s)["w1_minifasnet"] == 0.15


def test_best_match():
    rng = np.random.default_rng(0)
    a, b = l2_normalize(rng.normal(size=512)), l2_normalize(rng.normal(size=512))
    gallery = np.stack([a, a + 0.01 * rng.normal(size=512), b]).astype(np.float32)
    gallery = np.stack([l2_normalize(g) for g in gallery])
    uid, sim = best_match(a, gallery, [1, 1, 2], 0.6)
    assert uid == 1 and sim > 0.99
    uid, sim = best_match(l2_normalize(rng.normal(size=512)), gallery, [1, 1, 2], 0.6)
    assert uid is None
    assert best_match(a, np.zeros((0, 512)), [], 0.6) == (None, 0.0)
