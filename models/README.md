# Folder model

File di folder ini **tidak masuk GitHub** (terlalu besar, diabaikan `.gitignore`). Salin dari Google Drive:

| File | Asal di Google Drive |
|---|---|
| `minifasnet_v1se_finetuned.pth` | `skripsi/finetuned_models/finetuned_models_60-20-20/` |
| `minifasnet_v2_finetuned.pth` | `skripsi/finetuned_models/finetuned_models_60-20-20/` |
| `cdcn_best_60-20-20.pth` | `skripsi/cdcn_models/cdcn_60-20-20/` (bukan `last.pth`) |
| `fusion_params_60-20-20.json` | `skripsi/fusion_models/fusion_60-20-20/` |
| `face_landmarker.task` | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task |

`fusion_params_*.json` boleh ikut di-commit (kecil, hanya angka bobot dan ambang).
Bobot FaceNet (VGGFace2, sekitar 100 MB) diunduh otomatis oleh `facenet-pytorch` saat pertama kali dipakai
(butuh internet) dan disimpan di cache PyTorch, bukan di folder ini.

Cek kelengkapan: `python scripts/check_env.py`
