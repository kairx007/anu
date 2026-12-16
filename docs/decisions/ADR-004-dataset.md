# Dataset version 1

Built on 2026-12-16 by `ml/scripts/01_prepare_data.py` on a Kaggle T4 (notebook `tvw-prepare-data`, version 2, code 4da6f19). GPU quota used by all runs so far: 0.43 h.

| Item | Count |
|---|---|
| Training images | 77,900 |
| Validation images | 4,100 |
| Person boxes added to HaGRID images by YOLO11s | 53,236 |
| Hand boxes added to COCO images by HaGRID's YOLOv10n | 25,707 |
| Gesture crops, train | about 28,500 per class, 6 classes |
| Gesture crops, validation | 1,500 per class |
| Test images | 500 person (COCO val2017, official boxes), 500 hand (HaGRID, people not used in training) |

Filled boxes were checked by eye on contact sheets: HaGRID looked correct; COCO has some false hands.

**Not included:** own phone frames (`test_own`). Adding them needs a version 2 manifest and re-scoring every rung.

HaGRID is under its own attribution-share-alike licence, which is not a Creative Commons licence; see `NOTICE.md`.
