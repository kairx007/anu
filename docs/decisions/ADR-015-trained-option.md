# Trained option: teacher models in the app, for comparison only

The app offers the teachers next to the pretrained model. They are outside the 1 MB and 5 s limits and load only when picked. The detector (YOLO11n) is AGPL-3.0.

Person and hand AP50 on the frozen test set (500 photos each), measured on 2026-12-16 on a Mac from the source models, not the converted browser files:

| Model | Input | Person AP50 | Hand AP50 |
|---|---|---|---|
| FastestDet pretrained | 352 | 0.510 | - |
| FastestDet pretrained | 288 | 0.404 | - |
| YOLO11n teacher | 384 | 0.653 | 0.998 |

Gesture teacher: 99.8% on 612 test crops cut with the labelled hand boxes.

**Removed from the public site on 2026-12-16.** The converted files are kept in `web/models-trained/`. To bring the option back, move them to `web/public/models/full/`, set `full.available` in `modes.js`, and restore the accuracy numbers in `results.json`.
