# Our two-class detector and gesture model

FastestDet (person, hand) trained on YOLO11n-merged labels, 60 epochs at 352 px and 4 at 288 px. A 59,046-weight gesture CNN distilled from the MobileNetV2 teacher. The app runs the detector at 256 px.

AP50 on the frozen test sets (500 photos each), from the PyTorch models on Kaggle, not the converted browser files:

| Model | Input | Person | Hand |
|---|---|---|---|
| Pretrained FastestDet | 288 | 0.403 | - |
| Ours | 288 | 0.428 | 0.942 |
| Ours | 256 | 0.405 | 0.906 |

Gesture accuracy: 99.2% on 612 test crops cut with labelled hand boxes.

Not done: score cut-off chosen on validation images (0.5 is provisional), phone frame rate, scoring the converted files.
