# Where training runs

**Decision:** Kaggle GPU notebooks are primary. Google Colab is the backup and runs the gesture classifier in parallel.

**Not yet measured** (fill in with the date):

| Item | Value |
|---|---|
| Kaggle weekly GPU quota left | 30.00 of 30 h on 2026-12-16, resets 2026-12-19 00:00 UTC (`kaggle quota`) |
| One epoch on 5,000 images, YOLO11n | |
| One epoch on 5,000 images, FastestDet | |
| Final image size and epoch counts | |

**Checked on 2026-12-16:** `scripts/kaggle-run.py 00_dummy_job.py -- --epochs 2` completed on a Kaggle CPU and `last.json` (epoch 2) downloaded to the laptop. GPU not yet tried.
