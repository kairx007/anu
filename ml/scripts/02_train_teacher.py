"""Trains the YOLO11n person and hand teacher, which is also the S0 baseline.

--limit N times one epoch on N training images and stops. Attach the data output.
"""

import argparse
import csv
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from tinyvision import cloud

SCRATCH = pathlib.Path("/tmp/anu-data")


def data_yaml(name: str, root: pathlib.Path, train: str, val: str) -> str:
    path = SCRATCH / f"{name}.yaml"
    path.write_text(f"path: {root}\ntrain: {train}\nval: {val}\nnames: {{0: person, 1: hand}}\n")
    return str(path)


def ap50(model, yaml: str, imgsz: int) -> dict:
    """AP@0.5 per class that has labels in this set."""
    box = model.val(data=yaml, imgsz=imgsz, batch=32, device=0, plots=False).box
    return {("person", "hand")[int(c)]: round(float(v), 4)
            for c, v in zip(box.ap_class_index, box.ap50, strict=True)}


def main() -> None:
    parser = cloud.add_run_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=512)
    args = parser.parse_args()
    import torch
    from ultralytics import YOLO

    out = cloud.work_dir()
    cloud.record_commit(out)
    cloud.unpack("data.tar", SCRATCH)
    images = len(list((SCRATCH / "yolo/images/train").glob("*.jpg")))
    yaml = data_yaml("train", SCRATCH / "yolo", "images/train", "images/val")
    gpus = list(range(torch.cuda.device_count()))
    assert gpus, "this needs a GPU"

    common = {"data": yaml, "imgsz": args.imgsz, "batch": 64, "device": gpus, "workers": 4,
              "seed": 0, "project": str(out / "runs"), "exist_ok": True}
    if args.limit:
        model = YOLO("yolo11n.pt")
        model.train(name="timing", epochs=1, fraction=min(args.limit / images, 1.0),
                    plots=False, **common)
        rows = list(csv.DictReader((out / "runs/timing/results.csv").open()))
        seconds = float(rows[-1]["time"])
        timing = {"images_timed": args.limit, "images_total": images, "seconds": seconds,
                  "full_epoch_minutes": round(seconds * images / args.limit / 60, 1),
                  "gpus": len(gpus), "imgsz": args.imgsz}
        (out / "timing.json").write_text(json.dumps(timing, indent=2))
        print(json.dumps(timing))
        return

    if args.resume:
        YOLO(args.resume).train(resume=True)
    else:
        YOLO("yolo11n.pt").train(name="teacher", epochs=args.epochs, optimizer="AdamW", lr0=0.002,
                                 cos_lr=True, patience=4, save_period=1, **common)
    best = out / "runs/teacher/weights/best.pt"
    shutil.copy(best, out / "teacher_yolo11n.pt")

    cloud.unpack("testset.tar", SCRATCH)
    model = YOLO(best)
    metrics = {"imgsz": args.imgsz, "val": ap50(model, yaml, args.imgsz)}
    for part, cls in (("test_person", "person"), ("test_hand", "hand")):
        test = data_yaml(part, SCRATCH / "testset", f"images/{part}", f"images/{part}")
        metrics[part] = {cls: ap50(model, test, args.imgsz)[cls]}
    (out / "teacher_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
