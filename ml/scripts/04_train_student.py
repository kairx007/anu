"""Trains the two-class FastestDet student on teacher-merged labels.

Attach the data and teacher outputs. --limit N trains one epoch on N images and stops.
"""

import argparse
import json
import math
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/FastestDet")]
from tinyvision import cloud, detect_eval, pseudo

SCRATCH = pathlib.Path("/tmp/anu-data")
CHANNELS = {"person": 5, "hand": 6}


def read(path: pathlib.Path) -> list[tuple]:
    if not path.exists():
        return []
    rows = (line.split() for line in path.read_text().split("\n") if line)
    return [(int(r[0]), *map(float, r[1:])) for r in rows]


def relabel(teacher, images: list[pathlib.Path], out_dir: pathlib.Path) -> dict:
    """Write each image's merged labels next to it, where FastestDet's loader looks."""
    totals = {"replaced": 0, "added": 0}
    for start in range(0, len(images), 64):
        batch = images[start:start + 64]
        results = teacher.predict([str(p) for p in batch], conf=0.35, iou=0.6, imgsz=512,
                                  verbose=False, device=0)
        for image, result in zip(batch, results, strict=True):
            boxes = read(out_dir / f"{image.stem}.txt")
            # COCO file names are numbers: there persons are human labels, hands were filled.
            real_cls = 0 if image.stem.isdigit() else 1
            preds = [((int(c), *xywh), conf) for c, conf, xywh in
                     zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                         result.boxes.xywhn.tolist(), strict=True)]
            merged, counts = pseudo.merge([b for b in boxes if b[0] == real_cls],
                                          [b for b in boxes if b[0] != real_cls], preds)
            image.with_suffix(".txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in merged))
            for key in totals:
                totals[key] += counts[key]
    return totals


def main() -> None:
    parser = cloud.add_run_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--finetune", type=int, default=4, help="extra epochs at 288 px")
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    import cv2
    import numpy as np
    import torch
    from module.detector import Detector
    from module.loss import DetectorLoss
    from torch.utils.data import DataLoader
    from ultralytics import YOLO
    from utils.datasets import TensorDataset, collate_fn

    cv2.setNumThreads(0)
    random.seed(0)
    torch.manual_seed(0)
    out = cloud.work_dir()
    cloud.record_commit(out)
    cloud.unpack("data.tar", SCRATCH)
    cloud.unpack("testset.tar", SCRATCH)
    weights = next(pathlib.Path("/kaggle/input").rglob("teacher_yolo11n.pt"))

    images = sorted((SCRATCH / "yolo/images/train").glob("*.jpg"))
    if args.limit:
        images = random.sample(images, args.limit)
    started = time.time()
    stats = {"train_images": len(images),
             **relabel(YOLO(weights), images, SCRATCH / "yolo/labels/train")}
    stats["label_seconds"] = round(time.time() - started)
    (out / "merge_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)

    class Augmented(TensorDataset):
        """Upstream crop and zoom-out, plus mirroring and lighting changes."""

        def __getitem__(self, index):
            image, label = super().__getitem__(index)
            image = image.numpy()
            if random.random() < 0.5:
                image = image[:, :, ::-1]
                if len(label):
                    label[:, 2] = 1 - label[:, 2]
            gain = random.uniform(0.7, 1.3)
            shift = random.uniform(-25, 25)
            image = np.clip(image.astype(np.float32) * gain + shift, 0, 255).astype(np.uint8)
            return torch.from_numpy(image), label

    listing = SCRATCH / "train.txt"
    listing.write_text("".join(f"{p}\n" for p in images))

    device = "cuda"
    model = Detector(2, True).to(device)
    pretrained = torch.load(next((ROOT / "third_party/FastestDet/weights").glob("*.pth")),
                            map_location="cpu")
    own = model.state_dict()
    keep = {k: v for k, v in pretrained.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    print(f"loaded {len(keep)}/{len(own)} tensors", flush=True)
    loss_of = DetectorLoss(torch.device(device))

    def train(size: int, epochs: int, lr: float, name: str) -> None:
        dataset = Augmented(str(listing), size, size, True)
        loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True,
                            collate_fn=collate_fn, num_workers=4, persistent_workers=True)
        optimiser = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.949,
                                    weight_decay=0.0005)
        steps, warmup = epochs * len(loader), len(loader)
        first, step = 0, 0
        last = out / f"last_{name}.pt"
        if args.resume and args.resume.name == last.name:
            state = torch.load(args.resume)
            model.load_state_dict(state["model"])
            optimiser.load_state_dict(state["optimiser"])
            first, step = state["epoch"], state["epoch"] * len(loader)
        for epoch in range(first, epochs):
            model.train()
            began = time.time()
            for x, targets in loader:
                scale = min(1.0, (step + 1) / warmup)
                cosine = 0.05 + 0.95 * (1 + math.cos(math.pi * step / steps)) / 2
                for group in optimiser.param_groups:
                    group["lr"] = lr * scale * cosine
                preds = model(x.to(device).float() / 255)
                loss = loss_of(preds, targets.to(device))[-1]
                optimiser.zero_grad()
                loss.sum().backward()
                optimiser.step()
                step += 1
            print(f"{name} epoch {epoch + 1}/{epochs}: loss {loss.item():.3f}, "
                  f"{time.time() - began:.0f} s", flush=True)
            state = {"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                     "epoch": epoch + 1}
            cloud.atomic_save(last, lambda p, s=state: torch.save(s, p))

    if args.limit:
        began = time.time()
        train(352, 1, args.lr, "timing")
        print(json.dumps({"epoch_seconds": round(time.time() - began), "images": len(images)}))
        return

    def score(net, size: int, channels: dict) -> dict:
        result = {}
        for cls, name in enumerate(channels):
            part = SCRATCH / "testset/images" / f"test_{name}"
            result[name] = detect_eval.ap50(
                net, sorted(part.glob("*.jpg")), SCRATCH / "testset/labels" / f"test_{name}",
                channels, cls, size, device)
        return result

    baseline = Detector(80, True).to(device)
    baseline.load_state_dict(pretrained)
    metrics = {"pretrained": {s: score(baseline, s, {"person": 5}) for s in (352, 288)}}

    def finish(size: int, name: str) -> None:
        metrics[name] = {s: score(model, s, CHANNELS) for s in (352, 288, 256)}
        (out / "student_metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics), flush=True)
        torch.save(model.state_dict(), out / f"{name}.pt")
        model.eval()
        torch.onnx.export(model, torch.zeros(1, 3, size, size, device=device),
                          str(out / f"{name}.onnx"), opset_version=11, dynamo=False)

    train(352, args.epochs, args.lr, "main")
    finish(352, "student_352")
    if args.finetune:
        train(288, args.finetune, args.lr / 4, "finetune")
        finish(288, "student_288")


if __name__ == "__main__":
    main()
