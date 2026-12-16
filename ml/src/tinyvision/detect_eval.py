"""AP@0.5 for FastestDet-style outputs, fed the way the browser feeds them."""

import pathlib


def decode(preds, channels: dict[str, int], conf: float = 0.001, iou: float = 0.45):
    """(boxes xyxy in 0..1, scores, labels) per image. `channels` maps class name to channel."""
    import torch
    from torchvision.ops import batched_nms

    n, _, h, w = preds.shape
    p = preds.permute(0, 2, 3, 1)
    probs = torch.stack([p[..., c] for c in channels.values()], -1)
    best, label = probs.max(-1)
    score = p[..., 0].clamp(min=0) ** 0.6 * best.clamp(min=0) ** 0.4
    gy, gx = torch.meshgrid(torch.arange(h, device=p.device), torch.arange(w, device=p.device),
                            indexing="ij")
    cx, cy = (gx + p[..., 1].tanh()) / w, (gy + p[..., 2].tanh()) / h
    bw, bh = p[..., 3].sigmoid(), p[..., 4].sigmoid()
    boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)
    out = []
    for i in range(n):
        keep = score[i] > conf
        b, s, c = boxes[i][keep], score[i][keep], label[i][keep]
        kept = batched_nms(b, s, c, iou)[:100]
        out.append((b[kept].cpu(), s[kept].cpu(), c[kept].cpu()))
    return out


def ap50(model, images: list[pathlib.Path], labels: pathlib.Path, channels: dict[str, int],
         cls: int, size: int, device: str) -> float:
    """AP@0.5 of one class. `cls` is its index in the label files and in `channels`."""
    import cv2
    import torch
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = {"images": [], "annotations": [], "categories": [{"id": 1}]}
    found = []
    model.eval()
    for n, path in enumerate(images):
        image = cv2.imread(str(path))  # BGR, as the detector expects
        height, width = image.shape[:2]
        truth["images"].append({"id": n})
        for line in (labels / f"{path.stem}.txt").read_text().split("\n"):
            if line and int(line.split()[0]) == cls:
                x, y, w, h = map(float, line.split()[1:])
                box = [(x - w / 2) * width, (y - h / 2) * height, w * width, h * height]
                truth["annotations"].append({"id": len(truth["annotations"]) + 1, "image_id": n,
                                             "category_id": 1, "bbox": box,
                                             "area": box[2] * box[3], "iscrowd": 0})
        small = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(small).permute(2, 0, 1)[None].float().to(device) / 255
        with torch.no_grad():
            boxes, scores, found_labels = decode(model(x), channels)[0]
        for (x1, y1, x2, y2), score, label in zip(boxes.tolist(), scores.tolist(),
                                                  found_labels.tolist(), strict=True):
            if label == cls:
                found.append({"image_id": n, "category_id": 1, "score": score,
                              "bbox": [x1 * width, y1 * height,
                                       (x2 - x1) * width, (y2 - y1) * height]})
    if not found:
        return 0.0
    gt = COCO()
    gt.dataset = truth
    gt.createIndex()
    run = COCOeval(gt, gt.loadRes(found), "bbox")
    run.evaluate()
    run.accumulate()
    run.summarize()
    return round(float(run.stats[1]), 4)
