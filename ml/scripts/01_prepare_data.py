"""Builds the person and hand dataset, the gesture crops and the frozen test set.

Stages run in order; finished downloads are reused. Large work happens in --scratch,
and only archives, counts and preview sheets are written to the output folder.
Run the whole thing on a small slice first:  --limit 40
"""

import argparse
import collections
import hashlib
import json
import pathlib
import random
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from concurrent import futures

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from tinyvision import cloud, data

HAGRID_REPO = "cj-mills/hagrid-sample-500k-384p"
HAGRID_ZIP = "hagrid-sample-500k-384p.zip"
HAND_WEIGHTS = ("https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
                "datasets/hagrid_v2/models/YOLOv10n_hands.pt")
COCO_ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
PER_CLASS, EXTRA_TOTAL, COCO_TRAIN, COCO_VAL_SPLIT, TEST_EACH = 10_000, 2_000, 30_000, 0.05, 500


def download(url: str, path: pathlib.Path) -> pathlib.Path:
    if not path.exists():
        print("downloading", url, flush=True)
        cloud.atomic_save(path, lambda temp: urllib.request.urlretrieve(url, temp))
    return path


def write_labels(image: pathlib.Path, lines, mode="w") -> None:
    label = image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt"
    label.parent.mkdir(parents=True, exist_ok=True)
    with label.open(mode) as f:
        f.writelines(line + "\n" for line in lines)


def stage_hagrid(args, root: pathlib.Path) -> list[dict]:
    """Extract the sampled images and write hand boxes. Returns one record per image."""
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(HAGRID_REPO, HAGRID_ZIP, repo_type="dataset",
                              local_dir=args.scratch / "download")
    records = []
    with zipfile.ZipFile(archive) as z:
        base = "hagrid-sample-500k-384p"
        per_class = args.limit or PER_CLASS
        extra = max((args.limit or EXTRA_TOTAL) // len(data.EXTRA_FOLDERS), 1)
        for folder in data.MAIN_FOLDERS + data.EXTRA_FOLDERS:
            ann = json.loads(z.read(f"{base}/ann_train_val/{folder}.json"))
            by_split = collections.defaultdict(list)
            for image_id, entry in ann.items():
                by_split[data.split_of(entry["user_id"])].append(image_id)
            quota = per_class if folder in data.MAIN_FOLDERS else extra
            chosen = {
                "train": data.sample(by_split["train"], round(quota * 0.95)),
                "val": data.sample(by_split["val"], max(round(quota * 0.05), 1)),
                # test users only ever go to the test set; extras are not tested
                "test": data.sample(by_split["test"], min(TEST_EACH // 5, args.limit or TEST_EACH))
                        if folder in data.MAIN_FOLDERS else [],
            }
            for split, ids in chosen.items():
                top = root / ("testset" if split == "test" else "yolo")
                name = "test_hand" if split == "test" else split
                for image_id in ids:
                    entry = ann[image_id]
                    image = top / "images" / name / f"{image_id}.jpg"
                    image.parent.mkdir(parents=True, exist_ok=True)
                    image.write_bytes(z.read(f"{base}/hagrid_500k/train_val_{folder}/{image_id}.jpg"))
                    write_labels(image, [data.yolo_line(1, *box) for box in entry["bboxes"]])
                    records.append({"image": image, "split": split, "user": entry["user_id"],
                                    "hands": list(zip(entry["labels"], entry["bboxes"]))})
    users = {s: {r["user"] for r in records if r["split"] == s} for s in ("train", "val", "test")}
    assert not (users["train"] & users["val"] or users["train"] & users["test"]
                or users["val"] & users["test"]), "a person is in two splits"
    return records


def fetch_coco_image(info: dict, out: pathlib.Path) -> None:
    for attempt in range(4):
        try:
            out.write_bytes(urllib.request.urlopen(info["coco_url"], timeout=60).read())
            return
        except OSError:
            if attempt == 3:
                raise


def stage_coco(args, root: pathlib.Path) -> None:
    """Person images: train2017 for train and val, val2017 for the test set."""
    from pycocotools.coco import COCO

    archive = download(COCO_ANNOTATIONS, args.scratch / "download" / "coco_ann.zip")
    folder = args.scratch / "download" / "coco"
    with zipfile.ZipFile(archive) as z:
        for part in ("train", "val"):
            z.extract(f"annotations/instances_{part}2017.json", folder)
    for part in ("train", "val"):
        coco = COCO(folder / "annotations" / f"instances_{part}2017.json")
        person = coco.getCatIds(catNms=["person"])[0]

        def people(image_id, coco=coco, person=person):
            anns = coco.loadAnns(coco.getAnnIds(imgIds=image_id, catIds=[person]))
            return [a for a in anns if not a["iscrowd"]]

        usable = [i for i in coco.getImgIds(catIds=[person])
                  if any(a["area"] > 32 * 32 for a in people(i))]
        ids = data.sample(usable, args.limit * 5 if args.limit else
                          COCO_TRAIN if part == "train" else TEST_EACH)
        jobs = []
        for n, image_id in enumerate(ids):
            info = coco.loadImgs(image_id)[0]
            if part == "val":
                image = root / "testset" / "images" / "test_person" / info["file_name"]
            else:
                split = "val" if n < len(ids) * COCO_VAL_SPLIT else "train"
                image = root / "yolo" / "images" / split / info["file_name"]
            image.parent.mkdir(parents=True, exist_ok=True)
            write_labels(image, [data.yolo_line(0, x / info["width"], y / info["height"],
                                                w / info["width"], h / info["height"])
                                 for x, y, w, h in (a["bbox"] for a in people(image_id))])
            jobs.append((info, image))
        with futures.ThreadPoolExecutor(32) as pool:
            list(pool.map(lambda job: fetch_coco_image(*job), jobs))
        print(f"coco {part}: {len(jobs)} images", flush=True)


def fill(weights, images: list[pathlib.Path], cls: int, classes=None) -> int:
    """Add the boxes of a pretrained detector as class `cls`. Returns how many were added."""
    import torch
    from ultralytics import YOLO

    model, added = YOLO(weights), 0
    device = 0 if torch.cuda.is_available() else "cpu"
    for start in range(0, len(images), 64):
        batch = images[start:start + 64]
        results = model.predict([str(p) for p in batch], classes=classes, conf=0.40, iou=0.6,
                                imgsz=640, verbose=False, device=device)
        for image, result in zip(batch, results, strict=True):
            boxes = result.boxes.xywhn.tolist()
            write_labels(image, [data.yolo_line(cls, x - w / 2, y - h / 2, w, h)
                                 for x, y, w, h in boxes], mode="a")
            added += len(boxes)
    return added


def stage_crops(root: pathlib.Path, records: list[dict]) -> dict:
    """96x96 hand crops: the labelled box plus two jittered copies."""
    from PIL import Image

    rng, hands = random.Random(0), collections.defaultdict(list)
    for r in records:
        if r["split"] == "test":
            continue
        for n, (label, box) in enumerate(r["hands"]):
            if label in data.TO_GESTURE:
                hands[(r["split"], data.TO_GESTURE[label])].append((r["image"], n, box))
    counts = {}
    for split in ("train", "val"):
        biggest = max((len(v) for (s, g), v in hands.items() if s == split and g != "no_gesture"),
                      default=0)
        for gesture in data.GESTURES:
            chosen = hands[(split, gesture)]
            if gesture == "no_gesture" and len(chosen) > biggest:
                chosen = rng.sample(chosen, biggest)
            out = root / "crops" / split / gesture
            out.mkdir(parents=True, exist_ok=True)
            for image_path, n, box in chosen:
                image = Image.open(image_path).convert("RGB")
                for copy in range(3):
                    shift = (rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)) if copy else (0, 0)
                    scale = rng.uniform(0.85, 1.15) if copy else 1.0
                    area = data.crop_box(box, *image.size, shift=shift, scale=scale)
                    if area[2] - area[0] < 2 or area[3] - area[1] < 2:
                        continue
                    image.crop(area).resize((96, 96)).save(out / f"{image_path.stem}_{n}_{copy}.jpg",
                                                           quality=92)
            counts[f"{split}/{gesture}"] = len(list(out.glob("*.jpg")))
    return counts


def stage_testset(root: pathlib.Path, records: list[dict]) -> dict:
    """Hash every test file so later runs can prove they score the same images."""
    parts = {}
    for name in ("test_person", "test_hand"):
        folder = root / "testset" / "images" / name
        parts[name] = [{"file": p.name, "sha1": hashlib.sha1(p.read_bytes()).hexdigest()}
                       for p in sorted(folder.glob("*.jpg"))]
    hands = {r["image"].name: [{"label": label, "box": box} for label, box in r["hands"]]
             for r in records if r["split"] == "test"}
    (root / "testset" / "hands.json").write_text(json.dumps(hands))
    return {"version": 1, "parts": parts}


def preview(root: pathlib.Path, out: pathlib.Path) -> None:
    """Contact sheets of 50 HaGRID and 50 COCO training images with their boxes."""
    from PIL import Image, ImageDraw

    out.mkdir(parents=True, exist_ok=True)
    images = sorted((root / "yolo" / "images" / "train").glob("*.jpg"))
    for name, group in (("coco", [p for p in images if p.stem.isdigit()]),
                        ("hagrid", [p for p in images if not p.stem.isdigit()])):
        sheet = Image.new("RGB", (10 * 256, 5 * 256), "black")
        for i, path in enumerate(data.sample(group, 50)):
            image = Image.open(path).convert("RGB")
            draw = ImageDraw.Draw(image)
            label = path.parents[2] / "labels" / "train" / f"{path.stem}.txt"
            for line in label.read_text().split("\n"):
                if not line:
                    continue
                cls, x, y, w, h = map(float, line.split())
                W, H = image.size
                draw.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H],
                               outline="lime" if cls == 0 else "red", width=3)
            image.thumbnail((256, 256))
            sheet.paste(image, (i % 10 * 256, i // 10 * 256))
        sheet.save(out / f"{name}.jpg", quality=85)


def pack(folder: pathlib.Path, archive: pathlib.Path) -> None:
    with tarfile.open(archive, "w") as tar:
        tar.add(folder, arcname=folder.name)


def main() -> None:
    parser = cloud.add_run_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--scratch", type=pathlib.Path, default=pathlib.Path("/tmp/anu-data"))
    args = parser.parse_args()
    out = cloud.work_dir()
    cloud.record_commit(out)
    root = args.scratch / "build"
    shutil.rmtree(root, ignore_errors=True)  # labels are appended to, so start clean

    records = stage_hagrid(args, root)
    print(f"hagrid: {len(records)} images", flush=True)
    stage_coco(args, root)

    images = sorted((root / "yolo" / "images").rglob("*.jpg"))
    hagrid = [p for p in images if not p.stem.isdigit()]
    coco = [p for p in images if p.stem.isdigit()]
    filled = {"person_boxes_added_to_hagrid": fill("yolo11s.pt", hagrid, 0, classes=[0])}
    hands = download(HAND_WEIGHTS, args.scratch / "download" / "hands.pt")
    filled["hand_boxes_added_to_coco"] = fill(str(hands), coco, 1)

    crops = stage_crops(root, records)
    manifest = stage_testset(root, records)
    preview(root, out / "preview")

    stats = {"limit": args.limit, **filled, "crops": crops,
             "images": {s: len(list((root / "yolo" / "images" / s).glob("*.jpg")))
                        for s in ("train", "val")},
             "test": {k: len(v) for k, v in manifest["parts"].items()}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    (out / "test_manifest.json").write_text(json.dumps(manifest, indent=1))
    pack(root / "yolo", out / "data.tar")
    pack(root / "crops", out / "gesture_crops.tar")
    pack(root / "testset", out / "testset.tar")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
