"""Trains a tiny gesture CNN, distilled from the MobileNetV2 teacher.

Input is RGB in 0..1 and the output is logits, as the teacher. Attach the data and teacher outputs.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from tinyvision import cloud, data

SCRATCH = pathlib.Path("/tmp/anu-data")


def test_crops():
    """(crop, class index) for the hands of people never used in training."""
    from PIL import Image

    hands = json.loads((SCRATCH / "testset/hands.json").read_text())
    for name, entries in sorted(hands.items()):
        image = Image.open(SCRATCH / "testset/images/test_hand" / name).convert("RGB")
        for hand in entries:
            gesture = data.TO_GESTURE.get(hand["label"])
            if gesture:
                area = data.crop_box(hand["box"], *image.size)
                yield image.crop(area).resize((96, 96)), data.GESTURES.index(gesture)


def main() -> None:
    parser = cloud.add_run_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets
    from torchvision import transforms as T
    from torchvision.models import mobilenet_v2

    classes = len(data.GESTURES)

    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = mobilenet_v2()
            self.net.classifier[1] = nn.Linear(self.net.last_channel, classes)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

    def conv(into, out, kernel, stride=1, groups=1):
        return nn.Sequential(nn.Conv2d(into, out, kernel, stride, kernel // 2, groups=groups,
                                       bias=False), nn.BatchNorm2d(out), nn.ReLU())

    def separable(into, out, stride):
        return nn.Sequential(conv(into, into, 3, stride, into), conv(into, out, 1))

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                conv(3, 16, 3, 2), separable(16, 32, 1), separable(32, 64, 2),
                separable(64, 64, 1), separable(64, 128, 2), separable(128, 128, 1),
                separable(128, 160, 2))
            self.head = nn.Linear(160, classes)

        def forward(self, x):
            return self.head(self.features(x * 2 - 1).mean((2, 3)))

    torch.manual_seed(0)
    out = cloud.work_dir()
    cloud.record_commit(out)
    cloud.unpack("gesture_crops.tar", SCRATCH)
    cloud.unpack("testset.tar", SCRATCH)

    augment = T.Compose([
        T.RandomResizedCrop(96, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
        T.RandomHorizontalFlip(),  # never vertical: thumbs up would become thumbs down
        T.RandomRotation(20), T.ColorJitter(0.4, 0.4, 0.4, 0.05),
        T.RandomApply([T.GaussianBlur(3)], p=0.3), T.ToTensor()])

    def folder(split, transform):
        found = datasets.ImageFolder(SCRATCH / "crops" / split, transform)
        found.target_transform = lambda i, names=found.classes: data.GESTURES.index(names[i])
        return found

    train, val = folder("train", augment), folder("val", T.ToTensor())
    if args.limit:
        train = Subset(train, data.sample(range(len(train)), args.limit))
    loaders = {name: DataLoader(ds, batch_size=256, shuffle=name == "train", num_workers=4,
                                pin_memory=True, drop_last=name == "train")
               for name, ds in (("train", train), ("val", val))}
    loaders["test"] = DataLoader([(T.functional.to_tensor(i), y) for i, y in test_crops()],
                                 batch_size=256)

    teacher = Teacher().cuda().eval()
    teacher.load_state_dict(torch.load(
        next(pathlib.Path("/kaggle/input").rglob("gesture_teacher_mnv2.pt"))))
    model = Tiny().cuda()
    weights = sum(p.numel() for p in model.parameters())
    print(f"student weights: {weights}", flush=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, epochs=args.epochs,
                                                   steps_per_epoch=len(loaders["train"]))

    @torch.no_grad()
    def confusion(loader):
        """Rows are the true gesture, columns the predicted one."""
        model.eval()
        table = torch.zeros(classes, classes, dtype=torch.long)
        for x, y in loader:
            for truth, guess in zip(y.tolist(), model(x.cuda()).argmax(1).tolist(), strict=True):
                table[truth, guess] += 1
        return table

    best, temperature = 0.0, 3.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in loaders["train"]:
            x, y = x.cuda(), y.cuda()
            with torch.no_grad():
                soft = F.softmax(teacher(x) / temperature, 1)
            logits = model(x)
            distil = F.kl_div(F.log_softmax(logits / temperature, 1), soft, reduction="batchmean")
            loss = 0.7 * distil * temperature**2 + 0.3 * F.cross_entropy(logits, y)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        table = confusion(loaders["val"])
        accuracy = (table.trace() / table.sum()).item()
        print(f"epoch {epoch}: loss {loss.item():.3f}, val accuracy {accuracy:.4f}", flush=True)
        if accuracy > best:
            best = accuracy
            cloud.atomic_save(out / "gesture_student.pt",
                              lambda p: torch.save(model.state_dict(), p))

    model.load_state_dict(torch.load(out / "gesture_student.pt"))
    table = confusion(loaders["test"])
    metrics = {"classes": data.GESTURES, "weights": weights, "val_accuracy": round(best, 4),
               "test_accuracy": round((table.trace() / table.sum()).item(), 4),
               "test_crops": int(table.sum()), "test_confusion": table.tolist()}
    (out / "gesture_student_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics))
    torch.onnx.export(model.cpu().eval(), torch.zeros(1, 3, 96, 96),
                      str(out / "gesture_student.onnx"), opset_version=13,
                      input_names=["input"], output_names=["logits"], dynamo=False)


if __name__ == "__main__":
    main()
