"""Trains the MobileNetV2 gesture teacher (S0) on 96x96 hand crops.

Input is RGB in 0..1; ImageNet normalisation happens inside the model, so the browser
feeds plain pixels. Attach the data output.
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
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets
    from torchvision import transforms as T
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    class Normalised(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
            self.net.classifier[1] = nn.Linear(self.net.last_channel, len(data.GESTURES))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

    torch.manual_seed(0)
    out = cloud.work_dir()
    cloud.record_commit(out)
    cloud.unpack("gesture_crops.tar", SCRATCH)
    cloud.unpack("testset.tar", SCRATCH)

    augment = T.Compose([
        T.RandomResizedCrop(96, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),  # never vertical: thumbs up would become thumbs down
        T.RandomRotation(15), T.ColorJitter(0.3, 0.3, 0.3, 0.05),
        T.RandomApply([T.GaussianBlur(3)], p=0.2), T.ToTensor()])

    def folder(split, transform):
        found = datasets.ImageFolder(SCRATCH / "crops" / split, transform)
        # ImageFolder numbers classes alphabetically; use our order instead.
        found.target_transform = lambda i, names=found.classes: data.GESTURES.index(names[i])
        return found

    train, val = folder("train", augment), folder("val", T.ToTensor())
    if args.limit:
        train = Subset(train, data.sample(range(len(train)), args.limit))
    loaders = {name: DataLoader(ds, batch_size=256, shuffle=name == "train", num_workers=4,
                                pin_memory=True) for name, ds in (("train", train), ("val", val))}
    test = [(T.functional.to_tensor(image), label) for image, label in test_crops()]
    loaders["test"] = DataLoader(test, batch_size=256)

    model = Normalised().cuda()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.1)
    start, best = 0, 0.0
    if args.resume:
        state = torch.load(args.resume)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        start, best = state["epoch"], state["best"]

    @torch.no_grad()
    def confusion(loader):
        """Rows are the true gesture, columns the predicted one."""
        model.eval()
        table = torch.zeros(len(data.GESTURES), len(data.GESTURES), dtype=torch.long)
        for x, y in loader:
            for truth, guess in zip(y.tolist(), model(x.cuda()).argmax(1).tolist(), strict=True):
                table[truth, guess] += 1
        return table

    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        for x, y in loaders["train"]:
            optimiser.zero_grad()
            with torch.autocast("cuda"):
                loss = loss_of(model(x.cuda()), y.cuda())
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        schedule.step()
        table = confusion(loaders["val"])
        accuracy = (table.trace() / table.sum()).item()
        print(f"epoch {epoch}: loss {loss.item():.3f}, val accuracy {accuracy:.4f}", flush=True)
        if accuracy > best:
            best = accuracy
            cloud.atomic_save(out / "gesture_teacher_mnv2.pt",
                              lambda p: torch.save(model.state_dict(), p))
        state = {"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                 "schedule": schedule.state_dict(), "epoch": epoch, "best": best}
        cloud.atomic_save(out / "last.pt", lambda p, s=state: torch.save(s, p))

    model.load_state_dict(torch.load(out / "gesture_teacher_mnv2.pt"))
    table = confusion(loaders["test"])
    metrics = {"classes": data.GESTURES, "val_accuracy": round(best, 4),
               "test_accuracy": round((table.trace() / table.sum()).item(), 4),
               "test_crops": int(table.sum()), "test_confusion": table.tolist()}
    (out / "gesture_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics))
    torch.onnx.export(model.cpu().eval(), torch.zeros(1, 3, 96, 96),
                      str(out / "gesture_teacher_mnv2.onnx"), opset_version=13,
                      input_names=["input"], output_names=["logits"], dynamo=False)


if __name__ == "__main__":
    main()
