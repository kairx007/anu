"""Exports the pretrained FastestDet weights to ONNX at a smaller input size."""

import pathlib
import sys

import torch

repo = pathlib.Path("ml/third_party/FastestDet").resolve()
sys.path.insert(0, str(repo))
from module.detector import Detector

size, out = int(sys.argv[1]), sys.argv[2]
net = Detector(80, True)
net.load_state_dict(torch.load(next((repo / "weights").glob("*.pth")), map_location="cpu"))
torch.onnx.export(net.eval(), torch.zeros(1, 3, size, size), out, opset_version=11, dynamo=False)
