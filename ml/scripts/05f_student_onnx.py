"""Exports our two-class detector to ONNX at a given input size."""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path("ml/third_party/FastestDet").resolve()))
from module.detector import Detector

size, out = int(sys.argv[1]), sys.argv[2]
net = Detector(2, True)
net.load_state_dict(torch.load("ml/models/student_288.pt", map_location="cpu"))
torch.onnx.export(net.eval(), torch.zeros(1, 3, size, size), out, opset_version=11, dynamo=False)
