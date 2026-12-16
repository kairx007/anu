"""Exports the pretrained FastestDet weights to ONNX with a cheaper channel shuffle.

The original shuffle converts to many GatherV2 copies, half of the detector's time in TF.js.
Taking every second channel gives the same numbers with a strided slice. Weights are unchanged.
"""

import pathlib
import sys

import torch

repo = pathlib.Path("ml/third_party/FastestDet").resolve()
sys.path.insert(0, str(repo))
from module.detector import Detector
from module.shufflenetv2 import ShuffleV2Block

size, out = int(sys.argv[1]), sys.argv[2]
net = Detector(80, True)
net.load_state_dict(torch.load(next((repo / "weights").glob("*.pth")), map_location="cpu"))
net.eval()

sample = torch.rand(1, 3, size, size)
with torch.no_grad():
    before = net(sample)
ShuffleV2Block.channel_shuffle = lambda self, x: (x[:, 0::2], x[:, 1::2])
with torch.no_grad():
    assert torch.equal(net(sample), before), "the new shuffle changed the output"

torch.onnx.export(net, sample, out, opset_version=11, dynamo=False)
