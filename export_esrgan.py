"""Export OpenMMLab ESRGAN-PSNR x4 to raw ONNX and check CPU FP32 parity.

Reference architecture: MMagic 1.2.0 configs/esrgan/esrgan_psnr-x4c64b23g32_1xb16-1000k_div2k.py
The output is a generator graph, without SDK preprocessing or postprocessing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import onnx
import onnxruntime as ort
import torch
from torch import nn
import torch.nn.functional as F

from verify_ort import verify

SHA256 = "bf5c993cf5b24fa44d83200a5c00232254686a0384d37d554ae817e7009b139a"


def conv(cin, cout):
    return nn.Conv2d(cin, cout, kernel_size=3, padding=1)


class DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i+1}", conv(64 + i * 32, 32 if i < 4 else 64))

    def forward(self, x):
        features = x
        for layer in (self.conv1, self.conv2, self.conv3, self.conv4):
            growth = F.leaky_relu(layer(features), 0.2)
            features = torch.cat((features, growth), dim=1)
        return x + 0.2 * self.conv5(features)


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = conv(3, 64)
        self.body = nn.Sequential(*(RRDB() for _ in range(23)))
        self.conv_body = conv(64, 64)
        self.conv_up1, self.conv_up2 = conv(64, 64), conv(64, 64)
        self.conv_hr, self.conv_last = conv(64, 64), conv(64, 3)

    def forward(self, x):
        first = self.conv_first(x)
        y = first + self.conv_body(self.body(first))
        for layer in (self.conv_up1, self.conv_up2):
            y = F.leaky_relu(layer(F.interpolate(y, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(y), 0.2))


def load_generator(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("expected the OpenMMLab bf5c993c checkpoint")
        stream.seek(0)
        data = torch.load(stream, map_location="cpu", weights_only=True)
    state = data.get("state_dict", data)
    net = Generator()
    net.load_state_dict({k.removeprefix("generator."): v for k, v in state.items()},
                        strict=True)
    return net.eval()


@torch.no_grad()
def export(checkpoint, output):
    net = load_generator(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(42)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        graph = Path(temp) / "generator.onnx"
        torch.onnx.export(
            net, torch.rand(1, 3, 16, 16, generator=rng), str(graph),
            input_names=["lr"], output_names=["sr"], opset_version=17, dynamo=False,
            dynamic_axes={"lr": {2: "h", 3: "w"}, "sr": {2: "out_h", 3: "out_w"}},
        )
        onnx.checker.check_model(str(graph))
        session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
        for h, w in [(8, 13), (17, 11), (32, 32)]:
            x = torch.rand(1, 3, h, w, generator=rng)
            report = verify(session, x.numpy(), net(x).numpy())
            print(json.dumps({"input_hw": [h, w], **report}, allow_nan=False))
            if not report["passed"]:
                raise RuntimeError("FP32 parity failed")
        del session
        # Publish only after validation. Hard links fail if the output already exists.
        output.hardlink_to(graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".onnx" or args.output.exists():
        parser.error("choose a new .onnx output path")
    torch.set_num_threads(1)
    export(args.checkpoint, args.output)
