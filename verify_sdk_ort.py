"""Linux: python verify_sdk_ort.py ./build/sdk_smoke MODEL_DIR models/esrgan.onnx

Use the same RGB FP32 generator as the CPU SDK package. Compares the two
32x24 probes after clipping and rounding to BGR8. This complements the raw
tensor test in verify_ort.py. A difference of one intensity level is allowed.
"""
import argparse
import subprocess
import sys

import numpy as np
import onnxruntime as ort


def references(model):
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError("expected one input and one output")
    name = session.get_inputs()[0].name
    y, x = np.indices((24, 32))
    rgb = np.stack((4*(x+y), 10*y, 7*x)).astype(np.float32)[None]
    frames = []
    for probe in (rgb, 255 - rgb):
        out, = session.run(None, {name: probe / 255})
        if out.shape != (1, 3, 96, 128) or out.dtype != np.float32:
            raise ValueError(f"expected FP32 x4 output, got {out.shape} {out.dtype}")
        if not np.isfinite(out).all():
            raise ValueError("non-finite generator output")
        bgr = out[0, ::-1].transpose(1, 2, 0)
        frames.append(np.rint(np.clip(bgr, 0, 1)*255).astype(np.uint8).tobytes())
    return b"".join(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("package")
    parser.add_argument("model")
    args = parser.parse_args()
    try:
        result = subprocess.run([args.binary, args.package, "--reference-stdin"],
                                input=references(args.model), timeout=120)
        return result.returncode if result.returncode >= 0 else 2
    except Exception as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
