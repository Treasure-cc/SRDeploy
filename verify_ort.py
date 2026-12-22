"""Compare an exported ESRGAN-PSNR x4 ONNX graph with raw PyTorch tensors.

Usage: python verify_ort.py end2end.onnx lr.npy reference.npy
Save the exact generator input and output (eval mode, before clipping or
quantization) with np.save(path, tensor.detach().cpu().numpy()).
Requires numpy and onnxruntime. Exit 0 for agreement, 1 for numerical
mismatch, 2 for invalid inputs or runtime errors.
"""
import argparse
import json
import math

import numpy as np


def check_tensor(name, tensor, shape=None):
    if not isinstance(tensor, np.ndarray) or tensor.dtype != np.float32:
        raise ValueError(f"{name}: expected a float32 array")
    if tensor.ndim != 4 or tensor.shape[:2] != (1, 3) or not tensor.size:
        raise ValueError(f"{name}: expected nonempty [1,3,H,W], got {tensor.shape}")
    if shape is not None and tensor.shape != shape:
        raise ValueError(f"{name}: expected {shape}, got {tensor.shape}")
    if not np.isfinite(tensor).all():
        raise ValueError(f"{name}: non-finite values")


def verify(session, lr, reference, atol=1e-4, rtol=1e-4):
    if any(not math.isfinite(v) or v < 0 for v in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    check_tensor("input", lr)
    shape = (1, 3, lr.shape[2] * 4, lr.shape[3] * 4)
    check_tensor("reference", reference, shape)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("expected one input and one output")
    actual, = session.run([outputs[0].name], {inputs[0].name: np.ascontiguousarray(lr)})
    check_tensor("output", actual, shape)

    # Promote before subtraction and squaring to avoid float32 overflow.
    ref = reference.astype(np.float64)
    error = np.abs(actual - ref)
    failures = int(np.count_nonzero(error > atol + rtol * np.abs(ref)))
    return dict(shape=shape, mae=float(error.mean()), max_abs=float(error.max()),
                rmse=float(np.sqrt(np.mean(error ** 2))), mismatches=failures,
                atol=atol, rtol=rtol, passed=failures == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("lr")
    parser.add_argument("reference")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    try:
        import onnxruntime as ort
        lr = np.load(args.lr, allow_pickle=False)
        ref = np.load(args.reference, allow_pickle=False)
        session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
        report = verify(session, lr, ref, args.atol, args.rtol)
    except Exception as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
