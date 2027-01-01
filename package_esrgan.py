"""Package export_esrgan.py's standalone RGB graph for MMDeploy 1.3.1 CPU."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import onnx

from verify_sdk_ort import references


def package(graph, target):
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)
        model = stage / "end2end.onnx"
        shutil.copyfile(graph, model)
        net = onnx.load(model, load_external_data=False)
        if any(onnx.external_data_helper.uses_external_data(t) for t in net.graph.initializer):
            raise ValueError("expected a standalone ONNX file")
        if ([v.name for v in net.graph.input] != ["lr"] or
                [v.name for v in net.graph.output] != ["sr"]):
            raise ValueError("expected lr -> sr from export_esrgan.py")
        onnx.checker.check_model(net)
        del net
        raw = references(model)
        if raw[:len(raw)//2] == raw[len(raw)//2:]:
            raise ValueError("constant reference output")
        deploy = dict(version="1.3.1", task="Restorer", models=[
            dict(name="esrgan", net=model.name, weights="", backend="onnxruntime",
                 precision="FP32", batch_size=1, dynamic_shape=True)])
        tasks = [
            dict(type="Task", name="preprocess", module="Transform",
                 input=["img"], output=["prep_output"], transforms=[
                     dict(type="LoadImageFromFile", color_type="color"),
                     dict(type="Normalize", mean=[0]*3, std=[255]*3, to_rgb=True),
                     dict(type="ImageToTensor", keys=["img"]),
                     dict(type="Collect", keys=["img"], meta_keys=["img_shape"])]),
            dict(type="Task", name="esrgan", module="Net", is_batched=False,
                 input=["prep_output"], output=["infer_output"],
                 input_map={"img": "lr"}, output_map={"output": "sr"}),
            dict(type="Task", name="postprocess", module="mmedit",
                 component="TensorToImg", params={}, input=["infer_output"],
                 output=["post_output"])]
        pipeline = dict(pipeline=dict(input=["img"], output=["post_output"], tasks=tasks))
        for name, obj in (("deploy", deploy), ("pipeline", pipeline)):
            (stage / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
        stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    package(args.graph, args.target)
