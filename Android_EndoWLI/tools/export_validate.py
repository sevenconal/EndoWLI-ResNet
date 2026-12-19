"""Export trained timm models and compare them to the original Python pipeline."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from torch.nn.functional import conv2d, interpolate

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(ROOT / "ResNet_Project" / "EndoWLI_v2"))
from grad_cam import explain
from image_files import iter_scans, open_rgb
from pipeline import Letterbox, letterbox_geometry, load_model, make_transform

CHECKPOINTS = {
    "resnet34": "resnet34_20261212T222322_673608Z",
    "resnet18": "resnet18_20261212T192814_668867Z",
    "resnet50": "resnet50_20261213T110513_276309Z",
}
ASSETS = PROJECT / "app" / "src" / "main" / "assets" / "models"
FIXTURES = PROJECT / "app" / "src" / "androidTest" / "assets" / "parity"
REPORT = PROJECT / "dogrulama"
EXPORT_CACHE = PROJECT / ".export-cache"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class ResNetWithGradCam(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        if model.global_pool.pool_type != "avg" or not isinstance(model.fc, torch.nn.Linear):
            raise ValueError("Grad-CAM export requires global average pooling and a linear head.")
        self.model = model

    def forward(self, image):
        features = self.model.forward_features(image)
        logits = self.model.forward_head(features)
        # d(logit_c)/d(feature_kij) is fc.weight[c,k] / (H * W) at every location.
        weights = self.model.fc.weight[:, :, None, None] / (features.shape[2] * features.shape[3])
        return logits, conv2d(features, weights).relu()


def cropped_heat(cam, image, size):
    left, top, width, height = letterbox_geometry(*image.size, size)
    enlarged = interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    cropped = enlarged[top:top + height, left:left + width]
    cropped = cropped - cropped.min()
    maximum = cropped.max().item()
    return (cropped / maximum if maximum > 0 else cropped).numpy()


def regression_cases(dataset, classes):
    FIXTURES.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    samples = {}
    for label in classes:
        scans = list(iter_scans(dataset / label))
        for source in sorted(rng.sample(scans, min(len(scans), 3))):
            asset = f"test-{len(samples) + 1:02}{source.suffix.lower()}"
            shutil.copyfile(source, FIXTURES / asset)
            samples[source] = (asset, source.relative_to(dataset).as_posix(), label)

    # Asymmetric RGB/alpha patterns cover both bicubic pass orders and all EXIF transforms.
    y, x = np.indices((803, 307))
    pixels = np.stack(((3*x + y) % 256, (x + 2*y) % 256, (x*y) % 256, (x+y) % 256), axis=-1)
    pattern = Image.fromarray(pixels.astype(np.uint8))
    for orientation in range(1, 9):
        asset = f"orientation-{orientation}.png"
        exif = Image.Exif()
        exif[274] = orientation
        path = FIXTURES / asset
        pattern.save(path, exif=exif)
        samples[path] = (asset, f"EXIF {orientation}", "")
    return samples


def compare(model_id):
    relative = Path("output_resnet") / "train" / CHECKPOINTS[model_id] / "best.pt"
    checkpoint_path = ROOT / relative
    model, checkpoint = load_model(checkpoint_path, torch.device("cpu"))
    classes, prep = checkpoint["classes"], checkpoint["preprocess"]
    assert checkpoint["model"] == model_id
    assert len(classes) == 4 and checkpoint["state_dict"]["fc.weight"].shape[0] == 4
    assert prep["image_size"] == 224 and prep["interpolation"] == "bicubic"
    assert all(p.dtype == torch.float32 for p in model.parameters())
    transform = make_transform(prep)
    letterbox = Letterbox(prep["image_size"], prep["interpolation"])

    model_file = ASSETS / f"{model_id}.onnx"
    temp_model = EXPORT_CACHE / f"{model_id}.onnx"
    dataset = ROOT / "Dataset_resnet" / "test"
    fixtures = regression_cases(dataset, classes)
    example = transform(open_rgb(next(iter(fixtures)))).unsqueeze(0)
    with torch.inference_mode():
        torch.onnx.export(
            ResNetWithGradCam(model).eval(), example, str(temp_model),
            input_names=["image"], output_names=["logits", "grad_cam"],
            opset_version=17, dynamo=False, external_data=False,
        )
    onnx.checker.check_model(str(temp_model))
    graph = onnx.load(str(temp_model), load_external_data=False).graph
    assert all(node.op_type != "Softmax" for node in graph.node)
    assert graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    for value, shape in [
        (graph.input[0], [1, 3, 224, 224]),
        (graph.output[0], [1, 4]),
        (graph.output[1], [1, 4, 7, 7]),
    ]:
        assert [dim.dim_value for dim in value.type.tensor_type.shape.dim] == shape
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(temp_model), options, providers=["CPUExecutionProvider"])
    rows, references = [], []
    paths = [(p, label) for label in classes for p in iter_scans(dataset / label)]
    with torch.inference_mode():
        for path, truth in paths + [(p, "") for p in fixtures if p.parent == FIXTURES]:
            image = open_rgb(path)
            tensor = transform(image).unsqueeze(0)
            py_logits = model(tensor)[0]
            output, cams = session.run(["logits", "grad_cam"], {"image": tensor.numpy()})
            ort_logits = torch.from_numpy(output[0])
            py_scores = py_logits.softmax(dim=0)
            ort_scores = ort_logits.softmax(dim=0)
            py_label, ort_label = classes[py_scores.argmax()], classes[ort_scores.argmax()]
            score_diff = (py_scores - ort_scores).abs().max().item()
            logit_diff = (py_logits - ort_logits).abs().max().item()
            if path in fixtures:
                asset, name, _ = fixtures[path]
                rgb_file = f"{model_id}-{asset}.rgb"
                (FIXTURES / rgb_file).write_bytes(letterbox(image).tobytes())
                target = int(py_scores.argmax())
                with torch.inference_mode(False), torch.enable_grad():
                    grad_input = tensor.clone().requires_grad_()
                    from_autograd, _, _, _ = explain(model, grad_input, image.size, prep, target)
                crop = cropped_heat(torch.from_numpy(cams[:, target:target + 1]), image, prep["image_size"])
                restored = np.asarray(Image.fromarray(crop).resize(image.size, Image.Resampling.BILINEAR))
                heat_diff = float(np.abs(from_autograd - restored).max())
                if heat_diff > 1e-3:
                    raise RuntimeError(f"{path}: Grad-CAM diverged from Python autograd ({heat_diff=}).")
                heat_file = f"{model_id}-{asset}.heat"
                (FIXTURES / heat_file).write_bytes(crop.astype("<f4").tobytes())
                references.append({
                    "asset": asset, "image": name, "expected_rgb": rgb_file,
                    "expected_heat": heat_file, "grad_cam_autograd_diff": heat_diff,
                    "true_label": truth, "python_label": py_label,
                    "python_scores": py_scores.tolist(), "python_logits": py_logits.tolist(),
                })
            if truth:
                rows.append({
                    "image": path.relative_to(dataset).as_posix(), "true_label": truth,
                    "python_label": py_label, "onnx_label": ort_label,
                    "max_score_diff": score_diff, "max_logit_diff": logit_diff,
                    **{f"python_{c}": float(p) for c, p in zip(classes, py_scores)},
                    **{f"onnx_{c}": float(p) for c, p in zip(classes, ort_scores)},
                })
            if py_label != ort_label or score_diff > 1e-4 or logit_diff > 1e-3:
                raise RuntimeError(f"{path}: Python and ONNX diverged ({logit_diff=}, {score_diff=}).")

    del session
    temp_model.replace(model_file)
    with (REPORT / f"{model_id}_python_onnx.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "id": model_id, "name": model_id.replace("resnet", "ResNet"), "classes": classes,
        **prep, "onnx_file": model_file.name, "checkpoint": relative.as_posix(),
        "checkpoint_sha256": sha256(checkpoint_path), "onnx_sha256": sha256(model_file),
        "best_epoch": checkpoint["best_epoch"],
    }
    write_json(ASSETS / f"{model_id}.json", meta)
    write_json(FIXTURES / f"{model_id}.json", references)
    summary = {
        "images": len(rows),
        "top1_agreement": sum(row["python_label"] == row["onnx_label"] for row in rows),
        "max_score_diff": max(row["max_score_diff"] for row in rows),
        "max_logit_diff": max(row["max_logit_diff"] for row in rows),
        "python_accuracy": sum(row["python_label"] == row["true_label"] for row in rows) / len(rows),
        "grad_cam_images": len(references),
        "grad_cam_max_autograd_diff": max(row["grad_cam_autograd_diff"] for row in references),
    }
    write_json(REPORT / f"{model_id}_python_onnx.json", summary)
    print(model_id, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("models", nargs="+", choices=list(CHECKPOINTS))
    args = cli.parse_args()
    torch.set_num_threads(4)
    ASSETS.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    EXPORT_CACHE.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        compare(name)
