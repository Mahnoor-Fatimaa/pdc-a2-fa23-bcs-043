"""Food-101 classifier REST service (PDC Assignment 2, FA23-BCS-043).

GET  /accuracy -> the six required fields, read from model/metrics.json (written by kaggle/train.py)
POST /predict  -> multipart file field "image" -> {"label": ..., "confidence": ...}

Preprocessing is identical to the test-set evaluation in kaggle/train.py
(JPEG draft decode -> Resize(resize) -> CenterCrop(img_size) -> ImageNet normalisation).
"""
import asyncio
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
ACCURACY_FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, int(os.environ.get("TORCH_THREADS", os.cpu_count() or 1))))


def build_model(arch, num_classes):
    if arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch.startswith("efficientnet_b"):
        m = getattr(models, arch)(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"unknown arch {arch}")
    return m


def load_rgb(src, resize):
    """Same decode as kaggle/train.py:load_rgb."""
    img = Image.open(src)
    img.draft("RGB", (resize, resize))
    return img.convert("RGB")


ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
CLASSES = list(ckpt["classes"])
RESIZE = int(ckpt["resize"])
MODEL = build_model(ckpt["arch"], len(CLASSES))
MODEL.load_state_dict(ckpt["state_dict"])
MODEL.eval()
TF = transforms.Compose([
    transforms.Resize(RESIZE),
    transforms.CenterCrop(int(ckpt["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(ckpt["mean"], ckpt["std"]),
])
METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
del ckpt

app = FastAPI(title="Food-101 classifier - FA23-BCS-043")


@app.get("/")
def root():
    return {"service": "food101-classifier", "student_id": METRICS.get("student_id"),
            "endpoints": ["GET /accuracy", "POST /predict (multipart field 'image')"]}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": METRICS.get("model_version")}


@app.get("/accuracy")
def accuracy():
    out = {k: METRICS.get(k) for k in ACCURACY_FIELDS}
    out["accuracy"] = float(out["accuracy"])
    out["gpus"] = int(out["gpus"])
    out["train_minutes"] = float(out["train_minutes"])
    return out


def classify(data: bytes):
    try:
        x = TF(load_rgb(io.BytesIO(data), RESIZE)).unsqueeze(0)
    except (UnidentifiedImageError, OSError, ValueError):
        return None
    with torch.inference_mode():
        probs = torch.softmax(MODEL(x)[0].float(), dim=0)
    conf, idx = probs.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}


# All inference runs on ONE long-lived thread: PyTorch keeps per-thread CPU state (~3 MB) for every
# thread that runs the model, so spreading requests over a thread pool makes memory grow.
INFER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    result = await asyncio.get_running_loop().run_in_executor(INFER, classify, data)
    if result is None:
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    return result
