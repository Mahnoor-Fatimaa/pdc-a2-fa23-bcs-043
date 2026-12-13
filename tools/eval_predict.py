"""Grader-style check: GET /accuracy, then POST test.txt images to /predict and compare with the labels.
Usage: python tools/eval_predict.py <base url> <list of image ids> <images dir>
Standard library only."""
import json, sys, uuid, urllib.request
from pathlib import Path

base, list_file, img_dir = sys.argv[1].rstrip("/"), Path(sys.argv[2]), Path(sys.argv[3])
acc = json.load(urllib.request.urlopen(base + "/accuracy", timeout=20))
print("GET /accuracy ->", json.dumps(acc))
need = {"accuracy": float, "model_version": str, "trained_on_batch": str, "gpus": int,
        "train_minutes": float, "student_id": str}
for k, t in need.items():
    assert k in acc and isinstance(acc[k], t), f"/accuracy field {k} missing or not {t.__name__}"

ids = [l.strip() for l in list_file.read_text().splitlines() if l.strip()]
correct = done = 0
for iid in ids:
    p = img_dir / f"{iid}.jpg"
    if not p.is_file():
        continue
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{p.name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + p.read_bytes() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(base + "/predict", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    r = json.load(urllib.request.urlopen(req, timeout=60))
    assert set(r) >= {"label", "confidence"}, r
    done += 1
    correct += r["label"] == iid.split("/")[0]
    if done == 1:
        print("POST /predict ->", json.dumps(r), "(true:", iid.split("/")[0] + ")")
pa = correct / max(1, done)
print(f"/predict top-1 on {done} test.txt images: {pa:.4f}; reported accuracy {acc['accuracy']:.4f}; "
      f"gap {abs(pa - acc['accuracy']) * 100:.1f} pp")
print("GRADER CRITERIA:", "PASS" if (done >= 200 and pa >= 0.65 and abs(pa - acc["accuracy"]) <= 0.08) else "FAIL")
