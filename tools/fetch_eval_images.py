"""Download the Food-101 images listed in an id file (e.g. eval/sample200.txt) from Kaggle, one file at a time,
so tools/eval_predict.py can run the grader-style /predict check locally. Uses only the Kaggle CLI (no GPU).
Usage: python tools/fetch_eval_images.py eval/sample200.txt eval/images [workers]
Skips images that are already present; safe to re-run after an interruption."""
import shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET = "dansbecker/food-101"
PREFIX = "food-101/food-101/images"          # path of the images inside the Kaggle dataset

ids_file, img_dir = Path(sys.argv[1]), Path(sys.argv[2])
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ids = [l.strip() for l in ids_file.read_text().splitlines() if l.strip()]
missing = [i for i in ids if not (img_dir / f"{i}.jpg").is_file()]
print(f"{len(ids)} ids, {len(ids) - len(missing)} present, {len(missing)} to download", flush=True)


def fetch(iid):
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(3):
            subprocess.run(["kaggle", "datasets", "download", DATASET, "-f", f"{PREFIX}/{iid}.jpg", "-p", tmp, "-q"],
                           capture_output=True, text=True)
            got = [p for p in Path(tmp).rglob("*.jpg") if p.name == f"{iid.split('/')[1]}.jpg"]
            if got and got[0].stat().st_size > 0:
                dst = img_dir / f"{iid}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(got[0]), dst)
                return iid, True
    return iid, False


failed = []
with ThreadPoolExecutor(workers) as ex:
    for n, (iid, ok) in enumerate(ex.map(fetch, missing), 1):
        if not ok:
            failed.append(iid)
        if n % 20 == 0 or n == len(missing):
            print(f"{n}/{len(missing)} done, {len(failed)} failed", flush=True)
have = sum((img_dir / f"{i}.jpg").is_file() for i in ids)
print(f"present: {have}/{len(ids)}" + (f"; failed: {failed}" if failed else ""))
sys.exit(0 if have == len(ids) else 1)
