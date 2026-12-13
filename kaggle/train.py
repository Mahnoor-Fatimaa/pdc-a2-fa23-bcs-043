"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-043). Runs as a Kaggle script on GPU T4 x2.

Two modes, chosen automatically:
  * FULL    (no model.pt in the checkpoint dataset): ImageNet-pretrained ResNet-50, fine-tuned on all
              of train.txt for EPOCHS epochs. Epoch 1 runs on 1 GPU, the rest on all GPUs
              (DataParallel), which gives the 1-GPU vs 2-GPU epoch time for the report.
  * RETRAIN (checkpoint dataset has model.pt): load it and train RETRAIN_EPOCHS more epochs on the
              new batch rows (label taken from the CSV's label column) + RETRAIN_EXTRA random
              train.txt images.
Both modes finish with top-1 accuracy on test.txt and write /kaggle/working/model.pt + metrics.json.

The train/test split is rebuilt here with exactly the same algorithm as split.py, because
`kaggle kernels push` uploads only this one file.
"""
import copy, csv, json, math, os, random, subprocess, sys, time
from pathlib import Path

T0 = time.time()

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# --------------------------------------------------------------------------------------------
# Set by Jenkins (jenkins/build.sh rewrites these two lines before `kaggle kernels push`).
RUN_ID = "manual"
EXPECTED_BATCH = ""
# --------------------------------------------------------------------------------------------

STUDENT_ID = "FA23-BCS-043"
SEED = 966135894            # from config/FA23-BCS-043.json
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2

ARCH = "resnet50"
IMG_SIZE = int(os.environ.get("PDC_IMG_SIZE", 224))   # crop fed to the network
RESIZE = int(os.environ.get("PDC_RESIZE", 256))       # eval resize (shorter side) before centre crop
BATCH_SIZE = 128            # global batch (split across GPUs by DataParallel)
EPOCHS = 16                 # first run: 15-20 required
LR = 0.02                   # SGD, ~0.01 per 64 images
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
EVAL_EVERY = 8              # extra mid-run test evaluation (logged only); final eval always runs
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000
RETRAIN_LR = 0.002

# Smoke mode: tiny subsets, for testing the pipeline cheaply. NEVER deploy a smoke model.
SMOKE = os.environ.get("PDC_SMOKE", "0") == "1"
PRETRAINED = os.environ.get("PDC_PRETRAINED", "1") == "1"

INPUT = Path(os.environ.get("PDC_INPUT_DIR", "/kaggle/input"))
OUT = Path(os.environ.get("PDC_OUTPUT_DIR", "/kaggle/working"))
CKPT_SLUG = "food101-ckpt-fa23-bcs-043"
BATCH_SLUG = "food101-batches-fa23-bcs-043"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.2f} min]", *a, flush=True)


# ------------------------------------------------------------------------------ data discovery
def find_food_root():
    """Directory under /kaggle/input that holds meta/classes.txt and images/ (layout may be nested)."""
    for root, dirs, _ in os.walk(INPUT):
        dirs.sort()
        r = Path(root)
        if (r / "meta" / "classes.txt").is_file() and (r / "images").is_dir():
            return r
        dirs[:] = [d for d in dirs if d != "images"]
    for root, dirs, files in os.walk(INPUT):   # help debugging if the layout is unexpected
        depth = Path(root).relative_to(INPUT).parts
        if len(depth) > 3:
            dirs[:] = []
            continue
        log("  input:", root, sorted(dirs)[:10], sorted(files)[:10])
    raise SystemExit("Food-101 (meta/classes.txt + images/) not found under " + str(INPUT))


def find_files(name_pred, food_root):
    """Files under /kaggle/input outside the Food-101 folder whose name matches name_pred."""
    hits = []
    for root, dirs, files in os.walk(INPUT):
        dirs.sort()
        r = Path(root)
        if r == food_root:
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d != "images"]
        hits += [r / f for f in sorted(files) if name_pred(f)]
    return hits


def split(seed, food_dir, tr=0.70, te=0.20):
    """Identical to split.py (Appendix A)."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ------------------------------------------------------------------------------ images
def load_rgb(src, resize=RESIZE):
    """Decode a JPEG. draft() lets libjpeg decode at reduced scale (never below `resize`), which
    is much cheaper on Kaggle's 4 CPU cores. app/main.py uses this exact function."""
    img = Image.open(src)
    img.draft("RGB", (resize, resize))
    return img.convert("RGB")


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.30, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.PILToTensor(),            # uint8; normalised on the GPU (cheaper on CPU + PCIe)
])
EVAL_TF = transforms.Compose([
    transforms.Resize(RESIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.PILToTensor(),
])


class FoodDS(Dataset):
    def __init__(self, img_dir, items, tf):
        self.img_dir, self.items, self.tf = img_dir, items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        return self.tf(load_rgb(self.img_dir / f"{iid}.jpg")), y


def make_loader(img_dir, items, train):
    workers = max(2, os.cpu_count() or 2)
    return DataLoader(
        FoodDS(img_dir, items, TRAIN_TF if train else EVAL_TF),
        batch_size=BATCH_SIZE if train else 256, shuffle=train, drop_last=train,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=True, prefetch_factor=4,
    )


# ------------------------------------------------------------------------------ model
def build_model(arch, num_classes, pretrained):
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch.startswith("efficientnet_b"):
        m = getattr(models, arch)(weights="DEFAULT" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(arch)
    return m


def unwrap(m):
    return m.module if isinstance(m, nn.DataParallel) else m


class Trainer:
    def __init__(self):
        self.cuda = torch.cuda.is_available()
        self.dev = torch.device("cuda:0" if self.cuda else "cpu")
        self.ngpu = torch.cuda.device_count() if self.cuda else 0
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1) * 255
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cuda)

    def prep(self, x):
        x = x.to(self.dev, non_blocking=True).float()
        return ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)

    def autocast(self):
        return torch.autocast(device_type=self.dev.type, dtype=torch.float16, enabled=self.cuda)

    def train_epoch(self, model, loader, opt, sched, crit, tag):
        model.train()
        t, seen, n = time.time(), 0, len(loader)
        for i, (x, y) in enumerate(loader):
            x, y = self.prep(x), y.to(self.dev, non_blocking=True)
            with self.autocast():
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.step(opt)
            self.scaler.update()
            sched.step()
            seen += y.numel()
            if i % 100 == 0 or i == n - 1:
                log(f"  {tag} it {i + 1}/{n} loss {loss.item():.3f} lr {opt.param_groups[0]['lr']:.4f} "
                    f"{seen / (time.time() - t):.0f} img/s")
        if self.cuda:
            torch.cuda.synchronize()
        return time.time() - t

    @torch.no_grad()
    def evaluate(self, model, loader):
        model.eval()
        correct = total = 0
        for x, y in loader:
            with self.autocast():
                pred = model(self.prep(x)).argmax(1).cpu()
            correct += (pred == y).sum().item()
            total += y.numel()
        return correct / max(1, total), total

    def gpu_benchmark(self, base, iters=20):
        """Pure GPU throughput (random tensors, no data loading) on 1 GPU and on all GPUs."""
        res = {}
        if not self.cuda:
            return res
        for n in sorted({1, self.ngpu}):
            m = copy.deepcopy(base).to(self.dev).to(memory_format=torch.channels_last)
            if n > 1:
                m = nn.DataParallel(m, device_ids=list(range(n)))
            m.train()
            x = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE, device=self.dev).contiguous(
                memory_format=torch.channels_last)
            y = torch.randint(0, 101, (BATCH_SIZE,), device=self.dev)
            for k in range(iters + 5):
                if k == 5:
                    torch.cuda.synchronize(); t = time.time()
                with self.autocast():
                    loss = nn.functional.cross_entropy(m(x), y)
                loss.backward()
                for p in m.parameters():
                    p.grad = None
            torch.cuda.synchronize()
            res[f"{n}gpu_img_per_s"] = round(iters * BATCH_SIZE / (time.time() - t), 1)
            log(f"GPU-only benchmark, {n} GPU(s): {res[f'{n}gpu_img_per_s']} img/s")
            del m, x, y
            torch.cuda.empty_cache()
        if len(res) == 2:
            res["speedup"] = round(res[f"{self.ngpu}gpu_img_per_s"] / res["1gpu_img_per_s"], 2)
        return res


def make_opt(model, lr, total_iters, warmup):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True,
                          weight_decay=WEIGHT_DECAY)

    def f(i):
        if i < warmup:
            return (i + 1) / warmup
        p = min(1.0, (i - warmup) / max(1, total_iters - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


# ------------------------------------------------------------------------------ main
def main():
    log(f"run_id={RUN_ID} expected_batch={EXPECTED_BATCH or '-'} smoke={SMOKE} python={sys.version.split()[0]} "
        f"torch={torch.__version__}")
    tr = Trainer()
    names = [torch.cuda.get_device_name(i) for i in range(tr.ngpu)]
    log(f"GPU count: {tr.ngpu} {names}")
    try:
        log(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip())
    except Exception:
        pass
    if tr.ngpu < 2:
        log("WARNING: fewer than 2 GPUs visible - expected Kaggle 'GPU T4 x2'")
    torch.backends.cudnn.benchmark = True

    food = find_food_root()
    img_dir = food / "images"
    log("Food-101 root:", food)
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)}")
    if not SMOKE:
        assert len(train_ids) == 70700 and len(test_ids) == 20200, "unexpected split size"

    ckpts = find_files(lambda f: f == "model.pt", food)
    ckpts.sort(key=lambda p: (CKPT_SLUG not in str(p), str(p)))
    mode = "retrain" if ckpts else "full"
    log("mode:", mode, "| checkpoint:", ckpts[0] if ckpts else None)
    if mode == "full" and EXPECTED_BATCH:
        raise SystemExit("Jenkins run but the checkpoint dataset has no model.pt: do the first full "
                         "training manually first (it takes longer than the 40-minute build timeout).")

    if SMOKE:   # tiny, but still every class
        rng = random.Random(0)
        train_ids = rng.sample(train_ids, 2020)
        test_ids = rng.sample(test_ids, 1010)

    if mode == "full":
        classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
        cidx = {c: i for i, c in enumerate(classes)}
        model = build_model(ARCH, len(classes), PRETRAINED)
        prev, batch_name, history = None, "none", []
        items = [(iid, cidx[iid.split("/")[0]]) for iid in train_ids]
        epochs, lr, warmup_epochs = (2 if SMOKE else EPOCHS), LR, 1
    else:
        ck = torch.load(ckpts[0], map_location="cpu", weights_only=True)
        classes = list(ck["classes"])
        cidx = {c: i for i, c in enumerate(classes)}
        model = build_model(ck["arch"], len(classes), pretrained=False)
        model.load_state_dict(ck["state_dict"])
        mpath = ckpts[0].parent / "metrics.json"
        prev = json.load(open(mpath)) if mpath.is_file() else ck.get("metrics", {})
        log("previous metrics:", json.dumps({k: prev.get(k) for k in
            ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes")}))
        history = list(prev.get("history", []))

        csvs = find_files(lambda f: f.lower().endswith(".csv"), food)
        if EXPECTED_BATCH:
            csvs = [p for p in csvs if p.stem == EXPECTED_BATCH]
            if not csvs:
                raise SystemExit(f"{EXPECTED_BATCH}.csv not in the batch dataset (stale version?)")
        if not csvs:
            raise SystemExit("retrain mode needs a batch CSV in the batch dataset")
        bpath = sorted(csvs, key=lambda p: (BATCH_SLUG not in str(p), str(p)))[0]
        batch_name = bpath.stem
        batch_items, skipped = [], 0
        with open(bpath, newline="") as f:
            for row in csv.DictReader(f):
                iid = (row.get("image_id") or "").strip()
                lab = (row.get("label") or "").strip()
                if not iid or lab not in cidx or not (img_dir / f"{iid}.jpg").is_file():
                    skipped += 1
                    continue
                batch_items.append((iid, cidx[lab]))    # class always from the label column
        log(f"batch {bpath}: {len(batch_items)} rows used, {skipped} skipped")
        if not batch_items:
            raise SystemExit("batch has no usable rows")
        n_extra = 1000 if SMOKE else RETRAIN_EXTRA
        rng = random.Random(f"{SEED}-{batch_name}-{RUN_ID}")
        extra = rng.sample(train_ids, min(n_extra, len(train_ids)))
        items = batch_items + [(iid, cidx[iid.split("/")[0]]) for iid in extra]
        epochs, lr, warmup_epochs = (1 if SMOKE else RETRAIN_EPOCHS), RETRAIN_LR, 0

    test_items = [(iid, cidx[iid.split("/")[0]]) for iid in test_ids]
    train_loader = make_loader(img_dir, items, train=True)
    test_loader = make_loader(img_dir, test_items, train=False)
    log(f"train images/epoch={len(items)} iters/epoch={len(train_loader)} epochs={epochs} lr={lr}")

    bench = tr.gpu_benchmark(model) if mode == "full" else {}

    model = model.to(tr.dev).to(memory_format=torch.channels_last)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    total = epochs * len(train_loader)
    warmup = min(500, len(train_loader)) if warmup_epochs else 50
    opt, sched = make_opt(model, lr, total, warmup)

    # FULL mode: epoch 1 on a single GPU (speedup baseline), then all GPUs.
    # RETRAIN mode: all GPUs from the start.
    single_first = mode == "full" and tr.ngpu > 1
    if tr.ngpu > 1 and not single_first:
        model = nn.DataParallel(model)
    epoch_s, mid_evals = [], []
    for ep in range(1, epochs + 1):
        if single_first and ep == 2:
            model = nn.DataParallel(model)
        ng = len(model.device_ids) if isinstance(model, nn.DataParallel) else min(1, tr.ngpu)
        sec = tr.train_epoch(model, train_loader, opt, sched, crit, f"ep {ep}/{epochs} [{ng} GPU]")
        epoch_s.append({"epoch": ep, "gpus": ng, "seconds": round(sec, 1)})
        log(f"epoch {ep} done in {sec:.1f}s on {ng} GPU(s)")
        if EVAL_EVERY and ep % EVAL_EVERY == 0 and ep != epochs:
            acc, _ = tr.evaluate(model, test_loader)
            mid_evals.append({"epoch": ep, "accuracy": round(acc, 4)})
            log(f"  test top-1 after epoch {ep}: {acc:.4f}")

    acc, n_test = tr.evaluate(model, test_loader)
    run_min = (time.time() - T0) / 60
    log(f"FINAL test top-1 accuracy = {acc:.4f} on {n_test} images; run time {run_min:.1f} min")

    one = [e["seconds"] for e in epoch_s if e["gpus"] == 1]
    multi = [e["seconds"] for e in epoch_s if e["gpus"] > 1]
    metrics = {
        "accuracy": round(acc, 4),
        "model_version": "build-0" if mode == "full" else f"pending-{RUN_ID}",   # Jenkins sets build-N
        "trained_on_batch": batch_name,
        "gpus": tr.ngpu if mode == "full" else int(prev.get("gpus", tr.ngpu)),
        "train_minutes": round(run_min, 1) if mode == "full" else float(prev.get("train_minutes", 0)),
        "student_id": STUDENT_ID,
        # ---- extra info (not served by /accuracy) ----
        "run_id": RUN_ID, "mode": mode, "smoke": SMOKE, "arch": ARCH if mode == "full" else ck["arch"],
        "img_size": IMG_SIZE, "resize": RESIZE, "batch_size": BATCH_SIZE, "epochs": epochs,
        "train_images": len(items), "test_images": n_test, "run_minutes": round(run_min, 1),
        "gpus_this_run": tr.ngpu, "gpu_names": names, "epoch_seconds": epoch_s, "mid_evals": mid_evals,
        "epoch_time_1gpu_s": one[0] if one else None,
        "epoch_time_2gpu_s": round(sum(multi) / len(multi), 1) if multi else None,
        "gpu_only_benchmark": bench,
        "previous_accuracy": prev.get("accuracy") if prev else None,
    }
    if one and multi:
        metrics["epoch_speedup"] = round(one[0] / metrics["epoch_time_2gpu_s"], 2)
    metrics["history"] = history + [{k: metrics[k] for k in (
        "run_id", "mode", "trained_on_batch", "accuracy", "run_minutes", "gpus_this_run",
        "epoch_time_1gpu_s", "epoch_time_2gpu_s")}]

    OUT.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in unwrap(model).state_dict().items()}
    torch.save({"arch": metrics["arch"], "num_classes": len(classes), "classes": classes,
                "img_size": IMG_SIZE, "resize": RESIZE, "mean": MEAN, "std": STD,
                "state_dict": sd}, OUT / "model.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("wrote", OUT / "model.pt", "and", OUT / "metrics.json")
    print("METRICS " + json.dumps({k: metrics[k] for k in (
        "accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id",
        "run_id", "run_minutes", "epoch_time_1gpu_s", "epoch_time_2gpu_s")}), flush=True)


if __name__ == "__main__":
    main()
