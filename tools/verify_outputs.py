"""Check a downloaded Kaggle first-run output against the assignment before it is deployed.
Usage: python tools/verify_outputs.py <dir with model.pt + metrics.json>
Exit code 0 only if every hard requirement holds. Never edits the files."""
import json, sys
from pathlib import Path

d = Path(sys.argv[1])
m = json.loads((d / "metrics.json").read_text())
size_mb = (d / "model.pt").stat().st_size / 1e6
ok = True


def check(cond, msg):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


check(set(("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")) <= set(m),
      "all six /accuracy fields present")
check(m.get("smoke") is False, f"not a smoke run (smoke={m.get('smoke')})")
check(m.get("mode") == "full", f"first full run (mode={m.get('mode')})")
check(m.get("arch") == "resnet50", f"arch={m.get('arch')}")
check(80 < size_mb < 120, f"model.pt size {size_mb:.1f} MB (ResNet-50 with 101 classes is ~95 MB)")
check(15 <= int(m.get("epochs", 0)) <= 20, f"epochs={m.get('epochs')} (15-20)")
check(int(m.get("gpus", 0)) == 2, f"gpus={m.get('gpus')} {m.get('gpu_names')} (must be 2)")
check(30 <= float(m.get("train_minutes", 0)) <= 90, f"train_minutes={m.get('train_minutes')} (30-90)")
check(m.get("test_images") == 20200, f"evaluated on {m.get('test_images')} test.txt images (20200)")
check(m.get("train_images") == 70700, f"trained on {m.get('train_images')} train.txt images (70700)")
check(float(m.get("accuracy", 0)) >= 0.70, f"accuracy={m.get('accuracy')} (grader needs >= 0.70)")
check(m.get("student_id") == "FA23-BCS-043", f"student_id={m.get('student_id')}")
check(m.get("trained_on_batch") == "none", f"trained_on_batch={m.get('trained_on_batch')}")
t1, t2 = m.get("epoch_time_1gpu_s"), m.get("epoch_time_2gpu_s")
if t1 and t2:
    print(f"INFO epoch time 1 GPU = {t1} s, 2 GPUs = {t2} s, speedup = {t1 / t2:.2f}x")
print("INFO gpu-only benchmark:", m.get("gpu_only_benchmark"))
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED - do not deploy")
sys.exit(0 if ok else 1)
