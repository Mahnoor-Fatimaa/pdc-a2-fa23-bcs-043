# pdc-a2-fa23-bcs-043 — Food-101 classifier: multi-GPU training, Docker serving, Jenkins retraining

CSC334 Parallel and Distributed Computing, Assignment 2 — **FA23-BCS-043**

| | |
|---|---|
| Model | ResNet-50 (ImageNet-pretrained) fine-tuned on Food-101, PyTorch, AMP, `DataParallel` on Kaggle **GPU T4 x2** |
| Serving | FastAPI in Docker — Docker Hub `mahnoorrr/fa23-bcs-043-food101` (`:latest` + `:build-N`) |
| CI/CD | Jenkins Freestyle job, GitHub webhook → Kaggle retrain → accuracy gate → Docker deploy |

## Repository layout

```
config/FA23-BCS-043.json    personal config (seed, fractions)
split.py                    instructor's split script (Appendix A, unchanged)
data/                       data batches (data/batch_XX.csv: image_id,label) — a push here triggers retraining
kaggle/train.py             Kaggle training script (first run + retrain mode)
kaggle/kernel-metadata.json Kaggle kernel definition (GPU, internet, 3 dataset sources, T4 x2)
app/main.py                 FastAPI app: GET /accuracy, POST /predict
app/model/                  model.pt + metrics.json are copied here before `docker build` (not in git)
Dockerfile                  CPU-only PyTorch image serving the app on port 8000
jenkins/build.sh            the Jenkins "Execute shell" build step
tools/fetch_outputs.sh      download + validate the first Kaggle run (model.pt, metrics.json); no deploy
tools/deploy_initial.sh     one-time build-0 deploy (checkpoint dataset, Docker Hub, EC2), only if validation passes
tools/fetch_eval_images.py  download the 200 eval images; tools/eval_predict.py runs the grader-style check
```

## Split

```bash
python split.py config/FA23-BCS-043.json <food-101 folder containing meta/ and images/> .
# -> train=70700 test=20200
```
`kaggle/train.py` rebuilds the same split on Kaggle (same algorithm and seed), because
`kaggle kernels push` uploads only the script. The reserved 10% is never used.

## Training (`kaggle/train.py`)

* **First run** (checkpoint dataset has no `model.pt`): ResNet-50 IMAGENET1K_V2, 16 epochs on all of
  `train.txt`, SGD + Nesterov, cosine LR, label smoothing 0.1, mixed precision, 224 px crops.
  Epoch 1 runs on **1 GPU** and epochs 2–16 on **2 GPUs**, which gives the 1-GPU vs 2-GPU epoch time.
  A short GPU-only benchmark (random tensors) gives the compute-only speedup as well.
* **Retrain** (checkpoint dataset has `model.pt`): loads it and trains 5 more epochs on the batch rows
  (class always taken from the `label` column) + 30,000 random `train.txt` images.
* Both runs evaluate top-1 accuracy on `test.txt` and write `model.pt` and `metrics.json` to
  `/kaggle/working`. `gpus` and `train_minutes` always describe the first full run and are copied
  forward unchanged on every retrain.

Kaggle resources (replace `KAGGLE_USERNAME` with the Kaggle username; `jenkins/build.sh` does this automatically):

| Resource | Slug |
|---|---|
| Kernel | `KAGGLE_USERNAME/pdc-a2-train-fa23-bcs-043` |
| Food-101 | `dansbecker/food-101` |
| Batch dataset (private) | `KAGGLE_USERNAME/food101-batches-fa23-bcs-043` |
| Checkpoint dataset (private) | `KAGGLE_USERNAME/food101-ckpt-fa23-bcs-043` |

## Web app

```
GET  /accuracy -> {"accuracy": 0.83, "model_version": "build-0", "trained_on_batch": "none",
                   "gpus": 2, "train_minutes": 55.2, "student_id": "FA23-BCS-043"}
POST /predict  -> multipart field "image" -> {"label": "apple_pie", "confidence": 0.93}
```
Values come from `app/model/metrics.json`, which is baked into the image together with `model.pt`,
so `/accuracy` always describes the model being served. `/predict` uses exactly the same
preprocessing as the test evaluation in `train.py`.

```bash
cp <kaggle output>/model.pt <kaggle output>/metrics.json app/model/
docker build -t mahnoorrr/fa23-bcs-043-food101:latest -t mahnoorrr/fa23-bcs-043-food101:build-0 .
docker run -d --restart always --name food101-app -p 8000:8000 mahnoorrr/fa23-bcs-043-food101:latest
curl http://localhost:8000/accuracy
curl -F image=@some_food.jpg http://localhost:8000/predict
```

## Jenkins pipeline (`jenkins/build.sh`)

Trigger: GitHub hook trigger for GITScm polling (webhook `http://<jenkins-ip>:8080/github-webhook/`).
Execute shell: `bash jenkins/build.sh`. Credentials: `kaggle.json` (secret file → `KAGGLE_JSON`) and Docker Hub
username/token (→ `DOCKERHUB_USER` / `DOCKERHUB_TOKEN`).

1. `git diff --name-only HEAD~1 HEAD -- data/` → the batch CSV; if there is none, the build stops (success).
2. `kaggle datasets version` (batch dataset) → wait for `kaggle datasets status` = ready.
3. `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4` (GPU T4 x2) → poll `kaggle kernels status` (40 min timeout).
4. `kaggle kernels output` → `model.pt`, `metrics.json` (checked to come from this build).
5. Gate: new accuracy vs `curl $APP_URL/accuracy` (0 if the app is down).
   * better → `model_version = build-$BUILD_NUMBER`, upload checkpoint dataset version, `docker build`,
     push `:latest` and `:build-$BUILD_NUMBER`, `docker rm -f` + `docker run -d --restart always -p 8000:8000`, **"model deployed"**
   * not better → **"model rejected"**, build succeeds, nothing changes.

## Deployment

| | |
|---|---|
| GitHub | https://github.com/Mahnoor-Fatimaa/pdc-a2-fa23-bcs-043 |
| Jenkins job | http://52.64.113.117:8080/job/PDC-A2-FA23-BCS-043/ |
| Web app | http://52.64.113.117:8000/accuracy |
| Docker Hub | https://hub.docker.com/r/mahnoorrr/fa23-bcs-043-food101 |

`jenkins/build.sh` starts with a preflight (Kaggle CLI, Docker daemon, Kaggle API login, Docker Hub login)
that runs on every build, so a broken credential fails the build immediately.

## Status (2026-12-13, 22:45 UTC)

* First T4 x2 run (`mahnoorfatimaaa/pdc-a2-train-fa23-bcs-043`) COMPLETE: ResNet-50, 16 epochs on 70,700 images,
  GPU count 2 (Tesla T4 x2), **top-1 accuracy 0.8377** on the 20,200 test.txt images, run time 137.1 min
  (longer than the 30-90 min target: `DataParallel` on Kaggle's PCIe-only T4 pair scales poorly, see below).
* Epoch time: 584.0 s on 1 GPU (epoch 1) vs 488.6 s mean on 2 GPUs (epochs 2-16) = **1.20x**. GPU-only benchmark
  (random tensors): 384.9 img/s on 1 GPU vs 161.6 img/s on 2 GPUs (0.42x) - the per-step weight broadcast and
  gradient reduction over PCIe cost more than the halved compute; real epochs still gain because data loading overlaps.
* Checkpoint dataset `mahnoorfatimaaa/food101-ckpt-fa23-bcs-043`: model.pt + metrics.json (build-0).
* Docker Hub: `:build-0` and `:latest` = `sha256:530b9cf05cb83a15d8c470a8e7257aa31199a2939df547c3b205b6c3252ccc12`.
* EC2: container `food101-app` (restart always) on http://52.64.113.117:8000; grader-style check with 200 test.txt
  images: /predict top-1 0.8150 vs reported 0.8377 (gap 2.3 pp) - PASS.
* Jenkins end-to-end test, build #9 (2026-12-13 22:12-22:38 UTC): push of `data/batch_test.csv` (1,000 rows from this
  student's own train.txt) -> batch dataset version -> retrain kernel on T4 x2 (5 epochs on 31,000 images, 21.9 min)
  -> new accuracy 0.8383 > served 0.8377 -> checkpoint uploaded, `:build-9` + `:latest`
  (`sha256:28792f3c6256f0c3df39a0595cbd5c6c2390233c6a778cfbe0480fc1f2d21883`) pushed, container replaced -> **model deployed**.
  The app now serves build-9 (200-image check: 0.8250, gap 1.3 pp). `:build-0` is unchanged on Docker Hub.
