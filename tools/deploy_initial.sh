#!/usr/bin/env bash
# One-time Part-I deployment of the FIRST real Kaggle T4 x2 model (build-0). Run from the repo root on the
# laptop (Docker Desktop is logged in to Docker Hub; the SSH key reaches the EC2 host).
#   bash tools/deploy_initial.sh [kernel-id]
# Refuses to deploy unless tools/verify_outputs.py passes on the downloaded metrics.json.
set -euo pipefail
KERNEL="${1:-mahnoorfatimaaa/pdc-a2-train-fa23-bcs-043}"
IMAGE="mahnoorrr/fa23-bcs-043-food101"
CKPT_DS="mahnoorfatimaaa/food101-ckpt-fa23-bcs-043"
EC2="ubuntu@52.64.113.117"          # Elastic IP of the Jenkins/app instance
KEY="${KEY:-$HOME/Downloads/pdc-a2-key.pem}"
OUT="kaggle_output/initial-$(echo "$KERNEL" | cut -d/ -f2)"
say() { echo "[$(date '+%H:%M:%S')] $*"; }

kaggle kernels status "$KERNEL" | grep -qi complete || { echo "kernel $KERNEL is not COMPLETE"; exit 1; }
if [ ! -f "$OUT/metrics.json" ]; then
    say "downloading outputs of $KERNEL -> $OUT (kept permanently, never overwritten)"
    mkdir -p "$OUT"
    kaggle kernels output "$KERNEL" -p "$OUT" -q
fi
grep -hE 'GPU count|epoch [0-9]+ done|FINAL test' "$OUT"/*.log 2>/dev/null | tail -n 25 || true
python tools/verify_outputs.py "$OUT"

say "uploading model.pt + metrics.json as the first version of $CKPT_DS (needed by every Jenkins retrain)"
T="$(mktemp -d)"; cp "$OUT/model.pt" "$OUT/metrics.json" kaggle/checkpoints/dataset-metadata.json "$T/"
# upload from inside the folder: on Windows the Kaggle CLI breaks on an absolute -p path (bad upload-cache name)
(cd "$T" && kaggle datasets version -p . -m "build-0: first full T4 x2 run" -q)
rm -rf "$T"

say "docker build + push $IMAGE:build-0 and :latest"
cp "$OUT/model.pt" "$OUT/metrics.json" app/model/
docker build -t "$IMAGE:build-0" -t "$IMAGE:latest" .
docker push "$IMAGE:build-0"
docker push "$IMAGE:latest"

say "deploying on EC2 port 8000"
ssh -i "$KEY" "$EC2" "sudo docker pull -q $IMAGE:build-0 && (sudo docker rm -f food101-app 2>/dev/null || true) && \
  sudo docker run -d --restart always --name food101-app -p 8000:8000 $IMAGE:build-0"
for _ in $(seq 1 60); do curl -fsS --max-time 5 http://52.64.113.117:8000/health >/dev/null 2>&1 && break; sleep 3; done
curl -fsS --max-time 5 http://52.64.113.117:8000/health \
    || { echo "app not reachable on 52.64.113.117:8000 (container logs: ssh ... sudo docker logs food101-app; check the security group allows TCP 8000)"; exit 1; }
echo

say "grader-style check against the deployed app"
python tools/eval_predict.py http://52.64.113.117:8000 eval/sample200.txt eval/images
