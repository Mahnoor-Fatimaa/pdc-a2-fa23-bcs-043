#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" step for pdc-a2-fa23-bcs-043.
# The job's shell box contains just:   bash jenkins/build.sh
#
# Credentials (Jenkins -> Credentials, bound in the job under "Use secret text(s) or file(s)"):
#   KAGGLE_JSON      secret file  -> your kaggle.json (username + key)
#   DOCKERHUB_USER   username     \  "Username and password" credential
#   DOCKERHUB_TOKEN  password     /  (Docker Hub access token)
# Optional job environment overrides: APP_PORT, APP_URL, KAGGLE_BIN, KAGGLE_ACCELERATOR.
set -euo pipefail

DOCKER_REPO="fa23-bcs-043-food101"
KERNEL_SLUG="pdc-a2-train-fa23-bcs-043"
BATCH_DS_SLUG="food101-batches-fa23-bcs-043"
CKPT_DS_SLUG="food101-ckpt-fa23-bcs-043"
CONTAINER="food101-app"
APP_PORT="${APP_PORT:-8000}"
APP_URL="${APP_URL:-http://localhost:${APP_PORT}}"
KAGGLE="${KAGGLE_BIN:-kaggle}"
KAGGLE_ACCELERATOR="${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}"     # = "GPU T4 x2" (see kaggle kernels push --help)
TIMEOUT_MIN=40
POLL_S=30
BUILD_NUMBER="${BUILD_NUMBER:-0}"
VERSION="build-${BUILD_NUMBER}"
cd "${WORKSPACE:-$(pwd)}"

say()  { echo "[$(date '+%H:%M:%S')] $*"; }
die()  { echo "ERROR: $*" >&2; exit 1; }
json() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

TMP="$(mktemp -d)"
cleanup() { git checkout -q -- kaggle/ 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT
# docker login writes into a throwaway config dir, so no token is ever stored in ~jenkins/.docker
export DOCKER_CONFIG="$TMP/docker"
mkdir -p "$DOCKER_CONFIG"

# ---------------------------------------------------------------- (0) preflight (every build)
# Fails fast if a tool or credential is broken, instead of after a 40-minute Kaggle run.
say "Preflight: tools"
for t in git python3 curl docker "$KAGGLE"; do
    command -v "$t" >/dev/null 2>&1 || die "required command not found for $(id -un): $t"
done
"$KAGGLE" --version 2>&1 | tail -n 1
docker version --format 'docker server {{.Server.Version}}' || die "$(id -un) cannot reach the Docker daemon"
say "Preflight: credentials"
[ -n "${KAGGLE_JSON:-}" ] && [ -f "$KAGGLE_JSON" ] || die "KAGGLE_JSON credential is not bound"
[ -n "${DOCKERHUB_USER:-}" ] && [ -n "${DOCKERHUB_TOKEN:-}" ] || die "DOCKERHUB_USER / DOCKERHUB_TOKEN credential is not bound"
printf '%s' "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin >/dev/null 2>&1 \
    || die "Docker Hub login failed for user $DOCKERHUB_USER (check the bound credential)"
docker logout >/dev/null 2>&1 || true
say "Docker Hub login OK (user $DOCKERHUB_USER)"
export KAGGLE_CONFIG_DIR="$TMP/kaggle-cfg"
mkdir -p "$KAGGLE_CONFIG_DIR"
cp "$KAGGLE_JSON" "$KAGGLE_CONFIG_DIR/kaggle.json"
chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json"
KUSER="$(json "$KAGGLE_CONFIG_DIR/kaggle.json" username)"
KERNEL_ID="$KUSER/$KERNEL_SLUG"
say "Kaggle user: $KUSER"
"$KAGGLE" kernels status "$KERNEL_ID" || die "Kaggle API check failed (kaggle kernels status $KERNEL_ID)"

# ---------------------------------------------------------------- (1) find the new batch file
say "Commit: $(git log -1 --format='%h %an: %s')"
say "+ git diff --name-only HEAD~1 HEAD -- data/"
if git rev-parse -q --verify HEAD~1 >/dev/null; then
    CHANGED="$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/)"
else
    CHANGED="$(git show --name-only --diff-filter=AM --pretty=format: HEAD -- data/)"
fi
echo "${CHANGED:-<nothing under data/>}"
BATCH_FILE="$(printf '%s\n' "$CHANGED" | grep -E '\.csv$' | tail -n 1 || true)"
if [ -z "$BATCH_FILE" ]; then
    say "No batch CSV added or changed in data/ by the latest commit - nothing to do."
    exit 0
fi
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
ROWS=$(( $(wc -l < "$BATCH_FILE") - 1 ))
say "Batch file: $BATCH_FILE  (name=$BATCH_NAME, ~$ROWS rows)"
head -n 1 "$BATCH_FILE" | grep -q 'image_id' && head -n 1 "$BATCH_FILE" | grep -q 'label' \
    || die "$BATCH_FILE must have the columns image_id,label"

# Guards before any upload or GPU run.
# (a) Never push a new kernel version while a run is queued or running: the push would replace that run,
#     and `kaggle kernels output` only ever returns the latest version.
KST="$("$KAGGLE" kernels status "$KERNEL_ID" 2>&1 || true)"
case "${KST,,}" in
    *queued*|*running*|*new_script*)
        die "Kaggle kernel $KERNEL_ID is busy ($KST); not starting another run. Rebuild when it has finished." ;;
esac
# (b) Retraining needs the first model in the checkpoint dataset; without it train.py stops on Kaggle,
#     but only after waiting for a GPU.
"$KAGGLE" datasets files "$KUSER/$CKPT_DS_SLUG" 2>/dev/null | grep -q 'model\.pt' \
    || die "$KUSER/$CKPT_DS_SLUG has no model.pt yet: deploy the first model (tools/deploy_initial.sh) before retraining"

dataset_meta() {   # dataset_meta <dir> <slug>
    printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$2" "$KUSER" "$2" > "$1/dataset-metadata.json"
}
wait_dataset_ready() {   # wait_dataset_ready <owner/slug>
    local st end=$(( $(date +%s) + 600 ))
    sleep 15
    while :; do
        st="$("$KAGGLE" datasets status "$1" 2>&1 | tail -n 1 || true)"
        say "kaggle datasets status $1 -> $st"
        case "${st,,}" in
            *ready*) return 0 ;;
            *error*|*fail*) die "dataset $1 failed to process" ;;
        esac
        [ "$(date +%s)" -lt "$end" ] || die "dataset $1 not ready after 10 minutes"
        sleep 15
    done
}

# upload the batch as a new version of the private batch dataset
mkdir -p "$TMP/batch"
cp "$BATCH_FILE" "$TMP/batch/"
dataset_meta "$TMP/batch" "$BATCH_DS_SLUG"
say "+ kaggle datasets version -p <dir with $BATCH_NAME.csv> ($KUSER/$BATCH_DS_SLUG)"
"$KAGGLE" datasets version -p "$TMP/batch" -m "$VERSION: $BATCH_NAME" -q
wait_dataset_ready "$KUSER/$BATCH_DS_SLUG"
# 'ready' can still describe the previous version for a moment: also wait until the new CSV is listed,
# otherwise the kernel could mount the old version and stop with "<batch>.csv not in the batch dataset".
for _ in $(seq 1 30); do
    "$KAGGLE" datasets files "$KUSER/$BATCH_DS_SLUG" 2>/dev/null | grep -q "$BATCH_NAME.csv" && break
    sleep 10
done
"$KAGGLE" datasets files "$KUSER/$BATCH_DS_SLUG" 2>/dev/null | grep -q "$BATCH_NAME.csv" \
    || die "$BATCH_NAME.csv is not listed in $KUSER/$BATCH_DS_SLUG after 5 minutes"
say "$BATCH_NAME.csv is listed in the latest version of $KUSER/$BATCH_DS_SLUG"

# ---------------------------------------------------------------- (2) start retraining on Kaggle
sed -i "s|KAGGLE_USERNAME|$KUSER|g" kaggle/kernel-metadata.json
sed -i -e "s|^RUN_ID = .*|RUN_ID = \"$VERSION\"|" \
       -e "s|^EXPECTED_BATCH = .*|EXPECTED_BATCH = \"$BATCH_NAME\"|" kaggle/train.py
grep -E '^(RUN_ID|EXPECTED_BATCH) = ' kaggle/train.py
ACC_FLAG=()
if "$KAGGLE" kernels push --help 2>&1 | grep -q -- '--accelerator'; then
    ACC_FLAG=(--accelerator "$KAGGLE_ACCELERATOR")
fi
say "+ kaggle kernels push -p kaggle/ ${ACC_FLAG[*]}"
"$KAGGLE" kernels push -p kaggle/ "${ACC_FLAG[@]}"
git checkout -q -- kaggle/

# ---------------------------------------------------------------- (3) poll until finished
say "Polling kaggle kernels status $KERNEL_ID (timeout ${TIMEOUT_MIN} min)"
START=$(date +%s); DEADLINE=$(( START + TIMEOUT_MIN * 60 )); SEEN_ACTIVE=0
sleep "$POLL_S"
while :; do
    ST="$("$KAGGLE" kernels status "$KERNEL_ID" 2>&1 || true)"
    say "$(( ($(date +%s) - START) / 60 )) min: $(echo "$ST" | tr '\n' ' ')"
    case "${ST,,}" in
        *queued*|*running*|*new_script*) SEEN_ACTIVE=1 ;;
        *complete*)
            # a 'complete' right after the push may still be the previous run; the run_id check below guards it
            if [ "$SEEN_ACTIVE" = 1 ] || [ $(( $(date +%s) - START )) -gt 180 ]; then break; fi ;;
        *error*|*cancel*)
            "$KAGGLE" kernels output "$KERNEL_ID" -p "$TMP/failed" -o -q >/dev/null 2>&1 || true
            tail -c 4000 "$TMP"/failed/*.log 2>/dev/null || true
            die "Kaggle run failed: $ST" ;;
    esac
    [ "$(date +%s)" -lt "$DEADLINE" ] || die "Kaggle run did not finish within ${TIMEOUT_MIN} minutes"
    sleep "$POLL_S"
done
KAGGLE_MIN=$(( ($(date +%s) - START + 59) / 60 ))

# ---------------------------------------------------------------- (4) download model.pt + metrics.json
OUT="$TMP/out"
say "+ kaggle kernels output $KERNEL_ID -p <out>"
"$KAGGLE" kernels output "$KERNEL_ID" -p "$OUT" -o -q
[ -f "$OUT/model.pt" ] && [ -f "$OUT/metrics.json" ] || die "model.pt / metrics.json missing from kernel output"
[ "$(json "$OUT/metrics.json" run_id)" = "$VERSION" ] || die "downloaded output is not from this build (run_id mismatch)"
grep -ohE 'GPU count: [0-9]+[^"\\]*|FINAL test top-1[^"\\]*' "$OUT"/*.log 2>/dev/null | sed 's/^/  kaggle log: /' || true
say "Kaggle run took ~${KAGGLE_MIN} min (wall clock incl. queue); script time $(json "$OUT/metrics.json" run_minutes) min"

# ---------------------------------------------------------------- gate
NEW_ACC="$(json "$OUT/metrics.json" accuracy)"
say "+ curl -s $APP_URL/accuracy"
CUR_JSON="$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null || true)"
echo "${CUR_JSON:-<app not reachable>}"
OLD_ACC="$(printf '%s' "$CUR_JSON" | python3 -c 'import json,sys; print(float(json.load(sys.stdin)["accuracy"]))' 2>/dev/null || echo 0)"
say "new accuracy = $NEW_ACC   current (served) accuracy = $OLD_ACC"

if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$OLD_ACC"; then
    say "New model is not better ($NEW_ACC <= $OLD_ACC). Nothing is uploaded or deployed."
    echo "model rejected"
    exit 0
fi

# ---------------------------------------------------------------- deploy
python3 - "$OUT/metrics.json" "$VERSION" <<'PY'
import json, sys
p, v = sys.argv[1], sys.argv[2]
m = json.load(open(p)); m["model_version"] = v
open(p, "w").write(json.dumps(m, indent=2))
print("metrics.json:", json.dumps({k: m[k] for k in ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")}))
PY

say "Uploading model.pt as a new version of $KUSER/$CKPT_DS_SLUG"
mkdir -p "$TMP/ckpt"
cp "$OUT/model.pt" "$OUT/metrics.json" "$TMP/ckpt/"
dataset_meta "$TMP/ckpt" "$CKPT_DS_SLUG"
"$KAGGLE" datasets version -p "$TMP/ckpt" -m "$VERSION acc=$NEW_ACC batch=$BATCH_NAME" -q
wait_dataset_ready "$KUSER/$CKPT_DS_SLUG"

[ -n "${DOCKERHUB_USER:-}" ] && [ -n "${DOCKERHUB_TOKEN:-}" ] || die "Docker Hub credential is not bound"
IMAGE="$(echo "$DOCKERHUB_USER" | tr '[:upper:]' '[:lower:]')/$DOCKER_REPO"
mkdir -p app/model
cp "$OUT/model.pt" "$OUT/metrics.json" app/model/
say "+ docker build -t $IMAGE:latest -t $IMAGE:$VERSION ."
docker build -t "$IMAGE:latest" -t "$IMAGE:$VERSION" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "$IMAGE:$VERSION"
docker push "$IMAGE:latest"
docker logout >/dev/null 2>&1 || true

say "Replacing the running container"
docker rm -f "$CONTAINER" 2>/dev/null || true
docker run -d --restart always --name "$CONTAINER" -p "$APP_PORT:8000" "$IMAGE:$VERSION"

for _ in $(seq 1 40); do
    SERVED="$(curl -fsS --max-time 5 "$APP_URL/accuracy" 2>/dev/null || true)"
    if printf '%s' "$SERVED" | grep -q "\"$VERSION\""; then break; fi
    sleep 3
done
echo "$SERVED"
printf '%s' "$SERVED" | grep -q "\"$VERSION\"" || die "new container is not serving $VERSION"
docker image prune -f >/dev/null 2>&1 || true
echo "model deployed"
