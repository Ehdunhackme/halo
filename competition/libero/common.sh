# shellcheck shell=bash
# Sourced by setup.sh and the check scripts once they set OUT: the pins, OUT's layout, Halo's training image and its
# vLLM image run with docker, and the LIBERO driver run on the host in PEAR's simulator environment.
HALO_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0
MINISTRAL_REPO=mistralai/Ministral-3-8B-Instruct-2512-BF16
MINISTRAL_REV=fb3313d27dd71163eb24636a1845883489b542f2
PORT=8000
SERVER=libero-policy-server

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PEAR=$OUT/pear              # PEAR, at setup.sh's pinned commit
FR_ENVS=$OUT/flashrobo-envs # FlashRobo's env classes: LIBERO-90 and the persistent scene
FR_EPISODES=$OUT/flashrobo-episodes # FlashRobo's eval lists: 976 LIBERO held out of its training, LIBERO-Pro's 1,600
WORK=$OUT/work             # PEAR's WORK_DIR: uv, its Python, the LIBERO checkouts and environments, Mesa
SIM_ENV=$WORK/envs/libero
SIM_PRO_ENV=$WORK/envs/libero_pro
MINISTRAL=$OUT/models/ministral

step() { echo "[$(date +%T)] $*"; }
die() {
    echo "error: $*" >&2
    exit 1
}

case "$OUT/" in "$REPO"/*) die "OUT ($OUT) is inside the checkout: pick a directory outside it" ;; esac

require_setup() {
    [ -f "$OUT/setup.json" ] || die "$OUT/setup.json is missing: run bash competition/libero/setup.sh $OUT first"
}

# Cap at the measured 48:32 concurrency. A prior 128-worker run peaked at 185 GiB.
# Budget 2 GiB per simulator plus 16 GiB headroom, in groups of three and two.
eval_workers() {
    local available=$1 groups
    [[ $available =~ ^[0-9]+$ ]] || die "cannot read MemAvailable from /proc/meminfo"
    groups=$(( (available - 16) / 10 ))
    ((groups >= 1)) || die "need at least 26 GiB available after vLLM starts, got $available GiB"
    if ((groups > 16)); then groups=16; fi
    echo "$((3 * groups)) $((2 * groups))"
}

# require_free_gpus IDS: every GPU of the comma list IDS exists and has under 1 GiB in use.
require_free_gpus() {
    local used
    used=$(nvidia-smi -i "$1" --query-gpu=index,memory.used --format=csv,noheader,nounits) || die "no GPU $1 here"
    awk -F', ' '$2 > 1024 { print "GPU " $1 " has " $2 " MiB in use"; busy = 1 } END { exit busy }' <<< "$used" ||
        die "GPU $1 is busy: stop what runs on it first"
}

# halo CMD...: CMD in Halo's image on GPU 0, the checkout at /workspace (where the image's editable halo install and
# PYTHONPATH point) and OUT at its own path.
halo() {
    docker run --rm -i --gpus '"device=0"' --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
        -e HF_HOME="$OUT/hf" -e HF_TOKEN -e HALO_DATASET_NUM_PROC -e WANDB_MODE=disabled -v "$REPO:/workspace" -v "$OUT:$OUT" -w /workspace \
        "$HALO_IMAGE" "$@"
}

# hub_download KWARGS: huggingface_hub.snapshot_download(KWARGS) in Halo's image. Every repository here is public.
hub_download() {
    halo python -c "from huggingface_hub import snapshot_download; snapshot_download($1)"
}

# download_model REPO REVISION DIR: the model's HF-format files into DIR, without Mistral's consolidated.safetensors.
download_model() {
    step "download $1@$2"
    hub_download "repo_id='$1', revision='$2', local_dir='$3', ignore_patterns=['consolidated.safetensors']"
}

download_ministral() {
    download_model "$MINISTRAL_REPO" "$MINISTRAL_REV" "$MINISTRAL"
}

stop_server() {
    docker logs "$SERVER" > "$RUN/vllm.log" 2>&1 || true
    docker rm -f "$SERVER" > /dev/null 2>&1 || true
}

# serve GPUS WEIGHTS FLAGS...: vLLM from its image on the GPUs GPUS (a comma list), WEIGHTS served as "policy" on
# 127.0.0.1:$PORT with FLAGS, until the calling script exits; RUN/vllm.log holds the server's log then. Loopback only:
# the image turns on vLLM's dev endpoints.
serve() {
    local gpus=$1 weights=$2
    shift 2
    require_free_gpus "$gpus"
    ! docker inspect "$SERVER" > /dev/null 2>&1 ||
        die "a container named $SERVER exists: another check runs, or a killed one left it (docker rm -f $SERVER)"
    ! curl -s -o /dev/null "http://127.0.0.1:$PORT/" || die "port $PORT is in use"
    step "serve $weights on GPU $gpus: $*"
    trap stop_server EXIT
    trap 'exit 1' INT TERM
    docker run -d --name "$SERVER" --gpus "\"device=$gpus\"" --ipc=host --network host -v "$OUT:$OUT" \
        -e VLLM_CACHE_ROOT="$OUT/cache/vllm" "$VLLM_IMAGE" "$weights" --served-model-name policy \
        --host 127.0.0.1 --port "$PORT" --gpu-memory-utilization 0.90 "$@" > /dev/null
    for _ in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
            step "server up"
            return
        fi
        [ "$(docker inspect -f '{{.State.Running}}' "$SERVER")" = true ] || break
        sleep 10
    done
    docker logs --tail 60 "$SERVER" 2>&1
    die "the vLLM server did not come up in 30 minutes; its log: $RUN/vllm.log"
}

# drive RUN SIM FLAGS...: libero_driver.py against the served policy with FLAGS, in the simulator environment SIM
# (SIM_ENV, or SIM_PRO_ENV for LIBERO-Pro), its episodes in RUN and its log in RUN/driver.log, then summarize.py's
# summary.json and turns.csv in RUN. Fails when the driver lost an episode.
drive() {
    local run=$1 sim=$2 lost
    shift 2
    step "driver (log: $run/driver.log)"
    PYTHONPATH="$PEAR:$FR_ENVS:$HERE" LIBERO_PYTHON="$sim/bin/python" LIBERO_CONFIG_PATH="$sim/etc/libero" \
        LIBERO_MESA_DIR="$WORK/envs/mesa" "$sim/bin/python" "$HERE/libero_driver.py" \
        --base-url "http://127.0.0.1:$PORT" --model policy --out "$run" "$@" > "$run/driver.log" 2>&1 ||
        {
            tail -40 "$run/driver.log"
            die "the driver failed"
        }
    lost=$(grep -c '^EPISODE_FAILED' "$run/driver.log" || true)
    step "summary"
    "$SIM_ENV/bin/python" "$HERE/summarize.py" "$run" "$OUT/setup.json" "$run"
    [ "$lost" = 0 ] || die "the driver lost $lost episodes: grep EPISODE_FAILED $run/driver.log"
}
