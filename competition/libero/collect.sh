#!/usr/bin/env bash
# Takeover episodes for training (DAgger-style): STUDENT plays each LIBERO-90 episode of PLAN in the flat form it was
# trained on, and FlashRobo-27B takes over at a turn drawn per episode from FIRST..LAST (seed 0) with a fresh
# conversation (system prompt and the current state only), turn by turn as it was trained. Collection only: the
# episodes come from LIBERO-90 tasks that overlap no eval task (overlap.py), never from an eval suite. Both models serve
# from Halo's vLLM image at the eval's 8,192 tokens a turn and 65,536-token context: the student on GPU 0 and the
# teacher on GPU 1, or both on GPU 0 when the node has one card of 130 GiB or more (an H200). Runs setup.sh first when
# OUT has no setup.json. Writes OUT/collect/<time>/: episodes/ (every episode's text; frames only of the successful
# ones, the only ones convert_episodes.py reads), summary.json, turns.csv, driver.log and both servers' logs.
#   bash competition/libero/collect.sh OUT STUDENT PLAN FIRST LAST
# STUDENT: REPO@REVISION of full HF weights on the Hub, or a directory of them inside OUT. PLAN: suite:tasks:trials,
# e.g. libero_90:56,3,5,85:0,29-49.
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/collect.sh OUT STUDENT PLAN FIRST LAST}" && cd "$1" && pwd)
STUDENT=${2:?STUDENT: REPO@REVISION or a directory inside OUT}
PLAN=${3:?PLAN: suite:tasks:trials, e.g. libero_90:56,3,5,85:0,29-49}
FIRST=${4:?FIRST: the earliest takeover turn}
LAST=${5:?LAST: the latest takeover turn}
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
[[ $PLAN == libero_90:* ]] || die "PLAN must name libero_90 tasks: collection never plays an eval suite"
[[ $FIRST =~ ^[0-9]+$ && $LAST =~ ^[0-9]+$ ]] && ((FIRST <= LAST)) || die "FIRST and LAST must be turns, FIRST <= LAST"
TEACHER_REPO=DCTR/FlashRobo-27B
TEACHER_REV=d10b47f5c647f3ad9712c8afacf3605428beda16
TEACHER_SERVER=libero-teacher-server
TEACHER_PORT=$((PORT + 1))
CONCURRENCY=8    # 24 crashed the teacher's server on one card; 8 is the tested load
TURN_TOKENS=8192 # as eval.sh
WINDOW=65536
STUDENT_GIB=40   # one card: 16.7 GiB of weights and ~21 GiB of KV (~158k tokens) for the student, the rest the teacher's

[ -f "$OUT/setup.json" ] || bash "$HERE/setup.sh" "$OUT"
case $STUDENT in
    *@*)
        WEIGHTS=$OUT/models/${STUDENT%@*}
        download_model "${STUDENT%@*}" "${STUDENT#*@}" "$WEIGHTS"
        ;;
    *)
        WEIGHTS=$(cd "$STUDENT" && pwd)
        case "$WEIGHTS/" in "$OUT"/*) ;; *) die "$WEIGHTS is outside OUT, the one directory the servers mount" ;; esac
        ;;
esac
[ -f "$WEIGHTS/config.json" ] || die "$WEIGHTS holds no config.json"
TEACHER=$OUT/models/flashrobo-27b
download_model "$TEACHER_REPO" "$TEACHER_REV" "$TEACHER"

RUN=$OUT/collect/$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN"
mapfile -t cards < <(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits)
total_mib=${cards[0]#*, }
if ((${#cards[@]} >= 2)); then
    student_flags=(--gpu-memory-utilization 0.90) teacher_gpu=1 one_card=0
else
    ((total_mib >= 130 * 1024)) || die "one card of $((total_mib / 1024)) GiB: use a node with two cards or one of 130 GiB+"
    student_flags=(--gpu-memory-utilization "$(awk -v g="$STUDENT_GIB" -v t="$total_mib" 'BEGIN { printf "%.3f", g * 1024 / t }')")
    teacher_gpu=0 one_card=1
fi

stop_teacher() {
    docker logs "$TEACHER_SERVER" > "$RUN/vllm-teacher.log" 2>&1 || true
    docker rm -f "$TEACHER_SERVER" > /dev/null 2>&1 || true
}
# The student serves as "policy" on PORT through common.sh (its later --gpu-memory-utilization wins over serve()'s).
serve 0 "$WEIGHTS" --config-format hf --load-format hf --tokenizer-mode hf --max-model-len "$WINDOW" \
    --max-num-seqs 64 "${student_flags[@]}"
trap 'stop_teacher; stop_server' EXIT
((one_card)) || require_free_gpus "$teacher_gpu"
! docker inspect "$TEACHER_SERVER" > /dev/null 2>&1 || die "a container named $TEACHER_SERVER exists (docker rm -f it)"
free_mib=$(nvidia-smi -i "$teacher_gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
util=$(awk -v f="$free_mib" -v t="$total_mib" 'BEGIN { printf "%.3f", (f - 6 * 1024) / t }')
step "serve the teacher on GPU $teacher_gpu (utilization $util)"
docker run -d --name "$TEACHER_SERVER" --gpus "\"device=$teacher_gpu\"" --ipc=host --network host -v "$OUT:$OUT" \
    -e VLLM_CACHE_ROOT="$OUT/cache/vllm" "$VLLM_IMAGE" "$TEACHER" --served-model-name teacher --host 127.0.0.1 \
    --port "$TEACHER_PORT" --gpu-memory-utilization "$util" --max-model-len "$WINDOW" --max-num-seqs 32 \
    --mamba-cache-mode align --enable-prefix-caching --limit-mm-per-prompt '{"image": 64, "video": 0}' \
    --generation-config vllm > /dev/null
for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$TEACHER_PORT/health" > /dev/null && break
    [ "$(docker inspect -f '{{.State.Running}}' "$TEACHER_SERVER")" = true ] || break
    sleep 10
done
curl -sf "http://127.0.0.1:$TEACHER_PORT/health" > /dev/null || {
    docker logs --tail 60 "$TEACHER_SERVER" 2>&1
    die "the teacher's server did not come up; its log: $RUN/vllm-teacher.log"
}

# A server that dies mid-run ends every later episode on a request error: stop the driver so the run fails loudly.
(
    misses=0
    while sleep 30; do
        if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && curl -sf "http://127.0.0.1:$TEACHER_PORT/health" > /dev/null; then
            misses=0
        elif ((++misses >= 2)); then
            echo "[$(date +%T)] a server stopped answering: stopping the driver" >> "$RUN/watchdog.log"
            pkill -f "libero_driver.py .*--out $RUN" || true
            exit
        fi
    done
) &
watchdog=$!
drive "$RUN" "$SIM_ENV" --plan "$PLAN" --concurrency "$CONCURRENCY" --env-class libero90_subgoal_env.Libero90SubgoalEnv \
    --flat-history --teacher-url "http://127.0.0.1:$TEACHER_PORT" --teacher-model teacher --teacher-qwen-thinking \
    --takeover-turns "$FIRST" "$LAST" --takeover-seed 0 --teacher-fresh --max-turn-tokens "$TURN_TOKENS" \
    --max-context "$WINDOW"
kill "$watchdog" 2> /dev/null || true
# Frames only of successful episodes: the rows read no others.
for ep in "$RUN"/episodes/*/; do
    grep -q '"success": true' "$ep/episode.json" 2> /dev/null || rm -rf "$ep/frames"
done
successes=$(grep -l '"success": true' "$RUN"/episodes/*/episode.json 2> /dev/null | wc -l || true)
step "$successes successful episodes of $(find "$RUN/episodes" -name episode.json | wc -l) in $RUN"
[ ! -s "$RUN/watchdog.log" ] || die "$(cat "$RUN/watchdog.log")"
errors=$(grep -l '"end_reason": "request_error' "$RUN"/episodes/*/episode.json 2> /dev/null | wc -l || true)
((errors == 0)) || die "$errors episodes ended on a server error: see $RUN/vllm-teacher.log and $RUN/vllm.log"
step "done"
