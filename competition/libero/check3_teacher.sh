#!/usr/bin/env bash
# Check 3: the teacher, FlashRobo-27B (DCTR/FlashRobo-27B, BF16, 56 GB), on N LIBERO-90 tasks spread over the 90 (task
# floor(90 i / N), i = 0..N-1; default 20), trial 0, all in flight at once, with the request settings of FlashRobo's
# libero_driver.py: thinking on and kept in context at effort xhigh, temperature 1.0, top-p 0.95, top-k -1, at most 25
# turns of up to 32,768 tokens, PEAR's plain prompt, and FlashRobo's persistent-scene LIBERO-90 env (400 native steps).
# Served from Halo's vLLM image (vLLM 0.32.0 registers Qwen3_5ForConditionalGeneration) with the flags of FlashRobo's
# evaluation/scripts/serve_model.sh at the 128k budget (4,096 + 128,000) and without its reasoning parser: the driver
# splits the raw text at </think> itself. Tensor parallel over GPUs 0 and 1 on a machine with two or more, else GPU 0
# if it has 96 GB or more.
# Writes OUT/check3/<time>/: summary.json, turns.csv, driver.log, vllm.log, episodes/.
#   bash competition/libero/check3_teacher.sh OUT [N]
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/check3_teacher.sh OUT [N]}" && cd "$1" && pwd)
N=${2:-20}
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
if ! [[ $N =~ ^[0-9]+$ ]] || ((N < 1 || N > 90)); then die "N must be from 1 to 90"; fi
require_setup
TEACHER_REPO=DCTR/FlashRobo-27B
TEACHER_REV=d10b47f5c647f3ad9712c8afacf3605428beda16
TEACHER=$OUT/models/flashrobo-27b
WINDOW=$((4096 + 128000)) # the server's context and the driver's --max-context
if [ "$(nvidia-smi -L | wc -l)" -ge 2 ]; then
    GPUS=0,1 TP=2
elif [ "$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits)" -ge 90000 ]; then
    GPUS=0 TP=1
else
    die "the teacher needs two GPUs or one with 96 GB or more: 56 GB of weights leave too little cache on one 80 GB GPU"
fi
RUN=$OUT/check3/$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN"

step "download $TEACHER_REPO@$TEACHER_REV"
hub_download "repo_id='$TEACHER_REPO', revision='$TEACHER_REV', local_dir='$TEACHER'"
serve "$GPUS" "$TEACHER" --tensor-parallel-size "$TP" --max-model-len "$WINDOW" --max-num-seqs 32 \
    --mamba-cache-mode align --enable-prefix-caching --limit-mm-per-prompt '{"image": 64, "video": 0}' \
    --generation-config vllm
tasks=$(for ((i = 0; i < N; i++)); do echo $((90 * i / N)); done | paste -sd, -)
# At most 32 episodes per server, FlashRobo's sessions per replica.
drive "$RUN" "$SIM_ENV" --qwen-thinking --max-context "$WINDOW" --concurrency $((N < 32 ? N : 32)) \
    --env-class libero90_env.Libero90Env --plan "libero_90:$tasks:0"

# Pass: at least 40% of the episodes succeed (8 of 20).
"$SIM_ENV/bin/python" - "$RUN" "$N" << 'EOF'
import json, sys
summary = json.load(open(f"{sys.argv[1]}/summary.json"))
results, turn = summary["results"], summary["timing"]["per_turn"]
n = int(sys.argv[2])
need = (2 * n + 4) // 5  # 40%, rounded up
assert results["complete"] and results["episodes"] == n, results
passed = results["success"] >= need
print(f"check 3 {'passes' if passed else 'fails'}: {results['success']} of {n} succeeded, the gate is {need}")
print(f"tokens per turn: mean {turn['completion_tokens']['mean']}, p90 {turn['completion_tokens']['p90']}; "
      f"seconds per turn: model {turn['model_s']['mean']}, simulator {turn['sim_s']['mean']}")
sys.exit(0 if passed else 1)
EOF
step "done: $RUN"
