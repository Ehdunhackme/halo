#!/usr/bin/env bash
# Check 1: base Ministral 3 8B as a LIBERO policy in FlashRobo's loop (libero_driver.py), with the settings of our
# first runs: vLLM on Halo's HF route with no tool parser and a 65,536-token window; temperature 1.0, top-p 0.95, strict
# parsing, at most 25 turns of 1,024 generated tokens; every episode in flight at once. N_EPISODES (default 40) are the
# four standard suites x tasks 0 to N_EPISODES/4-1 x trial 0. DRIVER_FLAGS go to the driver after these settings and
# override them, e.g. `--lenient-parse --temperature 0.15` for check 1b. One GPU (GPU 0).
# Writes OUT/check1/<time>/: summary.json, turns.csv, driver.log, vllm.log, episodes/.
#   bash competition/libero/check1_zero_shot.sh OUT [N_EPISODES] [DRIVER_FLAGS...]
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/check1_zero_shot.sh OUT [N_EPISODES] [DRIVER_FLAGS...]}" &&
    cd "$1" && pwd)
N=${2:-40}
shift $(($# < 2 ? $# : 2))
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
if ! [[ $N =~ ^[0-9]+$ ]] || ((N % 4 != 0 || N < 4 || N > 40)); then
    die "N_EPISODES must be a multiple of 4 from 4 to 40"
fi
require_setup
WINDOW=65536 # the server's context and the driver's --max-context: 25 turns of two 512 px frames, ~380 tokens each
RUN=$OUT/check1/$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN"

download_ministral
# No multimodal flag: vLLM 0.32 takes up to 999 images per prompt by default and Mistral 3 sets no cap.
serve 0 "$MINISTRAL" --config-format hf --load-format hf --tokenizer-mode hf --max-model-len "$WINDOW" \
    --max-num-seqs 64
last=$((N / 4 - 1))
drive "$RUN" "$SIM_ENV" --max-turn-tokens 1024 --max-context "$WINDOW" --concurrency "$N" \
    --plan "libero_spatial:0-$last:0+libero_object:0-$last:0+libero_goal:0-$last:0+libero_10:0-$last:0" "$@"

# Pass: every episode ran end to end, and the frames reached the model (two of ~380 tokens each put a first turn well
# past its ~550 text tokens).
"$SIM_ENV/bin/python" - "$RUN" "$N" << 'EOF'
import csv, json, sys
results = json.load(open(f"{sys.argv[1]}/summary.json"))["results"]
first = [int(row["prompt_tokens"]) for row in csv.DictReader(open(f"{sys.argv[1]}/turns.csv")) if row["turn"] == "0"]
assert results["complete"] and results["episodes"] == int(sys.argv[2]), results
assert not any(str(reason).startswith("request_error") for reason in results["end_reasons"]), results["end_reasons"]
assert min(first) >= 1000, f"first-turn prompts of {first} tokens: the frames did not reach the model"
print(f"check 1 passes: {results['episodes']} episodes ran end to end; {results['success']} succeeded, "
      f"{results['parse_failures']} ended on an unreadable action")
EOF
step "done: $RUN"
