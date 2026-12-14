#!/usr/bin/env bash
# The ft-mistral eval: one model as a LIBERO robot policy in FlashRobo's loop (libero_driver.py: PEAR's prompt, cameras,
# action format and controller, strict parsing, temperature 1.0, top-p 0.95, at most 25 turns) on held-out episodes
# that sample_episodes.py draws from each seed out of FlashRobo's evaluation lists: 80 of the 976 LIBERO episodes it
# held out of its training (2 of each of the four standard suites' 40 tasks) and 48 of LIBERO-Pro's 1,600 (3 per
# suite and perturbation). A turn generates at most 8,192 tokens and an episode's context holds 65,536. The simulator
# keeps each episode's scene open between turns (FlashRobo's persistent scene, bit-identical to PEAR's replay path and
# about 6x faster). vLLM serves the model once from Halo's image on GPU 0, as in the single-GPU runs. A seed
# runs both sets at once, the seeds one after another. Runs setup.sh first when OUT has no setup.json.
# Prints one EVAL_RESULT line per seed and set; writes OUT/eval/<time>/s<seed>/: result.json, the episode files, and
# per set the driver run (summary.json, turns.csv, driver.log, episodes/). OUT/eval/<time>/vllm.log holds the server's.
#   [FLAT=1] bash competition/libero/eval.sh OUT MODEL SEEDS
# MODEL: base (Ministral 3 8B at its pinned revision), REPO@REVISION of full HF weights on the Hub, or a directory of
# them inside OUT. SEEDS: one seed or a comma list, e.g. 0,1,2. FLAT=1 sends each turn's history as one user message
# (the driver's --flat-history), the form convert_episodes.py --flat-history trains; the default is turn by turn.
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/eval.sh OUT MODEL SEEDS}" && cd "$1" && pwd)
MODEL=${2:?MODEL: base, REPO@REVISION or a directory inside OUT}
SEEDS=${3:?SEEDS: one seed or a comma list, e.g. 0,1,2}
FLAT=${FLAT:-0}
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
[[ $SEEDS =~ ^[0-9]+(,[0-9]+)*$ ]] || die "SEEDS must be integers joined by commas, not $SEEDS"
[[ $FLAT =~ ^[01]$ ]] || die "FLAT must be 0 or 1, not $FLAT"
history=()
((FLAT == 0)) || history=(--flat-history)
N_LIBERO=80
N_PRO=48
TURN_TOKENS=8192 # the teacher's turns on check 3: p99 7,476 tokens, 1 of 136 over this
WINDOW=65536     # the server's context and the driver's --max-context; 25 turns of frames take ~19k of it

if [[ ! -s "$OUT/setup.json" || ! -x "$SIM_ENV/bin/python" || ! -x "$SIM_PRO_ENV/bin/python" ]]; then
    bash "$HERE/setup.sh" "$OUT"
fi
require_free_gpus 0
case $MODEL in
    base)
        download_ministral
        WEIGHTS=$MINISTRAL LABEL=$MINISTRAL_REPO@$MINISTRAL_REV
        ;;
    *@*)
        WEIGHTS=$OUT/models/${MODEL%@*} LABEL=$MODEL
        download_model "${MODEL%@*}" "${MODEL#*@}" "$WEIGHTS"
        ;;
    *)
        WEIGHTS=$(cd "$MODEL" && pwd) LABEL=$MODEL
        case "$WEIGHTS/" in "$OUT"/*) ;; *) die "$WEIGHTS is outside OUT, the one directory the server mounts" ;; esac
        ;;
esac
RUN=$OUT/eval/$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN"
serve 0 "$WEIGHTS" --config-format hf --load-format hf --tokenizer-mode hf --max-model-len "$WINDOW" \
    --max-num-seqs 64 --data-parallel-size 1

# Measure after loading the model. Only queue width changes, never the seed sample.
available_gib=$(awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo)
workers=$(eval_workers "$available_gib")
read -r libero_workers pro_workers <<< "$workers"
step "$available_gib GiB available: $libero_workers LIBERO and $pro_workers LIBERO-Pro workers per seed"

for seed in ${SEEDS//,/ }; do
    dir=$RUN/s$seed
    mkdir -p "$dir/libero" "$dir/libero_pro"
    PYTHONPATH="$PEAR" LIBERO_CONFIG_PATH="$SIM_ENV/etc/libero" "$SIM_ENV/bin/python" "$HERE/sample_episodes.py" \
        "$seed" "$N_LIBERO" "$N_PRO" "$FR_EPISODES/libero_heldout_976.json" "$FR_EPISODES/libero_pro_1600.json" "$dir"
    drive "$dir/libero" "$SIM_ENV" --episode-file "$dir/libero.json" --concurrency "$libero_workers" \
        --env-class persist_libero_env.PersistentLiberoEnv --max-turn-tokens "$TURN_TOKENS" --max-context "$WINDOW" \
        "${history[@]}" &
    libero=$!
    drive "$dir/libero_pro" "$SIM_PRO_ENV" --episode-file "$dir/libero_pro.json" --concurrency "$pro_workers" \
        --env-class persist_libero_pro_env.PersistentLiberoProEnv --max-turn-tokens "$TURN_TOKENS" \
        --max-context "$WINDOW" "${history[@]}" &
    pro=$!
    wait "$libero" || die "seed $seed: the LIBERO run failed; its log: $dir/libero/driver.log"
    wait "$pro" || die "seed $seed: the LIBERO-Pro run failed; its log: $dir/libero_pro/driver.log"

    # A server error ends an episode as a failure the model did not make, so any one fails the run. An HTTP 400 after a
    # turn that left the window no room for the next prompt is the model's own failure (base's 8,192-token replies).
    "$SIM_ENV/bin/python" - "$dir" "$LABEL" "$seed" "$N_LIBERO" "$N_PRO" << 'EOF'
import hashlib, json, sys
from pathlib import Path
seed_dir, model, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
result = {"model": model, "seed": seed}
for name, n in (("libero", int(sys.argv[4])), ("libero_pro", int(sys.argv[5]))):
    results = json.loads((seed_dir / name / "summary.json").read_text())["results"]
    args = json.loads((seed_dir / name / "args.json").read_text())
    assert results["complete"] and results["episodes"] == n, f"{name}: {results['episodes']} of {n} episodes finished"
    errors = []
    for path in sorted((seed_dir / name / "episodes").glob("*/episode.json")):
        reason = json.loads(path.read_text())["end_reason"]
        turns = (path.parent / "turns.jsonl").read_text().splitlines()
        if reason.startswith("request_error: <HTTPError 400") and turns:
            last = json.loads(turns[-1])
            if last["prompt_tokens"] + last["completion_tokens"] > args["max_context"] - 2048:
                continue
        if reason.startswith("request_error"):
            errors.append(path.parent.name)
    assert not errors, f"{name}: episodes ended on server errors: {errors}"
    result[name] = {
        **results,
        "episodes_sha256": hashlib.sha256((seed_dir / f"{name}.json").read_bytes()).hexdigest(),
        "sampling": {k: args[k] for k in ("temperature", "top_p", "top_k", "max_rounds", "max_turn_tokens",
                                          "max_context", "flat_history")},
    }
    keys = ("episodes", "success", "success_rate", "success_wilson95", "parse_failure_rate")
    print("EVAL_RESULT " + json.dumps({"model": model, "seed": seed, "set": name, **{k: results[k] for k in keys}}))
(seed_dir / "result.json").write_text(json.dumps(result, indent=1))
EOF
done
step "done: $RUN"
