#!/usr/bin/env bash
# The general check: one model, served by vLLM from its image on GPU 0, on GSM8K's test set (1,319), a 500-item
# MMLU-Pro subset and 300 calculator problems with tools (general/*.jsonl.gz, through Halo's eval_env.py: one sample,
# at most 4,096 tokens), then IFEval through lm-eval 0.4.13 (greedy, at most 4,096 tokens). Writes
# OUT/general/<time>/: <set>.json per eval_env.py set, ifeval/ (lm-eval's results and samples) and vllm.log.
#   bash competition/libero/general_check.sh OUT MODEL
# MODEL: base (Ministral 3 8B at its pinned revision), REPO@REVISION of full HF weights on the Hub, or a directory of
# them inside OUT.
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/general_check.sh OUT MODEL}" && cd "$1" && pwd)
MODEL=${2:?MODEL: base, REPO@REVISION or a directory inside OUT}
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
MAX_TOKENS=4096
BOXED='Solve the problem step by step and put your final numeric answer in \\boxed{}.'
TOOLS='Solve the problem, using the tools to compute. Put your final numeric answer in \\boxed{}.'
# exam_qa reads the first stated letter, so ask for one closing statement of it.
CHOICE='Answer the multiple-choice question. Think it through, then end your reply with the line: The answer is X, where X is one letter from A to J.'

case $MODEL in
    base)
        download_ministral
        WEIGHTS=$MINISTRAL
        ;;
    *@*)
        WEIGHTS=$OUT/models/${MODEL%@*}
        download_model "${MODEL%@*}" "${MODEL#*@}" "$WEIGHTS"
        ;;
    *)
        WEIGHTS=$(cd "$MODEL" && pwd)
        case "$WEIGHTS/" in "$OUT"/*) ;; *) die "$WEIGHTS is outside OUT, the one directory the server mounts" ;; esac
        ;;
esac
RUN=$OUT/general/$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN/data"
serve 0 "$WEIGHTS" --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
    --max-num-seqs 128 --enable-auto-tool-choice --tool-call-parser mistral

# general_set SET ENV KWARGS [CONTEXT]: general/SET.jsonl.gz through eval_env.py as ENV, results in RUN/SET.json.
general_set() {
    local set=$1 env=$2 kwargs=$3 ctx=${4:-}
    step "$set"
    gunzip -c "$HERE/general/$set.jsonl.gz" > "$RUN/data/$set.jsonl"
    docker run --rm --network host -e OPENAI_API_KEY=local -e HALO_SANDBOX_BACKEND=local -v "$REPO:/workspace" \
        -v "$OUT:$OUT" -w /workspace "$HALO_IMAGE" python scripts/environments/inference/eval_env.py \
        --env_type "$env" --split train --num_examples 0 --max_tokens "$MAX_TOKENS" --max_workers 64 \
        --request_timeout 600 --prompt_field prompt --answer_field answer --id_field id --env_kwargs "$kwargs" \
        ${ctx:+--context_fields "$ctx"} --base_url "http://127.0.0.1:$PORT/v1" --model policy \
        --dataset "$RUN/data/$set.jsonl" --num_samples 1 --output_path "$RUN/$set.json" < /dev/null
}
general_set gsm8k exam_qa "{\"system_prompt\":\"$BOXED\"}"
general_set mmlu_pro exam_qa "{\"system_prompt\":\"$CHOICE\"}" choices
general_set arith native_math "{\"system_prompt\":\"$TOOLS\"}"

step "ifeval"
docker run --rm --network host -e OPENAI_API_KEY=local -e NLTK_DATA="$OUT/cache/nltk" -v "$OUT:$OUT" "$HALO_IMAGE" \
    bash -c "set -e
        [ -x '$OUT/lmeval-env/bin/lm_eval' ] || { python -m venv --system-site-packages '$OUT/lmeval-env' &&
            '$OUT/lmeval-env/bin/pip' install -q 'lm-eval[api,ifeval]==0.4.13'; }
        mkdir -p '$OUT/cache/nltk'
        '$OUT/lmeval-env/bin/lm_eval' --model local-chat-completions --tasks ifeval --apply_chat_template \
            --model_args 'model=policy,base_url=http://127.0.0.1:$PORT/v1/chat/completions,num_concurrent=64,max_retries=3,tokenized_requests=False,timeout=600' \
            --gen_kwargs max_gen_toks=$MAX_TOKENS --output_path '$RUN/ifeval' --log_samples"
step "done: $RUN"
