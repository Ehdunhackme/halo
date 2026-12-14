#!/usr/bin/env bash
# Check 2: 20 optimizer steps of one-GPU LoRA SFT of Ministral 3 8B with Halo, in Halo's image on GPU 0, on multi-turn
# image rows built from the 32 public LIBERO episodes of DCTR/ours-infer-bench (convert_episodes.py drops the rows
# longer than the recipe's max_length), one row per step, with the recipe's SDPA attention. Prints the loss and peak
# memory per step and checks that the adapter saved with tensors in the language model only. Not a result.
# Writes OUT/check2/<time>/: rows.jsonl, rows.log, train.yaml, train.log, ckpt/.
#   bash competition/libero/check2_sft_smoke.sh OUT
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/check2_sft_smoke.sh OUT}" && cd "$1" && pwd)
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
require_setup
DATA_REPO=DCTR/ours-infer-bench
DATA_REV=171ab8249cd91b92c7464bb1e5d0ec0a860b85b5
DATA=$OUT/data/ours-infer-bench
RECIPE=examples/sft/ministral3/ministral3-8b-libero-lora.yaml
RUN=$OUT/check2/$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN"
require_free_gpus 0

download_ministral
step "download $DATA_REPO@$DATA_REV (traces/libero)"
hub_download "repo_id='$DATA_REPO', repo_type='dataset', revision='$DATA_REV', local_dir='$DATA',
    allow_patterns=['traces/libero/*']"

step "rows (log: $RUN/rows.log)"
halo python competition/libero/convert_episodes.py "$DATA/traces/libero" "$RECIPE" "$MINISTRAL" "$RUN/rows.jsonl" \
    > "$RUN/rows.log" 2>&1 ||
    {
        tail -40 "$RUN/rows.log"
        die "the conversion failed"
    }
grep '^kept ' "$RUN/rows.log"
sed "s|^- path/to/libero_rows.jsonl$|- $RUN/rows.jsonl|" "$REPO/$RECIPE" > "$RUN/train.yaml"
grep -q "^- $RUN/rows.jsonl$" "$RUN/train.yaml" || die "$RECIPE has no dataset line '- path/to/libero_rows.jsonl'"

step "20 LoRA steps on GPU 0 (log: $RUN/train.log)"
halo env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py "$RUN/train.yaml" \
    --model_name_or_path="$MINISTRAL" --output_dir="$RUN/ckpt" --max_steps=20 --gradient_accumulation_steps=1 \
    --save_strategy=steps --save_steps=20 --enable_efficiency_metrics=true > "$RUN/train.log" 2>&1 ||
    {
        tr '\r' '\n' < "$RUN/train.log" | grep -v '^\s*$' | tail -60
        die "training failed"
    }

# Pass: the loss falls (steps 16-20 against steps 1-5), the run ends without running out of memory, and the adapter
# holds tensors of the language model only. The trainer prints each step's logs, efficiency metrics included, as a dict.
step "report"
halo python - "$RUN/train.log" "$RUN/ckpt/checkpoint-20/adapter_model.safetensors" << 'EOF'
import re, statistics, sys
from safetensors import safe_open

def value(line, key):
    return float(re.search(rf"'{key}': '?([^,'}}]+)", line).group(1))

lines = re.split(r"[\r\n]+", open(sys.argv[1]).read())
steps = [line for line in lines if line.startswith("{") and "'loss': " in line]
assert len(steps) == 20, f"{len(steps)} logged steps in {sys.argv[1]}, want 20"
for i, line in enumerate(steps, 1):
    print(f"step {i:2d}  loss {value(line, 'loss'):.4f}  peak {value(line, 'peak_allocated_gb'):.1f} GiB")
losses = [value(line, "loss") for line in steps]
head, tail = statistics.fmean(losses[:5]), statistics.fmean(losses[-5:])
peak = max(value(line, "training_peak_allocated_gb") for line in steps)
with safe_open(sys.argv[2], "pt") as f:
    keys = list(f.keys())
outside = [key for key in keys if "language_model" not in key]
print(f"mean loss: steps 1-5 {head:.4f}, steps 16-20 {tail:.4f}; peak memory {peak:.1f} GiB")
print(f"adapter: {len(keys)} tensors, {len(keys) - len(outside)} in the language model, {len(outside)} outside it")
assert keys and not outside, f"adapter tensors outside the language model: {outside[:5]}"
print(f"check 2 {'passes' if tail < head else 'fails: the loss did not fall'}")
sys.exit(0 if tail < head else 1)
EOF
step "done: $RUN"
