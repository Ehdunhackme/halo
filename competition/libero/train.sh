#!/usr/bin/env bash
# The submitted model's training, in Halo's image on GPU 0: a LoRA (the recipe) on the LIBERO rows, merged into Ministral
# 3 8B at full strength, then a second LoRA on the general rows from that merge, every assistant turn trained. The model
# is Ministral 3 8B with the LIBERO LoRA merged at 0.9 x its delta (lora_alpha x 0.9), then the general LoRA at 0.5.
# ROWS is general_replay.py mix's output: its first N rows are the LIBERO rows, the rest the general
# rows. Writes OUT/train/<time>/: the two checkpoints, their logs, and model/, the merged weights eval.sh serves.
#   bash competition/libero/train.sh OUT ROWS N
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/train.sh OUT ROWS N}" && cd "$1" && pwd -P)
ROWS=$(realpath "${2:?ROWS: general_replay.py mix output}")
N=${3:?N: the number of LIBERO rows at the head of ROWS}
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
RECIPE=examples/sft/ministral3/ministral3-8b-libero-lora.yaml
LIBERO_SCALE=0.9
GENERAL_SCALE=0.5
SEED=42
[[ $N =~ ^[1-9][0-9]*$ ]] || die "N must be a positive integer, not $N"
[ -s "$ROWS" ] || die "$ROWS is missing: put the dataset's rows.jsonl there"
case "$ROWS" in "$OUT"/*) ;; *) die "$ROWS is outside OUT, the one directory the container mounts" ;; esac
require_free_gpus 0
download_ministral
W=$OUT/train/$(date +%Y%m%d-%H%M%S)
mkdir -p "$W"
head -n "$N" "$ROWS" > "$W/rows-libero.jsonl"
tail -n +"$((N + 1))" "$ROWS" > "$W/rows-general.jsonl"
[ "$(wc -l < "$W/rows-libero.jsonl")" = "$N" ] && [ -s "$W/rows-general.jsonl" ] ||
    die "ROWS holds $(wc -l < "$ROWS") rows: not N LIBERO rows followed by general rows"
if grep -q '^{"episode": "general-' "$W/rows-libero.jsonl"; then die "N is too large: the first $N rows hold a general row"; fi
if grep -vq '^{"episode": "general-' "$W/rows-general.jsonl"; then die "N is too small: a LIBERO row follows row $N"; fi

# train TAG ROWS_FILE BASE: the recipe's LoRA on ROWS_FILE from BASE, its last checkpoint in W/ckpt-TAG.
train() {
    local tag=$1 rows=$2 base=$3
    step "train $tag on $(wc -l < "$rows") rows from $base"
    sed "s|^- path/to/libero_rows.jsonl$|- $rows|" "$REPO/$RECIPE" > "$W/$tag.yaml"
    grep -qx -- "- $rows" "$W/$tag.yaml" || die "$RECIPE has no dataset line to replace"
    halo env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py "$W/$tag.yaml" \
        --model_name_or_path="$base" --output_dir="$W/ckpt-$tag" --tools_field=tools --seed="$SEED" \
        --report_to=none > "$W/train-$tag.log" 2>&1 || { tail -40 "$W/train-$tag.log"; die "training $tag failed"; }
}

# merge TAG BASE SCALE OUT: SCALE x the delta of W/ckpt-TAG's last checkpoint merged into BASE, written to W/OUT.
merge() {
    local tag=$1 base=$2 scale=$3 out=$4 ckpt
    ckpt=$(ls -d "$W/ckpt-$tag"/checkpoint-* | sort -V | tail -1)
    step "merge $tag at $scale x the delta into $out"
    rm -rf "$W/merge-src" && mkdir "$W/merge-src"
    find "$ckpt" -maxdepth 1 -type f ! -name '*.pt' ! -name '*.pth' -exec cp {} "$W/merge-src/" \;
    # PEFT scales the delta by lora_alpha / r; the merge loads the base the adapter config names.
    halo python - "$W/merge-src/adapter_config.json" "$scale" "$base" > "$W/merge-$out.log" << 'EOF'
import json, sys
path, scale, base = sys.argv[1], float(sys.argv[2]), sys.argv[3]
config = json.load(open(path))
assert not config.get("use_rslora") and not config.get("use_dora") and not config.get("alpha_pattern"), config
config["lora_alpha"] *= scale
config["base_model_name_or_path"] = base
json.dump(config, open(path, "w"))
print(f"merge scale {scale}: lora_alpha {config['lora_alpha']}, base {base}")
EOF
    halo python scripts/after_training/merge_peft_adapters.py --adapter_dir "$W/merge-src" --output_dir "$W/$out" \
        >> "$W/merge-$out.log" 2>&1 || { tail -40 "$W/merge-$out.log"; die "merging $tag failed"; }
    rm -rf "$W/merge-src"
}
train libero "$W/rows-libero.jsonl" "$MINISTRAL"
merge libero "$MINISTRAL" 1 libero
train general "$W/rows-general.jsonl" "$W/libero"
merge libero "$MINISTRAL" "$LIBERO_SCALE" libero-scaled
merge general "$W/libero-scaled" "$GENERAL_SCALE" model
step "done: $W/model (FLAT=1 bash competition/libero/eval.sh $OUT $W/model 0,1,2)"
