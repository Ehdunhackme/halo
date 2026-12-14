#!/usr/bin/env bash
# CPU-only checks. No server, episodes, or benchmark results are created.
set -euo pipefail
OUT=$(mktemp -d)
trap 'rmdir "$OUT"' EXIT
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"

for invalid in "" unknown 0 25; do
    if (eval_workers "$invalid") >/dev/null 2>&1; then
        die "unexpected worker plan for '$invalid'"
    fi
done
[[ $(eval_workers 26) == "3 2" ]]
[[ $(eval_workers 175) == "45 30" ]]
[[ $(eval_workers 176) == "48 32" ]]
[[ $(eval_workers 1024) == "48 32" ]]

read -r standard pro <<< "$(eval_workers 200)"
for model in base trained; do
    last=5
    if [[ $model == trained ]]; then last=8; fi
    for ((seed=0; seed<=last; seed++)); do
        dir=$HERE/results/$model/s$seed
        grep -Eq "\"concurrency\":[[:space:]]*$standard," "$dir/libero/args.json"
        grep -Eq "\"concurrency\":[[:space:]]*$pro," "$dir/libero_pro/args.json"
    done
done
echo "Worker limits match all six base and nine trained seeds."
