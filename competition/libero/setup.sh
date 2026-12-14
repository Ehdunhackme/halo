#!/usr/bin/env bash
# Prepares an x86_64 Linux machine with NVIDIA GPUs and Docker for the LIBERO checks, everything under OUT: checks the
# GPUs, OUT's free disk and Docker's GPU access, pulls Halo's training and vLLM images, and installs PEAR's LIBERO and
# LIBERO-Pro simulators with PEAR's own installer (uv, Python 3.10, LIBERO and LIBERO-PRO at PEAR's pinned commits,
# LIBERO-Pro's perturbed tasks, robosuite, MuJoCo and Mesa, then its check that renders one episode's first
# observation) beside FlashRobo's LIBERO-90 env classes and evaluation episode lists. Writes the timings to
# OUT/setup.json, which the checks and eval.sh require. Safe to run again.
#   bash competition/libero/setup.sh OUT
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: bash competition/libero/setup.sh OUT}" && cd "$1" && pwd)
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
MIN_FREE_GB=100 # the two models (17 GB + 56 GB), the simulator environment and the runs
PEAR_COMMIT=f32aa1f7c2ec9c3f45630cc9f8541b3201e8e087
FLASHROBO_COMMIT=a49d1bcf43bcba869a949ce69043b6bf63616cfa
FLASHROBO=https://raw.githubusercontent.com/xiyuanyang45/FlashRobo/$FLASHROBO_COMMIT

rm -f "$OUT/setup.json"
mkdir -p "$OUT/logs" "$PEAR" "$FR_ENVS" "$FR_EPISODES"

step "preflight"
[ "$(uname -m)" = x86_64 ] || die "this is $(uname -m): Halo's images are x86_64"
for tool in docker nvidia-smi curl git getent tar sha256sum patch; do
    command -v "$tool" > /dev/null || die "$tool is missing on this machine: install it"
done
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
free -g | head -2
free_gb=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
echo "free on $OUT: $free_gb GB"
[ "$free_gb" -ge "$MIN_FREE_GB" ] || die "$OUT has $free_gb GB free, the checks need $MIN_FREE_GB GB"
docker info > /dev/null 2>&1 ||
    die "docker does not answer for $(id -un): add yourself to the docker group (sudo usermod -aG docker $(id -un)) and log in again"

step "pull $HALO_IMAGE and $VLLM_IMAGE"
t=$SECONDS
docker pull -q "$HALO_IMAGE"
docker pull -q "$VLLM_IMAGE"
pull_s=$((SECONDS - t))

step "Docker's GPUs"
host_gpus=$(nvidia-smi -L | wc -l)
docker_gpus=$(docker run --rm --gpus all "$HALO_IMAGE" nvidia-smi -L | wc -l) ||
    die "docker run --gpus all failed: install and configure the NVIDIA Container Toolkit"
[ "$docker_gpus" = "$host_gpus" ] ||
    die "Docker sees $docker_gpus of the $host_gpus GPUs: install and configure the NVIDIA Container Toolkit"
echo "$docker_gpus GPUs"

step "PEAR at $PEAR_COMMIT, FlashRobo's env classes and episode lists at $FLASHROBO_COMMIT"
curl -fsSL "https://codeload.github.com/mit-han-lab/pear/tar.gz/$PEAR_COMMIT" | tar -xz --strip-components=1 -C "$PEAR"
for f in libero90_env.py persist_libero_env.py persist_scene.py; do
    curl -fsSL -o "$FR_ENVS/$f" "$FLASHROBO/2_multi_token_prediction/data/envs/$f"
done
for f in libero_heldout_976.json libero_pro_1600.json; do
    curl -fsSL -o "$FR_EPISODES/$f" "$FLASHROBO/evaluation/episodes/$f"
done

step "PEAR's LIBERO install (log: $OUT/logs/libero-install.log)"
t=$SECONDS
WORK_DIR=$WORK bash "$PEAR/scripts/install.sh" libero > "$OUT/logs/libero-install.log" 2>&1 ||
    {
        tail -60 "$OUT/logs/libero-install.log"
        die "PEAR's LIBERO install failed"
    }
install_s=$((SECONDS - t))

step "PEAR's LIBERO-Pro install (log: $OUT/logs/libero-pro-install.log)"
t=$SECONDS
WORK_DIR=$WORK bash "$PEAR/scripts/install.sh" libero_pro > "$OUT/logs/libero-pro-install.log" 2>&1 ||
    {
        tail -60 "$OUT/logs/libero-pro-install.log"
        die "PEAR's LIBERO-Pro install failed"
    }
pro_install_s=$((SECONDS - t))
# The installer's check prints the first reset (scene build, reset, settling, two renders) as "LiberoEnv: ... in N s".
"$SIM_ENV/bin/python" - "$OUT/logs/libero-install.log" "$pull_s" "$install_s" "$pro_install_s" \
    > "$OUT/setup.json.tmp" << 'EOF'
import json, re, sys
check = [line.strip() for line in open(sys.argv[1]) if line.startswith("LiberoEnv: ")][-1]
first_reset = float(re.search(r" in ([\d.]+) s", check).group(1))
print(json.dumps({"pull_s": int(sys.argv[2]), "install_s": int(sys.argv[3]), "pro_install_s": int(sys.argv[4]),
                  "first_reset_s": first_reset, "check": check}))
EOF
mv "$OUT/setup.json.tmp" "$OUT/setup.json"
cat "$OUT/setup.json"
step "done: image pulls $pull_s s, LIBERO install $install_s s, LIBERO-Pro install $pro_install_s s"
