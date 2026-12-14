# LIBERO eval and training (ft-mistral submission)

`eval.sh` is the submission's eval ([Eval](#eval)) and `train.sh` its training ([Training data](#training-data)). Checks
1-3 are the feasibility checks run before the project. Everything runs on one x86_64 Linux machine with NVIDIA GPUs and
Docker, such as a Lambda Cloud 1x or 8x H100 instance; every download is public, so no token is needed.

## Prerequisites

- An NVIDIA driver, and Docker with the NVIDIA Container Toolkit that your user can run without sudo. If `docker info`
  fails, run `sudo usermod -aG docker $USER` and log in again.
- `nvidia-smi`, `git`, `curl`, `getent`, `tar`, `sha256sum` and `patch` on the host.
- An output directory `OUT` outside the checkout with 100 GB free. Docker's own disk needs about 60 GB more for the two
  images (24 GB to download).
- For `eval.sh`, use one idle GPU at index 0. We recommend 200 GiB of free host RAM.
  The runner caps parallelism at 48 LIBERO and 32 LIBERO-Pro workers, matching the recorded runs.
  With less than 176 GiB available after vLLM starts, it queues the same episodes in smaller groups.
  Its estimate reserves 16 GiB and allows 2 GiB per worker, with a minimum group of three and two.
  These are planning estimates. Smaller hosts may take longer or still run out of memory.
- Access to GitHub, the Hugging Face Hub, Amazon ECR Public (the images), PyPI, download.pytorch.org and conda-forge
  (PEAR's simulator install).

## Run

From the root of the checkout:

```bash
OUT=/path/on/a/large/disk/libero-checks
bash competition/libero/setup.sh "$OUT"
bash competition/libero/check1_zero_shot.sh "$OUT"
bash competition/libero/check1_zero_shot.sh "$OUT" 40 --lenient-parse --temperature 0.15   # check 1b
bash competition/libero/check2_sft_smoke.sh "$OUT"
bash competition/libero/check3_teacher.sh "$OUT"
```

Run them one at a time: they share GPU 0, port 8000 and the server's container name. Check 3 takes one to two hours,
so start it under `nohup` or `tmux`. A dropped SSH session stops it otherwise.

| Step | What it does | GPUs | Downloads | Time |
|---|---|---|---|---|
| `setup.sh` | checks the GPUs, the disk and Docker; pulls the images; installs PEAR's LIBERO and LIBERO-Pro simulators under `OUT/work` | none | 24 GB of images | image pulls, then about 1 min each for LIBERO and LIBERO-Pro |
| `check1_zero_shot.sh` | serves base Ministral 3 8B with vLLM and runs 40 LIBERO episodes at once | GPU 0, 40 GB or more | 18 GB of weights | about 10 min |
| `check2_sft_smoke.sh` | converts 32 public LIBERO episodes to SFT rows and trains 20 LoRA steps with Halo | GPU 0, 80 GB | 38 MB of episodes, and check 1's weights | about 30 min |
| `check3_teacher.sh` | serves FlashRobo-27B and runs 20 LIBERO-90 episodes at once | GPUs 0 and 1, or one GPU with 96 GB or more | 56 GB of weights | one to two hours |

The install and check 1 times come from our cluster runs. The others are estimates. A 1x H100 machine runs setup and
checks 1 and 2. Check 3 refuses one 80 GB GPU, so it needs the 8x machine.

Checks 1 and 3 take an episode count after `OUT` (check 1: a multiple of 4 up to 40; check 3: up to 90). Check 1
passes any further arguments to the driver.

## Pass rules

| Check | Question | Pass if |
|---|---|---|
| 1 | Does Ministral run in FlashRobo's loop? | the loop runs end to end; timing measured |
| 1b | How much of base's failure is JSON format? | numbers for a fair baseline (no pass rule) |
| 2 | Can Halo train it? | loss falls, no out-of-memory, the adapter saves |
| 3 | Does the teacher succeed on our training tasks? | at least 8 of 20 succeed |

Each check prints `check N passes` when it passes. Otherwise it prints the reason and exits non-zero.

## Eval

`eval.sh` scores one model and is the submission's eval command. It runs `setup.sh` itself when `OUT` has none.

```bash
FLAT=1 bash competition/libero/eval.sh "$OUT" base 0,1,2             # the reported baseline (Ministral 3 8B, pinned)
FLAT=1 bash competition/libero/eval.sh "$OUT" wc-halo-team/ministral-3-8b-libero-t3p@48ea6986ee2b17d98db8d19af669a9b455fc2fe2 0,1,2 # full HF weights on the Hub
```

The fine-tuned model was trained on flat rows (`convert_episodes.py --flat-history`), so run it with `FLAT=1`: each
turn then sends its history as one user message. The reported baseline also ran `base` with `FLAT=1`; without it,
`base` runs turn by turn, its native chat form. `result.json` records the form under `sampling.flat_history`.

Each seed draws from FlashRobo's evaluation lists: 80 of the 976 LIBERO episodes FlashRobo-27B was not trained on,
two initial states of each task of the four standard suites, and 48 of LIBERO-Pro's 1,600, three per suite and
perturbation. Training uses LIBERO-90 without the 64 tasks that overlap a task of the four held-out suites or of LIBERO-Pro's
perturbed sets (`overlap.py OUT_JSON PRO_BDDL_DIR`): the
instruction equals, contains, is a step of or nearly matches a held-out instruction, or the goal in LIBERO's task file
equals, contains or is part of a held-out task's goal, whichever object instance it names. LIBERO's instructions share
templates, so the remaining 26 still read alike.
`sample_episodes.py` ranks each stratum's episodes by a hash of the seed, so a seed gives the same episodes on any
machine, and an unused seed gives fresh ones. Episodes run as in check 1: strict parsing, temperature 1.0, top-p 0.95
and 25 turns, here with 8,192 tokens per turn and a 65,536-token context. vLLM serves one GPU.
The startup message and each set's `args.json` record the chosen worker counts. Run
`bash competition/libero/test_eval_workers.sh` to check the budget and recorded concurrency without Docker.

The simulator keeps each episode's scene open between turns instead of rebuilding it and replaying the history:
FlashRobo's `PersistentLiberoEnv` for LIBERO and `persist_libero_pro_env.py` for LIBERO-Pro. FlashRobo's
`sim_persist_check.py` found both bit-identical to PEAR's replay path, in actions, state and pixels, over 40 episodes
each (962 turns), at about a sixth of the simulator time.

Each seed prints one `EVAL_RESULT` line per set with its success, the 95% Wilson interval and the parse-failure rate,
and writes `OUT/eval/<time>/s<seed>/result.json`. A lost episode or a server error fails the run; an HTTP 400 after a
turn that filled the context window counts as the model's failure, as in `results/`.

## Training data

To rebuild the training file from published records, run this from the repository root in the Halo environment.
Set `HALO_SCRATCH` to a persistent directory shared with the host. The final line checks the original run's hash.
We have not verified the complete Hub rebuild.

```bash
set -e
OUT="${HALO_SCRATCH:?}/libero-train"
RECIPE=examples/sft/ministral3/ministral3-8b-libero-lora.yaml
hf download wc-halo-team/ministral-3-8b-libero-t3p-data --repo-type dataset --revision 602c003ebac048ee1a7e17430672250ee135f26e --include 'episodes/*' --include 'replay/*' --include exclude.json --local-dir "$OUT"
hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 --revision fb3313d27dd71163eb24636a1845883489b542f2 --exclude '*.safetensors' --local-dir "$OUT/processor"
for kind in chat gsm8k tools
do
  gzip -dc "$OUT/replay/traj-$kind.jsonl.gz" > "$OUT/traj-$kind.jsonl"
done
python competition/libero/convert_episodes.py "$OUT"/episodes/* "$RECIPE" "$OUT/processor" "$OUT/libero-rows.jsonl" --exclude-tasks "$OUT/exclude.json" --per-teacher-turn --history-actions --flat-history --max-reply-tokens 2367
python competition/libero/general_replay.py rows "$OUT/traj-chat.jsonl" "$OUT/traj-gsm8k.jsonl" "$OUT/traj-tools.jsonl" "$RECIPE" "$OUT/processor" "$OUT/general-rows.jsonl"
python competition/libero/general_replay.py mix "$OUT/libero-rows.jsonl" "$OUT/general-rows.jsonl" "$OUT/rows.jsonl"
echo "e7f200f461a1c99ffbbc055b848bb2bbd8b3f7d9846133e07eaf012a360aedd7  $OUT/rows.jsonl" | sha256sum -c -
```

On the host, run `bash competition/libero/train.sh "$HALO_SCRATCH/libero-train" "$HALO_SCRATCH/libero-train/rows.jsonl" 3542`.

### How we collected the data

The driver and
`overlap.py` run with the LIBERO simulator's Python from `setup.sh` (the driver as `common.sh`'s `drive` runs it), the
other steps in the Halo image.

```bash
# 1. Teacher episodes: FlashRobo-27B served as in check 3, one driver run per collection (plans in the dataset card)
SIM_ENV/bin/python competition/libero/libero_driver.py --base-url URL --model policy --out EPISODES/<collection> \
    --plan 'libero_90:<tasks>:<trials>' --env-class libero90_env.Libero90Env --qwen-thinking \
    --concurrency 24 --max-turn-tokens 32768 --max-context 132096
# 1b. Takeover episodes: STUDENT (the model trained on the teacher episodes alone) plays, FlashRobo-27B takes over at a
#    turn drawn from FIRST..LAST. Round 1: FIRST..LAST 2..7, trials 0,29-49; round 2: 8..12, trials 1-22; each round
#    on the four plans 56,3,5,85 / 60,87,34,76 / 69,37,64,58 / 63,17,16,32. Round 3: STUDENT is
#    flyingturtleboop/ministral-3-8b-libero-t2, FIRST..LAST 5..12, trials 0-44, the same four plans.
#    Episodes land in OUT/collect/<time>/episodes.
bash competition/libero/collect.sh OUT STUDENT 'libero_90:56,3,5,85:0,29-49' 2 7
bash competition/libero/collect.sh OUT STUDENT 'libero_90:56,3,5,85:1-22' 8 12
bash competition/libero/collect.sh OUT T2 'libero_90:56,3,5,85:0-44' 5 12
# 2. General prompts, then base Ministral's replies to them (served as in general_check.sh)
python competition/libero/general_prompts.py PROMPTS --seed 1 --gsm8k 600 --arith 600 --chat 600
#    general_check.sh's gsm8k and arith eval_env.py lines, on PROMPTS/gsm8k_train.jsonl and PROMPTS/arith_train.jsonl,
#    each with --save_trajectories traj-gsm8k.jsonl or traj-tools.jsonl
python competition/libero/general_replay.py sample PROMPTS/chat_train.jsonl URL MODEL traj-chat.jsonl \
    --temperature 0.7 --max-tokens 4096
# 3. The tasks that overlap the eval. PRO_BDDL: the dataset's libero-pro-bddl/bddl_files, the 16
#    {suite}_{perturbation} folders of the 160 LIBERO-Pro task files the eval runs. Output: the dataset's exclude.json.
(cd libero-pro-bddl && sha256sum -c tasks.sha256)
LIBERO_CONFIG_PATH=SIM_ENV/etc/libero SIM_ENV/bin/python competition/libero/overlap.py exclude.json PRO_BDDL
echo "948889cf905c8dd4ba4615649f623830bed285ad6cd5e9e6692087e5b43ed61e  exclude.json" | sha256sum -c
# 4. Rows (MODEL: Ministral 3 8B's files, for its processor)
python competition/libero/convert_episodes.py EPISODES/* examples/sft/ministral3/ministral3-8b-libero-lora.yaml \
    MODEL libero-rows.jsonl --exclude-tasks exclude.json --per-teacher-turn --history-actions --flat-history \
    --max-reply-tokens 2367
python competition/libero/general_replay.py rows traj-chat.jsonl traj-gsm8k.jsonl traj-tools.jsonl \
    examples/sft/ministral3/ministral3-8b-libero-lora.yaml MODEL general-rows.jsonl
python competition/libero/general_replay.py mix libero-rows.jsonl general-rows.jsonl rows.jsonl
sha256sum rows.jsonl   # e7f200f461a1c99ffbbc055b848bb2bbd8b3f7d9846133e07eaf012a360aedd7
# 5. Training (place the generated rows.jsonl inside OUT)
bash competition/libero/train.sh "$OUT" "$OUT/rows.jsonl" 3542
```

`convert_episodes.py` sorts every episode path, so the row order, and with it the hash, follows the folder names. The
submitted rows read collection I first, then J, then A to H (their cluster folders sorted that way), and the dataset's
`episodes/` folders (`00-I`, `01-J`, `02-A` ... `09-H`) sort in the same order, followed by the takeover rounds
(`10-loop1-s1` ... `13-loop1-s4` for round 1, `14-n2-s1` ... `17-n2-s4` for round 2, in the plan order above, then
`18-r3`, round 3's four plans in one folder). 2,367 is the largest reply cap that keeps at least 85% of the teacher
turns of all 19 collections. Sampling is unseeded, so steps 1 and 2
give new episodes and replies; the hash holds for the dataset's own episodes and replay files.

## Outputs

Everything goes under `OUT`:

- `setup.json`: the seconds of the image pulls and the install, and the simulator's first reset.
- `check1/<time>/`, `check3/<time>/`: `summary.json` (success with its 95% interval, parse failures by kind, timing per
  turn and per episode), `turns.csv` (one row per model turn), `driver.log`, `vllm.log`, and `episodes/` with every
  frame, model output and action.
- `check2/<time>/`: `rows.jsonl`, `train.yaml`, `train.log` and the checkpoint in `ckpt/`.
- `models/`, `data/`, `pear/`, `flashrobo-envs/`, `flashrobo-episodes/` and `work/`: the downloads and the simulator
  environment.

Files written by the containers belong to root.

## Files

- `common.sh`: the pins and helpers the scripts share.
- `eval.sh` and `sample_episodes.py`: the eval and its seeded episode sample.
- `libero_driver.py`: FlashRobo's LIBERO driver with our changes, which its docstring lists (Apache-2.0).
- `summarize.py`: turns a driver run into `summary.json` and `turns.csv`.
- `collect.sh` and `libero90_subgoal_env.py`: takeover collection on LIBERO-90 training tasks: the student and
  FlashRobo-27B served together, the driver handing each episode to the teacher at a turn drawn from FIRST..LAST.
- `convert_episodes.py`: turns successful LIBERO episodes (DCTR/ours-infer-bench's traces or our driver's runs) into
  Halo SFT rows for [the recipe](../../examples/sft/ministral3/ministral3-8b-libero-lora.yaml). An episode longer
  than the recipe's `max_length` keeps its longest prefix of whole turns that fits. It skips an episode a stopped run
  left unfinished (no `episode.json`). For takeover episodes (the driver's `--teacher-url`, where the teacher finishes
  an episode the student started), `--per-teacher-turn` writes one row per teacher turn. `--max-reply-tokens N` cuts
  each episode before its first teacher reply over N tokens, so the rows prefer short reasoning; with
  `--history-actions` it drops only that turn's row. `--history-actions` keeps only the actions of earlier turns, as
  the driver does, and `--flat-history` puts each row's history in one user message, so a row holds one reply;
  evaluate such a model with the driver's `--flat-history`.
- `overlap.py`: lists the LIBERO-90 tasks that overlap the held-out suites or LIBERO-Pro's perturbed sets, for
  `convert_episodes.py --exclude-tasks`.
- `persist_libero_pro_env.py`: LIBERO-Pro on FlashRobo's persistent scene.
- `general_prompts.py` and `general_replay.py`: the general replay data. The first writes the prompts (GSM8K train,
  calculator problems, Tulu 3 persona instruction-following prompts sharing no word 8-gram with IFEval); the second
  turns the base model's answers into rows (`rows`: correct GSM8K and calculator answers, chat replies ended under
  the token cap) and appends them to the LIBERO rows (`mix`).
- `train.sh`: the submitted model's training from `general_replay.py mix`'s rows: a LoRA on the LIBERO rows, then a
  LoRA on the general rows trained on the LIBERO merge at full strength; the model merges the first at 0.9 and the
  second at 0.5.
- `general_check.sh` and `general/`: the general check (GSM8K test, a 500-item MMLU-Pro subset, 300 calculator
  problems with tools, IFEval) on one model.
  `prep_general.py --mmlu_pro 500 --arith 300 --seed 0 --out_dir competition/libero/general` wrote `general/`: all of
  openai/gsm8k's test split, 500 TIGER-Lab/MMLU-Pro test items drawn with seed 0, and 300 seeded calculator problems
  (half `a * b + c`, half modular powers).
- `results/`: the submitted model's (seeds 0-8) and the base model's (seeds 0-5) per-seed eval results and general
  check, `paired-base-vs-trained.txt`, the paired comparison over seeds 0-5, and `paired-t2-vs-trained.txt`, the
  submitted model against T2, the model it was chosen over, seeds 0-8. `goal-test/` holds the base model's, T2's and
  the submitted model's runs on 100 LIBERO-Goal starts no seed drew (`paired-goal-test.txt`). `paired-ta-vs-t2.txt`
  and `paired-g2clean-vs-t2.txt` are T2's own selection over two earlier candidates. Per seed and set: the driver's
  `summary.json`, `run_summary.json`, `args.json`, `episodes.csv` and `turns.csv`, from our cluster wrapper;
  `general/tools.json.gz` is `general_check.sh`'s calculator set. `results/training/` holds T3's training logs and the
  two merges that make the submitted model (`merge-libero-0.9.log`, `merge-general-0.5.log`).

Pinned versions: PEAR `f32aa1f`, FlashRobo `a49d1bc`, Ministral `fb3313d`, FlashRobo-27B `d10b47f`,
DCTR/ours-infer-bench `171ab82`, and the images `halo:hopper-1.3.0` and `halo:vllm-0.32.0`.
