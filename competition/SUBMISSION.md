# Ministral 3 8B as a LIBERO robot policy

- Track: ft-mistral
- Best-use tracks: modal
- Team lead: @Ehdunhackme
- [Competition post on X](https://x.com/praneethsamine/status/2132344563805077981) · [Reply with the writeup](https://x.com/praneethsamine/status/2132344767828901937)
- Branch of the public fork that holds the final code: ft-mistral-submit
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16 at `fb3313d27dd71163eb24636a1845883489b542f2`
- [Writeup](https://huggingface.co/spaces/wc-halo-team/ministral-3-8b-libero-writeup) · [Model](https://huggingface.co/wc-halo-team/ministral-3-8b-libero-t3p) · [Training data](https://huggingface.co/datasets/wc-halo-team/ministral-3-8b-libero-t3p-data)

## What changed and why

Base Ministral rarely issued commands the simulator could read. We trained it with Halo LoRA SFT on 3,542
FlashRobo-27B turns from successful LIBERO-90 demonstrations and recoveries. During recovery, the student
starts the task and the teacher takes over. Only teacher actions contribute to the robotics loss. To retain
general skills, we trained a second adapter on 1,453 examples from the base model and merged the robotics
and replay adapters at weights of 0.9 and 0.5.

## Results

| Matched starts | Base | Our post-trained model |
| --- | ---: | ---: |
| LIBERO, seeds 0–5 | 0/480 | 47/480 |
| LIBERO-Goal subset | 0/120 | 26/120 |
| LIBERO-Pro, seeds 0–5 | 0/288 | 22/288 |
| New Goal layouts | 0/100 | 16/100 |

We used one GPU per seed across separate jobs on H100 and H200 for our model and H200 for base.
Seeds select the episodes. Generation uses temperature 1.0 and top-p 0.95 without a fixed sampling seed.
The command below reruns seeds 0–2, where our model scored 25/240 on LIBERO and 9/144 on Pro.

## How to reproduce

From this branch on the [evaluation host](libero/README.md#prerequisites), set `HALO_SCRATCH` outside the checkout.
Use idle GPU 0. Available host RAM limits parallel workers while episode counts stay fixed.
Run the same command with `base` in place of the checkpoint for the baseline.

```bash
FLAT=1 bash competition/libero/eval.sh "${HALO_SCRATCH:?set HALO_SCRATCH to a directory with 100 GB free}/libero-eval" wc-halo-team/ministral-3-8b-libero-t3p@48ea6986ee2b17d98db8d19af669a9b455fc2fe2 0,1,2
```

[Rebuild the rows](libero/README.md#training-data) and verify their checksum before training.

```bash
bash competition/libero/train.sh "${HALO_SCRATCH:?set HALO_SCRATCH to a directory with 100 GB free}/libero-train" "$HALO_SCRATCH/libero-train/rows.jsonl" 3542
```

## What it builds on

FlashRobo supplies the driver and episode lists, PEAR the controller and simulator interface, and LIBERO and
LIBERO-Pro the tasks. We used GSM8K, Tulu 3 persona IF, IFEval, MMLU-Pro and lm-eval for replay or general checks.
The [manifest](submission.yaml) lists sources and revisions.

## Limits

We trained the submitted model once and used some of the reported seeds to select it. The new layouts cover
only Goal. The measurements used cluster wrappers. Full Docker runtime is unverified. All tasks were simulated.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @psamin, 2026-12-12
- Rules read and accepted by: @randyxian08, 2026-12-13
- Rules read and accepted by: @Ehdunhackme, 2026-12-13
- Rules read and accepted by: @1clarkj, 2026-12-10
