# Ministral 3 8B as a LIBERO Robot Policy

White Circle Halo Competition · track ft-mistral · best-use track: Modal

**Team lead: @Ehdunhackme** · Team: @Ehdunhackme, @randyxian08, @1clarkj, @psamin

## Summary

Robot policies are moving from hand-coded controllers to agents that look, reason and act in a loop, and the best of these are large, specialized models. FlashRobo-27B, for example, drives a simulated robot arm purely through text. We asked a harder question: can a small, general-purpose 8B chat model learn the same closed-loop control, using only Halo post-training?

Before our post-training, Ministral 3 8B solves 0/120 held-out LIBERO-Goal runs (seeds 0–5), and 444 of its 480 runs across all four suites end on an action the driver cannot parse.

We LoRA fine-tuned it with Halo SFT on 3,542 turns from the 27B teacher, mixing normal teacher runs with three rounds of takeover rescues on non-overlapping LIBERO-90 tasks. We then merged the LIBERO LoRA at 0.9 weight with a 0.5-weight replay LoRA trained on the base model's own outputs to keep general skills intact, yielding **our submitted model**.

Our model solves **47/480 (9.8%)** held-out runs across all four LIBERO suites on seeds 0–5 (**66/720, 9.2%** on seeds 0–8) and **16/100 (16%)** on a LIBERO-Goal test set run once (base: 0/100), while passing all four general benchmarks.

| Benchmark | Base | Our model |
|---|---|---|
| **Held-out LIBERO, all 4 suites (seeds 0–5)** | 0/480 | **47/480 (9.8%)** |
| **Held-out LIBERO, all 4 suites (seeds 0–8)** | – | **66/720 (9.2%)** |
| **LIBERO-Goal, held-out (seeds 0–5)** | 0/120 | **26/120 (21.7%)** |
| **LIBERO-Goal held-out test (100 new starts, run once)** | 0/100 | **16/100 (16%)** |

Going from 0% to 9.8% across all four suites (and 0% to 16% on the LIBERO-Goal test set) is the jump from a model that rarely issues a valid action to one that finishes multi-step manipulation tasks on its own.

## What we did and why

FlashRobo-27B controls a LIBERO arm through text: each turn, it reads two camera frames and the arm state, reasons, and outputs one JSON action. Training an 8B model only on the teacher's runs (behavior cloning) breaks down once the student makes a small mistake and lands in states the teacher never saw. To teach recovery, we let an earlier version of our model drive and had the teacher take over partway through (DAgger-style), computing training loss only on the teacher's turns. We ran three takeover rounds, and trained each new model from the base on all turns collected so far.

## Why this is hard

- **No robot-action training to build on.** The base model starts from zero on this task. It has to learn the action format, the arm's coordinate frame and the physics of grasping from a few thousand teacher turns.
- **Closed loop, long horizon.** Each episode is up to 25 decisions, and one bad move compounds: the arm drifts into states no demonstration covers. This is why plain imitation fails and the takeover data matters.
- **A 3x smaller student, one GPU, no robot pretraining.** Our model learns from a 27B teacher on a single H200 with LoRA, and keeps its general skills (MMLU-Pro 0.652 vs. the base model's 0.644).
- **Strict eval.** Training never sees an eval task: 64 of 90 LIBERO-90 tasks are dropped for overlap, and every score is on held-out episodes, including perturbed LIBERO-Pro tasks.

## Method

| Part | Details |
|---|---|
| Training flow | **Base** (Ministral 3 8B) → **teacher-only model** → rounds 1–2 of takeovers (the teacher-only model drives) → **round-2 model (`T2`)** → round 3 of takeovers (`T2` drives) → **full-weight round-3 model (`T3`)** → **our model (`T3′`)**: `T3` with its LIBERO LoRA scaled to 0.9. Each model is trained from the base on all turns collected up to then |
| Training data | 3,542 teacher turns across 332 distinct task and trial pairs, drawn from FlashRobo-27B's own runs plus three DAgger-style takeover rounds (round 1: teacher takes over at turns 2–7; round 2: turns 8–12; round 3: turns 5–12) |
| Reply cap | Teacher replies over 2,367 tokens are dropped (keeps ≥ 85% of teacher turns) |
| Overlap filter | `competition/libero/overlap.py` drops 64/90 LIBERO-90 tasks matching evals; we train on 16 of the remaining 26 (the teacher succeeded on only those 16, and rows come only from successful episodes) |
| Replay LoRA | Merged at 0.5 weight; 1,453 base-model outputs, kept only when correct (GSM8K, calculator tool calls) or finished under the token cap (instruction-following) |
| LIBERO LoRA | Merged at 0.9 weight (scaling down full-weight `T3` to form our model `T3′`), which keeps general knowledge at the base model's level (MMLU-Pro 0.652 vs. 0.644) |
| LoRA recipe | `examples/sft/ministral3/ministral3-8b-libero-lora.yaml`: `r=64`, `alpha=128`, `lr=1e-4`, 1 epoch, 1× H200 |

## Limitations

- Success rates are still low, and picking the final model on the same seeds biases reported scores up.
- On LIBERO-Goal alone, our model's lead over our round-2 model (`T2`) (30 vs. 24 of 180) is not statistically significant (p = 0.19).
- On the seeds run after our round-3 recipe (`T3`) was designed (seeds 3–8), our model's lead over `T2` shrinks (41 vs. 34 of 480, p = 0.21).
- Some failures happen when replies get cut off at the 8,192-token limit.
- Tested in simulation only (no real robot).

## How to reproduce

Evaluate our model (`T3′`; requires idle GPUs on the node; host setup in `competition/libero/README.md`):

    FLAT=1 bash competition/libero/eval.sh "${HALO_SCRATCH:?set HALO_SCRATCH to a directory with 100 GB free}/libero-eval" wc-halo-team/ministral-3-8b-libero-t3p@48ea6986ee2b17d98db8d19af669a9b455fc2fe2 0,1,2

Use `base` instead of the model ID to evaluate the baseline.

Build `$HALO_SCRATCH/libero-train/rows.jsonl` from the [published episodes and replay logs](README.md#training-data). Verify its checksum and train on a host with at least 16 CPUs.

    bash competition/libero/train.sh "${HALO_SCRATCH:?set HALO_SCRATCH to a directory with 100 GB free}/libero-train" "$HALO_SCRATCH/libero-train/rows.jsonl" 3542

## Third-party materials

- **FlashRobo** (`github.com/xiyuanyang45/FlashRobo @a49d1bc`): driver, env classes, held-out eval lists
- **FlashRobo-27B** (`huggingface.co/DCTR/FlashRobo-27B @d10b47f`): teacher model
- **PEAR** (`github.com/mit-han-lab/pear @f32aa1f`): LIBERO wrapper, prompt, action format, controller
- **LIBERO** (`@8f1084e`, Liu et al., 2023) & **LIBERO-Pro** (`@eafdb80`): tasks and simulator
- **GSM8K, Tulu 3 persona IF, IFEval, MMLU-Pro, lm-eval 0.4.13**: replay data and general evals

## Platforms used

| Platform | Usage | Cost |
|---|---|---|
| Modal (competition credits) | Training earlier candidates, general benchmarks, evals | ~$230 metered ($0 billed) |
| Hugging Face Jobs (prepaid credits) | Training our round-2 model (`T2`), the student for round 3 (1× H200) | Prepaid ($0 billed) |
| PACE & Futurama (Georgia Tech) | Data collection, round-3 (`T3`) training, most evals | Free |
| Hugging Face Hub & Spaces | Model, dataset, writeup | Free |

One Modal app ran every job on its own single-H200 container: four candidate trainings we did not submit, general benchmarks for most candidates, and LIBERO evals including our model's held-out LIBERO-Goal test. Because the containers run side by side, one candidate's general check and six eval seeds could run at once, about 1 hour of wall-clock instead of about 6 back to back.

## Links

- **Model:** [wc-halo-team/ministral-3-8b-libero-t3p](https://huggingface.co/wc-halo-team/ministral-3-8b-libero-t3p)
- **Dataset:** [wc-halo-team/ministral-3-8b-libero-t3p-data](https://huggingface.co/datasets/wc-halo-team/ministral-3-8b-libero-t3p-data)
- **Code:** `Ehdunhackme/halo`, branch `ft-mistral-submit`
- [Team writeup and simulator replay](https://huggingface.co/spaces/wc-halo-team/ministral-3-8b-libero-writeup)

---

## Supporting results

All four LIBERO suites (temp 1.0, top-p 0.95, vLLM 0.32.0, 1 GPU (H100 or H200) per seed):

| Benchmark | Base | Round-2 (`T2`) | Our model (`T3′`) | Our model vs. `T2` (one-sided p) |
|---|---|---|---|---|
| Held-out LIBERO, seeds 0–5 | 0/480 | 26/480 (5.4%) | **47/480 (9.8%)** | 0.004 |
| Held-out LIBERO, seeds 0–8 | – | 44/720 (6.1%) | **66/720 (9.2%)** | 0.011 |
| LIBERO-Pro, seeds 0–5 | 0/288 | 13/288 (4.5%) | **22/288 (7.6%)** | 0.054 |
| LIBERO-Pro, seeds 0–8 | – | 19/432 (4.4%) | **32/432 (7.4%)** | 0.027 |
| LIBERO-Goal, seeds 0–8 | – | 24/180 (13.3%) | **30/180 (16.7%)** | 0.19 |
| LIBERO-Goal held-out test (100 new starts, run once) | 0/100 | 8/100 (8%) | **16/100 (16%)** | 0.038 |

General benchmarks (same harness for all three):

| Benchmark | Base | Round-2 (`T2`) | Our model (`T3′`) | Target |
|---|---|---|---|---|
| IFEval (prompt-level strict) | 0.597 | 0.619 | 0.621 | ≥ 0.57 |
| Arithmetic with tools (300) | 0.477 | 0.997 | 0.970 | ≥ 0.90 |
| GSM8K (1,319) | 1222/1319 | 0.926 | 1214/1319 | ≥ 0.92 |
| MMLU-Pro subset (500) | 0.644 | 0.620 | 0.652 | ≥ 0.61 |

Additional checks:

- Each candidate was adopted only by criteria set before its evals. Our round-2 model (`T2`) beat the teacher-only model (20/720, McNemar p = 0.001) and round-1-only takeovers (30/720, p = 0.043); our submitted model (`T3′`) beat `T2` across the four suites combined (66 vs. 44 of 720, p = 0.011).
- Full-weight round-3 (`T3`, LIBERO LoRA at 1.0 weight) reached 74/720 but dropped MMLU-Pro to 0.594; giving the replay LoRA more weight made it worse (0.596 at 0.75, 0.568 at 1.0), while scaling the LIBERO LoRA to 0.9 (our model, `T3′`) restored MMLU-Pro to 0.652.
- @1clarkj independently retrained our round-2 model (`T2`) from the committed code and data with matching losses (0.7323 vs. 0.7319 LIBERO; 0.4202 vs. 0.4169 general).
- Across 800 teacher states, our round-2 model (`T2`) matches the teacher's move 45.5% of the time (vs. 3.8% base Ministral 3 8B; 6.8% untrained Qwen3.5-9B).
