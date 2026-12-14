# Static Hugging Face writeup

The general benchmark table includes Round 1 (T-A), recorded for Modal run
900090 in the team's Praneeth trajectory (search for "T-A passes all four general bars").
Tools was 291/300. T-B was a separate retrain. The chart reads the three rounds
from that table and keeps base in the table. All chart deltas compare T3′ to T2.

The seed groups partition the nine paired seeds. T-A counts come from
`competition/libero/LOOP.md` at `0f3fff39` (25 successes on seeds 0–5,
12 on 3–5 and 5 on 6–8). T2 counts come from `results/trained/s*/libero/episodes.csv`
at `974ed4fd` on the same episode IDs. T-A suite counts aren't available, so
the suite view uses null values. T3′ comes from the current episode logs.

## Training figure and chart

The three-round chart uses the nine-seed comparison in `paired-ta-vs-t2.txt` and the
final model’s episode logs. The six-seed headline uses only runs shared with base.
Round 1 has no recorded Fresh Goal result. Keep that value null.
The builder embeds the front and wrist images at turn 2 of the juice replay and the
front image at turn 3 into `workflow.svg`. These frames illustrate the interface.
They come from Round 0 v2. The striped region shows the possible handoff turns.
The driver numbers actions from zero, so a handoff at 2 follows two student moves.

[Read the published report](https://huggingface.co/spaces/dunli5107/ministral-libero).

## Team Space

The [team report](https://huggingface.co/spaces/wc-halo-team/ministral-3-8b-libero-writeup)
compares base Ministral and the final T3′ policy in all charts.
Check for newer edits on the Space before publishing.
Build with `node competition/libero/writeup/build.mjs /tmp/index.html --team`.
The player embeds the continuous juice replay from Round 0 described below.
The base vs T3′ plate clip has only eight distinct frames and lacks per-step motion.
The training figure uses the T3′ half of `demo/compare_plate.mp4` at Space revision
`ce4a1f823332976359825b6fe43f68e3e37d99a1`. The two 256 px right-hand quadrants
at 0.5 seconds show the front and wrist frames. The upper right at 5.85 seconds
shows the final state. The two-model charts compare only the matched starts.

## Personal Space

From the repository root, use Node.js 22 or newer. No npm dependencies are needed.

```bash
node competition/libero/writeup/build.mjs /tmp/index.html
```

The builder checks the matched Goal episodes and generates the seed and suite tables from
`../results/`. It bundles DM Sans, its license, the charts and two silent videos with MP4 and WebM
encodings. Keep the generated HTML outside the repository.

## Camera replays

Both videos replay JSON commands from `../demo/data/rollouts.json` using PEAR's MotionController
(f32aa1f7), starting from LiberoEnv's initial observation. We used MuJoCo 3.8.1, robosuite 1.4.0 and
OSMesa. Each frame has four 384 × 384 views. The top row shows the front cameras and the bottom row
shows the wrist cameras. The earlier model is on the left. The player uses the same video for both
the large view and the insets to keep them synchronized. Playback runs at 20 frames per second,
excluding model inference time. The shorter run holds its last frame.

| Task | Left | Right | Frames including initial state |
|---|---|---|---|
| LIBERO-Goal 1, trial 1 (stove) | Round 0 v2 | Round 1 | 189 and 115 |
| LIBERO-Object 9, trial 0 (juice) | Round 0 v1 | Round 0 v2 | 220 and 171 |

On the stove replay both step counts matched. One intermediate status on the left was reached
instead of stopped at command 23. On the juice replay the floor texture and some action durations
differed from the original recording. Both clips reproduced the recorded failure on the left
and success on the right. These demonstrations are separate from the scored evaluation.
