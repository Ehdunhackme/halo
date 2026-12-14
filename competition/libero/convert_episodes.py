# ruff: noqa: T201
"""LIBERO episodes -> Halo SFT-VLM rows (JSONL), one row per successful episode.

A row is the conversation FlashRobo's libero_driver.py serves: PEAR's system prompt, then per turn a user message (the
arm state and reminder, then each camera's "[<name>]" label and frame) and the teacher's reply. Frames are embedded as
data URIs, so the file needs nothing beside it. Content is in parts form throughout, one Arrow type per column.
Reads both DCTR/ours-infer-bench's traces/libero (JPEG frames) and a run of our libero_driver.py (its episodes/,
PNG frames); failed episodes are skipped, and so are the LIBERO-90 tasks --exclude-tasks lists (overlap.py's output).

A row longer than the recipe's max_length keeps its longest prefix of whole turns that fits, measured as
VLMDataCollator measures it: Halo's own filter counts text alone, and the collator raises on a row its images push
over. A prefix trains the same first turns the whole row would; the turns after it are not trained.

--per-teacher-turn writes one row per teacher turn instead, ending on that turn. A takeover episode
(libero_driver.py --teacher-url) needs it with --history-actions --flat-history, so that each row holds only the
teacher's reply: Halo's VLM path trains every assistant turn and refuses train_on_last_assistant_only.
A row over max_length is dropped, and so are the episode's later ones.

--max-reply-tokens N cuts each episode before its first teacher reply over N tokens (the driver's completion_tokens),
so the rows prefer short reasoning: the eval caps a turn at 8,192 tokens, and a reply cut there has no action.

--actions-only renders every reply as the teacher's action alone (the text after its </think>), without reasoning;
--max-reply-tokens has nothing to cap there and is refused.

--history-actions (with --per-teacher-turn) renders earlier replies as their action alone and the row's own reply as
reasoning, </think>, action. libero_driver.py files the text before a reply's last </think> under reasoning_content,
which Ministral 3's template does not render, so a student answering this way keeps only its actions in the history,
as these rows do. --max-reply-tokens then drops a long reply's own row only: no later row holds its reasoning.

With --history-actions a turn whose reply has no reasoning before its </think> (an expert move without one) trains
no row and stays in later rows' history.
--drop-repetitive (with --history-actions) skips a teacher turn whose reply repeats itself: some 30-word span occurs
REPEAT_MIN times or more (the test of arXiv 2512.12895).
--flat-history (with --history-actions) writes each row as one user message and one reply: every earlier turn's
state, frames and action (HISTORY_ACTION) in order, then the current turn's, as libero_driver.py --flat-history sends
them. A row then holds a single assistant message, so a recipe that trains every assistant turn trains only the row's
own reply, without train_on_last_assistant_only, which Halo's VLM path refuses.

Usage: python convert_episodes.py <episode parent dir>... <recipe.yaml> <processor dir> <out.jsonl> [--exclude-tasks F]
       [--per-teacher-turn [--history-actions [--flat-history] [--drop-repetitive]]] [--actions-only] [--max-reply-tokens N]
"""

import argparse
import base64
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import yaml
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_render import render_vlm_training_text, run_vlm_processor

THINK_END = "</think>"
# An earlier turn's action inside a --flat-history user message; libero_driver.py --flat-history writes the same text.
HISTORY_ACTION = "\n\nYour action:\n{action}\n\n"
FRAME_TYPES = {".jpg": "image/jpeg", ".png": "image/png"}
REPEAT_SPAN = 30  # words
REPEAT_MIN = 20


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def frame_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image", "image": f"data:{FRAME_TYPES[path.suffix]};base64,{data}"}


def reply(raw: str) -> str:
    """Reasoning and action as one text: libero_driver.py stores a reply with no </think> whole as the assistant
    content, and Ministral 3 Instruct's template renders no reasoning_content, so earlier turns keep their reasoning."""
    reasoning, sep, action = raw.rpartition(THINK_END)
    if not sep:
        raise ValueError(f"reply without {THINK_END}: {raw[:200]!r}")
    return f"{reasoning.strip()}\n\n{action.strip()}"


def action_text(turn: dict) -> str:
    """The text after the reply's last </think>: what libero_driver.py keeps in the history when a reply has one."""
    return turn["raw_output"].rpartition(THINK_END)[2].strip()


def think_reply(raw: str) -> str:
    """Reasoning, </think>, then the action: the reply --history-actions trains."""
    reasoning, sep, action = raw.rpartition(THINK_END)
    if not sep:
        raise ValueError(f"reply without {THINK_END}: {raw[:200]!r}")
    return f"{reasoning.strip()}\n{THINK_END}\n\n{action.strip()}"


def turn_reply(turn: dict, actions_only: bool) -> str:
    """TURN's assistant message: a takeover episode's policy turn as libero_driver.py keeps it in the history, and so
    every turn with ACTIONS_ONLY; a teacher's turn through reply() otherwise."""
    if actions_only or turn.get("policy") == "policy":
        return action_text(turn)
    return reply(turn["raw_output"])


def flat_prompt(prompt: list[dict]) -> list[dict]:
    """PROMPT (system, user and assistant turns, ending on the row's own reply) as system, one user message, reply:
    each earlier turn's user content followed by its action as HISTORY_ACTION, then the current turn's content."""
    system, *turns, own = prompt
    content = []
    for k in range(0, len(turns), 2):
        content += turns[k]["content"]
        if k + 1 < len(turns):
            content.append(text_part(HISTORY_ACTION.format(action=turns[k + 1]["content"][0]["text"])))
    return [system, {"role": "user", "content": content}, own]


def is_repetitive(text: str) -> bool:
    """Whether some REPEAT_SPAN-word span of TEXT occurs REPEAT_MIN times or more."""
    words = text.split()
    spans = Counter(tuple(words[i : i + REPEAT_SPAN]) for i in range(len(words) - REPEAT_SPAN + 1))
    return bool(spans) and max(spans.values()) >= REPEAT_MIN


def load_turns(ep_dir: Path) -> list[dict]:
    turns = [json.loads(line) for line in (ep_dir / "turns.jsonl").read_text().splitlines()]
    if [t["turn"] for t in turns] != list(range(len(turns))):
        raise ValueError(f"{ep_dir.name}: turns out of order")
    return turns


def episode_row(ep_dir: Path, max_reply: int | None, actions_only: bool) -> tuple[dict, int | None, int]:
    """The episode's row, its takeover turn (None for a teacher-only episode) and the turns MAX_REPLY cut: the row
    stops before the first teacher reply over MAX_REPLY tokens. A failed episode's row has no turns: its last reply
    may stop before </think>, cut at the token limit."""
    meta = json.loads((ep_dir / "episode.json").read_text())
    if "recorded_success" in meta:  # a DCTR/ours-infer-bench trace
        if meta["turns_kept"] != meta["turns_total"]:
            raise ValueError(
                f"{ep_dir.name}: context-truncated trace ({meta['turns_kept']}/{meta['turns_total']} turns)"
            )
        name, success = meta["episode"], meta["recorded_success"]
    else:  # a libero_driver.py episode, which keeps its whole history
        name, success = ep_dir.name, meta["success"]
    takeover = meta.get("takeover_turn")
    if not success:
        return {"episode": name, "success": False, "prompt": []}, takeover, 0
    messages = [{"role": "system", "content": [text_part((ep_dir / "system_prompt.txt").read_text())]}]
    turns = load_turns(ep_dir)
    total = len(turns)
    if max_reply is not None:
        turns = list(
            itertools.takewhile(lambda t: t.get("policy") == "policy" or t["completion_tokens"] <= max_reply, turns)
        )
    for turn in turns:
        content = [text_part(turn["user_text"])]
        for frame in turn["frames"]:
            camera = Path(frame).stem.split("_", 1)[1]  # frames/turnNN_<camera>.jpg
            content += [text_part(f"[{camera}]"), frame_part(ep_dir / frame)]
        messages += [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [text_part(turn_reply(turn, actions_only))]},
        ]
    return {"episode": name, "success": success, "prompt": messages}, takeover, total - len(turns)


def find_libero90_task(tag: str) -> int | None:
    """The LIBERO-90 task id an episode directory's tag (<suite>_t<task>_r<trial>) names; None for another suite."""
    match = re.fullmatch(r"libero_90_t(\d+)_r\d+", tag)
    return int(match[1]) if match else None


def row_tokens(processor, eos_ids: frozenset[int], prompt: list[dict]) -> int:
    """The collated length: the training render, image placeholders expanded by the processor."""
    history, images = build_vlm_history(prompt)
    text = render_vlm_training_text(processor, processor.tokenizer, history, eos_ids)
    return run_vlm_processor(processor, [text], [images])["input_ids"].shape[1]


def find_longest_prefix(
    processor, eos_ids: frozenset[int], prompt: list[dict], max_length: int
) -> tuple[int, int] | None:
    """The most whole turns of PROMPT whose row fits MAX_LENGTH, with that row's tokens; None when the first turn does
    not fit. Searches only a row over MAX_LENGTH, by halving: a row's length grows with its turns."""
    turns = len(prompt) // 2
    tokens = row_tokens(processor, eos_ids, prompt)
    if tokens <= max_length:
        return turns, tokens
    lo, hi, best = 1, turns - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        tokens = row_tokens(processor, eos_ids, prompt[: 1 + 2 * mid])
        if tokens <= max_length:
            best, lo = (mid, tokens), mid + 1
        else:
            hi = mid - 1
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", type=Path, nargs="+", help="directories holding one directory per episode")
    parser.add_argument("recipe", type=Path, help="the SFT recipe; its max_length bounds the rows")
    parser.add_argument("processor", type=Path, help="the model's processor files (a checkpoint directory)")
    parser.add_argument("out", type=Path, help="output .jsonl")
    parser.add_argument("--exclude-tasks", type=Path, help="overlap.py's JSON list of LIBERO-90 task ids to drop")
    parser.add_argument("--per-teacher-turn", action="store_true", help="one row per teacher turn, ending on it")
    parser.add_argument("--max-reply-tokens", type=int, help="cut an episode before its first teacher reply over this")
    parser.add_argument("--actions-only", action="store_true", help="every reply is the teacher's action alone")
    parser.add_argument(
        "--history-actions", action="store_true", help="earlier replies as actions, the row's own with its reasoning"
    )
    parser.add_argument(
        "--flat-history", action="store_true", help="each row as one user message (all earlier turns) and one reply"
    )
    parser.add_argument(
        "--drop-repetitive", action="store_true", help="skip a teacher turn whose reply repeats itself"
    )
    args = parser.parse_args()
    if args.history_actions and (args.actions_only or not args.per_teacher_turn):
        parser.error("--history-actions needs --per-teacher-turn and excludes --actions-only")
    if (args.flat_history or args.drop_repetitive) and not args.history_actions:
        parser.error("--flat-history and --drop-repetitive need --history-actions")
    if args.actions_only and args.max_reply_tokens is not None:
        parser.error("--actions-only trains no reasoning, so --max-reply-tokens has nothing to cap")
    excluded = set(json.loads(args.exclude_tasks.read_text())) if args.exclude_tasks else set()

    max_length = yaml.safe_load(args.recipe.read_text())["max_length"]
    processor = AutoProcessor.from_pretrained(args.processor)
    eos_ids = resolve_eos_token_ids(
        processor.tokenizer,
        AutoConfig.from_pretrained(args.processor),
        GenerationConfig.from_pretrained(args.processor),
    )
    kept, prefixes, budget_cuts, long_turns, repetitive, unreasoned = [], 0, 0, 0, 0, 0
    episode_cap = None if args.history_actions else args.max_reply_tokens
    for ep_dir in sorted(p for parent in args.episodes for p in parent.iterdir() if p.is_dir()):
        task = find_libero90_task(ep_dir.name)
        if args.exclude_tasks and task is None:
            raise ValueError(
                f"{ep_dir.name}: not a libero_90_t<task>_r<trial> tag, so --exclude-tasks cannot screen it"
            )
        if task in excluded:
            print(f"skipped, overlaps the eval: {ep_dir.name}")
            continue
        if not (ep_dir / "episode.json").exists():  # the driver writes it last: a run stopped mid-episode leaves none
            print(f"skipped, unfinished: {ep_dir.name}")
            continue
        env = json.loads((ep_dir / "episode.json").read_text())["env"]
        if args.exclude_tasks and (env["suite"], env["task_id"]) != ("libero_90", task):
            raise ValueError(
                f"{ep_dir.name}: episode.json's env is {env['suite']} task {env['task_id']}, not its tag's"
            )
        row, takeover, over_budget = episode_row(ep_dir, episode_cap, args.actions_only or args.history_actions)
        if not row["success"]:
            print(f"skipped, failed: {row['episode']}")
            continue
        if over_budget:
            print(f"cut {over_budget} turns at a reply over {args.max_reply_tokens} tokens: {row['episode']}")
            budget_cuts += 1
        if len(row["prompt"]) == 1:
            print(f"skipped, no turn left: {row['episode']}")
            continue
        if args.per_teacher_turn:
            if (takeover or 0) >= len(row["prompt"]) // 2:
                print(f"skipped, no teacher turn: {row['episode']}")
                continue
            raw_turns = load_turns(ep_dir) if args.history_actions else None
            for turn in range(takeover or 0, len(row["prompt"]) // 2):
                prompt = row["prompt"][: 3 + 2 * turn]
                if raw_turns is not None:
                    raw = raw_turns[turn]
                    if args.max_reply_tokens is not None and raw["completion_tokens"] > args.max_reply_tokens:
                        print(f"skipped teacher turn {turn}, reply over {args.max_reply_tokens}: {row['episode']}")
                        long_turns += 1
                        continue
                    if not raw["raw_output"].rpartition(THINK_END)[0].strip():
                        print(f"skipped teacher turn {turn}, no reasoning: {row['episode']}")
                        unreasoned += 1
                        continue
                    if args.drop_repetitive and is_repetitive(raw["raw_output"]):
                        print(f"skipped teacher turn {turn}, repetitive reply: {row['episode']}")
                        repetitive += 1
                        continue
                    prompt[-1] = {"role": "assistant", "content": [text_part(think_reply(raw["raw_output"]))]}
                if args.flat_history:
                    prompt = flat_prompt(prompt)
                tokens = row_tokens(processor, eos_ids, prompt)
                if tokens > max_length:
                    print(f"dropped from teacher turn {turn}, over max_length: {row['episode']}")
                    break
                print(f"{tokens:7d} tokens  teacher turn {turn:2d}  {row['episode']}")
                kept.append({**row, "episode": f"{row['episode']}@{turn}", "prompt": prompt})
            continue
        if takeover is not None:
            raise SystemExit(
                f"{row['episode']} is a takeover episode, whose policy turns must not train: convert it with "
                "--per-teacher-turn --history-actions --flat-history"
            )
        turns = len(row["prompt"]) // 2
        fit = find_longest_prefix(processor, eos_ids, row["prompt"], max_length)
        if fit is None:
            print(f"skipped, its first turn is over max_length: {row['episode']}")
            continue
        kept_turns, tokens = fit
        print(f"{tokens:7d} tokens  {kept_turns:2d} of {turns:2d} turns  {row['episode']}")
        prefixes += kept_turns < turns
        kept.append({**row, "prompt": row["prompt"][: 1 + 2 * kept_turns]})
    if not kept:
        raise SystemExit(f"no successful episode under {args.episodes} fits max_length={max_length}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in kept)
    what = (
        f"{len(kept)} rows, one per teacher turn, from {len({row['episode'].rpartition('@')[0] for row in kept})} "
        "successful episodes"
        if args.per_teacher_turn
        else f"{len(kept)} successful episodes ({prefixes} as prefixes)"
    )
    print(
        f"kept {what}, "
        f"{sum(len(row['prompt']) // 2 for row in kept)} turns, at max_length={max_length}"
        f"{f', {budget_cuts} cut at a reply over {args.max_reply_tokens} tokens' if episode_cap else ''}"
        f"{f', {long_turns} teacher turns skipped at a reply over {args.max_reply_tokens} tokens' if args.history_actions and args.max_reply_tokens else ''}"
        f"{f', {repetitive} skipped as repetitive' if args.drop_repetitive else ''}"
        f"{f', {unreasoned} skipped with no reasoning' if args.history_actions else ''}; "
        f"{args.out.stat().st_size / 2**20:.1f} MiB -> {args.out}"
    )
    per_task = Counter(find_libero90_task(row["episode"].partition("@")[0]) for row in kept)
    print("rows per LIBERO-90 task:", dict(sorted(per_task.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))))


if __name__ == "__main__":
    main()
