# ruff: noqa: T201
"""General replay rows: base Ministral's own correct answers to general prompts (general_prompts.py), trained beside
the LIBERO rows so the student keeps base's behavior outside LIBERO. Trained on LIBERO rows alone, it answered the
general check's tool arithmetic at a median 3,099 tokens (base: 85) and lost most of the items base solves to the
4,096-token cap.

sample PROMPTS BASE_URL MODEL OUT: one reply from the served model to each prompt without an answer (general_prompts.py
    --chat), written as an eval_env.py trajectory file; a reply counts as successful when it ends before the token cap.
rows TRAJECTORIES... RECIPE PROCESSOR OUT: eval_env.py --save_trajectories files -> rows of the successful episodes,
    each with its tool schemas; a row over the recipe's max_length is dropped. --per-assistant-turn writes one row per
    assistant message, ending on it, for a recipe that sets train_on_last_assistant_only: true.
mix LIBERO_ROWS GENERAL_ROWS OUT: one file, LIBERO rows first, every row {"episode", "success", "prompt": JSON text,
    "tools": JSON text or ""}. datasets infers a JSONL's schema per chunk, so a file mixing the two message shapes as
    structs fails to load; JSON text has one type. A JSON-text conversation column is declared multimodal by its first
    row, hence LIBERO first. Train it with tools_field: tools.
"""

import argparse
import asyncio
import json
from pathlib import Path

import yaml
from openai import AsyncOpenAI
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_render import render_vlm_training_text

MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")


async def sample_replies(args: argparse.Namespace) -> list[dict]:
    client = AsyncOpenAI(base_url=args.base_url, api_key="local", timeout=600)
    gate = asyncio.Semaphore(64)

    async def reply(row: dict) -> dict:
        messages = [{"role": "user", "content": row["prompt"]}]
        async with gate:
            out = await client.chat.completions.create(
                model=args.model, messages=messages, temperature=args.temperature, max_tokens=args.max_tokens
            )
        (choice,) = out.choices
        return {
            "type": "episode",
            "id": row["id"],
            "success": choice.finish_reason == "stop",
            "generation_error": None,
            "truncated": choice.finish_reason == "length",
            "messages": [*messages, {"role": "assistant", "content": choice.message.content}],
        }

    rows = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    return await asyncio.gather(*(reply(row) for row in rows))


def sample(args: argparse.Namespace) -> None:
    episodes = asyncio.run(sample_replies(args))
    lines = [{"type": "meta", "tools": []}, *episodes]
    args.out.write_text("".join(json.dumps(line) + "\n" for line in lines))
    done = sum(ep["success"] for ep in episodes)
    print(f"{done} of {len(episodes)} replies ended before {args.max_tokens} tokens -> {args.out}")


def write_rows(args: argparse.Namespace) -> None:
    max_length = yaml.safe_load(args.recipe.read_text())["max_length"]
    processor = AutoProcessor.from_pretrained(args.processor)
    tokenizer = processor.tokenizer
    eos_ids = resolve_eos_token_ids(
        tokenizer, AutoConfig.from_pretrained(args.processor), GenerationConfig.from_pretrained(args.processor)
    )
    kept = []
    for path in args.trajectories:
        meta, *episodes = (json.loads(line) for line in path.read_text().splitlines())
        if meta["type"] != "meta":
            raise ValueError(f"{path}: first line is not eval_env.py's meta line")
        # A request carries tools only when there are some (engine_wire), so an empty list renders none.
        tools = meta["tools"] or None
        counts = dict.fromkeys(("kept", "failed", "over max_length"), 0)
        for ep in episodes:
            if not ep["success"] or ep["generation_error"] or ep["truncated"]:
                counts["failed"] += 1
                continue
            messages = [{k: m[k] for k in MESSAGE_KEYS if k in m} for m in ep["messages"]]
            history, images = build_vlm_history(messages)
            if images:
                raise ValueError(f"{path} {ep['id']}: a general episode with an image")
            text = render_vlm_training_text(
                processor, tokenizer, history, eos_ids, **({"tools": tools} if tools else {})
            )
            if len(tokenizer(text, add_special_tokens=False)["input_ids"]) > max_length:
                counts["over max_length"] += 1
                continue
            counts["kept"] += 1
            ends = (
                [i + 1 for i, m in enumerate(messages) if m["role"] == "assistant"]
                if args.per_assistant_turn
                else [len(messages)]
            )
            kept += [
                {
                    "episode": f"general-{ep['id']}" + (f"@{end}" if args.per_assistant_turn else ""),
                    "success": True,
                    "prompt": json.dumps(messages[:end]),
                    "tools": json.dumps(tools) if tools else "",
                }
                for end in ends
            ]
        print(f"{path}: {counts}")
    if not kept:
        raise SystemExit("no successful general episode")
    args.out.write_text("".join(json.dumps(row) + "\n" for row in kept))
    print(f"kept {len(kept)} general rows -> {args.out}")


def mix(args: argparse.Namespace) -> None:
    libero = general = 0
    with args.out.open("w") as out:
        with args.libero_rows.open() as f:
            for line in f:
                row = json.loads(line)
                out.write(json.dumps({**row, "prompt": json.dumps(row["prompt"]), "tools": ""}) + "\n")
                libero += 1
        with args.general_rows.open() as f:
            for line in f:
                out.write(line)
                general += 1
    print(f"mixed {libero} LIBERO rows, then {general} general rows -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample")
    p.add_argument("prompts", type=Path, help="general_prompts.py's chat_train.jsonl")
    p.add_argument("base_url", help="the OpenAI-compatible server, e.g. http://127.0.0.1:PORT/v1")
    p.add_argument("model", help="the served model name")
    p.add_argument("out", type=Path, help="output trajectory .jsonl")
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--max-tokens", type=int, required=True)
    p.set_defaults(run=sample)
    p = sub.add_parser("rows")
    p.add_argument("trajectories", type=Path, nargs="+", help="eval_env.py --save_trajectories files")
    p.add_argument("recipe", type=Path, help="the SFT recipe; its max_length bounds the rows")
    p.add_argument("processor", type=Path, help="the model's processor files (a checkpoint directory)")
    p.add_argument("out", type=Path, help="output .jsonl")
    p.add_argument("--per-assistant-turn", action="store_true", help="one row per assistant message, ending on it")
    p.set_defaults(run=write_rows)
    p = sub.add_parser("mix")
    p.add_argument("libero_rows", type=Path, help="convert_episodes.py's output")
    p.add_argument("general_rows", type=Path, help="this script's rows output")
    p.add_argument("out", type=Path)
    p.set_defaults(run=mix)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
