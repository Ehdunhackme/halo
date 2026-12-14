# ruff: noqa: T201
"""Prompts for the general replay rows (general_replay.py), as eval_env.py rows (id, prompt, answer): GSM8K train
questions, and seeded exact arithmetic that needs a calculator, in forms the general check's arithmetic (a * b + c,
modular powers) does not use. With --chat, also instruction-following prompts with format constraints (Tulu 3 persona
IF), none sharing a word 8-gram with an IFEval prompt, as rows without an answer for general_replay.py sample.

Usage: python general_prompts.py OUT_DIR --seed S --gsm8k N --arith N [--chat N]
"""

import argparse
import json
import math
import random
import re
from pathlib import Path

from datasets import load_dataset


def arith_row(i: int, rng: random.Random) -> dict:
    """Exact integers below 2**53, so the float numeric grader cannot accept a neighbor."""
    form = i % 4
    if form == 0:
        a, b, c, d = (rng.randrange(10**6, 10**7) for _ in range(4))
        if a * b < c * d:
            a, b, c, d = c, d, a, b
        prompt, answer = f"What is {a} * {b} - {c} * {d}?", a * b - c * d
    elif form == 1:
        n, d = rng.randrange(10**11, 10**12), rng.randrange(10**4, 10**5)
        prompt, answer = f"What is {n} divided by {d}, rounded down to a whole number?", n // d
    elif form == 2:
        a, b = rng.randrange(10**4, 10**5), rng.randrange(10**4, 10**5)
        prompt, answer = f"What is {a} cubed plus {b} cubed?", a**3 + b**3
    else:
        g, x, y = rng.randrange(10**3, 10**4), rng.randrange(10**5, 10**6), rng.randrange(10**5, 10**6)
        prompt, answer = f"What is the greatest common divisor of {g * x} and {g * y}?", math.gcd(g * x, g * y)
    return {"id": f"arith-train-{i}", "prompt": prompt, "answer": str(answer)}


def word_grams(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + 8]) for i in range(len(words) - 7)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gsm8k", type=int, required=True, help="GSM8K train questions to sample")
    parser.add_argument("--arith", type=int, required=True, help="arithmetic rows, a quarter of each form")
    parser.add_argument("--chat", type=int, default=0, help="instruction-following prompts to sample")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gsm8k = load_dataset("openai/gsm8k", "main", split="train")
    picked = sorted(random.Random(args.seed).sample(range(len(gsm8k)), args.gsm8k))
    math_rows = []
    for i in picked:
        final = gsm8k[i]["answer"].split("####")[-1].strip().replace(",", "")
        float(final)  # every GSM8K gold ends in one number
        math_rows.append({"id": f"gsm8k-train-{i}", "prompt": gsm8k[i]["question"], "answer": final})
    rng = random.Random(args.seed)
    for name, rows in (("gsm8k_train", math_rows), ("arith_train", [arith_row(i, rng) for i in range(args.arith)])):
        (args.out_dir / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{args.out_dir / name}.jsonl: {len(rows)} rows")
    if args.chat:
        chat = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
        ifeval = set().union(*(word_grams(r["prompt"]) for r in load_dataset("google/IFEval", split="train")))
        pool = [i for i in range(len(chat)) if not word_grams(chat[i]["prompt"]) & ifeval]
        print(f"{len(chat) - len(pool)} of {len(chat)} instruction prompts share a word 8-gram with IFEval: left out")
        picked = sorted(random.Random(args.seed).sample(pool, args.chat))
        rows = [{"id": f"tulu-if-{i}", "prompt": chat[i]["prompt"]} for i in picked]
        (args.out_dir / "chat_train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{args.out_dir / 'chat_train'}.jsonl: {len(rows)} rows")


if __name__ == "__main__":
    main()
