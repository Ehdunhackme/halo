# ruff: noqa: T201
"""Build the general-check sets: GSM8K test (answer reduced to its final number) and a seeded MMLU-Pro test subset
(options as choices, answer as a letter) for exam_qa, and seeded exact arithmetic that needs a tool (big products and
modular powers) for native_math. Local; writes gzipped JSONL rows with id, prompt, answer [, choices].

    python competition/libero/prep_general.py --mmlu_pro 500 --arith 300 --seed 0 --out_dir competition/libero/general
"""

import argparse
import gzip
import json
import random
from pathlib import Path

from datasets import load_dataset


def _write(path: Path, rows: list[dict]) -> None:
    with gzip.open(path, "wt", compresslevel=9) as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"{path}: {len(rows)} rows")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mmlu_pro", type=int, required=True, help="MMLU-Pro test rows to sample")
    p.add_argument("--arith", type=int, required=True, help="arithmetic rows, half products, half modular powers")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gsm8k = []
    for i, row in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
        final = row["answer"].split("####")[-1].strip().replace(",", "")
        float(final)  # every GSM8K gold ends in one number
        gsm8k.append({"id": f"gsm8k-{i}", "prompt": row["question"], "answer": final})
    _write(args.out_dir / "gsm8k.jsonl.gz", gsm8k)

    mmlu = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    picked = sorted(random.Random(args.seed).sample(range(len(mmlu)), args.mmlu_pro))
    rows = [
        {
            "id": f"mmlu-pro-{mmlu[i]['question_id']}",
            "prompt": mmlu[i]["question"],
            "answer": mmlu[i]["answer"],
            "choices": mmlu[i]["options"],
            "category": mmlu[i]["category"],
        }
        for i in picked
    ]
    if any(r["answer"] != "ABCDEFGHIJ"[mmlu[i]["answer_index"]] for r, i in zip(rows, picked, strict=True)):
        raise SystemExit("MMLU-Pro answer letter disagrees with answer_index")
    _write(args.out_dir / "mmlu_pro.jsonl.gz", rows)

    # Exact integers below 2**53, so the float numeric grader cannot accept a neighbor.
    rng = random.Random(args.seed)
    arith = []
    for i in range(args.arith):
        if i % 2 == 0:
            a, b, c = rng.randrange(10**6, 10**7), rng.randrange(10**6, 10**7), rng.randrange(10**5, 10**6)
            arith.append({"id": f"arith-{i}", "prompt": f"What is {a} * {b} + {c}?", "answer": str(a * b + c)})
        else:
            a, e, m = rng.randrange(10**4, 10**5), rng.randrange(10**3, 10**4), rng.randrange(10**8, 10**9)
            prompt = f"What is the remainder when {a} raised to the power {e} is divided by {m}?"
            arith.append({"id": f"arith-{i}", "prompt": prompt, "answer": str(pow(a, e, m))})
    _write(args.out_dir / "arith.jsonl.gz", arith)


if __name__ == "__main__":
    main()
