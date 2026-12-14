# ruff: noqa: T201
"""One driver run -> summary.json (success and parse-failure rates, actions that look like absolute targets, lenient
fixes; timing for sizing the judged sample) and turns.csv (one row per model turn).
Usage: python summarize.py RUN_DIR SETUP_JSON OUT_DIR
model_s is the request's wall time at the client, queueing at the server included; sim_s is the simulator call
(replay of the episode's native actions, the action through IK, two renders)."""

import collections
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ABSOLUTE_CM = 15  # an action moving x, y or z by more than this reads as an absolute target, not a change


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean": round(statistics.fmean(ordered), 2),
        "p50": round(statistics.median(ordered), 2),
        "p90": round(ordered[math.ceil(0.9 * len(ordered)) - 1], 2),
        "max": round(ordered[-1], 2),
    }


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p = k / n
    center = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((center - half) / (1 + z * z / n), 3) + 0.0, round((center + half) / (1 + z * z / n), 3)]  # no -0.0


run, setup_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
episodes, rows = [], []
for path in sorted(run.glob("episodes/*/episode.json")):
    episode = json.loads(path.read_text())
    episodes.append(episode)
    for line in (path.parent / "turns.jsonl").read_text().splitlines():
        turn = json.loads(line)
        rows.append(
            {
                "episode": path.parent.name,
                "turn": turn["turn"],
                "model_s": turn["gen_seconds"],
                "sim_s": turn.get("sim", {}).get("seconds"),
                "completion_tokens": turn["completion_tokens"],
                "prompt_tokens": turn["prompt_tokens"],
                "finish_reason": turn["finish_reason"],
                "parse_error": turn.get("parse_error"),
                "outcome": turn.get("sim", {}).get("outcome"),
                "executed": turn.get("sim", {}).get("executed"),
                "max_xyz_cm": max(abs(turn["action"]["arm"][q]) for q in "xyz") if turn.get("action") else None,
                "lenient_fixes": ";".join(turn.get("lenient_fixes", [])),
            }
        )
# absent when the driver was stopped before its end: the summary then covers the finished episodes only, and their
# success rate is biased upward (successes finish first)
complete = run.joinpath("run_summary.json").exists()
run_summary = json.loads(run.joinpath("run_summary.json").read_text()) if complete else {}
args = json.loads(run.joinpath("args.json").read_text())

n = len(episodes)
success = sum(e["success"] for e in episodes)
parse = [r for r in rows if r["parse_error"]]
actions = [r for r in rows if r["max_xyz_cm"] is not None]
absolute = [r for r in actions if r["max_xyz_cm"] > ABSOLUTE_CM]
by_suite: dict[str, list[int]] = {}
for e in episodes:
    by_suite.setdefault(e["env"]["suite"], [0, 0])
    by_suite[e["env"]["suite"]][0] += e["success"]
    by_suite[e["env"]["suite"]][1] += 1
summary = {
    "results": {
        "complete": complete,
        "episodes": n,
        "success": success,
        "success_rate": round(success / n, 3),
        "success_wilson95": wilson(success, n),
        "parse_failures": len(parse),
        "parse_failure_rate": round(len(parse) / n, 3),
        "parse_failures_by_finish_reason": {
            f: sum(r["finish_reason"] == f for r in parse) for f in {r["finish_reason"] for r in parse}
        },
        "parse_failures_by_kind": collections.Counter(
            re.sub(r": line \d+ column \d+ \(char \d+\)", "", r["parse_error"]) for r in parse
        ),
        "actions": len(actions),
        "episodes_with_actions": len({r["episode"] for r in actions}),
        f"actions_over_{ABSOLUTE_CM}cm": len(absolute),
        f"actions_over_{ABSOLUTE_CM}cm_rate": round(len(absolute) / len(actions), 3) if actions else None,
        f"episodes_with_action_over_{ABSOLUTE_CM}cm": len({r["episode"] for r in absolute}),
        "lenient_fixes": collections.Counter(fix for r in actions for fix in r["lenient_fixes"].split(";") if fix),
        "end_reasons": {r: sum(e["end_reason"] == r for e in episodes) for r in {e["end_reason"] for e in episodes}},
        "success_by_suite": by_suite,
    },
    "timing": {
        "setup": {
            **json.loads(setup_path.read_text()),
            "sim_process_start_s": stats(run_summary.get("sim_start_seconds", [])),
            "episode_reset_s": stats([e["reset_seconds"] for e in episodes]),
        },
        "per_turn": {
            "model_s": stats([r["model_s"] for r in rows]),
            "sim_s": stats([r["sim_s"] for r in rows if r["sim_s"] is not None]),
            "completion_tokens": stats([r["completion_tokens"] for r in rows]),
            "prompt_tokens": stats([r["prompt_tokens"] for r in rows]),
            "turns_at_token_cap": sum(r["finish_reason"] == "length" for r in rows),
        },
        "per_episode": {
            "wall_s": stats([e["wall_seconds"] for e in episodes]),
            "turns": stats([e["rounds"] for e in episodes]),
            "model_s": stats([e["gen_seconds"] for e in episodes]),
            "sim_s": stats([e["sim_seconds"] for e in episodes]),
            "completion_tokens": stats([e["completion_tokens"] for e in episodes]),
        },
        "batch": {
            "episodes": n,
            "concurrency": args["concurrency"],
            "max_turn_tokens": args["max_turn_tokens"],
            "max_rounds": args["max_rounds"],
            "wall_s": run_summary.get("driver_wall_s"),
        },
    },
}
out.mkdir(parents=True, exist_ok=True)
out.joinpath("summary.json").write_text(json.dumps(summary, indent=1))
with out.joinpath("turns.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(summary["results"]))
print(json.dumps(summary["timing"]))
