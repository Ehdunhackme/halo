# Derived from FlashRobo's 2_multi_token_prediction/data/libero_driver.py (https://github.com/xiyuanyang45/FlashRobo,
# commit a49d1bcf43bcba869a949ce69043b6bf63616cfa), Copyright 2026 the FlashRobo authors, licensed under the Apache
# License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). The changes are listed at the end of the docstring.
# ruff: noqa: T201
"""Closed-loop LIBERO driver for Qwen3.8-27B-PEAR behind an OpenAI-compatible SGLang server.

Reproduces PEAR's conversation (pear/envs/tool.py + pear/agent_loop): PEAR's system prompt with the LIBERO
environment facts and the task, each user turn = robot state JSON + reminder + [agentview]/[wrist] 512px frames,
each answer = thinking + a final ```json action block (the last block after the last </think>), previous turns'
thinking kept in context (preserve_thinking, as PEAR's deploy station does). The simulator is PEAR's own LiberoEnv
in its own process (stateless: each call replays the native actions so far).

Everything is saved per episode under --out/episodes/<suite>_t<task>_r<trial>/:
  frames/turnNN_{agentview,wrist}.png   the observation frames sent at turn NN
  system_prompt.txt                     the system prompt
  turns.jsonl                           one line per model turn (input text, raw output, action, usage, timing, sim)
  episode.json                          the summary (success, rounds, tokens, end reason)
Run with the LIBERO env's python and PYTHONPATH=<pear checkout>[:<this dir>/envs] (PEAR @ d604856a).

Copy of FlashRobo 2_multi_token_prediction/data/libero_driver.py for vLLM: the request sends the Qwen-only
chat_template_kwargs only with --qwen-thinking and never SGLang's return_meta_info; --lenient-parse accepts the
format slips of an untrained policy (lenient_action); episode.json adds reset_seconds (the first observation) and
run_summary adds sim_start_seconds (each simulator process's start), for sizing the judged sample. --teacher-url
and its flags run takeover episodes: the policy plays up to a turn drawn per episode from --takeover-turns, and the
teacher plays every later turn of the same conversation (each turn records its player in `policy`).
--takeover-never gives that share of episodes no takeover; --teacher-fresh restarts the teacher's conversation
at the takeover turn (system prompt and the current turn). An env class that returns `atoms` (the goal's predicates
and milestones) has them recorded per turn and in episode.json as atoms0.
--flat-history sends each turn as one user message: every earlier turn's state, frames and action (HISTORY_ACTION),
then the current turn's, as convert_episodes.py --flat-history writes its rows. In a takeover episode only the
policy's turns go flat: the teacher, trained turn by turn, gets the conversation as turns.
A simulator call that times out or loses its process starts a fresh process, so a late reply never answers a
later episode's request.
"""

from __future__ import annotations

import argparse
import base64
import io
import itertools
import json
import os
import pickle
import pkgutil
import random
import re
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pear
from pear.agent_loop.protocol import InvalidAction, JsonBlockProtocol
from pear.envs.libero.env import LiberoEnv
from pear.sim.schemas import ServerContext
from PIL import Image

# the PEAR checkout: $PEAR_ROOT, else the one `pear` was imported from (<checkout>/pear/__init__.py)
PEAR_ROOT = Path(os.environ.get("PEAR_ROOT") or Path(pear.__file__).resolve().parent.parent)
SYSTEM_PROMPT_TEMPLATE = (PEAR_ROOT / "pear/envs/system_prompt.md").read_text()
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
THINK_END = "</think>"
# An earlier turn's action inside a --flat-history user message; convert_episodes.py writes the same text.
HISTORY_ACTION = "\n\nYour action:\n{action}\n\n"
LENIENT_BLOCK_PATTERN = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)  # the json tag optional
JSON_COMMENT_PATTERN = re.compile(r"\s*(?://|#).*$", re.MULTILINE)


def lenient_action(block: str) -> tuple[object, list[str]]:
    """--lenient-parse: ``block`` without // and # comments, every part's missing quantities set to 0 (the arm's: no
    change; the gripper's width: hold); returns the action and the fixes it needed. check_action still applies."""
    text = JSON_COMMENT_PATTERN.sub("", block)
    fixes = ["comments"] if text != block else []
    action = json.loads(text)
    if isinstance(action, dict):
        for part, quantities in LiberoEnv.SCHEMA.items():
            values = action.setdefault(part, {})
            missing = [q for q in quantities if isinstance(values, dict) and q not in values]
            if missing:
                values.update(dict.fromkeys(missing, 0.0))
                fixes.append(f"{part} filled")
    return action, fixes


def parse_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def plan_episodes(text: str) -> list[dict]:
    """Episodes of several suites in one run: `suite:tasks:trials` entries joined by '+', or
    `suite:perturbation:tasks:trials` for the LIBERO-PRO family, whose env class addresses a task as
    (suite, perturbation, task_id, trial_id).

    e.g. "libero_10:0-9:1-9+libero_goal:0-9:0-4", or "libero_spatial:lan:0-9:0-49".  Commas stay free
    for ranges inside a field ("0-3,7").  Entries are concatenated in order, and --shard then strides
    over the whole list, so every worker gets a proportional mix of the suites rather than one suite
    per worker - which matters because suites differ a lot in episode length.

    The 4-field form may be mixed with the 3-field one in a single plan; the extra key simply rides
    along in env_args, and episode_tag() puts it in the directory name.
    """
    out = []
    for entry in text.split("+"):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) == 3:
            suite, tasks, trials = parts
            extra: dict = {}
        elif len(parts) == 4:
            suite, perturbation, tasks, trials = parts
            if not perturbation or perturbation.isdigit():
                raise SystemExit(
                    f"--plan entry {entry!r}: field 2 should be a perturbation name, not {perturbation!r}"
                )
            extra = {"perturbation": perturbation}
        else:
            raise SystemExit(f"--plan entry {entry!r}: want suite:tasks:trials or suite:perturbation:tasks:trials")
        out += [
            {"suite": suite, **extra, "task_id": t, "trial_id": r}
            for r in parse_range(trials)
            for t in parse_range(tasks)
        ]
    return out


def episode_file(path: str) -> tuple[list[dict], str]:
    """Episodes from a PEAR episode list, the format its own eval scripts take:

        {"env_class": "pear.envs.robodojo.env.RoboDojoEnv", "data_source": "task_name",
         "env": [{"task_name": ["general_pickup"], "layout_set": [0], "layout_id": [2, 4, 5],
                  "config_name": ["arx_x5"], "random_seed": [0, 1, 2]}]}

    or, for the LIBERO families, with "env" a single object and integer fields written as ranges:

        {"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite",
         "env": {"suite": ["libero_goal", "libero_10"], "task_id": "0-9", "trial_id": "0-4"}}

    An episode is one point of an entry's cross product, entries concatenated in order.  Three shapes
    a field can take, as the supplied lists actually use them:
      a list        every element, verbatim ("suite", "random_seed", "layout_id")
      a digit text  a range or comma list, expanded by parse_range: "0-9" is ten tasks, NOT the string
      anything else a single literal value ("default")

    This is how a family that is NOT addressed as (suite, task, trial) gets named: RoboDojo's env
    takes (task_name, config_name, layout_set, layout_id, random_seed), which no `--plan` grammar
    here can spell.  Using PEAR's own format rather than inventing one also means an episode set is
    the official file, so a count here is comparable to a number reported against the official set.

    Returns the episodes and the file's env_class ("" when it names none, leaving --env-class alone).
    """
    spec = json.loads(Path(path).read_text())
    env = spec.get("env") or []
    entries = [env] if isinstance(env, dict) else env
    out = []
    for entry in entries:
        if not entry:
            continue
        keys = list(entry)
        values = []
        for k in keys:
            v = entry[k]
            if isinstance(v, list):
                values.append(v)
            elif isinstance(v, str) and re.fullmatch(r"\d+([-,]\d+)*", v):
                values.append(parse_range(v))
            else:
                values.append([v])
        out += [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values)]
    if not out:
        raise SystemExit(f"--episode-file {path}: no episodes")
    return out, spec.get("env_class", "")


def png_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Simulator:
    """One LIBERO simulator process (PEAR's SimulatorProcess), used by one episode at a time."""

    def __init__(self, log_dir: Path, env_class: str = "pear.envs.libero.env.LiberoEnv") -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir, self.env_class = log_dir, env_class
        self._start()

    def _start(self) -> None:
        cls = pkgutil.resolve_name(self.env_class)  # LiberoEnv or an opt-in subclass (envs/persist_libero_env.py)
        config = {"env_class": self.env_class, "log_dir": str(self.log_dir)}
        [self.process], _ = cls.setup_env(ServerContext(config, self.log_dir, [], print))
        self.process.start()
        if not self.process.wait_ready(LiberoEnv.START_TIMEOUT_S):
            raise RuntimeError(f"simulator did not start; see {self.process.log_path}")

    def call(self, env_args: dict, history: list, action) -> dict:
        request = {"env_args": env_args, "history": history, "action": action}
        try:
            reply = self.process.call(request, LiberoEnv.ROLLOUT_TIMEOUT_S)
        except (TimeoutError, EOFError, OSError):
            # A timed-out request's late reply would answer the next request on this pipe: a fresh process.
            self.process.close()
            self.process.wait_or_kill(0)
            self._start()
            raise
        result = pickle.loads(reply)
        if "error" in result:
            raise RuntimeError(f"simulator error: {result['error']}")
        return result

    def close(self) -> None:
        self.process.close()


def chat(args, messages: list, max_tokens: int) -> tuple[dict, float]:
    body = {
        "model": args.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,  # sent explicitly: the server's default is the checkpoint's top_k 20
    }
    if args.qwen_thinking:
        body["chat_template_kwargs"] = {
            "enable_thinking": True,
            "preserve_thinking": True,
            "reasoning_effort": args.effort,
        }
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=args.request_timeout) as resp:
        out = json.loads(resp.read())
    return out, time.time() - t0


def user_content(result: dict, frame_dir: Path, turn: int) -> tuple[list, str, list[str]]:
    text = JsonBlockProtocol.turn_text(result["state"], REMINDER)
    content, files = [{"type": "text", "text": text}], []
    for name, image in zip(LiberoEnv.CAMERAS, result["images"], strict=True):
        path = frame_dir / f"turn{turn:02d}_{name}.png"
        image.save(path)
        files.append(str(path.relative_to(frame_dir.parent)))
        content.append({"type": "text", "text": f"[{name}]"})
        content.append({"type": "image_url", "image_url": {"url": png_data_url(image)}})
    return content, text, files


def episode_tag(env_args: dict) -> str:
    """The per-episode directory name, also the key prep_backbone.py keys its shards by.

    Every env_args key that is not the suite, the task or the trial goes into the name, so a family with
    an extra addressing dimension cannot collide: without the perturbation, LIBERO-PRO's lan / object /
    swap / task episodes of one (task, trial) would all be `libero_spatial_t0_r0` and silently overwrite
    each other, losing three quarters of a run.  The plain families have no extra keys, so their names
    are unchanged and every shard generated before 11-23 stays valid.

    A family addressed by none of those keys (RoboDojo: task_name / config_name / layout_set /
    layout_id / random_seed) takes the generic branch below instead.  It spells out every key, so it
    cannot collide whatever the addressing is, and it never fires for a LIBERO family -- those always
    carry suite/task_id/trial_id, so their names are byte-identical to before.
    """
    if not {"suite", "task_id", "trial_id"} <= env_args.keys():
        return "_".join(f"{k}-{env_args[k]}" for k in sorted(env_args))
    extra = "".join(f"_{env_args[k]}" for k in sorted(env_args) if k not in ("suite", "task_id", "trial_id"))
    return f"{env_args['suite']}{extra}_t{env_args['task_id']}_r{env_args['trial_id']}"


def teacher_args(args) -> argparse.Namespace:
    """ARGS with the teacher's server, model and thinking flag: what chat() sends on a takeover turn."""
    return argparse.Namespace(
        **{
            **vars(args),
            "base_url": args.teacher_url,
            "model": args.teacher_model,
            "qwen_thinking": args.teacher_qwen_thinking,
        }
    )


def run_episode(args, env_args: dict, sim: Simulator) -> dict:
    tag = episode_tag(env_args)
    ep_dir = Path(args.out) / "episodes" / tag
    if (ep_dir / "episode.json").exists():
        return json.loads((ep_dir / "episode.json").read_text())
    frame_dir = ep_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    turns_path = ep_dir / "turns.jsonl"
    turns_path.write_text("")

    takeover = never = None
    if args.teacher_url:  # seeded per episode, so reruns and shards draw the same turn
        rng = random.Random(f"{args.takeover_seed}:{tag}")
        never = args.takeover_never > 0 and rng.random() < args.takeover_never
        takeover = None if never else rng.randint(*args.takeover_turns)
        teacher = teacher_args(args)
    t_start = time.time()
    result = sim.call(env_args, [], None)
    reset_s = time.time() - t_start
    system = JsonBlockProtocol.system_prompt(
        SYSTEM_PROMPT_TEMPLATE, LiberoEnv.environment_prompt(result), result["instruction"]
    )
    (ep_dir / "system_prompt.txt").write_text(system)
    content, text, files = user_content(result, frame_dir, 0)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    flat = list(content)  # --flat-history's one user message: every turn's content and action so far
    history: list = []
    summary = {
        "env": env_args,
        "instruction": result["instruction"],
        "success": False,
        "done": False,
        "end_reason": None,
        "rounds": 0,
        "completion_tokens": 0,
        "last_prompt_tokens": 0,
        "gen_seconds": 0.0,
        "sim_seconds": 0.0,
        "reset_seconds": round(reset_s, 2),
    }
    if takeover is not None:
        summary["takeover_turn"] = takeover
    if never:
        summary["takeover"] = "never"  # the policy plays the whole episode
    if "atoms" in result:
        summary["atoms0"] = result["atoms"]

    for turn in range(args.max_rounds):
        max_tokens = max(1, min(args.max_turn_tokens, args.max_context - summary["last_prompt_tokens"] - 8192))
        policy_turn = takeover is None or turn < takeover
        if args.teacher_fresh and turn == takeover:  # the teacher plans from the current state, not the policy's turns
            messages = [messages[0], messages[-1]]
        request = [messages[0], {"role": "user", "content": flat}] if args.flat_history and policy_turn else messages
        try:
            out, gen_s = chat(args if policy_turn else teacher, request, max_tokens)
        except Exception as exc:  # context overflow or server error: end the episode, keep what it did
            summary["end_reason"] = f"request_error: {exc!r}"[:500]
            break
        choice = out["choices"][0]
        raw = choice["message"]["content"] or ""
        usage = out.get("usage", {})
        meta = out.get("meta_info") or choice.get("meta_info") or {}
        reasoning, sep, answer = raw.rpartition(THINK_END)
        if not sep:
            reasoning, answer = "", raw
        record = {
            "turn": turn,
            "user_text": text,
            "frames": files,
            "raw_output": raw,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "gen_seconds": round(gen_s, 3),
            "t_end": round(time.time(), 3),
            "spec_verify_ct": meta.get("spec_verify_ct"),
            "spec_accept_length": meta.get("spec_accept_length"),
            # server-side timing (needs --enable-metrics): time to first token, decode-only throughput, queueing
            "first_token_latency": meta.get("first_token_latency"),
            "decode_throughput": meta.get("decode_throughput"),
            "queue_time": meta.get("queue_time"),
            "e2e_latency": meta.get("e2e_latency"),
            "cached_tokens": meta.get("cached_tokens"),
            "meta_info": {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool)) or v is None},
        }
        if takeover is not None:
            record["policy"] = "policy" if turn < takeover else "teacher"
        ct = usage.get("completion_tokens") or 0
        record["e2e_tok_s"] = round(ct / gen_s, 2) if gen_s > 0 else None
        ftl = meta.get("first_token_latency")
        if ftl is not None and gen_s - ftl > 0 and ct > 1:
            record["decode_tok_s_client"] = round((ct - 1) / (gen_s - ftl), 2)
        if record["spec_verify_ct"]:
            record["al"] = round(ct / record["spec_verify_ct"], 3)
        summary["rounds"] = turn + 1
        summary["completion_tokens"] += usage.get("completion_tokens") or 0
        summary["last_prompt_tokens"] = usage.get("prompt_tokens") or 0
        summary["gen_seconds"] += gen_s
        summary["verify_ct"] = summary.get("verify_ct", 0) + (record["spec_verify_ct"] or 0)
        summary["ttft_seconds"] = summary.get("ttft_seconds", 0.0) + (ftl or 0.0)

        blocks = (LENIENT_BLOCK_PATTERN if args.lenient_parse else JsonBlockProtocol.JSON_BLOCK_PATTERN).findall(
            answer
        )
        action = None
        if blocks:
            try:
                if args.lenient_parse:
                    action, record["lenient_fixes"] = lenient_action(blocks[-1])
                    if not JsonBlockProtocol.JSON_BLOCK_PATTERN.search(answer):
                        record["lenient_fixes"].append("untagged fence")
                else:
                    action = json.loads(blocks[-1])
                JsonBlockProtocol.check_action(action, LiberoEnv.SCHEMA)
            except (json.JSONDecodeError, InvalidAction) as exc:
                record["parse_error"] = repr(exc)
                action = None
        else:
            record["parse_error"] = "no ```json block"
        record["action"] = action
        if action is None:
            summary["end_reason"] = "parse"
            with turns_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            break

        t_sim = time.time()
        result = sim.call(env_args, history, action)
        history.extend(result["actions"])
        sim_s = time.time() - t_sim
        summary["sim_seconds"] += sim_s
        done = bool(result["done"])
        success = done and sum(float(r) for r in result["rewards"]) > 0.0
        record["sim"] = {
            "executed": result["executed"],
            "outcome": result["outcome"],
            "done": done,
            "success": success,
            "seconds": round(sim_s, 2),
            "native_steps_total": len(history),
        }
        if "atoms" in result:
            record["atoms"] = result["atoms"]
        with turns_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

        messages.append({"role": "assistant", "content": answer.strip(), "reasoning_content": reasoning.strip()})
        if done or result["images"] is None:
            summary.update(done=done, success=success, end_reason="env")
            break
        content, text, files = user_content(result, frame_dir, turn + 1)
        messages.append({"role": "user", "content": content})
        flat += [{"type": "text", "text": HISTORY_ACTION.format(action=answer.strip())}, *content]
    else:
        summary["end_reason"] = "max_rounds"

    summary["wall_seconds"] = round(time.time() - t_start, 1)
    ct, g, tt = summary["completion_tokens"], summary["gen_seconds"], summary.get("ttft_seconds", 0.0)
    summary["e2e_tok_s"] = round(ct / g, 2) if g else None  # per-request: generated tokens / request time
    summary["decode_tok_s"] = round(ct / (g - tt), 2) if g - tt > 0 else None  # excluding time to first token
    summary["al"] = round(ct / summary["verify_ct"], 3) if summary.get("verify_ct") else None
    summary["ttft_seconds"] = round(tt, 2)
    summary["gen_seconds"] = round(summary["gen_seconds"], 1)
    summary["sim_seconds"] = round(summary["sim_seconds"], 1)
    (ep_dir / "episode.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--tasks", default="0-9")
    p.add_argument("--trials", default="0")
    p.add_argument("--shard", default="0/1", help="RANK/WORLD: this worker takes episodes[RANK::WORLD]")
    p.add_argument(
        "--plan", default="", help="suite:tasks:trials entries joined by '+' (overrides --suite/--tasks/--trials)"
    )
    p.add_argument(
        "--episode-file",
        default="",
        help="a PEAR episode list (JSON); for a family the "
        "--plan grammar cannot address, e.g. RoboDojo. "
        "Overrides --plan, and its env_class overrides "
        "--env-class unless --env-class was given.",
    )
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--max-rounds", type=int, default=25)  # PEAR's real-robot cap
    p.add_argument("--max-turn-tokens", type=int, default=32768)  # PEAR's real-robot per-round reasoning cap
    p.add_argument("--max-context", type=int, default=260096)  # PEAR deploy max_model_len
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=-1)  # PEAR deploy override_generation_config
    p.add_argument("--effort", default="xhigh")
    p.add_argument(
        "--qwen-thinking",
        action="store_true",
        help="send FlashRobo's chat_template_kwargs (thinking on and preserved, --effort) for Qwen3.8",
    )
    p.add_argument(
        "--lenient-parse",
        action="store_true",
        help="accept // and # comments, an untagged fence and missing quantities (0: no change / hold)",
    )
    p.add_argument("--request-timeout", type=float, default=3600)
    p.add_argument(
        "--flat-history",
        action="store_true",
        help="each turn as one user message holding every earlier turn's state, frames and action",
    )
    p.add_argument("--warmup", type=int, default=1)  # 1: two image requests before the episodes, excluded from stats
    p.add_argument(
        "--env-class",
        default=None,
        help="simulator env class; persist_libero_env.PersistentLiberoEnv keeps the scene open,"
        " libero90_env.Libero90Env adds LIBERO-90 (both need data/envs on PYTHONPATH)."
        " Default pear.envs.libero.env.LiberoEnv.",
    )
    p.add_argument("--teacher-url", default="", help="the teacher's server: runs takeover episodes")
    p.add_argument("--teacher-model", default="")
    p.add_argument("--teacher-qwen-thinking", action="store_true", help="--qwen-thinking for the teacher's requests")
    p.add_argument(
        "--takeover-turns",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        help="the teacher takes over at a turn drawn uniformly from FIRST..LAST (the turns the policy plays)",
    )
    p.add_argument("--takeover-seed", type=int)
    p.add_argument("--takeover-never", type=float, default=0.0, help="the share of episodes with no takeover")
    p.add_argument(
        "--teacher-fresh",
        action="store_true",
        help="at the takeover turn the teacher's conversation restarts: system prompt and the current turn only",
    )
    args = p.parse_args()
    takeover_args = (args.teacher_url, args.teacher_model, args.takeover_turns, args.takeover_seed is not None)
    if (any(takeover_args) or args.teacher_qwen_thinking) and not all(takeover_args):
        p.error("a takeover run needs --teacher-url, --teacher-model, --takeover-turns and --takeover-seed")
    if (args.takeover_never or args.teacher_fresh) and not args.teacher_url:
        p.error("--takeover-never and --teacher-fresh need a takeover run (--teacher-url ...)")
    if not 0 <= args.takeover_never < 1:
        p.error("--takeover-never needs 0 <= P < 1")
    if args.takeover_turns and not 0 <= args.takeover_turns[0] <= args.takeover_turns[1]:
        p.error("--takeover-turns needs 0 <= FIRST <= LAST")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # --episode-file beats --plan beats --suite/--tasks/--trials.  An explicit --env-class still wins over
    # the file's, so a persistent wrapper can be put in front of the class the file names.
    file_env_class = ""
    if args.episode_file:
        episodes, file_env_class = episode_file(args.episode_file)
    elif args.plan:
        episodes = plan_episodes(args.plan)
    else:
        episodes = [
            {"suite": args.suite, "task_id": t, "trial_id": r}
            for r in parse_range(args.trials)
            for t in parse_range(args.tasks)
        ]
    if args.env_class is None:
        args.env_class = file_env_class or "pear.envs.libero.env.LiberoEnv"
    # --shard RANK/WORLD lets many workers (one per GPU, across nodes) share one --out, each taking a
    # stride slice of the same episode list.  A stride and not a contiguous block, so the long and the
    # short tasks spread evenly over the workers.  run_episode() returns early when episode.json already
    # exists, so a requeued job resumes exactly.  args/run_summary carry a per-shard suffix so workers
    # sharing one --out never overwrite each other, and the summary counts only this shard's episodes.
    rank, world = (int(x) for x in args.shard.split("/"))
    if not 0 <= rank < world:
        raise SystemExit(f"--shard {args.shard}: need 0 <= RANK < WORLD")
    sfx = "" if world == 1 else f".{rank:03d}"
    if world > 1:
        episodes = episodes[rank::world]
    mine = {episode_tag(e) for e in episodes}
    (out / f"args{sfx}.json").write_text(json.dumps(vars(args), indent=1))
    lock = threading.Lock()
    sim_start_s: list[float] = []

    def worker(slot: int, queue: list) -> None:
        t0 = time.time()
        sim = Simulator(out / "sim_logs" / f"shard{rank:03d}-slot{slot}", args.env_class)
        sim_start_s.append(round(time.time() - t0, 2))
        try:
            while True:
                with lock:
                    if not queue:
                        return
                    env_args = queue.pop(0)
                try:
                    s = run_episode(args, env_args, sim)
                    print(f"EPISODE_DONE {json.dumps(s)}", flush=True)
                except Exception:
                    print(f"EPISODE_FAILED {env_args} {traceback.format_exc()}", flush=True)
        finally:
            sim.close()

    # warm-up: the first image request after a server starts pays a one-off cost (~73 s on a plain server: vision
    # encoder / image prefill paths compiled on first use), which would otherwise land in the first turn's TTFT
    if args.warmup:
        img = Image.new("RGB", (LiberoEnv.FRAME_SIZE, LiberoEnv.FRAME_SIZE), (128, 128, 128))
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image in one word."},
                    {"type": "image_url", "image_url": {"url": png_data_url(img)}},
                    {"type": "image_url", "image_url": {"url": png_data_url(img)}},
                ],
            }
        ]
        servers = [args, teacher_args(args)] if args.teacher_url else [args]
        for i, server in enumerate(servers * 2):
            _, s = chat(server, msgs, 16)
            print(f"WARMUP {i} {s:.1f}s", flush=True)

    queue = list(episodes)
    t_begin = time.time()
    print(
        f"DRIVER_START episodes={len(episodes)} shard={args.shard} concurrency={args.concurrency} t={time.time():.0f}",
        flush=True,
    )
    with ThreadPoolExecutor(args.concurrency) as pool:
        for f in [pool.submit(worker, i, queue) for i in range(args.concurrency)]:
            f.result()
    t_done = time.time()
    eps = [
        json.loads(p.read_text()) for p in sorted((out / "episodes").glob("*/episode.json")) if p.parent.name in mine
    ]
    ct = sum(e["completion_tokens"] for e in eps)
    g = sum(e["gen_seconds"] for e in eps)
    tt = sum(e.get("ttft_seconds") or 0 for e in eps)
    vc = sum(e.get("verify_ct") or 0 for e in eps)
    run = {
        "episodes": len(eps),
        "success": sum(e["success"] for e in eps),
        "rounds_mean": round(sum(e["rounds"] for e in eps) / max(1, len(eps)), 2),
        "completion_tokens": ct,
        "tokens_per_episode": round(ct / max(1, len(eps))),
        "per_request_e2e_tok_s": round(ct / g, 2) if g else None,
        "per_request_decode_tok_s": round(ct / (g - tt), 2) if g - tt > 0 else None,
        "ttft_mean_s": round(tt / max(1, sum(e["rounds"] for e in eps)), 3),
        "al": round(ct / vc, 3) if vc else None,
        "aggregate_tok_s_wall": round(ct / (t_done - t_begin), 2),  # all episodes' tokens / driver wall (incl. sim)
        "driver_wall_s": round(t_done - t_begin, 1),
        "gen_seconds": round(g, 1),
        "sim_seconds": round(sum(e["sim_seconds"] for e in eps), 1),
        "end_reasons": {r: sum(e["end_reason"] == r for e in eps) for r in {e["end_reason"] for e in eps}},
        "sim_start_seconds": sorted(sim_start_s),
    }
    (out / f"run_summary{sfx}.json").write_text(json.dumps(run, indent=1))
    print(f"RUN_SUMMARY {json.dumps(run)}", flush=True)
    print(f"DRIVER_DONE t={t_done:.0f}", flush=True)


if __name__ == "__main__":
    main()
