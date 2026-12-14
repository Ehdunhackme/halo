# ruff: noqa: T201
"""Near-duplicate check of the training tasks (LIBERO-90) against the held-out suites and LIBERO-PRO's perturbed sets
(PRO_BDDL_DIR: the pinned bddl_files, one folder per {suite}_{perturbation}), by instruction and by goal.
Prints each LIBERO-90 task's closest held-out instruction with difflib's ratio and the held-out tasks its goal overlaps,
and writes to OUT_JSON the ids of the LIBERO-90 tasks whose instruction equals a held-out one, is a step of one,
contains one, or is a near-duplicate of one (ratio at or above NEAR_DUPLICATE), or whose BDDL goal equals, is part of
or contains a held-out task's goal (goal_predicates: "put the middle black bowl on top of the cabinet" is libero_goal's
"put the bowl on top of the cabinet"), and any task whose instruction is an excluded task's (the policy reads the
instruction, not the scene's assets); convert_episodes.py --exclude-tasks drops their episodes. Run with the LIBERO
simulator environment's python. Reads the task map's and the BDDL files alone: importing libero.libero runs LIBERO's
config setup, and its benchmark package imports torch.
Usage: python overlap.py OUT_JSON PRO_BDDL_DIR
"""

import difflib
import importlib.util
import json
import re
import sys
from pathlib import Path

HELD_OUT = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRO_SETS = 16  # 4 suites x the perturbations lan, object, swap, task
# Their instruction is the bddl's :language, as the LIBERO-PRO env reads it.
PRO_LANGUAGE_PERTURBATIONS = ("lan", "task")
# e.g. "pick up the alphabet soup and put it in the basket" vs "... place it in the basket": 0.94
NEAR_DUPLICATE = 0.85


def instruction(task_name: str) -> str:
    """The task name without its scene prefix (LIBERO-90 and LIBERO-10 carry one), in words."""
    return re.sub(r"^(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_", "", task_name).replace("_", " ")


def goal_predicates(path: Path) -> frozenset[tuple[str, ...]]:
    """The BDDL file's goal, a conjunction of atoms, as atoms over object kinds: instance numbers dropped
    (akita_black_bowl_2 -> akita_black_bowl, wooden_cabinet_1_top_side -> wooden_cabinet_top_side)."""
    section = path.read_text().partition("(:goal")[2]
    atoms = re.findall(r"\((\w+)((?:\s+\w+)+)\)", section)
    if not atoms or re.search(r"\((Or|Not)\b", section):
        raise ValueError(f"{path}: goal is not a conjunction of atoms")
    return frozenset(
        (name.lower(), *(re.sub(r"_\d+(?=_|$)", "", arg) for arg in args.split())) for name, args in atoms
    )


def pro_held_out(pro_bddl: Path) -> dict[str, tuple[str, frozenset[tuple[str, ...]]]]:
    """Each LIBERO-PRO task's instruction and goal, keyed '{suite}_{perturbation} {file stem}'."""
    sets = sorted(p for p in pro_bddl.iterdir() if p.is_dir())
    if len(sets) != PRO_SETS:
        raise ValueError(f"{pro_bddl}: {len(sets)} task sets, expected {PRO_SETS}")
    out = {}
    for folder in sets:
        for path in sorted(folder.glob("*.bddl")):
            text = instruction(path.stem)
            if folder.name.rsplit("_", 1)[1] in PRO_LANGUAGE_PERTURBATIONS:
                text = " ".join(re.search(r"\(:language\s+([^)]*)\)", path.read_text())[1].lower().split())
            out[f"{folder.name} {path.stem}"] = (text, goal_predicates(path))
    return out


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    (package,) = importlib.util.find_spec("libero").submodule_search_locations
    path = Path(package) / "libero" / "benchmark" / "libero_suite_task_map.py"
    spec = importlib.util.spec_from_file_location("libero_suite_task_map", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    libero_task_map = module.libero_task_map
    bddl = Path(package) / "libero" / "bddl_files"
    held_out_tasks = {
        f"{suite} {i}": (instruction(name), goal_predicates(bddl / suite / f"{name}.bddl"))
        for suite in HELD_OUT
        for i, name in enumerate(libero_task_map[suite])
    } | pro_held_out(Path(sys.argv[2]))
    held_out = sorted({text for text, _ in held_out_tasks.values()})
    held_out_goals = {task: goal for task, (_, goal) in held_out_tasks.items()}
    excluded = []
    for task_id, name in enumerate(libero_task_map["libero_90"]):
        text = instruction(name)
        ratios = {other: difflib.SequenceMatcher(None, text, other).ratio() for other in held_out}
        closest = max(ratios, key=ratios.get)
        goal = goal_predicates(bddl / "libero_90" / f"{name}.bddl")
        same_goal = [task for task, other in held_out_goals.items() if goal <= other or other <= goal]
        overlaps = (
            ratios[closest] >= NEAR_DUPLICATE
            or any(text in other or other in text for other in held_out)
            or bool(same_goal)
        )
        if overlaps:
            excluded.append(task_id)
        goal_note = "  |  goal of " + ", ".join(same_goal) if same_goal else ""
        print(
            f"{task_id:2d}  {ratios[closest]:.2f}  {'excluded' if overlaps else '        '}  {text}  |  {closest}"
            + goal_note
        )
    excluded_texts = {instruction(libero_task_map["libero_90"][task_id]) for task_id in excluded}
    for task_id, name in enumerate(libero_task_map["libero_90"]):
        if task_id not in excluded and instruction(name) in excluded_texts:
            excluded.append(task_id)
            print(f"{task_id:2d}  excluded: the instruction of an excluded task")
    excluded.sort()
    Path(sys.argv[1]).write_text(json.dumps(excluded))
    print(f"{len(excluded)} of 90 LIBERO-90 tasks excluded: {excluded}")


if __name__ == "__main__":
    main()
