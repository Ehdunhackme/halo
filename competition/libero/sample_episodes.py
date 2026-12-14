# ruff: noqa: T201
"""A seeded sample of FlashRobo's evaluation episodes, as two PEAR episode files for libero_driver.py's --episode-file:
OUT_DIR/libero.json holds N_LIBERO of LIBERO_FILE's episodes (FlashRobo's 976 LIBERO episodes held out of its
training), the same number from every task; OUT_DIR/libero_pro.json holds N_PRO of PRO_FILE's (LIBERO-Pro's 1,600),
the same number from every suite and perturbation. Each stratum gives the episodes with the lowest sha256 of (SEED,
episode), so a seed names one sample on any machine and Python, and another seed draws another. Reads the files with
the driver's own reader, so it needs PEAR on PYTHONPATH.
Usage: python sample_episodes.py SEED N_LIBERO N_PRO LIBERO_FILE PRO_FILE OUT_DIR
"""

import hashlib
import json
import sys
from pathlib import Path

from libero_driver import episode_file


def draw(seed: int, episodes: list[dict], keys: tuple[str, ...], n: int) -> list[dict]:
    strata: dict[tuple, list[dict]] = {}
    for episode in episodes:
        strata.setdefault(tuple(episode[k] for k in keys), []).append(episode)
    k, rest = divmod(n, len(strata))
    smallest = min(map(len, strata.values()))
    if rest or not 0 < k <= smallest:
        raise SystemExit(f"{n} episodes do not split evenly over {len(strata)} strata of at least {smallest}")

    def rank(episode: dict) -> bytes:
        return hashlib.sha256(json.dumps([seed, episode], sort_keys=True).encode()).digest()

    return [episode for stratum in strata.values() for episode in sorted(stratum, key=rank)[:k]]


def write_sample(seed: int, n: int, source: Path, keys: tuple[str, ...], out: Path) -> None:
    episodes, env_class = episode_file(str(source))
    # one value per field, so each entry's cross product is one episode
    text = json.dumps(
        {
            "env_class": env_class,
            "data_source": json.loads(source.read_text())["data_source"],
            "env": [{k: [v] for k, v in e.items()} for e in draw(seed, episodes, keys, n)],
        },
        indent=1,
    )
    out.write_text(text)
    print(f"{out}: {n} of {len(episodes)} episodes, sha256 {hashlib.sha256(text.encode()).hexdigest()}")


def main() -> None:
    if len(sys.argv) != 7:
        raise SystemExit(__doc__)
    seed, n_libero, n_pro = (int(arg) for arg in sys.argv[1:4])
    libero_file, pro_file, out = (Path(arg) for arg in sys.argv[4:7])
    write_sample(seed, n_libero, libero_file, ("suite", "task_id"), out / "libero.json")
    write_sample(seed, n_pro, pro_file, ("suite", "perturbation"), out / "libero_pro.json")


if __name__ == "__main__":
    main()
