"""Agrega sim_state.task_name em todos os episódios do dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bc_policy_analysis.paths import default_dataset_dir, default_repo_root


def extract_task_name(sim_state: object) -> str | None:
    if sim_state is None:
        return None
    if isinstance(sim_state, str):
        try:
            sim_state = json.loads(sim_state)
        except json.JSONDecodeError:
            return None
    if not isinstance(sim_state, dict):
        return None
    return sim_state.get("task_name")


def iter_episode_jsons(dataset_dir: Path) -> list[Path]:
    if not dataset_dir.is_dir():
        return []
    out: list[Path] = []
    for child in sorted(dataset_dir.iterdir()):
        if child.is_dir() and child.name.startswith("episode_"):
            p = child / "data.json"
            if p.is_file():
                out.append(p)
    return out


def aggregate_task_names(dataset_dir: Path) -> tuple[Counter, list[tuple[str, Counter, int]], int]:
    """Retorna (contador global, lista por episódio, frames sem task_name)."""
    global_cnt: Counter = Counter()
    per_ep: list[tuple[str, Counter, int]] = []
    missing = 0

    for path in iter_episode_jsons(dataset_dir):
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        frames = data.get("data", [])
        ep_cnt: Counter = Counter()
        for fr in frames:
            tn = extract_task_name(fr.get("sim_state"))
            if tn:
                ep_cnt[tn] += 1
            else:
                missing += 1
        for k, v in ep_cnt.items():
            global_cnt[k] += v
        per_ep.append((path.parent.name, ep_cnt, len(frames)))

    return global_cnt, per_ep, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Pasta pick_cylinder_manipulation (default: <repo>/pick_cylinder_manipulation)",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Raiz do repositório")
    args = parser.parse_args()
    repo = args.repo_root or default_repo_root()
    ds = args.dataset_dir or default_dataset_dir(repo)

    print(f"Dataset: {ds}")
    global_cnt, per_ep, missing = aggregate_task_names(ds)

    print("\n=== Por episódio ===")
    for name, ep_cnt, nframes in per_ep:
        print(f"  {name}: {nframes} frames | {dict(ep_cnt)}")

    print("\n=== Agregado (contagem de frames por task_name) ===")
    for k, v in global_cnt.most_common():
        print(f"  {k}: {v}")

    if missing:
        print(f"\nFrames sem task_name: {missing}")
    else:
        print("\nFrames sem task_name: 0")

    if len(global_cnt) == 1:
        only = next(iter(global_cnt.keys()))
        print(f"\nConclusão: 100% dos frames com task_name = {only!r}")


if __name__ == "__main__":
    main()
