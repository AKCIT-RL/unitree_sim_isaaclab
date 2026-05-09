"""Agrega informa\u00e7\u00f5es de tasks/epis\u00f3dios do dataset LeRobot v2.1."""

from __future__ import annotations

import argparse
from pathlib import Path

from bc_policy_analysis.lerobot_dataset import (
    aggregate_task_frame_counts,
    load_episodes,
    load_info,
    load_tasks,
)
from bc_policy_analysis.paths import default_dataset_dir, default_repo_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Pasta raiz do dataset LeRobot (default: <repo>/pick_cylinder_manipulation_psi)",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Raiz do reposit\u00f3rio")
    args = parser.parse_args()
    repo = args.repo_root or default_repo_root()
    ds = args.dataset_dir or default_dataset_dir(repo)

    print(f"Dataset: {ds}")
    info = load_info(ds)
    tasks = load_tasks(ds)
    episodes = load_episodes(ds)

    print(f"  codebase_version: {info.codebase_version}")
    print(f"  robot_type: {info.robot_type}")
    print(f"  fps: {info.fps}")
    print(
        f"  total_episodes: {info.total_episodes}  total_frames: {info.total_frames}  "
        f"total_tasks: {info.total_tasks}"
    )

    print("\n=== Tasks (meta/tasks.jsonl) ===")
    for tidx, t in sorted(tasks.items()):
        print(f"  [{tidx}] {t.task!r} (cat={t.category!r})")

    print("\n=== Por epis\u00f3dio (meta/episodes.jsonl) ===")
    for ep in episodes:
        names = [tasks[t].task if t in tasks else f"task_{t}" for t in ep.tasks]
        print(
            f"  episode_{ep.episode_index:06d}: {ep.length} frames | tasks={names} "
            f"| instruction={ep.instruction!r}"
        )

    global_cnt, _ = aggregate_task_frame_counts(episodes, tasks)
    print("\n=== Agregado (frames por task) ===")
    for k, v in global_cnt.most_common():
        print(f"  {k}: {v}")

    if len(global_cnt) == 1:
        only = next(iter(global_cnt.keys()))
        print(f"\nConclus\u00e3o: 100% dos frames pertencem \u00e0 task {only!r}")


if __name__ == "__main__":
    main()
