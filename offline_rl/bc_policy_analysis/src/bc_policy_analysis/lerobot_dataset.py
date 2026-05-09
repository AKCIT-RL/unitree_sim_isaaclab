"""Loader m\u00ednimo para datasets LeRobot v2.1 (formato `pick_cylinder_manipulation_psi`).

Schema esperado:

```
<dataset_dir>/
    meta/info.json          # metadados gerais (fps, contagens, paths)
    meta/episodes.jsonl     # 1 linha por epis\u00f3dio: episode_index, tasks, length, instruction, ...
    meta/tasks.jsonl        # 1 linha por task: task_index, task, category, description
    meta/stats.json         # mean/std/min/max/q01/q99 por feature (states, action, ...)
    data/chunk-XXX/episode_NNNNNN.parquet
    videos/chunk-XXX/<cam>/episode_NNNNNN.mp4
```

Cada parquet tem colunas: `states` (list<float>), `action` (list<float>),
`timestamp`, `frame_index`, `episode_index`, `index`, `task_index`, `next.done`.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bc_policy_analysis.paths import data_dir, meta_dir


@dataclass(frozen=True)
class EpisodeMeta:
    episode_index: int
    length: int
    tasks: tuple[int, ...]
    instruction: str | None
    robot_type: str | None


@dataclass(frozen=True)
class TaskMeta:
    task_index: int
    task: str
    category: str | None
    description: str | None


@dataclass(frozen=True)
class DatasetInfo:
    codebase_version: str
    robot_type: str
    total_episodes: int
    total_frames: int
    total_tasks: int
    fps: int
    data_path: str
    video_path: str
    raw: dict[str, Any]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def load_info(dataset_dir: Path) -> DatasetInfo:
    raw = json.loads((meta_dir(dataset_dir) / "info.json").read_text(encoding="utf-8"))
    return DatasetInfo(
        codebase_version=raw.get("codebase_version", ""),
        robot_type=raw.get("robot_type", ""),
        total_episodes=int(raw.get("total_episodes", 0)),
        total_frames=int(raw.get("total_frames", 0)),
        total_tasks=int(raw.get("total_tasks", 0)),
        fps=int(raw.get("fps", 0)),
        data_path=raw.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"),
        video_path=raw.get("video_path", ""),
        raw=raw,
    )


def load_tasks(dataset_dir: Path) -> dict[int, TaskMeta]:
    rows = _read_jsonl(meta_dir(dataset_dir) / "tasks.jsonl")
    out: dict[int, TaskMeta] = {}
    for r in rows:
        idx = int(r["task_index"])
        out[idx] = TaskMeta(
            task_index=idx,
            task=str(r.get("task", "")),
            category=r.get("category"),
            description=r.get("description"),
        )
    return out


def load_episodes(dataset_dir: Path) -> list[EpisodeMeta]:
    rows = _read_jsonl(meta_dir(dataset_dir) / "episodes.jsonl")
    return [
        EpisodeMeta(
            episode_index=int(r["episode_index"]),
            length=int(r.get("length", 0)),
            tasks=tuple(int(t) for t in r.get("tasks", [])),
            instruction=r.get("instruction"),
            robot_type=r.get("robot_type"),
        )
        for r in rows
    ]


def load_stats(dataset_dir: Path) -> dict[str, Any]:
    path = meta_dir(dataset_dir) / "stats.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parquet_path(dataset_dir: Path, info: DatasetInfo, episode_index: int, chunk: int = 0) -> Path:
    rel = info.data_path.format(episode_chunk=chunk, episode_index=episode_index)
    return dataset_dir / rel


def list_parquet_shards(dataset_dir: Path) -> list[Path]:
    base = data_dir(dataset_dir)
    if not base.is_dir():
        return []
    return sorted(base.glob("chunk-*/episode_*.parquet"))


def aggregate_task_frame_counts(
    episodes: list[EpisodeMeta], tasks: dict[int, TaskMeta]
) -> tuple[Counter, list[tuple[int, Counter, int]]]:
    """Conta frames por nome de task agregando os epis\u00f3dios."""
    global_cnt: Counter = Counter()
    per_ep: list[tuple[int, Counter, int]] = []
    for ep in episodes:
        ep_cnt: Counter = Counter()
        if ep.tasks:
            share = ep.length // len(ep.tasks)
            remainder = ep.length - share * len(ep.tasks)
            for i, tidx in enumerate(ep.tasks):
                name = tasks[tidx].task if tidx in tasks else f"task_{tidx}"
                ep_cnt[name] += share + (remainder if i == 0 else 0)
        for k, v in ep_cnt.items():
            global_cnt[k] += v
        per_ep.append((ep.episode_index, ep_cnt, ep.length))
    return global_cnt, per_ep


def read_first_frame(dataset_dir: Path, info: DatasetInfo) -> dict[str, Any] | None:
    """Retorna primeira linha do primeiro shard como dict de listas/escalares."""
    shards = list_parquet_shards(dataset_dir)
    if not shards:
        return None
    import pyarrow.parquet as pq

    table = pq.read_table(shards[0])
    if table.num_rows == 0:
        return None
    row = table.slice(0, 1).to_pydict()
    return {k: v[0] for k, v in row.items()}


def feature_dim(stats: dict[str, Any], key: str) -> int | None:
    block = stats.get(key)
    if not isinstance(block, dict):
        return None
    mean = block.get("mean")
    if isinstance(mean, list):
        return len(mean)
    return None
