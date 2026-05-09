"""Gera offline_rl/BC_ANALYSIS_REPORT.md a partir do dataset LeRobot e do checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from bc_policy_analysis.analyze_dims import analyze_dims_to_string
from bc_policy_analysis.dataset_vectors import dataset_dims
from bc_policy_analysis.deploy_notes import DEPLOY_GAP_MD
from bc_policy_analysis.inspect_checkpoint import inspect_to_string
from bc_policy_analysis.lerobot_dataset import (
    aggregate_task_frame_counts,
    load_episodes,
    load_info,
    load_tasks,
)
from bc_policy_analysis.paths import (
    default_checkpoint,
    default_dataset_dir,
    default_repo_root,
)
from bc_policy_analysis.scan_strings import scan_strings_to_string


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Sa\u00edda Markdown (default: <repo>/offline_rl/BC_ANALYSIS_REPORT.md)",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    repo = (args.repo_root or default_repo_root()).resolve()
    out = args.output or (repo / "offline_rl" / "BC_ANALYSIS_REPORT.md")
    ds = (args.dataset_dir or default_dataset_dir(repo)).resolve()
    ckpt = (args.checkpoint or default_checkpoint(repo)).resolve()

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(repo))
        except ValueError:
            return str(p)

    lines: list[str] = []
    ap = lines.append

    ap("# Relat\u00f3rio BC policy / dataset (LeRobot v2.1)\n")
    ap("Gerado por `offline_rl/bc_policy_analysis` (`uv run bc-full-report`).\n")

    ap("## 1. Dataset \u2014 metadados LeRobot\n")
    info = load_info(ds)
    tasks = load_tasks(ds)
    episodes = load_episodes(ds)
    ap(f"Dataset: `{_rel(ds)}`\n")
    ap(
        f"- codebase_version: `{info.codebase_version}`  \n"
        f"- robot_type: `{info.robot_type}`  \n"
        f"- fps: **{info.fps}**  \n"
        f"- episodes: **{info.total_episodes}**  frames: **{info.total_frames}**  "
        f"tasks: **{info.total_tasks}**\n"
    )
    ap("**Tasks:**\n")
    for tidx, t in sorted(tasks.items()):
        ap(f"- `[{tidx}]` `{t.task}` (categoria: `{t.category}`)")
    ap("\n**Por epis\u00f3dio:**\n")
    for ep in episodes:
        names = [tasks[t].task if t in tasks else f"task_{t}" for t in ep.tasks]
        ap(
            f"- episode_{ep.episode_index:06d}: {ep.length} frames \u2014 tasks={names} "
            f"\u2014 instruction=`{ep.instruction}`"
        )
    global_cnt, _ = aggregate_task_frame_counts(episodes, tasks)
    ap("\n**Agregado (frames por task):**\n")
    for k, v in global_cnt.most_common():
        ap(f"- `{k}`: **{v}** frames")

    dims = dataset_dims(ds)
    ap("\n**Dimens\u00f5es do parquet (`meta/stats.json`):**\n")
    ap(f"- `states.dim`: **{dims['state_dim']}**")
    ap(f"- `action.dim`: **{dims['action_dim']}**")

    ap("\n## 2. Checkpoint \u2014 inspe\u00e7\u00e3o e dimens\u00f5es\n")
    ap("```text\n")
    ap(inspect_to_string(ckpt, display_name=_rel(ckpt)))
    ap(
        analyze_dims_to_string(
            ckpt,
            ds,
            ckpt_display=_rel(ckpt),
            dataset_display=_rel(ds),
        )
    )
    ap("```\n")

    ap("\n## 3. Strings no .pth (amostra)\n")
    ap("```text\n")
    ap(scan_strings_to_string(ckpt, max_lines=80))
    ap("```\n")

    ap("\n## 4. Deploy e contrato com o dataset\n")
    ap(DEPLOY_GAP_MD)
    ap("\n")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Escrito: {out}")


if __name__ == "__main__":
    main()
