"""Gera BC_ANALYSIS_REPORT.md na raiz do repositório."""

from __future__ import annotations

import argparse
from pathlib import Path

from bc_policy_analysis.analyze_dims import analyze_dims_to_string
from bc_policy_analysis.deploy_notes import DEPLOY_GAP_MD
from bc_policy_analysis.inspect_checkpoint import inspect_to_string
from bc_policy_analysis.paths import (
    default_checkpoint,
    default_dataset_dir,
    default_repo_root,
)
from bc_policy_analysis.scan_strings import scan_strings_to_string
from bc_policy_analysis.verify_dataset import aggregate_task_names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Saída Markdown (default: <repo>/offline_rl/BC_ANALYSIS_REPORT.md)",
    )
    args = parser.parse_args()
    repo = (args.repo_root or default_repo_root()).resolve()
    out = args.output or (repo / "offline_rl" / "BC_ANALYSIS_REPORT.md")
    ds = default_dataset_dir(repo)
    ckpt = default_checkpoint(repo)

    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(repo))
        except ValueError:
            return str(p.resolve())

    lines: list[str] = []
    ap = lines.append

    ap("# Relatório BC policy / dataset\n")
    ap("Gerado por `tools/bc_policy_analysis` (`uv run bc-full-report`).\n")

    ap("## 1. Dataset — task_name agregado\n")
    global_cnt, per_ep, missing = aggregate_task_names(ds)
    ap(f"Dataset: `{_rel(ds)}`\n")
    for name, ep_cnt, nframes in per_ep:
        ap(f"- **{name}**: {nframes} frames — {dict(ep_cnt)}")
    ap("\n**Agregado:**\n")
    for k, v in global_cnt.most_common():
        ap(f"- `{k}`: **{v}** frames")
    ap(f"\nFrames sem `task_name`: {missing}\n")

    ap("\n## 2. Checkpoint — inspeção e dimensões\n")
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
    ap(scan_strings_to_string(ckpt.resolve(), max_lines=80))
    ap("```\n")

    ap("\n## 4. Deploy e contrato proprioceptivo\n")
    ap(DEPLOY_GAP_MD)
    ap("\n")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Escrito: {out}")


if __name__ == "__main__":
    main()
