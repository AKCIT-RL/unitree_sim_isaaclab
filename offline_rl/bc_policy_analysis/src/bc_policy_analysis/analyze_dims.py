"""Compara dimens\u00f5es do checkpoint com `states`/`action` do dataset LeRobot."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import torch

from bc_policy_analysis.dataset_vectors import (
    ACTION_KEY,
    STATE_KEY,
    dataset_dims,
)
from bc_policy_analysis.inspect_checkpoint import _find_state_dict, infer_linear_io_shapes
from bc_policy_analysis.paths import (
    default_checkpoint,
    default_dataset_dir,
    default_repo_root,
)


def analyze_dims_to_string(
    ckpt: Path,
    dataset_dir: Path,
    *,
    ckpt_display: str | None = None,
    dataset_display: str | None = None,
) -> str:
    buf = io.StringIO()

    def p(*a, **k):
        print(*a, **k, file=buf)

    if not (dataset_dir / "meta" / "info.json").is_file():
        p(f"Dataset LeRobot n\u00e3o encontrado em {dataset_dir} (faltando meta/info.json).")
        return buf.getvalue()

    dims = dataset_dims(dataset_dir)
    state_dim = dims["state_dim"]
    action_dim = dims["action_dim"]

    p(f"=== Dataset LeRobot ({dataset_display or dataset_dir}) ===")
    p(f"  fps: {dims['fps']}  episodes: {dims['total_episodes']}  frames: {dims['total_frames']}")
    p(f"  {STATE_KEY}.dim: {state_dim}")
    p(f"  {ACTION_KEY}.dim: {action_dim}")

    p("\n=== Checkpoint ===", f"({ckpt_display or ckpt})")
    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = _find_state_dict(obj) if isinstance(obj, dict) else None
    if sd is None and isinstance(obj, dict):
        sd = obj if all(isinstance(v, torch.Tensor) for v in obj.values()) else None
    if not sd:
        p("N\u00e3o foi poss\u00edvel ler state_dict.")
        return buf.getvalue()

    fin, fout = infer_linear_io_shapes(sd)
    p(f"Heur\u00edstica Linear: dim_in={fin}, dim_out={fout}")

    p("\n=== Checagens r\u00e1pidas ===")
    if fin is not None and state_dim is not None:
        if fin == state_dim:
            p(f"OK: dim_in coincide com {STATE_KEY}.dim ({state_dim}).")
        else:
            p(
                f"AVISO: dim_in ({fin}) != {STATE_KEY}.dim ({state_dim}). "
                "Pode haver hist\u00f3rico, features extra (imagem) ou mismatch de schema."
            )
    if fout is not None and action_dim is not None:
        if fout == action_dim:
            p(f"OK: dim_out coincide com {ACTION_KEY}.dim ({action_dim}).")
        else:
            p(
                f"AVISO: dim_out ({fout}) != {ACTION_KEY}.dim ({action_dim}). "
                "Confira se a rede prediz subconjunto, deltas ou mant\u00e9m schema antigo."
            )
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()

    repo = args.repo_root or default_repo_root()
    ckpt = args.checkpoint or default_checkpoint(repo)
    ds = args.dataset_dir or default_dataset_dir(repo)
    print(analyze_dims_to_string(ckpt, ds), end="")


if __name__ == "__main__":
    main()
