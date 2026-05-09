"""Compara dimensões inferidas do checkpoint com o primeiro frame do dataset."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import torch

from bc_policy_analysis.dataset_vectors import (
    ORDER_KEYS,
    concat_action_lengths,
    concat_state_lengths,
    first_frame_from_episode,
)
from bc_policy_analysis.inspect_checkpoint import _find_state_dict, infer_linear_io_shapes
from bc_policy_analysis.paths import (
    default_checkpoint,
    default_dataset_dir,
    default_repo_root,
)
from bc_policy_analysis.verify_dataset import iter_episode_jsons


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

    paths = iter_episode_jsons(dataset_dir)
    if not paths:
        p(f"Nenhum episode_*/data.json em {dataset_dir}")
        return buf.getvalue()

    fr = first_frame_from_episode(paths[0])
    if not fr:
        p("Dataset sem frames.")
        return buf.getvalue()

    st = concat_state_lengths(fr)
    ac = concat_action_lengths(fr)

    p(
        f"=== Dataset (primeiro frame de {paths[0].parent.name} "
        f"em {dataset_display or dataset_dir}) ==="
    )
    p("Ordem de concatenação sugerida:", ORDER_KEYS)
    for k in ORDER_KEYS:
        p(f"  states.{k} qpos len: {st[k]}")
    p(f"  TOTAL state qpos: {st['total_state_qpos']}")
    for k in ORDER_KEYS:
        p(f"  actions.{k} qpos len: {ac[k]}")
    p(f"  TOTAL action qpos: {ac['total_action_qpos']}")

    p("\n=== Checkpoint ===", f"({ckpt_display or ckpt})")
    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = _find_state_dict(obj) if isinstance(obj, dict) else None
    if sd is None and isinstance(obj, dict):
        sd = obj if all(isinstance(v, torch.Tensor) for v in obj.values()) else None
    if not sd:
        p("Não foi possível ler state_dict.")
        return buf.getvalue()

    fin, fout = infer_linear_io_shapes(sd)
    p(f"Heurística Linear: dim_in={fin}, dim_out={fout}")

    p("\n=== Checagens rápidas ===")
    if fin is not None:
        if fin == st["total_state_qpos"]:
            p("OK: dim_in coincide com soma de states qpos (observação BC típica).")
        else:
            p(
                f"AVISO: dim_in ({fin}) != total state qpos ({st['total_state_qpos']}). "
                "Pode haver histórico, features extra, ou normalização embutida."
            )
    if fout is not None:
        if fout == ac["total_action_qpos"]:
            p("OK: dim_out coincide com soma de actions qpos.")
        else:
            p(
                f"AVISO: dim_out ({fout}) != total action qpos ({ac['total_action_qpos']}). "
                "Confira se a rede prediz subconjunto ou deltas."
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
