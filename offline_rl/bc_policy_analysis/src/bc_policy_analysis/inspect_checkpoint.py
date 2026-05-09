"""Carrega bc_policy(2).pth e imprime estrutura, metadados e shapes."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import torch

from bc_policy_analysis.paths import default_checkpoint, default_repo_root


def _find_state_dict(obj: Any) -> dict[str, torch.Tensor] | None:
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "net", "model", "policy"):
            v = obj.get(key)
            if isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values()):
                return v
        if obj and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in obj.items()):
            return obj  # type: ignore[return-value]
    return None


def infer_linear_io_shapes(sd: dict[str, torch.Tensor]) -> tuple[int | None, int | None]:
    """Heurística: primeira e última camada Linear (*.weight [out,in])."""
    linears: list[tuple[str, tuple[int, ...]]] = []
    for name, t in sd.items():
        if not name.endswith(".weight"):
            continue
        if t.dim() == 2:
            linears.append((name, tuple(t.shape)))
    if not linears:
        return None, None
    # Ordem lexicográfica costuma refletir ordem da rede (net.0, net.2, ...)
    linears.sort(key=lambda x: x[0])
    first_in = linears[0][1][1]
    last_out = linears[-1][1][0]
    return first_in, last_out


def inspect_to_string(ckpt_path: Path, *, display_name: str | None = None) -> str:
    buf = io.StringIO()

    def p(*a, **k):
        print(*a, **k, file=buf)

    p(f"Checkpoint: {display_name or ckpt_path}")
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    p(f"Tipo raiz: {type(obj).__name__}")

    if isinstance(obj, dict):
        p(f"Chaves top-level: {list(obj.keys())}")
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                continue
            if k in ("model_state_dict", "state_dict", "net", "policy"):
                continue
            if isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values()):
                continue
            s = repr(v)
            if len(s) > 400:
                s = s[:400] + "..."
            p(f"  meta {k}: {type(v).__name__} {s}")
        sd = _find_state_dict(obj)
    else:
        sd = None

    if sd is None and isinstance(obj, dict):
        sd = obj if all(isinstance(v, torch.Tensor) for v in obj.values()) else None

    if sd is None:
        p("\nNão foi possível isolar um state_dict de tensores.")
        return buf.getvalue()

    p(f"\nState dict: {len(sd)} tensores")
    for name, t in sorted(sd.items()):
        p(f"  {name}: {tuple(t.shape)} {t.dtype}")

    fin, fout = infer_linear_io_shapes(sd)
    p("\n=== Heurística Linear (primeira entrada, última saída) ===")
    p(f"  dim_in (estimada):  {fin}")
    p(f"  dim_out (estimada): {fout}")
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Arquivo .pth")
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()
    repo = args.repo_root or default_repo_root()
    ckpt_path = args.checkpoint or default_checkpoint(repo)
    print(inspect_to_string(ckpt_path, display_name=str(ckpt_path)), end="")


if __name__ == "__main__":
    main()
