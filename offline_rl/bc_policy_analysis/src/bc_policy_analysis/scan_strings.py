"""Extrai strings ASCII legíveis do .pth (proveniência opcional)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from bc_policy_analysis.paths import default_checkpoint, default_repo_root

MIN_LEN = 4
KEYWORDS = re.compile(
    r"(Isaac|Dex|Joint|Wholebody|pick|PickPlace|Move|Cylinder|task|episode|\.json|/home/)",
    re.I,
)


def extract_ascii_strings(data: bytes, min_len: int = MIN_LEN) -> list[str]:
    out: list[str] = []
    current = bytearray()
    for b in data:
        if 32 <= b < 127:
            current.append(b)
        else:
            if len(current) >= min_len:
                out.append(current.decode("ascii"))
            current = bytearray()
    if len(current) >= min_len:
        out.append(current.decode("ascii"))
    return out


def scan_strings_to_string(path: Path, max_lines: int = 200) -> str:
    import io

    buf = io.StringIO()

    def p(*a, **k):
        print(*a, **k, file=buf)

    raw = path.read_bytes()
    strings = extract_ascii_strings(raw)
    interesting = [s for s in strings if KEYWORDS.search(s)]

    p(f"Arquivo: {path} ({len(raw)} bytes)")
    p(f"Strings ASCII (len>={MIN_LEN}): {len(strings)}")
    p(f"Strings com palavras-chave: {len(interesting)}\n")

    shown = 0
    for s in interesting:
        if shown >= max_lines:
            p(f"... ({len(interesting) - shown} omitidas)")
            break
        p(s)
        shown += 1

    if not interesting:
        p("Nenhuma string relevante encontrada (comum em checkpoints só numéricos).")
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--max", type=int, default=200, help="Máx. linhas com keyword")
    args = parser.parse_args()
    repo = args.repo_root or default_repo_root()
    path = args.checkpoint or default_checkpoint(repo)
    print(scan_strings_to_string(path, max_lines=args.max), end="")


if __name__ == "__main__":
    main()
