# Análise BC policy / dataset (LeRobot v2.1)

Utilitários para inspecionar o checkpoint `.pth` e o dataset
`pick_cylinder_manipulation_psi/` (formato **LeRobot v2.1**).

## Setup

Ambiente [uv](https://github.com/astral-sh/uv):

```bash
cd offline_rl/bc_policy_analysis
uv sync
```

Caminhos padrão (resolvidos em `paths.py`):

- raiz do repo: cinco níveis acima de `src/bc_policy_analysis/paths.py`
  (override com `UNITREE_SIM_REPO_ROOT`).
- dataset: `<repo>/pick_cylinder_manipulation_psi`
  (override com `UNITREE_SIM_DATASET_DIR`).
- checkpoint: `<repo>/offline_rl/bc_policy(2).pth`.

## Comandos

| Comando | Descrição |
|---------|-----------|
| `uv run bc-verify-dataset` | Lê `meta/info.json`, `episodes.jsonl`, `tasks.jsonl` e mostra contagens por task |
| `uv run bc-inspect-checkpoint` | Estrutura, metadados e shapes do `.pth` |
| `uv run bc-analyze-dims` | Compara `states.dim` / `action.dim` (do `meta/stats.json` ou primeiro parquet) com `dim_in` / `dim_out` do checkpoint |
| `uv run bc-scan-strings` | Strings ASCII relevantes embutidas no `.pth` |
| `uv run bc-full-report` | Gera `offline_rl/BC_ANALYSIS_REPORT.md` com tudo acima |

Opções comuns:

```bash
uv run bc-inspect-checkpoint --checkpoint ../bc_policy\(2\).pth
uv run bc-verify-dataset    --dataset-dir ../../pick_cylinder_manipulation_psi
uv run bc-full-report       --repo-root ../..
```

## Esquema de dataset assumido

```
<dataset>/
├── meta/
│   ├── info.json          # codebase_version, fps, totals, layout
│   ├── episodes.jsonl     # 1 linha/episode (length, tasks, instruction, ...)
│   ├── tasks.jsonl        # task_index -> task_name
│   └── stats.json         # mean/std/min/max/q01/q99 por feature
├── data/chunk-XXX/episode_NNNNNN.parquet   # states, action, timestamp, ...
└── videos/chunk-XXX/<cam>/episode_NNNNNN.mp4
```

Cada parquet contém as colunas `states` (list<float32>), `action` (list<float32>),
`timestamp`, `frame_index`, `episode_index`, `index`, `task_index`, `next.done`.
A normalização oficial (`mean`, `std`, etc.) vive em `meta/stats.json` e deve ser
replicada em `norm_stats` no checkpoint do treino.

## Rodar a política no Isaac

Ver [`../policy_profiles/README.md`](../policy_profiles/README.md). Exemplo:

```bash
python sim_main.py \
  --task Isaac-PickPlace-Cylinder-G129-Dex1-Joint \
  --action_source policy \
  --policy ./offline_rl/bc_policy\(2\).pth \
  --enable_cameras --enable_dex1_dds --robot_type g129
```
