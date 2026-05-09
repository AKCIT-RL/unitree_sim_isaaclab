# Análise BC policy / dataset

Ambiente [uv](https://github.com/astral-sh/uv):

```bash
cd offline_rl/bc_policy_analysis
uv sync
```

Caminhos padrão assumem a raiz do repositório `unitree_sim_isaaclab` (cinco níveis acima de `src/bc_policy_analysis/paths.py`).

## Comandos

| Comando | Descrição |
|---------|-----------|
| `uv run bc-verify-dataset` | Agrega `task_name` em `pick_cylinder_manipulation/*/data.json` |
| `uv run bc-inspect-checkpoint` | Estrutura e shapes do `offline_rl/bc_policy(2).pth` |
| `uv run bc-analyze-dims` | Compara dimensões dataset × checkpoint |
| `uv run bc-scan-strings` | Strings legíveis dentro do `.pth` (proveniência) |
| `uv run bc-full-report` | Gera `offline_rl/BC_ANALYSIS_REPORT.md` na raiz do repo |

Opções comuns:

```bash
uv run bc-inspect-checkpoint --checkpoint ../bc_policy\(2\).pth
uv run bc-full-report --repo-root ../..
```

## Rodar a política no Isaac

Ver [`../policy_profiles/README.md`](../policy_profiles/README.md). Exemplo:

```bash
# Na raiz do repo, com o Python do Isaac Lab / ambiente do projeto
python sim_main.py \
  --task Isaac-PickPlace-Cylinder-G129-Dex1-Joint \
  --action_source policy \
  --policy ./offline_rl/bc_policy\(2\).pth \
  --enable_cameras --enable_dex1_dds --robot_type g129
```
