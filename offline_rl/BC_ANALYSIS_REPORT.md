# Relatório BC policy / dataset (LeRobot v2.1)

Gerado por `offline_rl/bc_policy_analysis` (`uv run bc-full-report`).

## 1. Dataset — metadados LeRobot

Dataset: `pick_cylinder_manipulation_psi`

- codebase_version: `v2.1`  
- robot_type: `g1_manipulation`  
- fps: **30**  
- episodes: **3**  frames: **10299**  tasks: **1**

**Tasks:**

- `[0]` `pick_cylinder` (categoria: `manipulation`)

**Por episódio:**

- episode_000000: 4479 frames — tasks=['pick_cylinder'] — instruction=`pick_cylinder`
- episode_000001: 1895 frames — tasks=['pick_cylinder'] — instruction=`pick_cylinder`
- episode_000002: 3925 frames — tasks=['pick_cylinder'] — instruction=`pick_cylinder`

**Agregado (frames por task):**

- `pick_cylinder`: **10299** frames

**Dimensões do parquet (`meta/stats.json`):**

- `states.dim`: **32**
- `action.dim`: **36**

## 2. Checkpoint — inspeção e dimensões

```text

Checkpoint: offline_rl/bc_policy(2).pth
Tipo raiz: dict
Chaves top-level: ['model_state_dict', 'norm_stats', 'policy_type', 'epoch', 'best_loss']
  meta policy_type: str 'deterministic'
  meta epoch: int 939
  meta best_loss: float 0.0024479241827332484

State dict: 8 tensores
  net.0.bias: (512,) torch.float32
  net.0.weight: (512, 51) torch.float32
  net.2.bias: (512,) torch.float32
  net.2.weight: (512, 512) torch.float32
  net.4.bias: (512,) torch.float32
  net.4.weight: (512, 512) torch.float32
  net.6.bias: (19,) torch.float32
  net.6.weight: (19, 512) torch.float32

=== Heurística Linear (primeira entrada, última saída) ===
  dim_in (estimada):  51
  dim_out (estimada): 19

=== Dataset LeRobot (pick_cylinder_manipulation_psi) ===
  fps: 30  episodes: 3  frames: 10299
  states.dim: 32
  action.dim: 36

=== Checkpoint === (offline_rl/bc_policy(2).pth)
Heurística Linear: dim_in=51, dim_out=19

=== Checagens rápidas ===
AVISO: dim_in (51) != states.dim (32). Pode haver histórico, features extra (imagem) ou mismatch de schema.
AVISO: dim_out (19) != action.dim (36). Confira se a rede prediz subconjunto, deltas ou mantém schema antigo.

```


## 3. Strings no .pth (amostra)

```text

Arquivo: /home/marcos/Documentos/unitree_sim_isaaclab/offline_rl/bc_policy(2).pth (2252067 bytes)
Strings ASCII (len>=4): 26348
Strings com palavras-chave: 0

Nenhuma string relevante encontrada (comum em checkpoints só numéricos).

```


## 4. Deploy e contrato com o dataset

## Integração no simulador

- `action_provider/create_action_provider.py` agora roteia `--action_source policy`
  para `offline_rl.action_provider_bc_torch.TorchBCActionProvider`.
- O provider pega a observação atual via `PolicyProfile.build_observation(env)`
  (em `offline_rl/policy_profiles/`) e converte a saída em offset de
  `JointPositionAction` com `scatter_action_offset`.
- Para uma nova task: registre uma classe `PolicyProfile` cujas `obs_dim`/`action_dim`
  batam com `states`/`action` do dataset LeRobot usado no treino.

## Contrato com o dataset LeRobot v2.1

Cada parquet (`data/chunk-XXX/episode_NNNNNN.parquet`) contém:

| coluna       | tipo            | descrição |
|--------------|-----------------|------------|
| `states`     | list<float32>   | vetor proprioceptivo (dim conferida em `meta/stats.json`) |
| `action`     | list<float32>   | vetor de ação |
| `timestamp`  | float32         | tempo (s) |
| `frame_index`| int64           | índice dentro do episódio |
| `episode_index` | int64        | índice global do episódio |
| `index`      | int64           | índice global do frame |
| `task_index` | int64           | referência para `meta/tasks.jsonl` |
| `next.done`  | bool            | flag de fim de episódio |

Metadados:

- `meta/info.json` — `fps`, `total_episodes`, `total_frames`, layout dos paths.
- `meta/episodes.jsonl` — 1 linha por episódio (`length`, `tasks`, `instruction`).
- `meta/tasks.jsonl` — mapa `task_index -> task_name`.
- `meta/stats.json` — `mean/std/min/max/q01/q99` por feature; **fonte oficial das
  estatísticas de normalização** que o checkpoint deve carregar em `norm_stats`.

Vídeos auxiliares (RGB egocêntrico) ficam em
`videos/chunk-XXX/<cam>/episode_NNNNNN.mp4` no `fps` declarado em `info.json`.

**Normalização:** o checkpoint precisa de `norm_stats` com `state_mean`,
`state_std`, `action_mean`, `action_std` consistentes com `meta/stats.json`.

