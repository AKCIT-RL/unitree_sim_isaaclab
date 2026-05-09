"""Texto fixo: gap sim_main / ActionProvider e contrato com dataset LeRobot."""

DEPLOY_GAP_MD = """
## Integra\u00e7\u00e3o no simulador

- `action_provider/create_action_provider.py` agora roteia `--action_source policy`
  para `offline_rl.action_provider_bc_torch.TorchBCActionProvider`.
- O provider pega a observa\u00e7\u00e3o atual via `PolicyProfile.build_observation(env)`
  (em `offline_rl/policy_profiles/`) e converte a sa\u00edda em offset de
  `JointPositionAction` com `scatter_action_offset`.
- Para uma nova task: registre uma classe `PolicyProfile` cujas `obs_dim`/`action_dim`
  batam com `states`/`action` do dataset LeRobot usado no treino.

## Contrato com o dataset LeRobot v2.1

Cada parquet (`data/chunk-XXX/episode_NNNNNN.parquet`) cont\u00e9m:

| coluna       | tipo            | descri\u00e7\u00e3o |
|--------------|-----------------|------------|
| `states`     | list<float32>   | vetor proprioceptivo (dim conferida em `meta/stats.json`) |
| `action`     | list<float32>   | vetor de a\u00e7\u00e3o |
| `timestamp`  | float32         | tempo (s) |
| `frame_index`| int64           | \u00edndice dentro do epis\u00f3dio |
| `episode_index` | int64        | \u00edndice global do epis\u00f3dio |
| `index`      | int64           | \u00edndice global do frame |
| `task_index` | int64           | refer\u00eancia para `meta/tasks.jsonl` |
| `next.done`  | bool            | flag de fim de epis\u00f3dio |

Metadados:

- `meta/info.json` \u2014 `fps`, `total_episodes`, `total_frames`, layout dos paths.
- `meta/episodes.jsonl` \u2014 1 linha por epis\u00f3dio (`length`, `tasks`, `instruction`).
- `meta/tasks.jsonl` \u2014 mapa `task_index -> task_name`.
- `meta/stats.json` \u2014 `mean/std/min/max/q01/q99` por feature; **fonte oficial das
  estat\u00edsticas de normaliza\u00e7\u00e3o** que o checkpoint deve carregar em `norm_stats`.

V\u00eddeos auxiliares (RGB egoc\u00eantrico) ficam em
`videos/chunk-XXX/<cam>/episode_NNNNNN.mp4` no `fps` declarado em `info.json`.

**Normaliza\u00e7\u00e3o:** o checkpoint precisa de `norm_stats` com `state_mean`,
`state_std`, `action_mean`, `action_std` consistentes com `meta/stats.json`.
""".strip()
