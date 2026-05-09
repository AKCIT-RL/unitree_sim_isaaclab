# Offline RL / BC

Pasta com tudo que é necessário para **rodar políticas offline (BC / Offline RL)** dentro do
`unitree_sim_isaaclab`.

## Conteúdo

| Caminho | Função |
|---------|--------|
| [`bc_policy(2).pth`](bc_policy(2).pth) | Checkpoint BC **state-only** (G1 29DoF + Dex1, task `Isaac-PickPlace-Cylinder-G129-Dex1-Joint`) |
| [`bc_vision_psi_policy.pth`](bc_vision_psi_policy.pth) | Checkpoint BC **com visão** (ResNet18 + state, dataset `pick_cylinder_manipulation_psi`) |
| [`action_provider_bc_torch.py`](action_provider_bc_torch.py) | `TorchBCActionProvider` (state-only) |
| [`action_provider_bc_vision.py`](action_provider_bc_vision.py) | `TorchVisionBCActionProvider` (ResNet18 + state) |
| [`policy_profiles/`](policy_profiles/) | Perfis obs/ação por task (registry) |
| [`bc_policy_analysis/`](bc_policy_analysis/) | Projeto `uv` com utilitários de análise do checkpoint/dataset |
| [`BC_ANALYSIS_REPORT.md`](BC_ANALYSIS_REPORT.md) | Relatório gerado por `uv run bc-full-report` |
| [`bcpolicy.md`](bcpolicy.md) | Guia em português para rodar a política dentro do container Docker |

## Rodar a política BC de exemplo

Na raiz do repositório, com o ambiente do Isaac Lab ativo:

### State-only (`bc_policy(2).pth`)

```bash
python sim_main.py \
  --task Isaac-PickPlace-Cylinder-G129-Dex1-Joint \
  --action_source policy \
  --policy ./offline_rl/bc_policy\(2\).pth \
  --enable_cameras \
  --enable_dex1_dds \
  --robot_type g129 \
  --policy_device cuda:0
```

### Com visão (`bc_vision_psi_policy.pth`)

```bash
python sim_main.py \
  --task Isaac-PickPlace-Cylinder-G129-Dex1-Joint \
  --action_source policy \
  --policy ./offline_rl/bc_vision_psi_policy.pth \
  --policy_profile pickplace_cylinder_psi_vision \
  --enable_cameras \
  --enable_dex1_dds \
  --robot_type g129 \
  --policy_device cuda:0
```

Opções relevantes:

- `--policy_uses_vision auto|true|false` — força ou detecta automaticamente se o
  checkpoint tem `vision_encoder.*` (default `auto`).
- `--policy_profile <chave>` — força um perfil quando o `--task` não tem default
  mapeado em [`policy_profiles/__init__.py`](policy_profiles/__init__.py).
  Para o checkpoint de visão use `pickplace_cylinder_psi_vision`.
- `--policy_device cuda:0|cpu|env` — onde rodar o forward (ResNet+MLP).
- `--no_render` — necessário no container Docker (livestream WebRTC).
- `--enable_cameras` é **obrigatório** para políticas com visão (a câmera
  `front_camera` é lida via `env.scene`).

## Adicionar uma nova política / task

1. Crie um perfil em `offline_rl/policy_profiles/<minha_task>.py` derivando de
   [`PolicyProfile`](policy_profiles/profile_base.py) (`obs_dim`, `action_dim`,
   `build_observation`, `scatter_action_offset`). Para política com visão,
   defina `uses_vision = True`, `camera_key`, `image_size`, e (opcional)
   sobrescreva `build_image`.
2. Registre a chave/`task_id` em [`policy_profiles/__init__.py`](policy_profiles/__init__.py).
3. Treine/exporte um checkpoint `.pth`:
   - **State-only**: `model_state_dict` com camadas `net.X.weight/bias` +
     `norm_stats` (`state_mean`, `state_std`, `action_mean`, `action_std`).
   - **Visão**: `model_state_dict` com `vision_encoder.*` (ResNet18) e
     `mlp.X.weight/bias`, mais `norm_stats`, `state_dim`, `action_dim`,
     `image_feature_dim`, `input_dim`, `hidden_dim` (igual ao formato do
     `bc_vision_psi_policy.pth`).
4. Rode `sim_main.py --action_source policy --policy <ckpt> [--policy_profile <chave>]`.

## Análise / debugging

Os utilitários assumem o dataset no formato **LeRobot v2.1**
(`pick_cylinder_manipulation_psi/` na raiz do repositório, com
`meta/`, `data/chunk-XXX/*.parquet` e `videos/chunk-XXX/<cam>/*.mp4`).

```bash
cd offline_rl/bc_policy_analysis
uv sync
uv run bc-verify-dataset         # totais, tasks e episódios
uv run bc-inspect-checkpoint     # estrutura e shapes do .pth
uv run bc-analyze-dims           # states/action × checkpoint
uv run bc-full-report            # gera ../BC_ANALYSIS_REPORT.md
```

Para apontar para outro caminho de dataset use a variável
`UNITREE_SIM_DATASET_DIR=/caminho/para/outro_dataset` ou `--dataset-dir`.

Detalhes em [`bc_policy_analysis/README.md`](bc_policy_analysis/README.md).
