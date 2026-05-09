# Perfis para política BC (`TorchBCActionProvider`)

Cada perfil implementa [`PolicyProfile`](profile_base.py): montagem do vetor de observação (treino) e conversão da predição em **offset** de `JointPositionAction` (Isaac `use_default_offset=True`).

## Perfis registrados

| Chave / `task_id` | Classe | Visão |
|-------------------|--------|-------|
| `Isaac-PickPlace-Cylinder-G129-Dex1-Joint` | `PickPlaceCylinderDex1JointProfile` | não |
| `pickplace_cylinder_dex1_joint`            | idem                                | não |
| `pickplace_cylinder_psi_vision`            | `PickPlaceCylinderPsiVisionProfile` | **sim** |

## Adicionar um novo ambiente

1. Crie um módulo `offline_rl/policy_profiles/meu_task.py` com uma subclasse de
   `PolicyProfile` (`obs_dim`, `action_dim`, `build_observation`,
   `scatter_action_offset`). Para visão, defina também `uses_vision = True`,
   `camera_key`, `image_size` e (se necessário) sobrescreva `build_image`.
2. Registre em [`__init__.py`](__init__.py) em `_REGISTRY` com o id Isaac e um nome curto.
3. Passe `--policy_profile nome_curto` se o `--task` ainda não tiver perfil default.

## Comando de exemplo

Na raiz do repositório (com ambiente Isaac Lab ativo):

```bash
# state-only
python sim_main.py \
  --task Isaac-PickPlace-Cylinder-G129-Dex1-Joint \
  --action_source policy \
  --policy offline_rl/bc_policy\(2\).pth \
  --enable_cameras --enable_dex1_dds --robot_type g129

# com visão (ResNet18 + state)
python sim_main.py \
  --task Isaac-PickPlace-Cylinder-G129-Dex1-Joint \
  --action_source policy \
  --policy offline_rl/bc_vision_psi_policy.pth \
  --policy_profile pickplace_cylinder_psi_vision \
  --enable_cameras --enable_dex1_dds --robot_type g129
```

Opções úteis: `--policy_profile pickplace_cylinder_dex1_joint`, `--policy_device cuda:0`.
