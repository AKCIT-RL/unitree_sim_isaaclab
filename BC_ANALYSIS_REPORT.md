# Relatório BC policy / dataset

Gerado por `tools/bc_policy_analysis` (`uv run bc-full-report`).

## 1. Dataset — task_name agregado

Dataset: `pick_cylinder_manipulation`

- **episode_0001**: 4479 frames — {'Isaac-PickPlace-Cylinder-G129-Dex1-Joint': 4479}
- **episode_0002**: 1895 frames — {'Isaac-PickPlace-Cylinder-G129-Dex1-Joint': 1895}
- **episode_0003**: 3925 frames — {'Isaac-PickPlace-Cylinder-G129-Dex1-Joint': 3925}

**Agregado:**

- `Isaac-PickPlace-Cylinder-G129-Dex1-Joint`: **10299** frames

Frames sem `task_name`: 0


## 2. Checkpoint — inspeção e dimensões

```text

Checkpoint: bc_policy(2).pth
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

=== Dataset (primeiro frame de episode_0001 em pick_cylinder_manipulation) ===
Ordem de concatenação sugerida: ('left_arm', 'right_arm', 'left_ee', 'right_ee', 'body')
  states.left_arm qpos len: 7
  states.right_arm qpos len: 7
  states.left_ee qpos len: 1
  states.right_ee qpos len: 1
  states.body qpos len: 35
  TOTAL state qpos: 51
  actions.left_arm qpos len: 7
  actions.right_arm qpos len: 7
  actions.left_ee qpos len: 1
  actions.right_ee qpos len: 1
  actions.body qpos len: 3
  TOTAL action qpos: 19

=== Checkpoint === (bc_policy(2).pth)
Heurística Linear: dim_in=51, dim_out=19

=== Checagens rápidas ===
OK: dim_in coincide com soma de states qpos (observação BC típica).
OK: dim_out coincide com soma de actions qpos.

```


## 3. Strings no .pth (amostra)

```text

Arquivo: /home/marcos_paulo/Documents/unitree_sim_isaaclab/bc_policy(2).pth (2252067 bytes)
Strings ASCII (len>=4): 26348
Strings com palavras-chave: 0

Nenhuma string relevante encontrada (comum em checkpoints só numéricos).

```


## 4. Deploy e contrato proprioceptivo

## Integração no simulador (gap atual)

- `action_provider/create_action_provider.py` só trata `dds`, `dds_wholebody` e `replay`. Não há ramo `policy`.
- `sim_main.py` força `dds_wholebody` quando `Wholebody` está no nome da task **ou** `--enable_wholebody_dds`; para `Isaac-PickPlace-Cylinder-G129-Dex1-Joint` isso **não** ocorre — o fluxo padrão é `dds`.
- Para rodar o `.pth` no Isaac, é necessário um **novo** `ActionProvider` (ou equivalente) que:
  1. Leia observações proprioceptivas do env no **mesmo formato** do treino.
  2. Execute `policy(obs)` e escreva o vetor de ação no `action_manager`.

## Contrato propriocepção (sem imagem)

Ordem sugerida alinhada ao `data.json` do dataset:

1. `states.left_arm.qpos`
2. `states.right_arm.qpos`
3. `states.left_ee.qpos`
4. `states.right_ee.qpos`
5. `states.body.qpos`

Confirmar com `bc-analyze-dims` se `dim_in` da rede coincide com a soma desses comprimentos. Idem para ações (`actions.*.qpos`) vs `dim_out`.

**Normalização:** este checkpoint inclui `norm_stats` (ex.: `state_mean` / `state_std` típicos). Na inferência, aplicar a mesma normalização ao vetor de observação antes do forward da MLP, e desnormalizar a saída se o treino usou alvo normalizado (confirmar no script de treino).

