"""Texto fixo: gap sim_main / ActionProvider e contrato proprioceptivo."""

DEPLOY_GAP_MD = """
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
""".strip()
