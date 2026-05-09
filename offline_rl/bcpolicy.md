Segue o que o repositório documenta e o que o commit `77de215` (“BC policy in new env”) adiciona.

## 1. Imagem Docker

O `Dockerfile` instala o conda `unitree_sim_env`, Isaac Sim 5.1, Isaac Lab em `/home/code/IsaacLab` e este projeto em **`/home/code/unitree_sim_isaaclab`** (clone feito **no build** a partir do GitHub). Se a imagem foi construída **antes** do seu commit com `offline_rl/bc_policy(2).pth` e `offline_rl/policy_profiles/`, o código dentro do container **não** terá isso — aí você precisa **montar o seu clone local** (recomendado) ou reconstruir a imagem.

Build (como no `README.md`):

```bash
cd /home/marcos/Documentos/unitree_sim_isaaclab
sudo docker pull nvidia/cuda:12.2.0-runtime-ubuntu22.04
sudo docker build -t unitree-sim:latest -f Dockerfile .
```

(Remova ou ajuste os `--build-arg` de proxy se não usar.)

## 2. Entrar no container (GPU + X11 + assets)

O `README.md` traz o `docker run` longo; o ponto crítico para **“ver o ambiente”** no Docker é o que o próprio README diz: use **`--no_render`** e o cliente WebRTC da NVIDIA (janela nativa do Sim no Docker costuma ser chata; WebRTC é o caminho documentado).

Adicione um volume **do seu repo** para o caminho do código no container:

```bash
xhost +local:docker

sudo docker run --gpus all -it --rm --network host \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics,display \
  -e LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH} \
  -e DISPLAY=${DISPLAY} \
  -e VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  -v /etc/vulkan/icd.d:/etc/vulkan/icd.d:ro \
  -v /usr/share/vulkan/icd.d:/usr/share/vulkan/icd.d:ro \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /home/marcos/Documentos/unitree_sim_isaaclab:/home/code/unitree_sim_isaaclab \
  -v /caminho/no/host/unitree_sim_isaaclab_usds:/home/code/isaacsim_assets \
  unitree-sim:latest /bin/bash
```

Troque `/caminho/no/host/unitree_sim_isaaclab_usds` pelo diretório real dos USDs no seu disco (como no README original com `unitree_sim_isaaclab_usds`).

## 3. Rodar a política `bc_policy(2).pth`

Dentro do container, na raiz do projeto montado:

```bash
cd /home/code/unitree_sim_isaaclab
source /opt/conda/etc/profile.d/conda.sh
conda activate unitree_sim_env

python sim_main.py \
  --task Isaac-PickPlace-Cylinder-G129-Dex1-Joint \
  --action_source policy \
  --policy '/home/code/unitree_sim_isaaclab/offline_rl/bc_policy(2).pth' \
  --enable_cameras \
  --enable_dex1_dds \
  --robot_type g129 \
  --device cuda:0 \
  --policy_device cuda:0 \
  --no_render
```

- **`--no_render`**: alinha com o README para Docker e liga o fluxo de livestream/WebRTC (`LIVESTREAM`, `PUBLIC_IP` — veja `sim_main.py` por volta das linhas 106–110).
- **`--policy`**: aspas simples evitam problema com `()` no nome do ficheiro.
- **`--policy_profile`**: só precisa se o `task_id` não tiver perfil default; para esta task o `offline_rl/policy_profiles/README.md` já aponta o perfil certo.

Se quiser janela X11 em vez de WebRTC, pode tentar **sem** `--no_render` com o mesmo `docker run` (DISPLAY e `/tmp/.X11-unix` já estão no README); o caminho “oficial” no doc do projeto para Docker continua sendo WebRTC.

## 4. Onde isto está documentado no repo

- Comando de exemplo da BC: `offline_rl/policy_profiles/README.md` (e espelho em `offline_rl/bc_policy_analysis/README.md`).
- Docker + `--no_render`: secção **2.3 / 2.4.2** do `README.md`.

Estou em **modo Ask** (só orientação); se quiseres que eu adapte o `docker run` ao teu path exato de assets ou valide flags no teu `sim_main.py` atual, diz o caminho do `unitree_sim_isaaclab_usds` no host.