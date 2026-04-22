# Psi0 Action Provider (G1 Tasks)

This document explains how to use the **Psi0** policy through the repo's `action_provider` integration, i.e. running `sim_main.py` with `--action_source psi0`.

The core component is `Psi0ActionProvider` (`action_provider/action_provider_psi0.py`), which:

1. Captures the current robot joint state and an egocentric camera image from the Isaac Lab environment.
2. Sends them to a remote Psi0 HTTP server (`POST /act`).
3. Receives a chunk of future joint actions and applies them to the simulator via the robot controller.

## Quick limitations / expectations

- **Best suited for manipulation tasks (non-`Wholebody`)**.  
  In `sim_main.py`, if your `--task` contains `Wholebody` (or `--enable_wholebody_dds` is set), the code forcibly switches `action_source` to `dds_wholebody`, overriding `psi0`.
- **Joint mapping is tuned for the G1 29-DOF arm** (see `_ARM_JOINT_NAMES` in `action_provider_psi0.py`).  
  If you use different robot types / joint naming conventions, you may need to adjust the mapping.
- The **camera key** you use must match what your Psi0 training/inference expects (default is `observation.images.egocentric`).

## 1) Start the Psi0 server

`Psi0ActionProvider` posts to:

`POST {psi0_server_url}/act`

So if you configure `psi0_server_url` as `http://localhost:22085`, the provider will call `http://localhost:22085/act`.

You can set the server URL in either of these ways:

- CLI arg: `--psi0_server_url http://localhost:22085`
- Env var: `PSI0_SERVER_URL=http://localhost:22085`

## 2) Run `sim_main.py` with `--action_source psi0`

Example for a G1 manipulation task (no `Wholebody`):

```bash
python sim_main.py \
  --device cpu \
  --enable_cameras \
  --task Isaac-Stack-RgyBlock-G129-Dex1-Joint \
  --robot_type g129 \
  --enable_dex1_dds \
  --action_source psi0 \
  --psi0_server_url http://localhost:22085 \
  --task_instruction "Stack the red block stably on the target."
```

### What each flag does (Psi0-related)

The provider reads these (either from CLI args or environment variables):

- `--psi0_server_url` (or `PSI0_SERVER_URL`)  
  Base URL of the Psi0 server. The provider appends `/act`.
- `--task_instruction` (or `PSI0_TASK_INSTRUCTION`, or falls back to `--task`)  
  Natural-language instruction sent to the model.
- `--psi0_camera_key` (or `PSI0_CAMERA_KEY`, default: `observation.images.egocentric`)  
  Key name used in the JSON payload for the image.
- `--psi0_arm_action_dim` (or `PSI0_ARM_ACTION_DIM`, default: `14`)  
  Number of arm joint dimensions expected at the start of the action vector.
- `--psi0_action_repeat` (or `PSI0_ACTION_REPEAT`, default: `1`)  
  How many simulator steps to repeat each Psi0 action step.

## 3) Action format / payload (what `Psi0ActionProvider` sends)

The provider builds a JSON body (conceptually) like:

- `image`: the captured RGB frame under `{ <psi0_camera_key>: <numpy_b64> }`
- `state`: arm joint positions as `float32` with shape `(1, state_dim)` (default arm dims = 14)
- `instruction`: your task instruction string
- plus empty placeholders: `history`, `condition`, `gt_action`, `dataset_name`, `timestamp`

It expects the Psi0 server to respond with:

- `action`: an array shaped `(Ta, Da)`  
  where `Ta = action_exec_horizon` and `Da = action_dim`.

The provider then:

- maps the first `psi0_arm_action_dim` dims into the simulator’s arm joints
- optionally maps additional dims into hand joints if hand/finger joints exist in the Isaac Lab robot model

## 4) Debugging

To get verbose runtime prints:

```bash
PSI0_DEBUG=1 python sim_main.py ... --action_source psi0 ...
```

Control summary frequency:

- `PSI0_DEBUG_EVERY` (default: `80`)

Common symptoms:

- If the first Psi0 `/act` response hasn’t arrived yet, the provider may temporarily output **zero actions** to keep the sim running.
- If the HTTP server endpoint is wrong or the server isn’t reachable, you’ll see messages like “Server call failed”.

## 5) Notes for selecting `--enable_*_dds`

Even though `--action_source psi0` controls the actions through the `action_provider`, this repo still constructs DDS objects in `sim_main.py`.

You typically need to enable DDS for the correct end-effector / hand model for your chosen `--task`:

- Dex1 tasks: use `--enable_dex1_dds`
- Dex3 tasks: use `--enable_dex3_dds`
- Inspire tasks: use `--enable_inspire_dds`

Only one of these should be enabled at a time.

