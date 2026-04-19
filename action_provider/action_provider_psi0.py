# Copyright (c) 2025, Unitree Robotics / PSI Lab. All Rights Reserved.
# License: Apache License, Version 2.0
"""
Psi0ActionProvider – bridges Isaac Lab observations → Psi0 HTTP server → joint actions.

Architecture
────────────
  Main thread (sim loop)
    └─ get_action(env)
          ├─ reads camera images and joint states directly from env
          ├─ enqueues observation to _obs_q (non-blocking, drops old)
          └─ returns next action from _action_buf (or zeros if not ready)

  Inference thread  (_inference_loop)
    └─ blocks on _obs_q
          ├─ serialises observation → POST /act on the Psi0 server
          └─ fills _action_buf with the returned action chunk

Request / response format (matches psi0_serve_simple.py + helpers.py)
────────────────────────────────────────────────────────────────────────
  POST /act  JSON body:
    {
      "image":       {"<camera_key>": <numpy_b64>},  # e.g. "observation.images.egocentric"
      "state":       {"states": <numpy_b64>},         # shape (1, state_dim) float32
      "instruction": "<task description>",
      "history":     {},
      "condition":   {},
      "gt_action":   null,
      "dataset_name": null,
      "timestamp":   null
    }

  Response JSON:
    {"action": <numpy_b64>, "err": <float>, "traj_image": <numpy_b64>}
    action shape: (Ta, Da)  – Ta = action_exec_horizon, Da = action_dim

State / action mapping (g1 29-DOF default)
────────────────────────────────────────────
  state  →  arm joint positions (14) from env  [indices 15-28 in g1 motor order]
           optionally + hand joint positions

  action ←  action[:arm_action_dim]  mapped to arm joints in the full action tensor
           optionally + action[arm_action_dim:arm_action_dim+hand_action_dim]
           mapped to hand joints

Customisation
─────────────
  Pass the following extra args through args_cli (see sim_main.py):

    --psi0_server_url         URL of the Psi0 server   (default: http://localhost:22085)
    --task_instruction        Natural-language instruction string
    --psi0_camera_key         LeRobot camera key       (default: observation.images.egocentric)
    --psi0_arm_action_dim     Number of arm-joint dims in the action vector (default: 14)
    --psi0_action_repeat      Sim steps per Psi0 action step (default: 1)

  Debug (environment variables)
  ─────────────────────────────
    PSI0_DEBUG=1              Extra prints (observation, mapped torques, inference thread).
    PSI0_DEBUG_EVERY=N        Rate for "zero action" / summary lines when PSI0_DEBUG=0 (default: 80).
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from base64 import b64decode, b64encode
from typing import Optional

import numpy as np
import torch

from action_provider.action_base import ActionProvider

# Joint order from g1_29dof_state.py (get_robot_arm_joint_names)
_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


# ── Numpy ↔ JSON serialisation (mirrors Psi0/src/psi/deploy/helpers.py) ───────

def _numpy_to_b64(arr: np.ndarray) -> dict:
    """Serialise a numpy array to a JSON-safe dict with base-64 payload."""
    from numpy.lib.format import dtype_to_descr
    arr = np.ascontiguousarray(arr)
    return {
        "__numpy__": b64encode(arr.tobytes()).decode(),
        "dtype": dtype_to_descr(arr.dtype),
        "shape": list(arr.shape),
    }


def _b64_to_numpy(dct: dict) -> np.ndarray:
    """Deserialise a base-64 dict back to a numpy array."""
    from numpy.lib.format import descr_to_dtype
    data = b64decode(dct["__numpy__"])
    arr = np.frombuffer(data, dtype=descr_to_dtype(dct["dtype"]))
    shape = dct["shape"]
    return arr.reshape(shape) if shape else arr[0]


def _convert_numpy(obj, func):
    """Recursively apply *func* to every numpy array (or __numpy__ dict) in *obj*."""
    if isinstance(obj, dict):
        if "__numpy__" in obj:
            return func(obj)
        return {k: _convert_numpy(v, func) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_numpy(item, func) for item in obj]
    if isinstance(obj, (np.ndarray, np.generic)):
        return func(obj)
    return obj


def _build_payload(image_dict: dict, states: np.ndarray, instruction: str) -> dict:
    """Build the JSON-serialisable request body for POST /act."""
    payload = {
        "image":        _convert_numpy(image_dict, _numpy_to_b64),
        "state":        {"states": _numpy_to_b64(states)},
        "instruction":  instruction,
        "history":      {},
        "condition":    {},
        "gt_action":    None,
        "dataset_name": None,
        "timestamp":    None,
    }
    return payload


def _parse_response(response_json: dict) -> Optional[np.ndarray]:
    """Extract the action chunk from the server response.

    Returns ndarray of shape (Ta, Da) or None on error.
    """
    try:
        action_raw = response_json["action"]
        if isinstance(action_raw, dict) and "__numpy__" in action_raw:
            return _b64_to_numpy(action_raw).astype(np.float32)
        # Fallback: plain nested list (json_numpy style)
        return np.array(action_raw, dtype=np.float32)
    except Exception as exc:
        print(f"[Psi0ActionProvider] Failed to parse response action: {exc}")
        return None


# ── Main class ────────────────────────────────────────────────────────────────

class Psi0ActionProvider(ActionProvider):
    """Action provider that queries a remote Psi0 FastAPI server for joint actions."""

    def __init__(self, env, args_cli):
        super().__init__("Psi0ActionProvider")

        # ── Server / task config ──────────────────────────────────────────────
        self._server_url = (
            os.environ.get("PSI0_SERVER_URL")
            or getattr(args_cli, "psi0_server_url", None)
            or "http://localhost:22085"
        ).rstrip("/") + "/act"

        # Instruction: prefer explicit arg, fall back to TASK env var, then task name
        raw_instruction = (
            getattr(args_cli, "task_instruction", None)
            or os.environ.get("PSI0_TASK_INSTRUCTION")
            or getattr(args_cli, "task", "manipulation task")
        )
        self._instruction = str(raw_instruction).lower().strip()

        # Camera key used during training (must match training dataset)
        self._camera_key = (
            getattr(args_cli, "psi0_camera_key", None)
            or os.environ.get("PSI0_CAMERA_KEY")
            or "observation.images.egocentric"
        )

        # Sim steps per Psi0 action (action repeat)
        self._action_repeat = int(
            os.environ.get("PSI0_ACTION_REPEAT")
            or getattr(args_cli, "psi0_action_repeat", 1)
        )

        # ── Joint mapping ─────────────────────────────────────────────────────
        self._env = env
        self._device = env.device
        self._arm_action_dim = int(
            getattr(args_cli, "psi0_arm_action_dim", None)
            or os.environ.get("PSI0_ARM_ACTION_DIM", 14)
        )
        self._setup_joint_mapping(env, args_cli)

        # ── Action buffer ─────────────────────────────────────────────────────
        # _action_buf  – list of 1-D numpy arrays (one per sim step)
        # _buf_idx     – index of the next action to return
        self._action_buf: list[np.ndarray] = []
        self._buf_idx: int = 0
        self._buf_lock = threading.Lock()

        # ── Thread communication ──────────────────────────────────────────────
        # _obs_q : main thread → inference thread (maxsize=1: drop stale obs)
        # _act_q : inference thread → main thread
        self._obs_q: queue.Queue = queue.Queue(maxsize=1)
        self._act_q: queue.Queue = queue.Queue(maxsize=4)

        # ── Inference thread ──────────────────────────────────────────────────
        self._infer_thread = threading.Thread(
            target=self._inference_loop, daemon=True, name="psi0-infer"
        )

        # Debug: set PSI0_DEBUG=1 for verbose; PSI0_DEBUG_EVERY=N to change summary interval (default 80)
        self._debug = os.environ.get("PSI0_DEBUG", "0").lower() in ("1", "true", "yes")
        self._debug_every = max(1, int(os.environ.get("PSI0_DEBUG_EVERY", "80")))
        self._get_action_count = 0
        self._zero_action_count = 0
        self._infer_post_count = 0  # successful POST /act in inference thread
        self._infer_none_count = 0  # failed or empty response
        self._first_chunk_logged = False

        # ActionProvider base sets is_running=False; override before starting thread
        self.is_running = True
        self._infer_thread.start()

        print(
            f"[Psi0ActionProvider] Initialised.\n"
            f"  server   : {self._server_url}\n"
            f"  instruction: {self._instruction!r}\n"
            f"  camera_key : {self._camera_key}\n"
            f"  action_repeat: {self._action_repeat}\n"
            f"  debug      : PSI0_DEBUG={'on' if self._debug else 'off'} "
            f"(set PSI0_DEBUG=1 for per-step traces; summary every {self._debug_every} steps)"
        )

    # ── Joint index setup ─────────────────────────────────────────────────────

    def _setup_joint_mapping(self, env, args_cli):
        """Pre-compute joint index tensors for fast gather in get_action."""
        all_names: list[str] = list(env.scene["robot"].data.joint_names)
        name_to_idx = {n: i for i, n in enumerate(all_names)}

        # Arm joint indices in the env's full joint vector
        self._arm_joint_idx = torch.tensor(
            [name_to_idx[n] for n in _ARM_JOINT_NAMES if n in name_to_idx],
            dtype=torch.long,
            device=self._device,
        )

        # Map arm actions back to full joint vector positions
        self._arm_target_idx = self._arm_joint_idx.clone()

        # Hand joint indices (gripper / dex3 / inspire) if present
        self._hand_joint_idx: Optional[torch.Tensor] = None
        self._hand_target_idx: Optional[torch.Tensor] = None
        hand_names = [n for n in all_names if "hand" in n or "finger" in n]
        if hand_names:
            self._hand_joint_idx = torch.tensor(
                [name_to_idx[n] for n in hand_names],
                dtype=torch.long,
                device=self._device,
            )
            self._hand_target_idx = self._hand_joint_idx.clone()

        n_joints = len(all_names)
        self._full_action_buf = torch.zeros(n_joints, device=self._device, dtype=torch.float32)
        print(
            f"[Psi0ActionProvider] Joint mapping: {len(self._arm_joint_idx)} arm joints"
            + (
                f", {len(self._hand_joint_idx)} hand joints"
                if self._hand_joint_idx is not None
                else ""
            )
        )

    # ── Observation capture (runs in main/sim thread) ─────────────────────────

    def _capture_obs(self, env) -> Optional[dict]:
        """Capture current camera frame and joint state from the env (main thread only)."""
        try:
            # Camera image – shape (H, W, 3) uint8
            scene_keys = list(env.scene.keys())
            img = None
            for cam_name in ("front_camera", "head_camera"):
                if cam_name in scene_keys:
                    raw = env.scene[cam_name].data.output["rgb"][0]
                    img = raw.cpu().numpy() if raw.device.type != "cpu" else raw.numpy()
                    break
            if img is None and any("camera" in k.lower() for k in scene_keys):
                cam_name = next(k for k in scene_keys if "camera" in k.lower())
                raw = env.scene[cam_name].data.output["rgb"][0]
                img = raw.cpu().numpy() if raw.device.type != "cpu" else raw.numpy()

            if img is None:
                print("[Psi0ActionProvider] No camera found – skipping inference step.")
                return None

            if self._debug and self._get_action_count % max(1, self._debug_every // 4) == 0:
                print(
                    f"[Psi0ActionProvider][dbg] obs: image shape={img.shape}, "
                    f"dtype={img.dtype}, mean={float(img.mean()):.1f}"
                )

            # Arm joint positions – shape (14,) float32
            joint_pos = env.scene["robot"].data.joint_pos  # (1, n_joints)
            arm_pos = (
                joint_pos[0].index_select(0, self._arm_joint_idx).cpu().numpy().astype(np.float32)
            )

            # State array shape: (1, state_dim) – extra dim expected by server
            state = arm_pos[np.newaxis, :]  # (1, 14)

            if self._debug and self._get_action_count % max(1, self._debug_every // 4) == 0:
                print(
                    f"[Psi0ActionProvider][dbg] state arm_pos shape={state.shape}, "
                    f"|state|={float(np.linalg.norm(state)):.4f}"
                )

            return {"image": img, "state": state}
        except Exception as exc:
            print(f"[Psi0ActionProvider] _capture_obs error: {exc}")
            return None

    # ── HTTP call (runs in inference thread) ──────────────────────────────────

    def _call_server(self, obs: dict) -> Optional[np.ndarray]:
        """POST observation to Psi0 server and return action chunk (Ta, Da)."""
        try:
            import requests  # lazily imported to avoid import error if not installed

            image_dict = {self._camera_key: obs["image"].astype(np.uint8)}
            payload = _build_payload(image_dict, obs["state"], self._instruction)

            resp = requests.post(
                self._server_url,
                data=json.dumps(payload),
                headers={"Content-Type": "application/json"},
                timeout=30,
            )
            resp.raise_for_status()
            parsed = _parse_response(resp.json())
            if parsed is not None:
                self._infer_post_count += 1
                na = float(np.linalg.norm(parsed))
                r0 = parsed[0] if parsed.ndim == 2 else parsed
                if self._infer_post_count == 1:
                    self._first_chunk_logged = True
                    print(
                        f"[Psi0ActionProvider] /act returned action shape={parsed.shape}, "
                        f"|.|={na:.4f}, row0 min/max={float(r0.min()):.4f}/{float(r0.max()):.4f}",
                        flush=True,
                    )
                elif self._debug and self._infer_post_count % 10 == 0:
                    print(
                        f"[Psi0ActionProvider] /act #{self._infer_post_count} shape={parsed.shape} "
                        f"|.|={na:.4f} row0 min/max={float(r0.min()):.4f}/{float(r0.max()):.4f}",
                        flush=True,
                    )
                elif not self._debug and self._infer_post_count % 60 == 0:
                    print(
                        f"[Psi0ActionProvider] /act ok (x{self._infer_post_count}) "
                        f"shape={parsed.shape} |.|={na:.4f}",
                        flush=True,
                    )
            else:
                self._infer_none_count += 1
                if self._infer_none_count == 1 or self._infer_none_count % 20 == 0:
                    print(
                        f"[Psi0ActionProvider] /act HTTP ok but action parse failed "
                        f"(count={self._infer_none_count})",
                        flush=True,
                    )
            return parsed
        except Exception as exc:
            self._infer_none_count += 1
            print(f"[Psi0ActionProvider] Server call failed: {exc}", flush=True)
            return None

    # ── Inference thread ──────────────────────────────────────────────────────

    def _inference_loop(self):
        """Background thread: obs → server → action chunk → queue."""
        print("[Psi0ActionProvider] Inference thread started.")
        while self.is_running:
            try:
                obs = self._obs_q.get(timeout=1.0)
            except queue.Empty:
                continue

            if obs is None:
                break

            actions = self._call_server(obs)
            if actions is not None and actions.ndim == 2 and actions.shape[0] > 0:
                # Expand each action by action_repeat
                expanded = []
                for a in actions:
                    expanded.extend([a] * self._action_repeat)
                if self._debug:
                    print(
                        f"[Psi0ActionProvider][dbg] queue chunk: {len(expanded)} single-step "
                        f"actions (repeat={self._action_repeat})",
                        flush=True,
                    )
                try:
                    self._act_q.put_nowait(expanded)
                except queue.Full:
                    # Replace oldest chunk
                    try:
                        self._act_q.get_nowait()
                    except queue.Empty:
                        pass
                    self._act_q.put_nowait(expanded)
            elif actions is None:
                pass
            else:
                self._infer_none_count += 1
                print(
                    f"[Psi0ActionProvider] Unexpected action array: {getattr(actions, 'shape', actions)!r} "
                    f"(expected 2D non-empty)",
                    flush=True,
                )

    # ── Main interface ─────────────────────────────────────────────────────────

    def get_action(self, env) -> Optional[torch.Tensor]:
        """Return the next action tensor for the sim.

        Captures observations from env (main thread), submits them to the
        inference thread asynchronously, and returns actions from the buffer.

        Returns None until the first action chunk arrives.
        """
        self._get_action_count += 1

        # Refill buffer if exhausted
        with self._buf_lock:
            if self._buf_idx >= len(self._action_buf):
                # Capture current observation and enqueue for inference
                obs = self._capture_obs(env)
                if obs is not None:
                    try:
                        # Drop stale observation if inference thread is still busy
                        if self._obs_q.full():
                            try:
                                self._obs_q.get_nowait()
                            except queue.Empty:
                                pass
                        self._obs_q.put_nowait(obs)
                    except queue.Full:
                        pass

                # Try to get a new chunk from inference thread (non-blocking)
                try:
                    self._action_buf = self._act_q.get_nowait()
                    self._buf_idx = 0
                    if self._debug:
                        print(
                            f"[Psi0ActionProvider][dbg] pulled new chunk, "
                            f"len={len(self._action_buf)}",
                            flush=True,
                        )
                except queue.Empty:
                    # Inference not ready yet – return zeros to keep sim alive
                    self._zero_action_count += 1
                    if (
                        self._zero_action_count == 1
                        or self._zero_action_count % self._debug_every == 0
                    ):
                        print(
                            f"[Psi0ActionProvider] returning ZERO action (no chunk ready yet) "
                            f"— count={self._zero_action_count} get_action_calls={self._get_action_count} "
                            f"(wait for first /act or fix HTTP)",
                            flush=True,
                        )
                    return self._zero_action()

            # Pop next action from buffer
            if self._buf_idx < len(self._action_buf):
                raw_action = self._action_buf[self._buf_idx]
                self._buf_idx += 1
                return self._map_to_tensor(raw_action, env)

        self._zero_action_count += 1
        if self._zero_action_count % self._debug_every == 0:
            print(
                f"[Psi0ActionProvider] returning ZERO action (buffer drained) "
                f"count={self._zero_action_count}",
                flush=True,
            )
        return self._zero_action()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _zero_action(self) -> torch.Tensor:
        """Return a zero action tensor of the correct shape."""
        return self._full_action_buf.clone().unsqueeze(0)

    def _map_to_tensor(self, raw_action: np.ndarray, env) -> torch.Tensor:
        """Map a flat Psi0 action array to the full joint action tensor.

        Expected Psi0 action layout (matches real g1 deployment):
          raw_action[0 : arm_action_dim]                – arm joint targets
          raw_action[arm_action_dim : arm+hand_dim]     – hand joint targets (optional)

        The rest of the dims (torso, locomotion) are ignored here; they would
        require a separate locomotion controller to be useful in the sim.
        """
        action_t = torch.from_numpy(raw_action.astype(np.float32)).to(self._device)
        full = self._full_action_buf.clone()

        arm_dim = min(self._arm_action_dim, len(self._arm_target_idx), action_t.shape[0])
        if arm_dim > 0:
            full.index_copy_(0, self._arm_target_idx[:arm_dim], action_t[:arm_dim])

        # Optionally write hand joints if the action vector is long enough
        if self._hand_target_idx is not None:
            hand_start = self._arm_action_dim
            hand_dim = min(len(self._hand_target_idx), action_t.shape[0] - hand_start)
            if hand_dim > 0:
                full.index_copy_(
                    0,
                    self._hand_target_idx[:hand_dim],
                    action_t[hand_start : hand_start + hand_dim],
                )

        out = full.unsqueeze(0)  # (1, n_joints)
        if self._debug and self._get_action_count % max(1, self._debug_every // 2) == 0:
            arm_vals = out[0].index_select(0, self._arm_target_idx)
            print(
                f"[Psi0ActionProvider][dbg] mapped full_action |.|={float(out.abs().sum()):.4f}, "
                f"arm part |.|={float(arm_vals.abs().sum()):.4f}, raw_action len={raw_action.shape[0]}",
                flush=True,
            )
        return out

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def cleanup(self):
        """Stop the inference thread cleanly."""
        self.is_running = False
        try:
            self._obs_q.put_nowait(None)
        except queue.Full:
            pass
