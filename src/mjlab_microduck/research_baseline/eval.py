"""Independent evaluation. Fast-reset is never applied here."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv

from mjlab_microduck.research_baseline.env_cfg import make_experiment_cfgs
from mjlab_microduck.research_baseline.stepping import disable_auto_reset, reset_done_envs
from mjlab_microduck.research_baseline.constants import (
    STAND_ANG_VEL_MAX,
    STAND_HEIGHT_M,
    STAND_HEIGHT_TOL_M,
    STAND_JOINT_SPEED_MAX,
    STAND_LIN_VEL_MAX,
    STAND_TILT_DEG,
)
from mjlab_microduck.research_baseline.metrics import (
    _feet_contact,
    _trunk_state,
    make_accumulator,
    standing_mask,
)
from mjlab_microduck.tasks.mdp import _servo_joint_vel


def _onnx_policy(path: Path, device: str):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]

    def act(obs_np: np.ndarray) -> np.ndarray:
        obs_np = obs_np.astype(np.float32)
        if obs_np.ndim == 1:
            obs_np = obs_np[None, :]
        # Official Hub policies are exported with batch size 1.
        rows = [sess.run([out.name], {inp.name: obs_np[i : i + 1]})[0] for i in range(obs_np.shape[0])]
        return np.concatenate(rows, axis=0)

    return act, inp.shape, out.shape


def evaluate_checkpoint(
    checkpoint: str | None,
    onnx_path: str | None,
    task: str,
    num_envs: int,
    steps: int,
    seed: int,
    device: str,
    out: Path,
) -> dict:
    env_cfg, rl_cfg = make_experiment_cfgs("F", task=task, play=True, eval_mode=True, from_scratch=True)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    disable_auto_reset(env)
    env.reset()
    acc = make_accumulator(env, walking=(task == "velstand"))
    heights = []
    tilts = []
    crit = {
        "height_ok": 0,
        "tilt_ok": 0,
        "feet_ok": 0,
        "vel_ok": 0,
        "joint_ok": 0,
        "standing": 0,
        "n": 0,
    }
    walking = task == "velstand"

    policy = None
    wrapped = None
    onnx_act = None
    obs_dim = None
    if checkpoint:
        from dataclasses import asdict
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab_microduck.tasks import MicroduckOnPolicyRunner

        wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
        runner = MicroduckOnPolicyRunner(wrapped, asdict(rl_cfg), None, device)
        runner.load(checkpoint)
        policy = runner.alg.actor
        obs = wrapped.get_observations()
    elif onnx_path:
        onnx_act, in_shape, out_shape = _onnx_policy(Path(onnx_path), device)
        obs_dim = int(in_shape[-1]) if in_shape[-1] else None
        obs_td = env.observation_manager.compute()
    else:
        raise SystemExit("provide --checkpoint or --onnx")

    for t in range(steps):
        if policy is not None:
            with torch.inference_mode():
                actions = policy(obs.to(device), stochastic_output=False)
            obs, rew, dones, extras = wrapped.step(actions)
            terminated = env.reset_terminated
            truncated = env.reset_time_outs
        else:
            actor = obs_td["actor"]
            if actor.ndim == 1:
                actor_np = actor.detach().cpu().numpy()[None, :]
            else:
                actor_np = actor.detach().cpu().numpy()
            # Legacy 61-D ONNX on a 65-D env: drop mouth joint blocks if needed.
            if obs_dim is not None and actor_np.shape[-1] != obs_dim:
                actor_np = _adapt_obs(actor_np, obs_dim)
            act = onnx_act(actor_np)
            act_t = torch.as_tensor(act, device=device, dtype=torch.float32)
            if act_t.shape[-1] == 14 and env.action_manager.total_action_dim == 15:
                padded = torch.zeros(act_t.shape[0], 15, device=device)
                padded[:, :9] = act_t[:, :9]
                padded[:, 10:] = act_t[:, 9:]
                act_t = padded
            obs_td, rew, terminated, truncated, extras = env.step(act_t)
            dones = terminated | truncated
        last = acc.update(env, dones=dones, terminated=terminated, time_outs=truncated)
        st = _trunk_state(env)
        stand_now = standing_mask(env)
        heights.append(st["z"].detach().cpu().numpy())
        tilts.append(st["tilt_deg"].detach().cpu().numpy())
        feet = _feet_contact(env)
        joint_speed = _servo_joint_vel(env, env.scene["robot"]).abs().mean(dim=-1)
        height_ok = (st["z"] - STAND_HEIGHT_M).abs() <= STAND_HEIGHT_TOL_M
        tilt_ok = st["tilt_deg"] <= STAND_TILT_DEG
        feet_ok = feet.all(dim=-1)
        vel_ok = (st["lin_speed"] <= STAND_LIN_VEL_MAX) & (st["ang_speed"] <= STAND_ANG_VEL_MAX)
        joint_ok = joint_speed <= STAND_JOINT_SPEED_MAX
        n = env.num_envs
        crit["n"] += n
        crit["height_ok"] += int(height_ok.sum().item())
        crit["tilt_ok"] += int(tilt_ok.sum().item())
        crit["feet_ok"] += int(feet_ok.sum().item())
        crit["vel_ok"] += int(vel_ok.sum().item())
        crit["joint_ok"] += int(joint_ok.sum().item())
        crit["standing"] += int(stand_now.sum().item())
        reset_done_envs(env, dones)
        if policy is not None:
            obs = wrapped.get_observations()
        else:
            obs_td = env.observation_manager.compute()

    heights_a = np.concatenate(heights)
    tilts_a = np.concatenate(tilts)
    stand = stand_now
    result = {
        "task": task,
        "steps": steps,
        "num_envs": num_envs,
        "seed": seed,
        "height_mean": float(heights_a.mean()),
        "height_p50": float(np.median(heights_a)),
        "tilt_mean_deg": float(tilts_a.mean()),
        "tilt_p50_deg": float(np.median(tilts_a)),
        "standing_frac_final": float(stand.float().mean().item()),
        "metrics": last,
        "standing_criteria_pass_rate": {
            k: (crit[k] / max(crit["n"], 1) if k != "n" else crit[k]) for k in crit
        },
        "note": (
            "Evaluation uses original 8 s VelStand timeout. Metrics are recorded "
            "on the terminal state before reset. Reset-to-stand is not recovery."
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    env.close()
    return result


def _adapt_obs(obs: np.ndarray, target_dim: int) -> np.ndarray:
    """Map 65-D actor obs to a 61-D legacy policy by dropping mouth channels."""
    if obs.shape[-1] == 65 and target_dim == 61:
        # layout: ang 0:3, grav 3:6, jpos 6:21 (15), jvel 21:36, act 36:51, cmd 51:65
        # legacy 61: drop mouth at joint index 9 in each 15-block and last mouth cmd.
        parts = [
            obs[..., 0:6],
            np.concatenate([obs[..., 6:15], obs[..., 16:21]], axis=-1),
            np.concatenate([obs[..., 21:30], obs[..., 31:36]], axis=-1),
            np.concatenate([obs[..., 36:45], obs[..., 46:51]], axis=-1),
            obs[..., 51:64],
        ]
        return np.concatenate(parts, axis=-1)
    return obs[..., :target_dim]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--onnx", default=None)
    p.add_argument("--task", default="velstand", choices=["velstand", "standup"])
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="logs/research_baseline/eval.json")
    args = p.parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    result = evaluate_checkpoint(
        args.checkpoint, args.onnx, args.task, args.num_envs, args.steps, args.seed, device, Path(args.out)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
