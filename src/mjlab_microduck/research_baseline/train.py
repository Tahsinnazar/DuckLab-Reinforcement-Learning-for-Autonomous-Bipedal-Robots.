"""Training entry for research_baseline experiments.

Headless by default. ``--live`` attaches a read-only dashboard. SIGINT /
dashboard stop saves a checkpoint before exit.
"""

from __future__ import annotations

import argparse
import os
import signal
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.research_baseline.constants import (
    DEFAULT_SMOKE_ENVS,
    DEFAULT_TRAIN_ENVS,
)
from mjlab_microduck.research_baseline.dashboard import LiveDashboard
from mjlab_microduck.research_baseline.env_cfg import make_experiment_cfgs
from mjlab_microduck.research_baseline.metrics import make_accumulator
from mjlab_microduck.research_baseline.snapshot import (
    SnapshotHub,
    TrainingSnapshot,
    capture_env_state,
    gpu_stats,
)
from mjlab_microduck.research_baseline.stepping import disable_auto_reset, reset_done_envs
from mjlab_microduck.tasks import MicroduckOnPolicyRunner


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lazy Duck research_baseline trainer")
    p.add_argument("--experiment", default="A", choices=list("ABCDEFabcdef"))
    p.add_argument("--task", default="velstand", choices=["velstand", "standup"])
    p.add_argument("--num-envs", type=int, default=DEFAULT_TRAIN_ENVS)
    p.add_argument("--max-iterations", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fallen-timeout", type=float, default=None)
    p.add_argument("--recovery-mode", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--display-envs", type=int, default=1, choices=[1, 4, 8])
    p.add_argument("--resume", type=str, default=None, help="checkpoint .pt to resume")
    p.add_argument("--from-scratch", action="store_true", default=True)
    p.add_argument("--pretrained-init", action="store_true", help="keep original VelStand teachers/warm-start flags")
    p.add_argument("--device", default=None)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def run_training(args: argparse.Namespace) -> Path:
    if args.smoke:
        args.num_envs = min(args.num_envs, DEFAULT_SMOKE_ENVS)
        args.max_iterations = 5 if args.max_iterations is None else args.max_iterations
    from_scratch = not args.pretrained_init
    experiment = args.experiment.upper()
    if experiment == "F":
        raise SystemExit("Experiment F is evaluation-only. Use eval_pretrained.")

    os.environ.setdefault("WANDB_MODE", "offline")
    if args.live:
        os.environ.setdefault("MUJOCO_GL", "glfw")
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    configure_torch_backends()

    env_cfg, rl_cfg = make_experiment_cfgs(
        experiment,
        task=args.task,
        play=False,
        fallen_timeout_s=args.fallen_timeout,
        recovery_mode=args.recovery_mode,
        from_scratch=from_scratch,
    )
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    rl_cfg.seed = args.seed
    rl_cfg.logger = "tensorboard"
    if args.max_iterations is not None:
        rl_cfg.max_iterations = args.max_iterations

    log_dir = Path(args.log_dir) if args.log_dir else (
        Path("logs") / "rsl_rl" / rl_cfg.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    log_dir.mkdir(parents=True, exist_ok=True)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    disable_auto_reset(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    agent_cfg = asdict(rl_cfg)
    runner = MicroduckOnPolicyRunner(wrapped, agent_cfg, str(log_dir), device)
    runner.logger.init_logging_writer()
    if args.resume:
        runner.load(args.resume)

    hub = SnapshotHub()
    dashboard = None
    if args.live:
        dashboard = LiveDashboard(env.sim.mj_model, hub)
        dashboard.display_count = args.display_envs
        dashboard.start()

    stop = {"flag": False}

    def _handle_sig(_sig, _frm) -> None:
        stop["flag"] = True
        hub.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    walking = args.task == "velstand"
    acc = make_accumulator(env, walking=walking)
    obs = wrapped.get_observations().to(device)
    runner.alg.train_mode()
    start_it = runner.current_learning_iteration
    total_it = start_it + rl_cfg.max_iterations
    t0 = time.time()
    transitions = 0
    last_metrics: dict = {}

    try:
        for it in range(start_it, total_it):
            if stop["flag"] or hub.stop_requested():
                break
            t_collect = time.time()
            with torch.inference_mode():
                for _ in range(rl_cfg.num_steps_per_env):
                    actions = runner.alg.act(obs)
                    obs, rewards, dones, extras = wrapped.step(actions.to(wrapped.device))
                    obs, rewards, dones = obs.to(device), rewards.to(device), dones.to(device)
                    # Terminal state is still in the buffers: auto-reset is off.
                    last_metrics = acc.update(
                        env,
                        dones=dones,
                        terminated=getattr(env, "reset_terminated", None),
                        time_outs=getattr(env, "reset_time_outs", None),
                    )
                    last_metrics["episode_time_s"] = float(env.episode_length_buf.float().mean().item() * env.step_dt)
                    reset_done_envs(env, dones)
                    obs = wrapped.get_observations().to(device)
                    runner.alg.process_env_step(obs, rewards, dones, extras)
                    runner.logger.process_env_step(rewards, dones, extras, None)
                    transitions += env.num_envs
                    if dashboard is not None:
                        qpos, qvel, extra_q, extra_v = capture_env_state(
                            env, dashboard.env_idx, dashboard.display_count
                        )
                        mem, util = gpu_stats()
                        elapsed = time.time() - t0
                        done_iters = max(it - start_it, 0) + 1
                        fps = transitions / max(elapsed, 1e-6)
                        remain = (total_it - it - 1) * (elapsed / done_iters)
                        terms = {}
                        try:
                            for name, val in env.reward_manager.get_active_iterable_terms(dashboard.env_idx):
                                terms[name] = float(val[0])
                        except Exception:
                            pass
                        hub.publish(
                            TrainingSnapshot(
                                iteration=it,
                                total_iterations=total_it,
                                transitions=transitions,
                                fps=fps,
                                elapsed_s=elapsed,
                                eta_s=remain,
                                env_idx=dashboard.env_idx,
                                display_count=dashboard.display_count,
                                qpos=qpos,
                                qvel=qvel,
                                extra_qpos=extra_q,
                                extra_qvel=extra_v,
                                metrics=last_metrics,
                                reward_terms=terms,
                                gpu_mem_mb=mem,
                                gpu_util=util,
                            )
                        )
                runner.alg.compute_returns(obs)
            loss_dict = runner.alg.update()
            runner.current_learning_iteration = it
            runner.logger.log(
                it=it,
                start_it=start_it,
                total_it=total_it,
                collect_time=time.time() - t_collect,
                learn_time=0.0,
                loss_dict=loss_dict,
                learning_rate=runner.alg.learning_rate,
                action_std=runner.alg.get_policy().output_std,
                rnd_weight=None,
            )
            collect_s = time.time() - t_collect
            print(
                f"[rb] exp={experiment} task={args.task} it={it} "
                f"rew={float(rewards.mean()):.3f} "
                f"stand={last_metrics.get('standing_frac', 0):.3f} "
                f"ALI={last_metrics.get('ali', 0):.3f} "
                f"recoveries={int(last_metrics.get('recovery_events', 0))} "
                f"fps={env.num_envs * rl_cfg.num_steps_per_env / max(collect_s, 1e-6):.0f} "
                f"loss={loss_dict.get('surrogate_loss', loss_dict)}",
                flush=True,
            )
            if it % rl_cfg.save_interval == 0:
                runner.save(str(log_dir / f"model_{it}.pt"))
        runner.save(str(log_dir / f"model_{runner.current_learning_iteration}.pt"))
        runner.logger.stop_logging_writer()
    finally:
        hub.mark_dead()
        if dashboard is not None:
            dashboard.close()
        env.close()

    metrics_path = log_dir / "research_metrics.json"
    import json

    metrics_path.write_text(json.dumps({"last": last_metrics, "transitions": transitions}, indent=2))
    print(f"[rb] finished. logs: {log_dir}", flush=True)
    if args.live:
        # GLFW/CUDA teardown can hang after a successful live run.
        os._exit(0)
    return log_dir


def main() -> None:
    run_training(_parse())


if __name__ == "__main__":
    main()
