"""Training entry for research_baseline experiments.

Headless by default. ``--live`` attaches a read-only dashboard. SIGINT /
dashboard stop saves a checkpoint before exit.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# mjlab imports glfw as a side effect; select X11 before that import.
if "--live" in sys.argv:
    from mjlab_microduck.research_baseline.glfw_backend import prefer_x11_glfw

    prefer_x11_glfw()

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.research_baseline.constants import (
    CHECKPOINT_INTERVAL,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_SMOKE_ENVS,
    DEFAULT_TRAIN_ENVS,
)
from mjlab_microduck.research_baseline.dashboard import LiveDashboard
from mjlab_microduck.research_baseline.env_cfg import make_experiment_cfgs
from mjlab_microduck.research_baseline.metrics import make_accumulator
from mjlab_microduck.research_baseline.snapshot import (
    SnapshotHub,
    TrainingSnapshot,
    capture_visible_state,
    gpu_stats,
)
from mjlab_microduck.research_baseline.stepping import disable_auto_reset, reset_done_envs
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.ducklab.train_logger import DuckLabTrainLogger, wandb_online_requested
from mjlab_microduck.ducklab.wandb_io import auth_available


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lazy Duck research_baseline trainer")
    p.add_argument("--experiment", default="A", choices=list("ABCDEFabcdef"))
    p.add_argument("--task", default="velstand", choices=["velstand", "standup"])
    p.add_argument("--num-envs", type=int, default=DEFAULT_TRAIN_ENVS)
    p.add_argument("--max-iterations", type=int, default=None, help="default 10000; smoke keeps 5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fallen-timeout", type=float, default=None)
    p.add_argument("--recovery-mode", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--display-envs", type=int, default=4, help="visible ducks; independent of --num-envs")
    p.add_argument("--episode-length", type=float, default=None, help="episode duration in seconds")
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
    elif args.max_iterations is None:
        args.max_iterations = DEFAULT_MAX_ITERATIONS
    from_scratch = not args.pretrained_init
    experiment = args.experiment.upper()
    if experiment == "F":
        raise SystemExit("Experiment F is evaluation-only. Use eval_pretrained.")

    # Local/offline remains the default. Online W&B is opt-in and uses the
    # existing authenticated account; credentials are never printed.
    if wandb_online_requested() and auth_available():
        os.environ["WANDB_MODE"] = "online"
        rl_logger = "wandb"
    else:
        os.environ.setdefault("WANDB_MODE", "offline")
        rl_logger = "tensorboard"
    if args.live:
        os.environ.setdefault("MUJOCO_GL", "glfw")
        os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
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
    if args.num_envs < 1:
        raise SystemExit("--num-envs must be >= 1")
    if args.display_envs < 1:
        raise SystemExit("--display-envs must be >= 1")
    if args.display_envs > args.num_envs:
        print(
            f"[rb] visible ducks {args.display_envs} > training ducks {args.num_envs}; "
            f"clamping visible count to {args.num_envs}",
            flush=True,
        )
        args.display_envs = args.num_envs
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    if args.episode_length is not None:
        if args.episode_length <= 0:
            raise SystemExit("--episode-length must be > 0")
        env_cfg.episode_length_s = float(args.episode_length)
    if args.fallen_timeout is not None and "fallen_too_long" in env_cfg.terminations:
        env_cfg.terminations["fallen_too_long"].params["max_duration_s"] = float(args.fallen_timeout)
    rl_cfg.seed = args.seed
    rl_cfg.logger = rl_logger
    rl_cfg.max_iterations = int(args.max_iterations)
    rl_cfg.save_interval = CHECKPOINT_INTERVAL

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
    lifecycle_path = log_dir / "ducklab" / "lifecycle.json"

    def _write_lifecycle(status: str, reason: str = "") -> None:
        hub.set_status(status, reason)
        lifecycle_path.parent.mkdir(parents=True, exist_ok=True)
        lifecycle_path.write_text(
            json.dumps(
                {
                    "status": status,
                    "reason": reason,
                    "iteration": int(getattr(runner, "current_learning_iteration", 0)),
                    "wall_time": time.time(),
                },
                indent=2,
            )
        )

    def _handle_sig(sig, _frm) -> None:
        if sig == getattr(signal, "SIGUSR1", None):
            hub.request_pause(True)
            return
        if sig == getattr(signal, "SIGUSR2", None):
            hub.request_pause(False)
            return
        stop["flag"] = True
        hub.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _handle_sig)
    if hasattr(signal, "SIGUSR2"):
        signal.signal(signal.SIGUSR2, _handle_sig)
    _write_lifecycle("running")

    walking = args.task == "velstand"
    acc = make_accumulator(env, walking=walking)
    ducklab = DuckLabTrainLogger(
        log_dir,
        env,
        walking=walking,
        experiment=experiment,
        task=args.task,
        display_count=args.display_envs,
        config={
            "experiment": experiment,
            "task": args.task,
            "num_envs": args.num_envs,
            "seed": args.seed,
            "fallen_timeout_s": args.fallen_timeout,
            "recovery_mode": args.recovery_mode,
            "episode_length_s": float(env.max_episode_length) * float(env.step_dt),
            "max_iterations": rl_cfg.max_iterations,
        },
    )
    obs = wrapped.get_observations().to(device)
    runner.alg.train_mode()
    start_it = runner.current_learning_iteration
    total_it = start_it + rl_cfg.max_iterations
    t0 = time.time()
    transitions = 0
    last_metrics: dict = {}
    last_snap = TrainingSnapshot(status="running")
    exit_reason = "completed"

    try:
        for it in range(start_it, total_it):
            if stop["flag"] or hub.stop_requested():
                exit_reason = "stopped"
                break
            paused_written = False
            while hub.pause_requested() and not (stop["flag"] or hub.stop_requested()):
                if not paused_written:
                    _write_lifecycle("paused", "pause requested")
                    paused_written = True
                last_snap.status = "paused"
                last_snap.status_reason = "pause requested"
                last_snap.pause_requested = True
                hub.publish(last_snap, force=True)
                time.sleep(0.05)
            if stop["flag"] or hub.stop_requested():
                exit_reason = "stopped"
                break
            _write_lifecycle("running")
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
                    ducklab.observe(
                        env,
                        dones,
                        rewards,
                        iteration=it,
                        transitions=transitions + env.num_envs,
                        fps=transitions / max(time.time() - t0, 1e-6),
                        elapsed_s=time.time() - t0,
                        eta_s=(total_it - it - 1) * ((time.time() - t0) / max(it - start_it + 1, 1)),
                        terminated=getattr(env, "reset_terminated", None),
                        time_outs=getattr(env, "reset_time_outs", None),
                    )
                    reset_done_envs(env, dones)
                    obs = wrapped.get_observations().to(device)
                    runner.alg.process_env_step(obs, rewards, dones, extras)
                    runner.logger.process_env_step(rewards, dones, extras, None)
                    transitions += env.num_envs
                    if dashboard is not None:
                        qpos, qvel, extra_q, extra_v, extra_o, extra_ids = capture_visible_state(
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
                        last_snap = TrainingSnapshot(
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
                            extra_origins=extra_o,
                            extra_ids=extra_ids,
                            metrics=last_metrics,
                            reward_terms=terms,
                            gpu_mem_mb=mem,
                            gpu_util=util,
                            status="paused" if hub.pause_requested() else "running",
                        )
                        hub.publish(last_snap)
                runner.alg.compute_returns(obs)
            t_learn = time.time()
            loss_dict = runner.alg.update()
            learn_s = time.time() - t_learn
            runner.current_learning_iteration = it
            ducklab.record_update(
                iteration=it,
                loss_dict=loss_dict,
                collect_s=time.time() - t_collect,
                learn_s=learn_s,
            )
            runner.logger.log(
                it=it,
                start_it=start_it,
                total_it=total_it,
                collect_time=time.time() - t_collect,
                learn_time=learn_s,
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
            if it % CHECKPOINT_INTERVAL == 0:
                runner.save(str(log_dir / f"model_{it}.pt"))
        runner.save(str(log_dir / f"model_{runner.current_learning_iteration}.pt"))
        runner.logger.stop_logging_writer()
        final_status = "completed" if exit_reason == "completed" else "stopped"
        _write_lifecycle(final_status, exit_reason)
        last_snap.status = final_status
        last_snap.status_reason = exit_reason
        last_snap.alive = True
        hub.publish(last_snap, force=True)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        crash_path = log_dir / "crash.log"
        crash_path.write_text(traceback.format_exc())
        print(f"[rb] training crashed: {reason}", flush=True)
        print(f"[rb] crash log: {crash_path}", flush=True)
        try:
            runner.save(str(log_dir / f"model_{runner.current_learning_iteration}.pt"))
        except Exception:
            pass
        _write_lifecycle("crashed", reason)
        last_snap.status = "crashed"
        last_snap.status_reason = reason
        hub.publish(last_snap, force=True)
        if not args.live:
            raise
    finally:
        ducklab.close()
        if dashboard is not None and args.live:
            # Keep the read-only viewer open on the last real snapshot.
            while dashboard.is_running():
                hub.publish(last_snap, force=True)
                time.sleep(0.1)
            dashboard.close()
        hub.mark_dead()
        env.close()

    metrics_path = log_dir / "research_metrics.json"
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
