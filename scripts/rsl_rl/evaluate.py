# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Script to evaluate a trained RL policy across terrain types.

Metrics reported per terrain (pulled directly from your existing reward/termination/metric managers):
  - success_rate        : fraction of episodes that timed out (not base_contact termination)
  - vel_error_xy        : mean of Metrics/base_velocity/error_vel_xy over the episode
  - vel_error_yaw       : mean of Metrics/base_velocity/error_vel_yaw over the episode
  - feet_stumble        : mean episode reward of feet_stumble term (already computed by mdp)
  - feet_slide          : mean episode reward of feet_slide term (already computed by mdp)
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate an RL policy per terrain type.")
parser.add_argument("--num_episodes", type=int, default=100,
                    help="Number of episodes to evaluate per terrain.")
parser.add_argument("--task", type=str, default="AME-G1-29DOF-Play-v0",
                    help="Name of the task (use the *-Play variant).")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point",
                    help="RL agent configuration entry point.")
parser.add_argument("--num_envs", type=int, default=10,
                    help="Parallel envs per evaluation batch.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--use_pretrained_checkpoint", action="store_true")

parser.add_argument("--output_dir", type=str, default=None,
                    help="Directory to save CSV and JSON results.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False,
    help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--terrain", type=str, default=None, help="Name of a single terrain to evaluate")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = False          # no video needed for eval
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectRLEnvCfg,
    DirectMARLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import ame_locomotion.tasks  # noqa: F401


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TerrainStats:
    name: str
    n_episodes: int = 0
    n_success: int = 0                      # timeout (not fall)
    vel_errors_xy:  List[float] = field(default_factory=list)   # per-episode mean
    vel_errors_yaw: List[float] = field(default_factory=list)
    feet_stumble:   List[float] = field(default_factory=list)   # per-episode mean reward term
    feet_slide:     List[float] = field(default_factory=list)
    fell_flags: List[bool] = field(default_factory=list)

    def success_rate(self) -> float:
        return self.n_success / max(1, self.n_episodes)

    def mean(self, lst: List[float]) -> float:
        return float(np.mean(lst)) if lst else float("nan")

    def std(self, lst: List[float]) -> float:
        return float(np.std(lst)) if lst else float("nan")
    
    def true_success_rate(self, vel_threshold: float = 0.3) -> float:
        true_successes = sum(
            1 for fell, err in zip(self.fell_flags, self.vel_errors_xy)
            if not fell and err < vel_threshold
        )
        return true_successes / max(1, self.n_episodes)


# ---------------------------------------------------------------------------
# Metric helpers — all pulled from existing IsaacLab managers
# ---------------------------------------------------------------------------

def _get_termination_flags(env) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (timed_out, fell) bool tensors of shape [num_envs].
    Uses the termination manager directly — same source as your TensorBoard logs.
    """
    try:
        term_mgr = env.unwrapped.termination_manager
        timed_out = term_mgr.get_term("time_out")           # [N] bool
        fell      = term_mgr.get_term("base_contact")       # [N] bool
        return timed_out.bool(), fell.bool()
    except Exception:
        # fallback: if names differ, return all-False
        num = env.num_envs
        dev = env.unwrapped.device
        return torch.zeros(num, dtype=torch.bool, device=dev), \
               torch.zeros(num, dtype=torch.bool, device=dev)


def _get_metric_values(env) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (error_vel_xy, error_vel_yaw) of shape [num_envs].
    Uses the metrics manager — same as Metrics/base_velocity/* in TensorBoard.
    """
    try:
        metrics_mgr = env.unwrapped.extras.get("log", {})
        # IsaacLab stores per-step metrics in env.extras["log"]
        err_xy  = metrics_mgr.get("Metrics/base_velocity/error_vel_xy",  None)
        err_yaw = metrics_mgr.get("Metrics/base_velocity/error_vel_yaw", None)
        dev = env.unwrapped.device
        if err_xy is None:
            err_xy  = torch.zeros(env.num_envs, device=dev)
        if err_yaw is None:
            err_yaw = torch.zeros(env.num_envs, device=dev)
        return _to_per_env(err_xy, env.num_envs, dev), \
               _to_per_env(err_yaw, env.num_envs, dev)
    except Exception:
        dev = env.unwrapped.device
        z = torch.zeros(env.num_envs, device=dev)
        return z, z.clone()


def _get_reward_terms(env) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (feet_stumble, feet_slide) per-env scalars for the current step.
    Reads directly from the reward manager — same computation as training.
    """
    try:
        log = env.unwrapped.extras.get("log", {})
        dev = env.unwrapped.device
        stumble = log.get("Episode_Reward/feet_stumble", None)
        slide = log.get("Episode_Reward/feet_slide", None)
        if stumble is None :
            stumble = torch.zeros(env.num_envs, device=dev)
        if slide is None :
            slide = torch.zeros(env.num_envs, device=dev)
        
        stumble_tensor = _to_per_env(stumble, env.num_envs, dev)
        slide_tensor = _to_per_env(slide, env.num_envs, dev)
        return stumble_tensor, slide_tensor
    except Exception:
        print("no reward")
        dev = env.unwrapped.device
        z = torch.zeros(env.num_envs, device=dev)
        return z, z.clone()


def _to_per_env(val, num_envs: int, device) -> torch.Tensor:
    """Ensure val is a [num_envs] float tensor."""
    if isinstance(val, torch.Tensor):
        if val.shape == ():
            return val.expand(num_envs)
        return val.float()
    return torch.full((num_envs,), float(val), device=device)


# ---------------------------------------------------------------------------
# Terrain isolation helpers
# ---------------------------------------------------------------------------

def _build_single_terrain_cfg(base_env_cfg, terrain_name: str, terrain_subcfg):
    """
    Return a copy of env_cfg where only `terrain_name` is active (proportion=1).
    Mutates a clone of the sub_terrains dict.
    """
    import copy
    cfg = copy.deepcopy(base_env_cfg)

    # Strip cameras
    for attr in list(vars(cfg.scene).keys()):
        obj = getattr(cfg.scene, attr)
        if hasattr(obj, "data_types") and hasattr(obj, "spawn"):
            setattr(cfg.scene, attr, None)

    gen = cfg.scene.terrain.terrain_generator
    if gen is None:
        return cfg

    # set all proportions to 0 except the target
    for name, sub in gen.sub_terrains.items():
        sub.proportion = 1.0 if name == terrain_name else 0.0
    return cfg


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

@hydra_task_config(args_cli.task, args_cli.agent)
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlBaseRunnerCfg,
):
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed if args_cli.seed is None else args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # ---- checkpoint ----
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[ERROR] Pre-trained checkpoint unavailable.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    print(f"[INFO] Checkpoint: {resume_path}")

    # ---- collect terrain names ----
    gen = env_cfg.scene.terrain.terrain_generator
    if gen is not None:
        terrain_names = list(gen.sub_terrains.keys())
    else:
        terrain_names = ["default"]

    # ---- filter to single terrain ----
    if args_cli.terrain is not None :
        if args_cli.terrain not in terrain_names:
            print(f"[ERROR] Terrain '{args_cli.terrain}' not found.")
            print(f"[INFO] Available terrains : {terrain_names}")
            simulation_app.close()
            return
        terrain_names = [args_cli.terrain]

    print(f"[INFO] Terrains to evaluate: {terrain_names}")

    # ---- results storage ----
    stats: Dict[str, TerrainStats] = {name: TerrainStats(name=name) for name in terrain_names}

    num_envs = args_cli.num_envs
    num_episodes = args_cli.num_episodes

    # ------------------------------------------------------------------ #
    # Evaluate each terrain in a fresh environment                        #
    # ------------------------------------------------------------------ #
    for terrain_name in terrain_names:
        print(f"\n{'='*60}")
        print(f"  Evaluating terrain: {terrain_name}")
        print(f"{'='*60}")

        # Build terrain-specific env config
        if gen is not None:
            single_cfg = _build_single_terrain_cfg(env_cfg, terrain_name, None)
            # Also force 1 row × num_envs cols so all envs land on this terrain
            single_cfg.scene.terrain.terrain_generator.num_rows = 1
            single_cfg.scene.terrain.terrain_generator.num_cols = num_envs
            single_cfg.scene.terrain.terrain_generator.curriculum = False
            single_cfg.episode_length_s = 10.0
        else:
            single_cfg = env_cfg

        # Create environment
        env = gym.make(args_cli.task, cfg=single_cfg, render_mode=None)
        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        # Load policy
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner: {agent_cfg.class_name}")
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        device   = env.unwrapped.device
        dt       = env.unwrapped.step_dt
        max_ep_len = int(single_cfg.episode_length_s / dt)

        ts = stats[terrain_name]

        # ---- episode tracking per env ----
        episodes_done     = torch.zeros(num_envs, dtype=torch.long,  device=device)
        episode_fell      = torch.zeros(num_envs, dtype=torch.bool,  device=device)
        ep_err_xy_acc     = torch.zeros(num_envs, device=device)
        ep_err_yaw_acc    = torch.zeros(num_envs, device=device)
        ep_stumble_acc    = torch.zeros(num_envs, device=device)
        ep_slide_acc      = torch.zeros(num_envs, device=device)
        ep_step_count     = torch.zeros(num_envs, device=device)

        # completed per-env buffers
        completed_fell:     List[bool]  = []
        completed_err_xy:   List[float] = []
        completed_err_yaw:  List[float] = []
        completed_stumble:  List[float] = []
        completed_slide:    List[float] = []

        obs = env.get_observations()

        while len(completed_fell) < num_episodes and simulation_app.is_running():
            with torch.inference_mode():
                actions, *_ = policy(obs)
                obs, _, dones, _ = env.step(actions)

            # ---- pull metrics from managers (same impl as training) ----
            _timed_out, fell_now = _get_termination_flags(env)
            err_xy, err_yaw      = _get_metric_values(env)
            stumble, slide       = _get_reward_terms(env)

            ep_err_xy_acc  += err_xy
            ep_err_yaw_acc += err_yaw
            ep_stumble_acc += stumble.abs()   # reward term is negative; store magnitude
            ep_slide_acc   += slide.abs()
            ep_step_count  += 1

            # sticky fall flag — base_contact fires on the reset step
            episode_fell |= fell_now

            # ---- flush completed episodes ----
            reset_mask = dones.bool()
            for i in range(num_envs):
                if not reset_mask[i]:
                    continue
                if len(completed_fell) >= num_episodes:
                    break

                n = max(1, int(ep_step_count[i].item()))
                completed_fell.append(episode_fell[i].item())
                completed_err_xy.append((ep_err_xy_acc[i]  / n).item())
                completed_err_yaw.append((ep_err_yaw_acc[i] / n).item())
                completed_stumble.append((ep_stumble_acc[i] / n).item())
                completed_slide.append((ep_slide_acc[i]   / n).item())

                # reset accumulators
                episode_fell[i]    = False
                ep_err_xy_acc[i]   = 0.0
                ep_err_yaw_acc[i]  = 0.0
                ep_stumble_acc[i]  = 0.0
                ep_slide_acc[i]    = 0.0
                ep_step_count[i]   = 0.0

                done_count = len(completed_fell)
                if done_count % max(1, num_episodes // 10) == 0:
                    print(f"  [{terrain_name}] {done_count}/{num_episodes} episodes done")

        # ---- aggregate ----
        ts.n_episodes    = len(completed_fell)
        ts.n_success     = sum(1 for f in completed_fell if not f)
        ts.fell_flags  = completed_fell
        ts.vel_errors_xy  = completed_err_xy
        ts.vel_errors_yaw = completed_err_yaw
        ts.feet_stumble  = completed_stumble
        ts.feet_slide    = completed_slide

        env.close()

        _print_terrain_summary(ts)

    # ---- save results ----
    os.makedirs(os.path.join("eval_results_redone", args_cli.output_dir), exist_ok=True)
    _save_results(stats, args_cli.output_dir, resume_path)

    print("\n[INFO] Evaluation complete.")
    print(f"[INFO] Results saved to: {os.path.abspath(args_cli.output_dir)}")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _print_terrain_summary(ts: TerrainStats):
    print(f"\n  ── {ts.name} ──")
    print(f"     Episodes        : {ts.n_episodes}")
    print(f"     Success rate    : {ts.success_rate()*100:.1f}%  (timeout / total)")
    print(f"     True Success rate    : {ts.true_success_rate()*100:.1f}%  (timeout / total)")
    print(f"     Vel error XY    : {ts.mean(ts.vel_errors_xy):.4f} ± {ts.std(ts.vel_errors_xy):.4f} m/s")
    print(f"     Vel error Yaw   : {ts.mean(ts.vel_errors_yaw):.4f} ± {ts.std(ts.vel_errors_yaw):.4f} rad/s")
    print(f"     Feet stumble    : {ts.mean(ts.feet_stumble):.6f}  (mean |reward term| / step)")
    print(f"     Feet slide      : {ts.mean(ts.feet_slide):.6f}  (mean |reward term| / step)")


def _save_results(stats: Dict[str, TerrainStats], out_dir: str, checkpoint_path: str):
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # ---- JSON (full detail with per-episode lists) ----
    json_data = {
        "checkpoint": checkpoint_path,
        "timestamp":  timestamp,
        "terrains": {},
    }
    for name, ts in stats.items():
        json_data["terrains"][name] = {
            "n_episodes":       ts.n_episodes,
            "n_success":        ts.n_success,
            "success_rate":     ts.success_rate(),
            "true_success_rate": ts.true_success_rate(),
            "vel_error_xy_mean":  ts.mean(ts.vel_errors_xy),
            "vel_error_xy_std":   ts.std(ts.vel_errors_xy),
            "vel_error_yaw_mean": ts.mean(ts.vel_errors_yaw),
            "vel_error_yaw_std":  ts.std(ts.vel_errors_yaw),
            "feet_stumble_mean":  ts.mean(ts.feet_stumble),
            "feet_slide_mean":    ts.mean(ts.feet_slide),
            # per-episode lists for downstream analysis / plotting
            "vel_errors_xy":   ts.vel_errors_xy,
            "vel_errors_yaw":  ts.vel_errors_yaw,
            "feet_stumble":    ts.feet_stumble,
            "feet_slide":      ts.feet_slide,
        }
    json_path = os.path.join("eval_results_redone", out_dir, f"eval_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)

    # ---- CSV (summary table) ----
    csv_path = os.path.join("eval_results_redone", out_dir, f"eval_{timestamp}.csv")
    fieldnames = [
        "terrain", "n_episodes", "success_rate", "true_success_rate",
        "vel_error_xy_mean", "vel_error_xy_std",
        "vel_error_yaw_mean", "vel_error_yaw_std",
        "feet_stumble_mean", "feet_slide_mean",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name, ts in stats.items():
            writer.writerow({
                "terrain":            name,
                "n_episodes":         ts.n_episodes,
                "success_rate":       f"{ts.success_rate():.4f}",
                "true_success_rate": f"{ts.true_success_rate():.4f}",
                "vel_error_xy_mean":  f"{ts.mean(ts.vel_errors_xy):.6f}",
                "vel_error_xy_std":   f"{ts.std(ts.vel_errors_xy):.6f}",
                "vel_error_yaw_mean": f"{ts.mean(ts.vel_errors_yaw):.6f}",
                "vel_error_yaw_std":  f"{ts.std(ts.vel_errors_yaw):.6f}",
                "feet_stumble_mean":  f"{ts.mean(ts.feet_stumble):.6f}",
                "feet_slide_mean":    f"{ts.mean(ts.feet_slide):.6f}",
            })

    # ---- pretty console table ----
    print("\n" + "="*90)
    print(f"{'EVALUATION SUMMARY':^90}")
    print(f"  Checkpoint: {os.path.basename(checkpoint_path)}")
    print("="*90)
    header = (f"{'Terrain':<28} {'Success':>8} {'TrueSuccess':>8} {'ErrXY':>8} {'ErrYaw':>8} "
              f"{'Stumble':>10} {'Slide':>10}")
    print(header)
    print("-"*90)
    for name, ts in stats.items():
        row = (
            f"{name:<28} "
            f"{ts.success_rate()*100:>7.1f}% "
            f"{ts.true_success_rate()*100:>7.1f}%"
            f"{ts.mean(ts.vel_errors_xy):>8.4f} "
            f"{ts.mean(ts.vel_errors_yaw):>8.4f} "
            f"{ts.mean(ts.feet_stumble):>10.6f} "
            f"{ts.mean(ts.feet_slide):>10.6f}"
        )
        print(row)
    print("="*90)
    print(f"  JSON : {json_path}")
    print(f"  CSV  : {csv_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
