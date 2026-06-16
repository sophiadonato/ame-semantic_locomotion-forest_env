# AME Locomotion Reproduction In Forest-like Environment with Semantic Integration (Isaac Lab + Unitree G1)

## Overview

This repository reproduces the Attention-Based Map Encoding (AME) method from the paper
Attention-Based Map Encoding for Learning Generalized Legged Locomotion.

- Simulation and training stack: NVIDIA Isaac Sim 5.0.0 + Isaac Lab 2.3.0
- Robot platform: Unitree G1 29DoF
- RL stack: RSL-RL (with custom network extensions in this project)

The goal is to learn robust legged locomotion policies with stronger terrain generalization using
elevation-map observations and attention-based terrain encoding.

## Where AME Is Implemented

The core AME network implementation is in:

- [rsl_rl/rsl_rl/modules/actor_critic_encoder.py](rsl_rl/rsl_rl/modules/actor_critic_encoder.py)

This file contains:

- CNN-based terrain feature extraction
- Multi-head attention fusion between local terrain features and proprioceptive state
- Encoded outputs for the Actor/Critic heads

## Installation

1. Install Isaac Lab

- Follow the official guide: https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html
- Conda is recommended.

2. Install this extension package

```bash
python -m pip install -e source/ame_locomotion
```

3. Install the local custom rsl_rl

```bash
python -m pip install -e rsl_rl
```

Note: This project depends on a customized Actor-Critic terrain encoder. Without installing the
local rsl_rl package, imports and runtime behavior may fail.

## Quick Start

Enter virtual environment :
```bash
conda activate env_isaaclab
```

Train:

```bash
python scripts/rsl_rl/train.py \
--task AME-G1-29DOF-v0 \
--num_envs 2048 \
--max_iterations 15000 \
--headless \
--resume \
--load_run 2026-xx-xx_xx-xx-xx  \
--checkpoint model_xxxx.pt  \

```

Play :

```bash
python scripts/rsl_rl/play.py \
--task AME-G1-29DOF-Play-v0 \
--checkpoint logs/rsl_rl/g1_ame/2026-xx-xx_xx-xx-xx/model_xxx.pt \
--num_envs 1 \
--video \
--video_length 300 \
--save_attention_weights \
--vis_attention \

```

Evaluate : 
```bash
python scripts/rsl_rl/evaluate.py \
--task AME-G1-29DOF-Play-v0 \
--checkpoint logs/rsl_rl/g1_ame/2026-xx-xx_xx-xx-xx/model_xxx.pt \
--num_episodes 1000 \
--terrain forest_floor_flat \
--output_dir evaluation_full_network \
--headless \
```

## Last version checkpoint
logs/rsl_rl/g1_ame/2026-04-29_16-06-44/model_34600.pt

## Reproduction Notes and Small Deviations

Our implementation mostly follows the paper design, with three small adjustments.

1. CNN input uses xyz coordinates instead of z-only height

- The CNN consumes full xyz map coordinates.
- We remove the post-CNN coordinate concatenation.
- In our tests, this often gives better training results.
- A likely reason is that position-related cues are learned earlier and more naturally.

2. CNN stride-based downsampling to reduce attention cost

- Higher map resolution or larger map coverage increases MHA sequence length.
- We apply stride-based downsampling in the CNN stage to shorten the sequence before MHA.
- Empirically, we did not observe clear final-policy degradation, while training cost is reduced.

3. AME2-style global-context

- We also add the AME2 design that extracts global context with an MLP + max-pool pathway.
- In our tests, this improves policy performance.
- The trade-off is weaker attention-weight interpretability and noticeably higher training cost.

## Key Files

- AME encoder: [rsl_rl/rsl_rl/modules/actor_critic_encoder.py](rsl_rl/rsl_rl/modules/actor_critic_encoder.py)
- Training script: [run_train.sh](run_train.sh)
- Play script: [run_play.sh](run_play.sh)
- Pretrained folder: [pretrained/](pretrained/)


# My complementary comments 

## Project architecture explanation 
- rsl_rl/rsl_rl : local copy of the RSL-RL library which is an open-source library implementing algorithms/networks for RL learning for robots; it's copied locally bc it is modified to add the new proposed architecture. Sub-architecture : 
    - runners : OnPolicy and Distillation runners manage the PPO and Student Distillation training loops
    - algorithms : distillation and ppo algorithms
    - modules : the proposed networks (for ppo and distillation training)

=> BASICALLY EVERYTHING RELATED TO THE RL 

- scripts : entry point of the code, contains the scripts that can be run from the command line, such as train.py or play.py. 
    - train.py : define arguments (--task, ...), load env cfg and runner cfg from gym registry, create Isaac Lab env, instantiate the runner (ie the RL algo), run the algo, save logs
    - play.py : same but doesn't learn, just apply policy from a checkpoint

=> BASICALLY THE LAUNCHER

- ame_locomotion : heart of the code, implements task-sepcific thinfs (terrain, observations, reward, ..)
    - tasks/manager_based/ame_locomotion : 
        - init : registers 2 Gym env (training or playing)
        - 29dof/velocity_env_cfg_29dof.py : define environment config that tells which robot to use, which terrain to use, which observation to collect, which reward to compute, which termination conditions apply, sensor definitions, ... 
        - mdp/ : modular decision process functions such as rewards, observations, ...
        - terrains/terrain_cfg.py : defines the curriculum terrain with sub-terrain types and friction values
        - agents/ame_rls_rl_ppo_cfg.py : define a runner cfg that configues the ActorCriticEncoder as the policy, the map dim, the Multi-Head Attention params, the PPO params, ... The network Actor Critic Encoder lives in the rsl_rl folder but is configured here
