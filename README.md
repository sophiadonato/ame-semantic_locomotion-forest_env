# AME Locomotion Reproduction (Isaac Lab + Unitree G1)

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

4. Pretrained checkpoint folder

- A pretrained checkpoint folder is included: [pretrained/](pretrained/)
- This repository includes released pretrained checkpoint files (.pt) for quick testing.
- ame1.pt: trained with the current default setup (33x21 elevation map, CNN downsampling enabled).
- ame2.pt: default setup plus global-context (attach_global=True).

## Quick Start

Train:

```bash
bash run_train.sh
```

Play / evaluate:

```bash
bash run_play.sh
```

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

## Token to push/pull on gitlab

SD1aRi8fJEkOICa4_mD17m86MQp1OjNsNwk.01.0z1mwdytc
