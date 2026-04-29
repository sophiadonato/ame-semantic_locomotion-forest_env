from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import math

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.warp import raycast_mesh
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

"""
Joint penalties.
"""


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the energy used by the robot's joints."""
    asset: Articulation = env.scene[asset_cfg.name]

    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


"""
Robot.
"""


def orientation_l2(
    env: ManagerBasedRLEnv, desired_gravity: list[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward the agent for aligning its gravity with the desired gravity vector using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    desired_gravity = torch.tensor(desired_gravity, device=env.device)
    cos_dist = torch.sum(asset.data.projected_gravity_b * desired_gravity, dim=-1)  # cosine distance
    normalized = 0.5 * cos_dist + 0.5  # map from [-1, 1] to [0, 1]
    return torch.square(normalized)


def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - asset.data.projected_gravity_b[:, 2])
    return reward


def joint_position_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, stand_still_scale: float, velocity_threshold: float
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    reward = torch.linalg.norm((asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.where(torch.logical_or(cmd > 0.0, body_vel > velocity_threshold), reward, stand_still_scale * reward)


"""
Feet rewards.
"""


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    # Penalize feet hitting vertical surfaces
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footpos_translated = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w[:, :].unsqueeze(1)
    footpos_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    cur_footvel_translated = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[
        :, :
    ].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footpos_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footpos_translated[:, i, :]
        )
        footvel_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footvel_translated[:, i, :]
        )
    foot_z_target_error = torch.square(footpos_in_body_frame[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(footvel_in_body_frame[:, :, :2], dim=2))
    reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
    ) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """
    Reward for feet contact when the command is zero.
    """
    # asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    reward = torch.sum(is_contact, dim=-1).float()
    return reward * (command_norm < 0.1)


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    # compute the reward
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )


"""
Feet Gait rewards.
"""


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name=None,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 0.1
    return reward


"""
Other rewards.
"""


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    # Iterate over all joint pairs
    for joint_pair in env.joint_mirror_joints_cache:
        # Calculate the difference for each pair and add to the total reward
        reward += torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    return reward


def joint_coordination_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, coord_joints: list[list[str]], coord_signs: list[list[float]] = None) -> torch.Tensor:
    """Reward coordinated motion between joint pairs using relative positions and signs.

    Args:
        coord_joints: List of joint pairs to coordinate.
        coord_signs: Sign per joint in each pair, e.g. [[1.0, -1.0]].
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    
    if not hasattr(env, "joint_coord_joints_cache") or env.joint_coord_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_coord_joints_cache = [
            [asset.find_joints(joint_name)[0] for joint_name in joint_pair] for joint_pair in coord_joints
        ]
    
    # Default signs (positive correlation)
    if coord_signs is None:
        coord_signs = [[1.0, 1.0]] * len(coord_joints)
    
    reward = torch.zeros(env.num_envs, device=env.device)
    
    # Iterate over all joint pairs
    for i, joint_indices in enumerate(env.joint_coord_joints_cache):
        # Get joint indices for the pair
        joint1_idx = joint_indices[0][0]  # First joint's first index
        joint2_idx = joint_indices[1][0]  # Second joint's first index
        
        # Get relative joint positions (relative to default)
        joint1_rel = asset.data.joint_pos[:, joint1_idx] - asset.data.default_joint_pos[:, joint1_idx]
        joint2_rel = asset.data.joint_pos[:, joint2_idx] - asset.data.default_joint_pos[:, joint2_idx]
        
        # Apply coordination signs
        joint1_signed = joint1_rel * coord_signs[i][0]
        joint2_signed = joint2_rel * coord_signs[i][1]
        
        # Calculate coordination error
        coord_error = torch.square(joint1_signed - joint2_signed)
        reward += coord_error
    
    reward *= 1 / len(coord_joints) if len(coord_joints) > 0 else 0
    return reward


def position_command_error_tanh(env: ManagerBasedRLEnv, std: float, command_name: str) -> torch.Tensor:
    """Reward position tracking with tanh kernel."""
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    distance = torch.norm(des_pos_b, dim=1)
    return 1 - torch.tanh(distance / std)


def time_limited_position_command_error_tanh(
    env: ManagerBasedRLEnv, std: float, command_name: str, activation_time: float
) -> torch.Tensor:
    """Reward position tracking with tanh kernel, activated when time-to-go is below a threshold."""
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    distance = torch.norm(des_pos_b, dim=1)
    time_left = command[:, 4]
    return (1 - torch.tanh(distance / std)) * (time_left < activation_time).float()


def velocity_towards_target_alignment(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    fine_grained_std: float = 0.2,
    threshold_ratio: float = 0.5,
) -> torch.Tensor:
    """Reward alignment between base velocity and target direction.
    
    The reward is the cosine similarity between the base velocity vector and the vector pointing to the target.
    This reward is disabled when the fine-grained position tracking reward (assumed to be based on
    time_limited_position_command_error_tanh) exceeds a certain threshold ratio of its maximum value (1.0).
    
    Args:
        fine_grained_std: The std parameter used in the fine-grained position tracking reward.
        fine_grained_activation_time: The activation_time parameter used in the fine-grained position tracking reward.
        threshold_ratio: The ratio of the max fine-grained reward at which to disable this guidance reward.
    """
    # Get commands
    command = env.command_manager.get_command(command_name)
    target_pos_b = command[:, :3]  # (N, 3)
    time_left = command[:, 4]      # (N,)
    
    # Target direction in 2D (base frame)
    target_vec_2d = target_pos_b[:, :2]
    dist = torch.norm(target_vec_2d, dim=1)
    target_dir_norm = target_vec_2d / (dist.unsqueeze(1) + 1e-6)

    # Robot Velocity in base frame
    asset: RigidObject = env.scene[asset_cfg.name]
    vel_b = asset.data.root_lin_vel_b[:, :2] # (N, 2)
    speed = torch.norm(vel_b, dim=1)
    vel_dir_norm = vel_b / (speed.unsqueeze(1) + 1e-6)

    # Cosine Similarity: dot product of normalized vectors
    alignment = torch.sum(target_dir_norm * vel_dir_norm, dim=1)
    
    # Reward only when moving somewhat towards target (positive alignment)
    # And scale by movement status (if not moving, direction is noise/irrelevant, reward 0)
    reward = torch.clamp(alignment, min=0.0) * (speed > 0.1).float()

    # Termination Condition check
    # Calculate what the fine-grained reward value would be
    # Formula: (1 - tanh(dist/std)) * (time < activation)
    fine_grained_val = (1 - torch.tanh(dist / fine_grained_std))
    
    # Disable if fine-grained reward is high enough (indicating we are in the "fine-tuning" zone)
    mask = fine_grained_val < threshold_ratio
    
    return reward * mask.float()


def heading_command_error_abs(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Penalize tracking orientation error."""
    command = env.command_manager.get_command(command_name)
    heading_b = command[:, 3]
    return heading_b.abs()


def obstacle_avoidance(env : ManagerBasedRLEnv, sensor_cfg : SceneEntityCfg, height_threshold : float = 0.3, lookahead_fraction : float = 0.4) -> torch.Tensor :
    "Penalize robot for moving into obstacles such as trees"
    sensor : RayCaster = env.scene.sensors[sensor_cfg.name]
    relative_pos_w = sensor.data.ray_hits_w - sensor.data.pos_w.unsqueeze(1)

    N, B, _ = relative_pos_w.shape
    L, W = 17, 11

    # Get height map in sensor local frame (done in elevation_map building)

    sensor_quat = sensor.data.quat_w  # (N, 4)
    # Handle different sensor alignments
    alignment = getattr(sensor.cfg, "ray_alignment", "base")
    if alignment == "yaw":
        sensor_quat = yaw_quat(sensor_quat)

    sensor_quat_expanded = (sensor_quat.unsqueeze(1).expand(N, B, 4).reshape(N*B, 4)).to(torch.float)
    relative_pos_w_reshaped = relative_pos_w.reshape(N*B, 3)
    sensor_coords = quat_apply_inverse(sensor_quat_expanded, relative_pos_w_reshaped)
    sensor_coords = sensor_coords.reshape(N, B, 3)
    sensor_coords = torch.nan_to_num(sensor_coords)
    height_map = sensor_coords[..., 2].reshape(N, L, W)

    # Cell above trehsold = obstacle
    lookahead = int(L*lookahead_fraction)
    front_height = height_map[:, :lookahead, :] #[N, lookahead, W]

    max_front_height = front_height.amax(dim=(1,2)) #[N]

    obstacle = torch.clamp( max_front_height - height_threshold, min=0.0) #obstacle signal prop to diff between max height ahead and threshold, 0 if max height ahead small (no obstacle)

    return obstacle 


