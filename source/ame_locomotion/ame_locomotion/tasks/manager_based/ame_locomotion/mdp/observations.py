from __future__ import annotations

import torch
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster
from isaaclab.utils.math import quat_apply_inverse, yaw_quat


from ..terrains.terrain_cfg import SUBTERRAIN_LABELS, TERRAIN_FRICTION, TERRAIN_SEMANTIC_LABELS

def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def ray_hits_s(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Get the 3D coordinates of scan points in the sensor's local coordinate 
    frame.

    This function converts the ray hit points from world coordinates to
    sensor-local coordinates. The returned coordinates represent the relative
    positions of scan points w.r.t. the sensor frame.

    Args:
        env: The environment containing the sensor.
        sensor_cfg: The SceneEntity configuration for the sensor.

    Returns:
        A flattened tensor containing the 3D coordinates of scan points in 
        sensor frame. The original shape (N, B, 3) is flattened to (N*B*3,) 
        for compatibility with other observation terms.
    """
    
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    relative_pos_w = sensor.data.ray_hits_w - sensor.data.pos_w.unsqueeze(1)
    sensor_quat = sensor.data.quat_w  # (N, 4)
    N, B, _ = relative_pos_w.shape
   
    # Handle different sensor alignments
    alignment = getattr(sensor.cfg, "ray_alignment", "base")
    if alignment == "yaw":
        sensor_quat = yaw_quat(sensor_quat)

    sensor_quat_expanded = (sensor_quat.unsqueeze(1).expand(N, B, 4).reshape(N*B, 4)).to(torch.float)
    relative_pos_w_reshaped = relative_pos_w.reshape(N*B, 3)
    sensor_coords = quat_apply_inverse(sensor_quat_expanded, relative_pos_w_reshaped)
    sensor_coords = sensor_coords.reshape(N, B, 3)

    # print("ray_hits_s:", torch.round(sensor_coords * 100) / 100)
    # print(sensor_coords.reshape(N, B*3))

    if torch.isnan(sensor_coords).any() or torch.isinf(sensor_coords).any():
        print(f"Warning: ray_hits_s contains NaN or Inf: {sensor_coords}")
        sensor_coords = torch.nan_to_num(sensor_coords)
        
    return sensor_coords.reshape(N, B*3)


def elevation_map(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, noise: bool = False) -> torch.Tensor:
    
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    relative_pos_w = sensor.data.ray_hits_w - sensor.data.pos_w.unsqueeze(1)
    sensor_quat = sensor.data.quat_w  # (N, 4)
    N, B, _ = relative_pos_w.shape
   
    # Handle different sensor alignments
    alignment = getattr(sensor.cfg, "ray_alignment", "base")
    if alignment == "yaw":
        sensor_quat = yaw_quat(sensor_quat)

    sensor_quat_expanded = (sensor_quat.unsqueeze(1).expand(N, B, 4).reshape(N*B, 4)).to(torch.float)
    relative_pos_w_reshaped = relative_pos_w.reshape(N*B, 3)
    sensor_coords = quat_apply_inverse(sensor_quat_expanded, relative_pos_w_reshaped)
    sensor_coords = sensor_coords.reshape(N, B, 3)

    if torch.isnan(sensor_coords).any() or torch.isinf(sensor_coords).any():
        # print(f"Warning: elevation_map contains NaN or Inf: {sensor_coords}")
        sensor_coords = torch.nan_to_num(sensor_coords)

    if noise:
        # Initialize buffers for shift and delayed observation
        # if getattr(env, "_elevation_map_shift", None) is None:
        #     env._elevation_map_shift = torch.zeros((env.num_envs, 2), device=env.device)
        if getattr(env, "_elevation_map_offset", None) is None or env._elevation_map_offset.shape != (N, 1):
            env._elevation_map_offset = torch.zeros((N, 1), device=env.device)
        # if getattr(env, "_last_elevation_map", None) is None or env._last_elevation_map.shape != (N, B * 3):
        #     env._last_elevation_map = torch.zeros((N, B * 3), device=env.device)

        # Resample x and y shift for reset environments (-3cm to 3cm)
        if hasattr(env, "reset_buf"):
            reset_env_ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1)
            if len(reset_env_ids) > 0:
                # env._elevation_map_shift[reset_env_ids] = torch.rand((len(reset_env_ids), 2), device=env.device) * 0.06 - 0.03
                env._elevation_map_offset[reset_env_ids] = torch.rand((len(reset_env_ids), 1), device=env.device) * 0.1 - 0.05

        # Apply x, y shift
        # sensor_coords[..., :2] += env._elevation_map_shift.unsqueeze(1)

        # Add Gaussian noise to each height value
        height_noise = torch.randn_like(sensor_coords[..., 2]) * 0.03 # std dev of 3 cm
        sensor_coords[..., 2] += height_noise  
        # Add a global offset noise to simulate sensor initialization error
        offset_noise = env._elevation_map_offset
        sensor_coords[..., 2] += offset_noise
        
    # Clip height values
    sensor_coords[..., 2] = torch.clamp(sensor_coords[..., 2], min=-1.2, max=1.0)

    current_map = sensor_coords.reshape(N, B * 3)

    return current_map
    
    # if noise:
    #     # Apply data delay: update map only every 5 steps or on reset (10Hz instead of 50Hz)
    #     update_mask = (env.episode_length_buf % 5 == 0)
    #     if hasattr(env, "reset_buf"):
    #         update_mask = update_mask | env.reset_buf
    #     update_env_ids = update_mask.nonzero(as_tuple=False).squeeze(-1)
        
    #     if len(update_env_ids) > 0:
    #         env._last_elevation_map[update_env_ids] = current_map[update_env_ids]

    #     return env._last_elevation_map.clone()
    # else:
    #     return current_map

def semantic_map(env : ManagerBasedRLEnv, sensor_cfg, num_classes : int) -> torch.Tensor : 
    """
    Returns a flatten tensor encoding semantic label for each cell of each env in the simulation (one-hot encoding)
    Shape : [num_envs, L*W*num_classes]
    
    Assume that eahc subterrain has only one class, which is correct for now since terrain tile are build to have a single environment

    """
    # Get raycaster sensor
    sensor : RayCaster = env.scene.sensors[sensor_cfg.name]
    ray_hits_w = sensor.data.ray_hits_w #xyz coord of each point in world coord, for each env/robot [N, L*W, 3]
    num_envs = ray_hits_w.shape[0]
    num_cells = ray_hits_w.shape[1]

    # Get semantic class for hit points
    terrain = env.scene.terrain
    subterrains = terrain.cfg.terrain_generator.sub_terrains
    subterrain_names = list(subterrains.keys())
    num_cols = terrain.cfg.terrain_generator.num_cols

    # each env/robot is on a specific terrain type "flat_forest_floor"/"water"/.. BUT terrain type is column nb not subtype, need to do mapping (as in friction)
    proportions = np.array([cfg.proportion for cfg in subterrains.values()])
    proportions /= np.sum(proportions)
    cumsum = np.cumsum(proportions)
    col_to_sub_idx = []
    for col_idx in range(num_cols) : 
        sub_idx = int(np.min(np.where(col_idx/num_cols + 0.001 < cumsum)[0]))
        col_to_sub_idx.append(sub_idx)
    col_to_sub_idx_tensor = torch.tensor(col_to_sub_idx, dtype=torch.long, device = env.device)

    sub_to_sem = torch.tensor([
        TERRAIN_SEMANTIC_LABELS[SUBTERRAIN_LABELS[name]] for name in subterrain_names
    ], dtype = torch.long, device=env.device)

    subtype = col_to_sub_idx_tensor[terrain.terrain_types] #[N]
    semantic_class = sub_to_sem[subtype] #[N]
    semantic_class_per_cell = semantic_class.unsqueeze(1).expand(num_envs, num_cells) #[N, L*W] -> 1 env on 1 subterrain, all cell in subterrain have same semantic val

    # One hot encoding [N, L*W, num_classes] (all zeros except the correct class)
    one_hot = torch.zeros(num_envs, num_cells, num_classes, dtype=torch.float32, device=env.device)
    one_hot.scatter_(2, semantic_class_per_cell.unsqueeze(-1), 1.0)

    return one_hot.reshape(num_envs, -1) #[N, L*W*num_classes]

def foot_friction_obs(env : ManagerBasedRLEnv) -> torch.Tensor :
    """
    Returns the friction coefficients under each foot for each env/robot
    Shape [Nx2]
    Only used as priviledged information by the critic
    """
    terrain = env.scene.terrain
    terain_types = terrain.terrain_types
    
    subterrains = terrain.cfg.terrain_generator.sub_terrains
    subnames = list(subterrains.keys())
    num_cols = terrain.cfg.terrain_generator.num_cols
    proportions = np.array([cfg.proportion for cfg in subterrains.values()])
    proportions /= np.sum(proportions)
    cumsum = np.cumsum(proportions)

    sub_to_friction = {
        "forest_floor_flat": TERRAIN_FRICTION.get("forest_floor"),
        "forest_floor_slope": TERRAIN_FRICTION.get("forest_floor"),
        "forest_floor_wave": TERRAIN_FRICTION.get("forest_floor"),
        "gravel": TERRAIN_FRICTION.get("gravel"),
        "rocks": TERRAIN_FRICTION.get("rocks"),
        "mud": TERRAIN_FRICTION.get("mud"),
        "stepping_stones": TERRAIN_FRICTION.get("rocks"),
        "logs": TERRAIN_FRICTION.get("tree"),
    }

    col_to_sf = []
    col_to_df = []
    for col in range(num_cols):
        sub_idx = int(np.min(np.where(col/num_cols + 0.001 < cumsum)[0]))
        name = subnames[sub_idx]
        sf, df = sub_to_friction.get(name, (0.8,0.8))
        col_to_sf.append(sf)
        col_to_df.append(df)

    sf_tensor = torch.tensor(col_to_sf, dtype=torch.float32, device=env.device)
    df_tensor = torch.tensor(col_to_df, dtype=torch.float32, device=env.device)

    static_friction = sf_tensor[terain_types]
    dynamic_frcition = df_tensor[terain_types]
    return torch.stack([static_friction, dynamic_frcition], dim=1)



def foot_slip_obs(env : ManagerBasedRLEnv, asset_cfg : SceneEntityCfg, sensor_cfg : SceneEntityCfg) -> torch.Tensor :
    """
    Returns, for each env, a slip signal. Robot is slipping if contact + feet moving in X or Y, when slipping the signal is >0, proportional to the speed of the mvmt
    Allows to react faster to slipping
    """
    #asset_cfg = config of robot body (gives the feet), sensor_cfg = config of sensors (gives the feet sensors)
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    foot_horizontal_velocity = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2] #take foot XY vel
    foot_speed = foot_horizontal_velocity.norm(dim=-1)

    contact_magnitude = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    foot_touch_floor = contact_magnitude.norm(dim=-1) > 1.0 #magnitude of contact force is bigger than threshold? True -> robot touches the ground

    slip = foot_speed * foot_touch_floor.float()

    return slip
    





