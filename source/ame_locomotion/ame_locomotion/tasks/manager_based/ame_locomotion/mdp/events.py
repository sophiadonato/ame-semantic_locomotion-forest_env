import numpy as np
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv

from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.terrain_cfg import (
    TERRAIN_FRICTION,
)

def randomize_friction_by_terrain(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Set robot friction based on terrain type at episode reset."""

    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain

    # Get correct shape from PhysX directly
    current_materials = asset.root_physx_view.get_material_properties()
    # shape: [num_envs, num_shapes, 3]
    num_shapes = current_materials.shape[1]

    # Reconstruct column -> sub-terrain name mapping
    sub_terrains = terrain.cfg.terrain_generator.sub_terrains
    sub_terrain_names = list(sub_terrains.keys())
    num_cols = terrain.cfg.terrain_generator.num_cols

    proportions = np.array([
        sub_cfg.proportion for sub_cfg in sub_terrains.values()
    ])
    proportions /= np.sum(proportions)

    col_to_name = []
    for col_idx in range(num_cols):
        sub_idx = int(np.min(np.where(
            col_idx / num_cols + 0.001 < np.cumsum(proportions)
        )[0]))
        col_to_name.append(sub_terrain_names[sub_idx])

    sub_to_friction = {
        "forest_floor_flat":  TERRAIN_FRICTION["forest_floor"],
        "forest_floor_slope": TERRAIN_FRICTION["forest_floor"],
        "forest_floor_wave":  TERRAIN_FRICTION["forest_floor"],
        "gravel":             TERRAIN_FRICTION["gravel"],
        "rocks":              TERRAIN_FRICTION["rocks"],
        "mud":                TERRAIN_FRICTION["mud"],
        "water":              TERRAIN_FRICTION["water"],
        "stepping_stones":    TERRAIN_FRICTION["rocks"],
        "logs":               TERRAIN_FRICTION["tree"],
    }

    # Start from current full materials — only update reset envs
    materials = current_materials.clone()  # [num_envs, num_shapes, 3] on CPU

    # Compute friction only for reset envs
    terrain_types_reset = terrain.terrain_types[env_ids]  # [num_reset_envs]

    for col_idx, sub_name in enumerate(col_to_name):
        sf, df = sub_to_friction.get(sub_name, (0.80, 0.80))
        mask = terrain_types_reset == col_idx          # [num_reset_envs]
        reset_ids = env_ids[mask]                      # actual env indices
        if len(reset_ids) == 0:
            continue
        materials[reset_ids, :, 0] = sf
        materials[reset_ids, :, 1] = df
        materials[reset_ids, :, 2] = 0.0

    # PhysX needs CPU tensor, full size
    asset.root_physx_view.set_material_properties(materials.cpu(), env_ids.cpu())