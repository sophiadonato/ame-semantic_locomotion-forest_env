# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for custom terrains."""

import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

from .loco_hf_terrains_cfg import *

ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=50.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.2),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.2),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1, grid_width=0.45, grid_height_range=(0.05, 0.2), platform_width=2.0
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.02, 0.10), noise_step=0.02, downsampled_scale=0.1, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "hf_steppingstones": terrain_gen.HfSteppingStonesTerrainCfg(
            proportion=0.2, stone_height_max=0.05, stone_width_range=(0.25, 0.5), stone_distance_range=(0.05, 0.25), platform_width=2.0,
            holes_depth=-2.0, border_width=0.25
        ),
        "hf_gaps": HfConcentricGapTerrainCfg(
                    proportion=0.2, gap_width_range=(0.1, 0.5), platform_width=2.0, border_width=0.25, gap_depth=-2.0,
                    ground_width_range=(0.5, 0.5), ground_height_max=0.025
        ),
    },
)
"""Rough terrains configuration."""

"""Forest terrain configuration """
TERRAIN_SEMANTIC_LABELS = {
    "forest_floor": 0,
    "gravel" : 1, 
    "rocks" : 2, 
    "mud" : 3, 
    "water" : 4, 
    "tree" : 5
}

TERRAIN_FRICTION = {
    # static (resistance to starting mvmt) and dynamic (resistance when moving)
    "forest_floor" : (0.8, 0.8),
    "gravel" : (0.7, 0.7), 
    "rocks" : (0.9, 0.9), 
    "mud" : (0.45, 0.35), #(0.45, 0.35) ou 0.3 0.25
    "water" : (0.35, 0.25),   #(0.35, 0.25) ou 0.2 0.15
    "tree" : (0.75, 0.75)
}

SUBTERRAIN_LABELS = {
    "forest_floor_flat" : "forest_floor", #forest flat = forest
    "forest_floor_slope" : "forest_floor", #forest slope = forest
    "forest_floor_wave" : "forest_floor", #forest wave = forest
    "gravel" : "gravel", #gravel = gravel
    "rocks" : "rocks", #rocks = rocks
    "mud" : "mud", #mud = mud
    "water" : "water", #water = water
    "stepping_stones" : "water", #stepping stone over water = water => "be careful water crossing ahead"
    "logs" : "tree", #log = tree
}

NUM_TERRAIN_LABELS = 6

FOREST_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=50.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={

        "forest_floor_flat": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.083,
            noise_range = (0.01, 0.04), 
            noise_step  = 0.01, 
            border_width = 0.25,
        ),

        "forest_floor_slope" : terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.083,
            slope_range = (0.1, 0.4),
            platform_width = 2.0,
            border_width = 0.25,
        ),

        "forest_floor_wave" : terrain_gen.HfWaveTerrainCfg(
            proportion=0.083,
            amplitude_range=(0.05, 0.15),
            num_waves=2,
            border_width = 0.25,
        ),

        "gravel": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.083,
            noise_range = (0.03, 0.08), 
            noise_step  = 0.01, 
            border_width = 0.25,
        ),

        "mud" : terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.085,
            noise_range = (0.005, 0.02), 
            noise_step  = 0.005, 
            border_width = 0.25,
        ),

        "water" : terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.083,
            noise_range = (0.0, 0.01), 
            noise_step  = 0.005, 
            border_width = 0.25,
        ),

        "rocks": terrain_gen.MeshRandomGridTerrainCfg(
            proportion = 0.25, 
            grid_width = 0.45,
            grid_height_range = (0.05, 0.18),
            platform_width = 2.0,
        ),

        "stepping_stones" : HfStonesBridgeTerrainCfg(
            proportion= 0.25,
            stone_height_max = 0.05,
            stone_width_range=(0.3, 0.5),
            stone_length_range = (0.4, 0.7),
            stone_distance_range=(0.1, 0.3),
            stone_lateral_distance_range = (0.0, 0.1),
            platform_width = 2.0,
            holes_depth = -1.0, 
            border_width = 0.25,
        ),

        "logs" : terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0,
            obstacle_height_mode="fixed",
            obstacle_height_range=(0.5, 1.5),
            obstacle_width_range = (0.2, 0.5),
            num_obstacles = 6,
            platform_width=2.0,
            border_width=0.25,
        )
    },
)
