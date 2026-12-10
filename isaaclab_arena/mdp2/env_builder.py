# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Any

from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, get_enabled_variations_by_key

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnvCfg


class ArenaMDP2EnvBuilder(ArenaEnvBuilder):
    """Build an Isaac Lab MDP2 environment config from an Arena environment.

    The scene comes from the scene, embodiment, and task as for a manager-based config. Their MDP comes from their
    partial MDP2 task configs, ``get_mdp2_task_cfg()``, which ``mdp2.compose`` merges entry by entry. Relation
    placement becomes a reset event that draws solved layouts from a pool on the GPU.

    Variations apply as for a manager-based config: the builder's Hydra overrides enable and tune them, and build-time
    variations change the assets before the scene config is built. Each enabled run-time variation becomes a reset event
    after placement, from the variation's ``get_mdp2_task_cfg()``, whose value every episode record holds.
    """

    def build_mdp2_env_cfg(self, layout_pool_size: int = 256) -> MDP2RLEnvCfg:
        """Build the MDP2 environment config of the Arena environment.

        The cameras keep the size and renderer that the environment and ``cfg.camera_renderer`` select, and the
        Newton Warp cameras convert the lights' intensities, after build-time variations, to radiance, as for a
        manager-based config. Every enabled variation must run in MDP2 environments, see
        ``VariationBase.assert_supported_in_mdp2()``.

        Args:
            layout_pool_size: Number of relation-solved layouts that reset worlds draw from.

        Returns:
            The environment config, for ``MDP2RLEnv``, after the environment's ``env_cfg_callback`` tunes it.
        """
        import isaaclab.sim as sim_utils
        from isaaclab_experimental import mdp2
        from isaaclab_experimental.envs import MDP2RLEnvCfg, ResetStep

        from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg
        from isaaclab_arena.mdp2.placement import make_layout_task_cfg
        from isaaclab_arena.mdp2.variations import variation_seed
        from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import (
            render_newton_warp_cameras_with_arena_lighting,
        )

        assert self.resolved_physics_backend is PhysicsBackend.NEWTON, "MDP2 environments run on Newton"
        arena_env = self.arena_env
        embodiment, task = arena_env.embodiment, arena_env.task
        assert embodiment is not None and task is not None, "An MDP2 environment needs an embodiment and a task"
        assert (
            self.cfg.recorded_variation_samples_path is None
        ), "MDP2 environments do not replay recorded variation samples yet"

        enabled_variations = get_enabled_variations_by_key(self.get_variations_with_overrides())
        # Before anything is built: a variation that MDP2 cannot run or show says so, rather than drawing values that
        # do not take effect.
        for variation in enabled_variations.values():
            variation.assert_supported_in_mdp2()
        # Build-time variations can change object geometry, so relation placement runs after them.
        self._apply_build_time_variations()
        placement_sampler = self._prepare_relation_placement(None)
        embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
        # Fit the cameras and select their renderer before embodiment.get_scene_cfg() reads them.
        self._apply_camera_resolution_mode()
        self._apply_camera_renderer()
        task.configure_for_embodiment(embodiment)
        scene_cfg = self._build_scene_cfg(embodiment, task)
        _assert_cameras_can_be_captured(scene_cfg, self.cfg.camera_renderer)

        parts = [part for part in (embodiment.get_mdp2_task_cfg(), task.get_mdp2_task_cfg()) if part is not None]
        if placement_sampler is not None:
            # After the reset events that set the defaults of the assets.
            parts.append(make_layout_task_cfg(placement_sampler, layout_pool_size))
        # After placement, as for manager-based configs: a variation can move an object that placement placed.
        for key, variation in enabled_variations.items():
            if isinstance(variation, RunTimeVariationBase):
                # Seeded by the environment's seed and the variation's key, as manager-based variations are.
                parts.append(variation.get_mdp2_task_cfg(seed=variation_seed(self.cfg.seed, key)))

        env_cfg = MDP2RLEnvCfg(
            sim=sim_utils.SimulationCfg(dt=1 / 120, render_interval=8, physics=ArenaPhysicsCfg().newton),
            scene=scene_cfg,
            task=mdp2.compose(*parts),
            decimation=8,
            seed=self.cfg.seed,
            # Render again after resets, so that the first images of an episode show its new layout.
            reset_step=[ResetStep.EVENTS, ResetStep.COMMIT, ResetStep.RENDER, ResetStep.OBSERVE],
        )
        if arena_env.env_cfg_callback is not None:
            env_cfg = arena_env.env_cfg_callback(env_cfg)
        # As for a manager-based config: Arena's lights are set for Isaac RTX, so every Newton Warp camera, including
        # the cameras that the environment callback adds, renders with them converted to radiance.
        render_newton_warp_cameras_with_arena_lighting(env_cfg.scene)
        return env_cfg


def _assert_cameras_can_be_captured(scene_cfg: Any, camera_renderer: CameraRenderer) -> None:
    """Assert that the cameras of the scene, if any, render with a renderer that MDP2 can capture."""
    from isaaclab.sensors import CameraCfg

    cameras = [field.name for field in fields(scene_cfg) if isinstance(getattr(scene_cfg, field.name), CameraCfg)]
    assert not cameras or camera_renderer is CameraRenderer.NEWTON_WARP, (
        "MDP2 captures each step, physics included, in CUDA graphs, but the Isaac RTX renderer of the cameras"
        f" {cameras} synchronizes the GPU stream on every physics step to update its transforms. Select"
        " camera_renderer 'newton_warp'."
    )
