# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

import torch
from dataclasses import fields
from typing import TYPE_CHECKING, Any

from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
from isaaclab_arena.relations.runtime.placement_sampler import RecordedPlacementSampler, supports_recorded_placement
from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.recorded_variation_replay import configure_recorded_variation_replay
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, get_enabled_variations_by_key
from isaaclab_arena.variations.variation_recorder import VariationRecorder

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.mdp2.episode_results import MDP2EpisodeResults

RTX_INTENSITY_PER_NEWTON_RADIANCE = 1000.0
"""Ratio of Arena's light intensities, set for Isaac RTX, to the radiance that Newton Warp cameras take.

Isaac Lab's Newton Warp renderer takes a dome or distant light's intensity as linear radiance, which saturates every
surface to white above about one. Arena's lights have intensities of about a thousand."""


class ArenaMDP2EnvBuilder(ArenaEnvBuilder):
    """Build an Isaac Lab MDP2 environment config from an Arena environment.

    The scene comes from the scene, embodiment, and task as for a manager-based config. Their MDP comes from their
    partial MDP2 task configs, ``get_mdp2_task_cfg()``, which ``mdp2.compose`` merges entry by entry. Relation
    placement becomes a reset event that writes solved layouts from a table on the GPU.

    Variations apply as for a manager-based config: the builder's Hydra overrides enable and tune them, build-time
    variations change the assets before the scene config is built, and ``cfg.recorded_variation_samples_path`` replays
    recorded samples. Each enabled run-time variation becomes a reset event after placement, from the variation's
    ``get_mdp2_variation()``. Placement and run-time variations record what each episode drew, or the row of the
    recorded episode it replayed, in its episode record, which :attr:`episode_results` turns into Arena's episode
    results. A task whose MDP2 config mirrors its completion criteria, see ``isaaclab_arena.mdp2.progress``, also records
    their progress, and the occurrences of its tracked events.
    """

    episode_results: MDP2EpisodeResults | None = None
    """Turns the episode records of the last built config into Arena's episode results."""

    def build_mdp2_env_cfg(self, layout_pool_size: int = 256) -> MDP2RLEnvCfg:
        """Build the MDP2 environment config of the Arena environment, and set :attr:`episode_results`.

        The cameras keep the size and renderer that the environment and ``cfg.camera_renderer`` select, as for a
        manager-based config. The lights' intensities, after build-time variations, are divided by
        :data:`RTX_INTENSITY_PER_NEWTON_RADIANCE` for the Newton Warp cameras. Every enabled variation must run in MDP2
        environments, see ``VariationBase.assert_supported_in_mdp2()``.

        Args:
            layout_pool_size: Number of relation-solved layouts that reset worlds draw from, when they do not replay
                recorded layouts.

        Returns:
            The environment config, for ``MDP2RLEnv``, after the environment's ``env_cfg_callback`` tunes it.
        """
        import isaaclab.sim as sim_utils
        from isaaclab_experimental import mdp2
        from isaaclab_experimental.envs import MDP2RLEnvCfg, ResetStep

        from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg
        from isaaclab_arena.mdp2.episode_results import MDP2EpisodeResults
        from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, LAYOUT_ROW, make_layout_task_cfg, solved_layouts
        from isaaclab_arena.mdp2.progress import MDP2Progress, progress_criteria, streak_quantities, task_path
        from isaaclab_arena.mdp2.variations import variation_seed

        assert self.resolved_physics_backend is PhysicsBackend.NEWTON, "MDP2 environments run on Newton"
        arena_env = self.arena_env
        embodiment, task = arena_env.embodiment, arena_env.task
        assert embodiment is not None and task is not None, "An MDP2 environment needs an embodiment and a task"

        variations = self.get_variations_with_overrides()
        enabled_variations = get_enabled_variations_by_key(variations)
        # Before anything is built: a variation that MDP2 cannot run or show says so, rather than drawing values that
        # do not take effect.
        for variation in enabled_variations.values():
            variation.assert_supported_in_mdp2()
        # As for a manager-based config: the recorded samples must match the enabled variations, and build-time
        # variations and relation placement take them.
        scheduler = None
        if self.cfg.recorded_variation_samples_path is not None:
            scheduler = configure_recorded_variation_replay(self.cfg.recorded_variation_samples_path, variations)
        # It records the build-time draws. The episode records hold the run-time ones, which the MDP2 events draw.
        variation_recorder = VariationRecorder()
        variation_recorder.attach(variations)
        # Build-time variations can change object geometry, so relation placement runs after them.
        self._apply_build_time_variations()
        placement_sampler = self._prepare_relation_placement(scheduler)
        embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
        # Fit the cameras and select their renderer before embodiment.get_scene_cfg() reads them.
        self._apply_camera_resolution_mode()
        self._apply_camera_renderer()
        task.configure_for_embodiment(embodiment)
        scene_cfg = self._build_scene_cfg(embodiment, task)
        _assert_cameras_can_be_captured(scene_cfg, self.cfg.camera_renderer)
        _scale_lights_to_newton_radiance(scene_cfg)

        task_part = task.get_mdp2_task_cfg()
        parts = [part for part in (embodiment.get_mdp2_task_cfg(), task_part) if part is not None]
        # A task whose MDP2 config mirrors its completion criteria records their progress, as manager-based ones do.
        criteria = progress_criteria(task.get_termination_cfg().success or []) if task_part is not None else ()
        milestones = []
        for criterion in criteria:
            for predicates in criterion.sequences.values():
                milestones += [predicate.path for predicate in predicates]
        mirrors_criteria = bool(milestones) and all(task_path(task_part, path) is not None for path in milestones)
        if mirrors_criteria:
            parts.append(mdp2.TaskCfg(quantities=streak_quantities(task_part, criteria)))
        tracked_events = task.get_mdp2_tracked_events() if task_part is not None else {}
        layouts = None
        # Record columns that hold the row of the replayed source record that each episode took.
        replay_rows = []
        if placement_sampler is not None:
            replay = isinstance(placement_sampler, RecordedPlacementSampler)
            if replay:
                layouts = placement_sampler.recorded_samples
            else:
                layouts = solved_layouts(placement_sampler, layout_pool_size)
            placement_seed = self.cfg.seed if self.cfg.placement_seed is None else self.cfg.placement_seed
            # After the reset events that set the defaults of the assets.
            parts.append(
                make_layout_task_cfg(
                    layouts,
                    placement_sampler.write_assets,
                    seed=variation_seed(placement_seed, LAYOUT_EVENT_NAME),
                    replay=replay,
                )
            )
            if replay:
                replay_rows.append(LAYOUT_ROW)
            # Poses alone do not say which member of an object set a layout placed, so such layouts are not recorded.
            if not supports_recorded_placement(arena_env.get_placement_assets()):
                layouts = None
        # After placement, as for manager-based configs: a variation can move an object that placement placed.
        source_records = [] if scheduler is None else scheduler.variation_record.episode_records
        runtime_variations = {}
        for key, variation in enabled_variations.items():
            if not isinstance(variation, RunTimeVariationBase):
                continue
            # A variation that the source did not record draws its values, as for manager-based configs.
            replay_samples = None
            if source_records and all(key in record.runtime_samples for record in source_records):
                replay_samples = [record.runtime_samples[key] for record in source_records]
            # Seeded by the environment's seed and the variation's key, as manager-based variations are.
            runtime_variations[key] = variation.get_mdp2_variation(
                seed=variation_seed(self.cfg.seed, key), replay_samples=replay_samples
            )
            parts.append(runtime_variations[key].task)
            if runtime_variations[key].replay_row is not None:
                replay_rows.append(runtime_variations[key].replay_row)
        build_time_samples = {}
        for key, record in variation_recorder.records.items():
            sample = record.sample_for_episode(0, 0)
            if key not in runtime_variations and sample is not None:
                build_time_samples[key] = sample.tolist() if isinstance(sample, torch.Tensor) else sample

        env_cfg = MDP2RLEnvCfg(
            sim=sim_utils.SimulationCfg(dt=1 / 120, render_interval=8, physics=ArenaPhysicsCfg().newton),
            scene=scene_cfg,
            task=mdp2.compose(*parts),
            decimation=8,
            seed=self.cfg.seed,
            # Render again after resets, so that the first images of an episode show its new layout.
            reset_step=[ResetStep.EVENTS, ResetStep.COMMIT, ResetStep.RENDER, ResetStep.OBSERVE],
            # The episode results list when each tracked event occurred.
            record_episode_events=bool(tracked_events),
        )
        if arena_env.env_cfg_callback is not None:
            env_cfg = arena_env.env_cfg_callback(env_cfg)
        self.episode_results = MDP2EpisodeResults(
            seed=self.cfg.seed,
            variations=runtime_variations,
            build_time_samples=build_time_samples,
            layouts=layouts,
            language_instruction=self.cfg.language_instruction or task.get_task_description(),
            progress=(
                MDP2Progress(
                    criteria=criteria,
                    control_step_dt=env_cfg.sim.dt * env_cfg.decimation,
                    tracked_event_names=tuple(tracked_events),
                )
                if mirrors_criteria
                else None
            ),
            task_terms=tuple(task.get_episode_recorder_terms()),
            replay_rows=tuple(replay_rows),
        )
        return env_cfg


def _scale_lights_to_newton_radiance(scene_cfg: Any) -> None:
    """Divide the intensity of each light of the scene config by :data:`RTX_INTENSITY_PER_NEWTON_RADIANCE`, in place.

    Each light gets new config objects, so that the assets of the environment keep their intensities.
    """
    from isaaclab.sim import LightCfg

    for field in fields(scene_cfg):
        asset_cfg = getattr(scene_cfg, field.name)
        spawn = getattr(asset_cfg, "spawn", None)
        if isinstance(spawn, LightCfg):
            spawn = spawn.replace(intensity=spawn.intensity / RTX_INTENSITY_PER_NEWTON_RADIANCE)
            setattr(scene_cfg, field.name, asset_cfg.replace(spawn=spawn))


def _assert_cameras_can_be_captured(scene_cfg: Any, camera_renderer: CameraRenderer) -> None:
    """Assert that the cameras of the scene, if any, render with a renderer that MDP2 can capture."""
    from isaaclab.sensors import CameraCfg

    cameras = [field.name for field in fields(scene_cfg) if isinstance(getattr(scene_cfg, field.name), CameraCfg)]
    assert not cameras or camera_renderer is CameraRenderer.NEWTON_WARP, (
        "MDP2 captures each step, physics included, in CUDA graphs, but the Isaac RTX renderer of the cameras"
        f" {cameras} synchronizes the GPU stream on every physics step to update its transforms. Select"
        " camera_renderer 'newton_warp'."
    )
