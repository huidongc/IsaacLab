# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warp as wp

from isaaclab.utils.warp import ProxyArray


class LidarData:
    """Batched lidar returns for one sensor.

    Buffers live on the simulation device and have one fixed-capacity row per environment.
    Packed rows store hits first in scan order. Ray-aligned rows keep missed returns in their
    original slots. In either layout, use :attr:`valid` to select matching points and intensities.
    """

    def __init__(self, num_envs: int, num_rays: int, device: str):
        """Allocate space for one full scan per environment.

        Args:
            num_envs: Number of environments.
            num_rays: Maximum number of return slots per environment.
            device: Simulation device that stores the buffers.
        """
        self._points = ProxyArray(wp.full((num_envs, num_rays), wp.vec3f(wp.inf), dtype=wp.vec3f, device=device))
        self._intensity = ProxyArray(wp.zeros((num_envs, num_rays), dtype=wp.float32, device=device))
        self._valid = ProxyArray(wp.zeros((num_envs, num_rays), dtype=wp.bool, device=device))

    @property
    def points(self) -> ProxyArray:
        """Cartesian XYZ positions in meters in the configured output frame.

        The frame is ``WORLD`` or ``SENSOR``. The
        Warp array has shape ``(num_envs, num_rays)`` and dtype ``vec3f``. The Torch view has shape
        ``(num_envs, num_rays, 3)``. Misses and unused slots are non-finite.
        """
        return self._points

    @property
    def intensity(self) -> ProxyArray:
        """Return intensity, shape ``(num_envs, num_rays)``. Misses and unused slots are zero."""
        return self._intensity

    @property
    def valid(self) -> ProxyArray:
        """Whether each slot contains a hit, shape ``(num_envs, num_rays)``."""
        return self._valid
