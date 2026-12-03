"""Gated swerve: a frozen pothole-steering prior and a learned gate.

Fine-tuning one network in traffic taught every traffic arm "never swerve"
(also on empty roads): crashes after noisy swerves pushed the whole lateral
output toward holding the line.  Here the steering skill is not trained at
all.  The lateral command is

    u_lat = g * u_prior + (1 - g) * u_hold,

where ``u_prior`` is the target-position command of a frozen policy trained
without traffic (S_pen1), fed the traffic-blind observation it was trained
on, ``u_hold`` targets the ego's current position, and the gate
``g in [0, 1]`` is the policy's second action.  The gate's network reads only
the corridor block and the traffic block, so it can suppress a swerve only
as a function of the next hazard group and of the cars on the swerve path;
an empty road and a clear path in traffic look the same to it.  The
longitudinal action is learned as before from the full observation.

``GatedSwervePolicy`` is the actor-critic (longitudinal tower on the base
observation, gate tower on a slice, critic on the base observation);
``GatedSwerveActionWrapper`` turns ``[a_x, gate]`` into ``[a_x, u_lat]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

from scripts.common.projected_ppo_cbf import CBFBaseFeaturesExtractor


# ----------------------------------------------------------------------------
# Policy
class _GatedExtractor(nn.Module):
    def __init__(self, base_dim: int, gate_slice: tuple[int, int], pi_arch: list[int], vf_arch: list[int],
                 gate_arch: list[int], activation_fn: type[nn.Module], device: Any) -> None:
        super().__init__()

        def tower(width: int, arch: list[int]) -> nn.Sequential:
            layers: list[nn.Module] = []
            for size in arch:
                layers += [nn.Linear(width, size), activation_fn()]
                width = size
            return nn.Sequential(*layers)

        self.gate_lo, self.gate_hi = (int(v) for v in gate_slice)
        self.lon_net = tower(base_dim, pi_arch).to(device)
        self.gate_net = tower(self.gate_hi - self.gate_lo, gate_arch).to(device)
        self.value_net = tower(base_dim, vf_arch).to(device)
        self.lon_dim = pi_arch[-1]
        self.gate_dim = gate_arch[-1]
        self.latent_dim_pi = self.lon_dim + self.gate_dim
        self.latent_dim_vf = vf_arch[-1]

    def forward(self, features: th.Tensor):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return th.cat((self.lon_net(features), self.gate_net(features[:, self.gate_lo:self.gate_hi])), dim=1)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class _BlockActionNet(nn.Module):
    """Mean action: longitudinal from the longitudinal latent, gate from the gate latent only."""

    def __init__(self, lon_dim: int, gate_dim: int) -> None:
        super().__init__()
        self.lon_dim = int(lon_dim)
        self.lon = nn.Linear(lon_dim, 1)
        self.gate = nn.Linear(gate_dim, 1)

    def forward(self, latent: th.Tensor) -> th.Tensor:
        return th.cat((self.lon(latent[:, : self.lon_dim]), self.gate(latent[:, self.lon_dim:])), dim=1)


class GatedSwervePolicy(ActorCriticPolicy):
    def __init__(self, *args, base_dim: int, gate_slice: tuple[int, int] | list[int],
                 gate_arch: list[int] | None = None, gate_init: float = 0.95, **kwargs) -> None:
        self.base_dim = int(base_dim)
        self.gate_slice = (int(gate_slice[0]), int(gate_slice[1]))
        self.gate_arch = list(gate_arch or [32, 32])
        self.gate_init = float(gate_init)
        if not 0 <= self.gate_slice[0] < self.gate_slice[1] <= self.base_dim:
            raise ValueError(f"gate_slice {self.gate_slice} must lie inside the base observation ({self.base_dim})")
        kwargs["features_extractor_class"] = CBFBaseFeaturesExtractor
        kwargs["features_extractor_kwargs"] = {"base_observation_dim": self.base_dim}
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        arch = self.net_arch
        pi_arch = list(arch["pi"]) if isinstance(arch, dict) else list(arch)
        vf_arch = list(arch["vf"]) if isinstance(arch, dict) else list(arch)
        self.mlp_extractor = _GatedExtractor(self.base_dim, self.gate_slice, pi_arch, vf_arch, self.gate_arch,
                                             self.activation_fn, self.device)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        extractor = self.mlp_extractor
        self.action_net = _BlockActionNet(extractor.lon_dim, extractor.gate_dim).to(self.device)
        for layer in (self.action_net.lon, self.action_net.gate):
            nn.init.orthogonal_(layer.weight, gain=0.01)
            nn.init.zeros_(layer.bias)
        low, high = float(self.action_space.low[1]), float(self.action_space.high[1])
        with th.no_grad():  # start with the prior's swerve almost fully on
            self.action_net.gate.bias.fill_(low + self.gate_init * (high - low))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(base_dim=self.base_dim, gate_slice=list(self.gate_slice), gate_arch=self.gate_arch,
                    gate_init=self.gate_init)
        return data


def transfer_flat_policy(model: Any, source_state: dict[str, th.Tensor]) -> list[str]:
    """Initialise a GatedSwervePolicy from a standard (flat) policy checkpoint.

    The longitudinal tower and critic take the source's towers (input columns
    beyond the source width zeroed), the longitudinal output takes the
    source's first action row; the gate tower keeps its fresh init.  gSDE
    ``log_std`` rows of the longitudinal latent come from the source; the gate
    rows keep their init level.
    """

    target = model.policy.state_dict()
    notes = []

    def put(dst: str, value: th.Tensor) -> None:
        want = target[dst].shape
        if value.shape != want:
            if value.ndim == 2 and value.shape[0] == want[0] and value.shape[1] < want[1]:
                grown = th.zeros(want, dtype=value.dtype)
                grown[:, : value.shape[1]] = value
                notes.append(f"{dst} {tuple(value.shape)}->{tuple(want)}")
                value = grown
            else:
                raise ValueError(f"cannot transfer {dst}: {tuple(value.shape)} vs {tuple(want)}")
        target[dst] = value.clone()

    for key, value in source_state.items():
        if key.startswith("mlp_extractor.policy_net."):
            put(key.replace("mlp_extractor.policy_net.", "mlp_extractor.lon_net."), value)
        elif key.startswith("mlp_extractor.value_net.") or key.startswith("value_net."):
            put(key, value)
        elif key == "action_net.weight":
            put("action_net.lon.weight", value[:1])
        elif key == "action_net.bias":
            put("action_net.lon.bias", value[:1])
        elif key == "log_std":
            grown = target["log_std"].clone()
            rows = min(value.shape[0], grown.shape[0])
            grown[:rows, 0] = value[:rows, 0]
            target["log_std"] = grown
    model.policy.load_state_dict(target)
    return notes


# ----------------------------------------------------------------------------
# Environment side
class GatedSwerveActionWrapper(gym.Wrapper):
    """``[a_x, gate]`` (normalised) -> ``[a_x, g u_prior + (1 - g) u_hold]``.

    Sits directly outside :class:`LateralTargetActionWrapper`, so both
    commands are normalised target-position commands.  The prior is a frozen
    policy checkpoint; it reads the first ``prior_dim`` features of the base
    observation with the neighbour rows zeroed (it was trained without
    traffic) and its deterministic mean action is box-clipped to the physical
    bounds, then normalised.
    """

    def __init__(self, env: gym.Env, *, lateral: Any, task: Any, prior_path: str | Path, canonical_dim: int,
                 neighbor_rows: int, ax_bounds: tuple[float, float], ay_bounds: tuple[float, float]) -> None:
        super().__init__(env)
        from scripts.common.projected_ppo_cbf import LatentActionPPO

        self.lateral = lateral
        self.task = task
        prior = LatentActionPPO.load(str(prior_path), device="cpu")
        self.prior_policy = prior.policy
        self.prior_policy.set_training_mode(False)
        self.prior_obs_width = int(np.prod(prior.observation_space.shape))
        self.prior_dim = int(prior.cbf_layout.base_observation_dim) if hasattr(prior, "cbf_layout") else None
        del prior
        self.canonical_dim = int(canonical_dim)
        self.rows = 1 + int(neighbor_rows)
        self.row_width = (self.canonical_dim - 2) // self.rows
        if self.row_width * self.rows + 2 != self.canonical_dim:
            raise ValueError("unexpected canonical observation layout for the swerve prior")
        self.low = np.asarray([ax_bounds[0], ay_bounds[0]], dtype=np.float32)
        self.high = np.asarray([ax_bounds[1], ay_bounds[1]], dtype=np.float32)
        self._last_obs: np.ndarray | None = None
        self.last_gate = 1.0
        self.last_prior_command = 0.0

    def _prior_command(self) -> float:
        obs = np.asarray(self._last_obs, dtype=np.float32).reshape(-1)
        width = self.prior_dim or obs.size
        view = np.zeros(self.prior_obs_width, dtype=np.float32)
        view[:width] = obs[:width]
        view[self.row_width:self.rows * self.row_width] = 0.0  # traffic-blind, as trained
        with th.no_grad():
            action = self.prior_policy._predict(th.as_tensor(view).unsqueeze(0), deterministic=True)
        phys = np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[:2], self.low, self.high)
        return float(2.0 * (phys[1] - self.low[1]) / (self.high[1] - self.low[1]) - 1.0)

    def _hold_command(self) -> float:
        y = float(self.task.base.vehicle.position[1])
        road_width = float(self.task.base.config["road_width"])
        y_lo = 0.5 * float(self.task.base.vehicle.WIDTH) + self.lateral.margin_m
        y_hi = road_width - y_lo
        return float(np.clip(2.0 * (y - y_lo) / (y_hi - y_lo) - 1.0, -1.0, 1.0))

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._last_obs = observation
        return observation, info

    def step(self, action):
        command = np.array(action, dtype=np.float32, copy=True).reshape(-1)
        gate = float(np.clip(0.5 * (float(command[1]) + 1.0), 0.0, 1.0))
        prior = self._prior_command()
        command[1] = gate * prior + (1.0 - gate) * self._hold_command()
        self.last_gate, self.last_prior_command = gate, prior
        observation, reward, terminated, truncated, info = self.env.step(command.reshape(np.shape(action)))
        self._last_obs = observation
        info = dict(info)
        info["swerve_gate"] = gate
        return observation, reward, terminated, truncated, info
