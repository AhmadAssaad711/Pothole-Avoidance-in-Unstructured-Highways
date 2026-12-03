"""Gated-residual lateral policy: one network whose pothole steering cannot erode.

gated_v1 (frozen S_pen1 steering x a learned gate, lateral otherwise held)
made crashes worse: without any lateral response to cars the policy could
only slow down, crawled at the 4 m/s floor and was clipped by passing cars.
The flat fine-tuning arms (T_occ_conf) did cut crashes, through lateral
moves, but in doing so unlearned pothole avoidance on empty roads too.

Here the lateral mean is composed inside the policy:

    u = g * u_prior + (1 - g) * u_hold + d,

* ``u_prior``: a frozen copy of the pothole policy's lateral head (S_pen1),
  fed the traffic-blind view it was trained on (neighbour rows zeroed);
* ``u_hold``: the target-position command that holds the current position
  (from the ego row's normalised y);
* ``g = sigmoid(c0 + h(t) - h(t_clear))``: a gate that reads only the
  traffic block (cars on the swerve path) and equals ``sigmoid(c0)`` whenever
  that path is clear;
* ``d = B (tanh r(x) - tanh r(x_empty))``: a bounded traffic residual that
  reads the ego row, the neighbour rows and the traffic block, minus its own
  value with the cars removed.

On a road without cars ``g = sigmoid(c0)`` and ``d = 0`` exactly, whatever
the weights, so the empty-road lateral behaviour is the prior's and nothing
learned in traffic can change it.  In traffic the gate can cancel a swerve
whose path is occupied and the residual can learn lateral responses to cars.
The critic is an ordinary tower on the full base observation.  The
longitudinal action is either an ordinary tower (``lon_mode="free"``) or, with
``lon_mode="residual"``, the prior's own a_x plus a bounded residual built the
same way (its value minus its value with the cars removed), so that the whole
empty-road policy is the prior's.  ``residual_input="full"`` lets the lateral
residual read the whole base observation (potholes included) instead of the
ego, neighbour and traffic rows; it is still zero without cars.  It deploys as
a single policy (the prior is part of it).
"""

from __future__ import annotations

import math

from typing import Any

import torch as th
from torch import nn
from stable_baselines3.common.distributions import StateDependentNoiseDistribution
from stable_baselines3.common.policies import ActorCriticPolicy

from scripts.common.projected_ppo_cbf import CBFBaseFeaturesExtractor

# Traffic block (config.TRAFFIC_CORRIDOR_FEATURES) without ``swerve_needed``,
# when no car is on the swerve path: alongside 0, gaps 1, closing speeds 0.
CLEAR_PATH = (0.0, 1.0, 1.0, 0.0, 0.0)


def _tower(width: int, arch: list[int], activation_fn: type[nn.Module]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for size in arch:
        layers += [nn.Linear(width, size), activation_fn()]
        width = size
    return nn.Sequential(*layers)


class _GatedResidualExtractor(nn.Module):
    """Actor latent = [noise basis | lon mean, lateral mean]; critic latent as usual."""

    def __init__(self, *, base_dim: int, prior_dim: int, row_width: int, rows: int, traffic_slice: tuple[int, int],
                 pi_arch: list[int], vf_arch: list[int], gate_arch: list[int], residual_arch: list[int],
                 activation_fn: type[nn.Module], lat_scale: float, hold_gain: float, gate_c0: float,
                 residual_bound: float, device: Any, lon_mode: str = "free", residual_input: str = "traffic",
                 lon_residual_bound: float = 3.0, gate_deadband: float = 0.0,
                 gate_skip_init: list[float] | None = None) -> None:
        super().__init__()
        self.base_dim, self.prior_dim = int(base_dim), int(prior_dim)
        self.row_width, self.rows = int(row_width), int(rows)
        self.t_lo, self.t_hi = (int(v) for v in traffic_slice)
        if self.t_hi - self.t_lo != 1 + len(CLEAR_PATH):
            raise ValueError("traffic_slice must cover the 6-feature traffic block")
        self.lat_scale, self.hold_gain = float(lat_scale), float(hold_gain)
        self.gate_c0, self.residual_bound = float(gate_c0), float(residual_bound)
        if lon_mode not in ("free", "residual") or residual_input not in ("traffic", "full"):
            raise ValueError(f"unknown lon_mode {lon_mode!r} or residual_input {residual_input!r}")
        self.lon_mode, self.residual_input = lon_mode, residual_input
        self.lon_residual_bound = float(lon_residual_bound)
        self.gate_deadband = float(gate_deadband)
        n_canon = self.row_width * self.rows
        self.lon_net = _tower(self.base_dim, pi_arch, activation_fn)
        self.lon_head = nn.Linear(pi_arch[-1], 1)
        self.prior_net = _tower(self.prior_dim, pi_arch, activation_fn)
        self.prior_head = nn.Linear(pi_arch[-1], 1)
        # Only with lon_mode "residual" (absent otherwise, so older checkpoints load unchanged).
        self.prior_lon_head = nn.Linear(pi_arch[-1], 1) if lon_mode == "residual" else None
        self.gate_net = _tower(len(CLEAR_PATH), gate_arch, activation_fn)
        self.gate_head = nn.Linear(gate_arch[-1], 1)
        # Optional trainable linear skip on the gate logit, w . (t - t_clear), started at a
        # hand-set prior (e.g. a car alongside closes the gate).  PPO only rarely sees a car
        # beside the swerve path, and one seed in two never learned to close the gate for it.
        # Zero on a clear path, so the empty-road policy is unchanged.  Absent when None
        # (older checkpoints load unchanged).
        self.gate_skip = None
        if gate_skip_init is not None:
            if len(gate_skip_init) != len(CLEAR_PATH):
                raise ValueError(f"gate_skip_init needs {len(CLEAR_PATH)} weights")
            self.gate_skip = nn.Linear(len(CLEAR_PATH), 1, bias=False)
        self._gate_skip_init = None if gate_skip_init is None else [list(map(float, gate_skip_init))]
        res_width = self.base_dim if residual_input == "full" else n_canon + (self.t_hi - self.t_lo)
        self.residual_net = _tower(res_width, residual_arch, activation_fn)
        self.residual_head = nn.Linear(residual_arch[-1], 1)
        self.value_net = _tower(self.base_dim, vf_arch, activation_fn)
        for module in (m for m in (self.prior_net, self.prior_head, self.prior_lon_head) if m is not None):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.register_buffer("clear_path", th.tensor(CLEAR_PATH, dtype=th.float32))
        self.noise_dim = pi_arch[-1] + gate_arch[-1] + residual_arch[-1]
        self.latent_dim_pi = self.noise_dim  # gSDE basis; the two means ride behind it
        self.latent_dim_vf = vf_arch[-1]
        self.to(device)

    def init_heads(self) -> None:
        heads = [self.gate_head, self.residual_head] + ([self.lon_head] if self.lon_mode == "residual" else [])
        for head in heads:
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        if self.gate_skip is not None:  # after SB3's orthogonal init, which would overwrite it
            with th.no_grad():
                self.gate_skip.weight.copy_(th.tensor(self._gate_skip_init))

    def _parts(self, features: th.Tensor) -> dict[str, th.Tensor]:
        n_canon = self.row_width * self.rows
        blind = features[:, : self.prior_dim].clone()
        blind[:, self.row_width:n_canon] = 0.0
        prior_latent = self.prior_net(blind)
        prior_phys = self.prior_head(prior_latent).clamp(-self.lat_scale, self.lat_scale)
        u_prior = prior_phys / self.lat_scale
        u_hold = (self.hold_gain * features[:, :1]).clamp(-1.0, 1.0)

        path = features[:, self.t_lo + 1:self.t_hi]
        gate_latent = self.gate_net(path)
        gate_clear = self.gate_head(self.gate_net(self.clear_path.expand_as(path)))
        logit = self.gate_c0 + self.gate_head(gate_latent) - gate_clear
        if self.gate_skip is not None:
            logit = logit + self.gate_skip(path - self.clear_path)
        gate = th.sigmoid(logit)
        if self.gate_deadband > 0.0:
            # The hold command tracks the ego's current position, so any gate
            # above zero still creeps toward the prior's target.  With a
            # deadband g0 the swerve is fully off for g <= g0 and exactly on
            # for a clear path: g_eff = clamp((g - g0) / (sigmoid(c0) - g0), 0, 1),
            # leaky (slope 0.05 outside [0, 1]) so a saturated gate still learns.
            top = 1.0 / (1.0 + math.exp(-self.gate_c0))
            x = (gate - self.gate_deadband) / (top - self.gate_deadband)
            inside = x.clamp(0.0, 1.0)
            gate = inside + 0.05 * (x - inside)

        # The same observation with the cars removed: neighbour rows zero, swerve path clear.
        no_cars = features.clone()
        no_cars[:, self.row_width:n_canon] = 0.0
        no_cars[:, self.t_lo + 1:self.t_hi] = self.clear_path
        if self.residual_input == "full":
            x, empty = features, no_cars
        else:
            pick = lambda f: th.cat((f[:, :n_canon], f[:, self.t_lo:self.t_hi]), dim=1)
            x, empty = pick(features), pick(no_cars)
        residual_latent = self.residual_net(x)
        d = self.residual_bound * (th.tanh(self.residual_head(residual_latent))
                                   - th.tanh(self.residual_head(self.residual_net(empty))))

        lon_latent = self.lon_net(features)
        if self.lon_mode == "residual":
            prior_lon = self.prior_lon_head(prior_latent).clamp(-self.lat_scale, self.lat_scale)
            lon_d = self.lon_residual_bound * (th.tanh(self.lon_head(lon_latent))
                                               - th.tanh(self.lon_head(self.lon_net(no_cars))))
            lon = prior_lon + lon_d
        else:
            lon_d = th.zeros_like(gate)
            lon = self.lon_head(lon_latent)
        lateral = self.lat_scale * (gate * u_prior + (1.0 - gate) * u_hold + d)
        return dict(lon_latent=lon_latent, gate_latent=gate_latent, residual_latent=residual_latent,
                    lon=lon, lon_residual=lon_d, lateral=lateral, gate=gate, residual=d, u_prior=u_prior,
                    u_hold=u_hold)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        p = self._parts(features)
        return th.cat((p["lon_latent"], p["gate_latent"], p["residual_latent"], p["lon"], p["lateral"]), dim=1)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)

    def forward(self, features: th.Tensor):
        return self.forward_actor(features), self.forward_critic(features)


class GatedResidualPolicy(ActorCriticPolicy):
    def __init__(self, *args, base_dim: int, prior_dim: int, row_width: int = 5, rows: int = 6,
                 traffic_slice: tuple[int, int] | list[int] | None = None, gate_arch: list[int] | None = None,
                 residual_arch: list[int] | None = None, hold_gain: float = 5.1 / 4.0, gate_c0: float = 3.0,
                 residual_bound: float = 0.5, lon_mode: str = "free", residual_input: str = "traffic",
                 lon_residual_bound: float = 3.0, gate_deadband: float = 0.0,
                 gate_skip_init: list[float] | None = None, **kwargs) -> None:
        self.base_dim, self.prior_dim = int(base_dim), int(prior_dim)
        self.row_width, self.rows = int(row_width), int(rows)
        self.traffic_slice = tuple(int(v) for v in (traffic_slice or (self.base_dim - 6, self.base_dim)))
        self.gate_arch = list(gate_arch or [32, 32])
        self.residual_arch = list(residual_arch or [64, 64])
        self.hold_gain, self.gate_c0, self.residual_bound = float(hold_gain), float(gate_c0), float(residual_bound)
        self.lon_mode, self.residual_input = str(lon_mode), str(residual_input)
        self.lon_residual_bound = float(lon_residual_bound)
        self.gate_deadband = float(gate_deadband)
        self.gate_skip_init = None if gate_skip_init is None else [float(v) for v in gate_skip_init]
        kwargs["features_extractor_class"] = CBFBaseFeaturesExtractor
        kwargs["features_extractor_kwargs"] = {"base_observation_dim": self.base_dim}
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        arch = self.net_arch
        pi_arch = list(arch["pi"]) if isinstance(arch, dict) else list(arch)
        vf_arch = list(arch["vf"]) if isinstance(arch, dict) else list(arch)
        low, high = float(self.action_space.low[1]), float(self.action_space.high[1])
        if abs(low + high) > 1e-6:
            raise ValueError("the lateral action box must be symmetric")
        self.mlp_extractor = _GatedResidualExtractor(
            base_dim=self.base_dim, prior_dim=self.prior_dim, row_width=self.row_width, rows=self.rows,
            traffic_slice=self.traffic_slice, pi_arch=pi_arch, vf_arch=vf_arch, gate_arch=self.gate_arch,
            residual_arch=self.residual_arch, activation_fn=self.activation_fn, lat_scale=high,
            hold_gain=self.hold_gain, gate_c0=self.gate_c0, residual_bound=self.residual_bound, device=self.device,
            lon_mode=self.lon_mode, residual_input=self.residual_input, lon_residual_bound=self.lon_residual_bound,
            gate_deadband=self.gate_deadband, gate_skip_init=self.gate_skip_init)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.mlp_extractor.init_heads()
        for parameter in self.action_net.parameters():  # the means come from the extractor
            parameter.requires_grad_(False)
        self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
                                              lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor):
        n = self.mlp_extractor.noise_dim
        noise_basis, mean_actions = latent_pi[:, :n], latent_pi[:, n:]
        if isinstance(self.action_dist, StateDependentNoiseDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std, noise_basis)
        return self.action_dist.proba_distribution(mean_actions, self.log_std)

    def lateral_parts(self, obs: th.Tensor) -> dict[str, th.Tensor]:
        """Gate, residual, prior and hold commands for diagnostics."""

        with th.no_grad():
            return self.mlp_extractor._parts(self.extract_features(obs, self.pi_features_extractor))

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(base_dim=self.base_dim, prior_dim=self.prior_dim, row_width=self.row_width, rows=self.rows,
                    traffic_slice=list(self.traffic_slice), gate_arch=self.gate_arch,
                    residual_arch=self.residual_arch, hold_gain=self.hold_gain, gate_c0=self.gate_c0,
                    residual_bound=self.residual_bound, lon_mode=self.lon_mode, residual_input=self.residual_input,
                    lon_residual_bound=self.lon_residual_bound, gate_deadband=self.gate_deadband,
                    gate_skip_init=self.gate_skip_init)
        return data


def transfer_pothole_policy(model: Any, source_state: dict[str, th.Tensor]) -> list[str]:
    """Initialise from a flat pothole policy (e.g. S_pen1).

    Its actor tower and lateral output become the frozen prior (exact width),
    its actor tower and longitudinal output also initialise the longitudinal
    tower (input columns beyond the source width zeroed), its critic the
    critic.  gSDE ``log_std`` of the longitudinal latent rows (longitudinal
    column) comes from the source; everything else keeps its init.
    """

    target = model.policy.state_dict()
    notes: list[str] = []
    lon_residual = model.policy.mlp_extractor.lon_mode == "residual"

    def put(dst: str, value: th.Tensor, widen: bool) -> None:
        want = target[dst].shape
        if value.shape != want:
            if widen and value.ndim == 2 and value.shape[0] == want[0] and value.shape[1] < want[1]:
                grown = th.zeros(want, dtype=value.dtype)
                grown[:, : value.shape[1]] = value
                notes.append(f"{dst} {tuple(value.shape)}->{tuple(want)}")
                value = grown
            else:
                raise ValueError(f"cannot transfer {dst}: {tuple(value.shape)} vs {tuple(want)}")
        target[dst] = value.clone()

    for key, value in source_state.items():
        if key.startswith("mlp_extractor.policy_net."):
            rest = key[len("mlp_extractor.policy_net."):]
            put("mlp_extractor.lon_net." + rest, value, widen=True)
            put("mlp_extractor.prior_net." + rest, value, widen=False)
        elif key.startswith("mlp_extractor.value_net.") or key.startswith("value_net."):
            put(key, value, widen=True)
        elif key in ("action_net.weight", "action_net.bias"):
            leaf = key.split(".")[-1]
            if lon_residual:  # S_pen1's a_x is the frozen prior; the residual head stays near zero
                put(f"mlp_extractor.prior_lon_head.{leaf}", value[:1], widen=False)
            else:
                put(f"mlp_extractor.lon_head.{leaf}", value[:1], widen=False)
            put(f"mlp_extractor.prior_head.{leaf}", value[1:2], widen=False)
        elif key == "log_std":
            grown = target["log_std"].clone()
            rows = min(value.shape[0], model.policy.mlp_extractor.lon_head.in_features)
            grown[:rows, 0] = value[:rows, 0]
            target["log_std"] = grown
    model.policy.load_state_dict(target)
    return notes
