"""GatedResidualPolicy: on a road without cars the learned lateral parts cannot act."""

import numpy as np
import torch as th
from gymnasium import spaces

from saferl.potholes.gated_residual import CLEAR_PATH, GatedResidualPolicy


def _policy():
    base = 93
    obs_space = spaces.Box(-np.inf, np.inf, (base + 10,), np.float32)
    act_space = spaces.Box(-3.0, 3.0, (2,), np.float32)
    return GatedResidualPolicy(obs_space, act_space, lambda _: 3e-4, base_dim=base, prior_dim=87,
                               net_arch={"pi": [16, 8], "vf": [16, 8]}, use_sde=True, gate_c0=2.0)


def _empty_road_obs(n, rng):
    obs = rng.normal(size=(n, 103)).astype(np.float32)
    obs[:, 5:30] = 0.0  # no neighbours
    obs[:, 88:93] = CLEAR_PATH  # nothing on the swerve path (feature 87, swerve_needed, is free)
    return th.as_tensor(obs)


def test_gate_and_residual_are_inert_without_cars():
    th.manual_seed(0)
    policy = _policy()
    with th.no_grad():  # arbitrary learned weights
        for module in (policy.mlp_extractor.gate_net, policy.mlp_extractor.gate_head,
                       policy.mlp_extractor.residual_net, policy.mlp_extractor.residual_head):
            for p in module.parameters():
                p.normal_(0.0, 0.3)
    obs = _empty_road_obs(64, np.random.default_rng(0))
    parts = policy.lateral_parts(obs)
    assert th.allclose(parts["gate"], th.sigmoid(th.tensor(2.0)))
    assert th.count_nonzero(parts["residual"]) == 0
    busy = obs.clone()
    busy[:, 5:30] = 0.5
    busy[:, 88:93] = th.tensor([1.0, 0.1, 0.2, 0.5, 0.5])
    busy_parts = policy.lateral_parts(busy)
    assert busy_parts["residual"].abs().min() > 0
    assert not th.allclose(busy_parts["gate"], parts["gate"])


def test_prior_is_frozen_and_means_compose():
    policy = _policy()
    assert not any(p.requires_grad for p in policy.mlp_extractor.prior_net.parameters())
    assert all(id(p) not in {id(q) for g in policy.optimizer.param_groups for q in g["params"]}
               for p in policy.mlp_extractor.prior_net.parameters())
    obs = _empty_road_obs(8, np.random.default_rng(1))
    parts = policy.lateral_parts(obs)
    mean = policy.get_distribution(obs).distribution.mean.detach()
    g = parts["gate"]
    want = 3.0 * (g * parts["u_prior"] + (1 - g) * parts["u_hold"] + parts["residual"])
    assert th.allclose(mean[:, 1:2], want, atol=1e-6)


def test_full_residual_policy_is_the_prior_without_cars():
    th.manual_seed(1)
    base = 93
    policy = GatedResidualPolicy(spaces.Box(-np.inf, np.inf, (base + 10,), np.float32),
                                 spaces.Box(-3.0, 3.0, (2,), np.float32), lambda _: 3e-4, base_dim=base, prior_dim=87,
                                 net_arch={"pi": [16, 8], "vf": [16, 8]}, use_sde=True, lon_mode="residual",
                                 residual_input="full")
    ex = policy.mlp_extractor
    with th.no_grad():
        for module in (ex.lon_net, ex.lon_head, ex.residual_net, ex.residual_head, ex.gate_net, ex.gate_head):
            for p in module.parameters():
                p.normal_(0.0, 0.3)
    obs = _empty_road_obs(32, np.random.default_rng(2))
    parts = policy.lateral_parts(obs)
    assert th.count_nonzero(parts["lon_residual"]) == 0 and th.count_nonzero(parts["residual"]) == 0
    blind = obs[:, :87].clone()
    blind[:, 5:30] = 0.0
    with th.no_grad():
        prior_lon = ex.prior_lon_head(ex.prior_net(blind)).clamp(-3, 3)
    assert th.allclose(policy.get_distribution(obs).distribution.mean[:, :1], prior_lon, atol=1e-6)
    busy = obs.clone()
    busy[:, 5:30] = 0.4
    assert policy.lateral_parts(busy)["lon_residual"].abs().min() > 0


def test_gate_deadband_is_exactly_on_when_clear_and_off_below_the_band():
    th.manual_seed(2)
    base = 93
    policy = GatedResidualPolicy(spaces.Box(-np.inf, np.inf, (base + 10,), np.float32),
                                 spaces.Box(-3.0, 3.0, (2,), np.float32), lambda _: 3e-4, base_dim=base, prior_dim=87,
                                 net_arch={"pi": [16, 8], "vf": [16, 8]}, use_sde=True, gate_c0=3.5,
                                 gate_deadband=0.3)
    ex = policy.mlp_extractor
    with th.no_grad():
        for module in (ex.gate_net, ex.gate_head, ex.residual_net, ex.residual_head):
            for p in module.parameters():
                p.normal_(0.0, 0.3)
    obs = _empty_road_obs(32, np.random.default_rng(3))
    parts = policy.lateral_parts(obs)
    assert th.allclose(parts["gate"], th.ones_like(parts["gate"]))
    mean = policy.get_distribution(obs).distribution.mean.detach()
    assert th.allclose(mean[:, 1:2], 3.0 * parts["u_prior"], atol=1e-6)
    busy = obs.clone()
    busy[:, 88:93] = th.tensor([1.0, 0.1, 0.2, 0.5, 0.5])
    with th.no_grad():  # a gate head that pushes the raw gate below the band on this path
        clear = th.as_tensor(CLEAR_PATH).float().unsqueeze(0)
        direction = ex.gate_net(busy[:1, 88:93]) - ex.gate_net(clear)
        ex.gate_head.weight.copy_(-50.0 * direction / direction.pow(2).sum())
    g = policy.lateral_parts(busy)["gate"]
    with th.no_grad():
        raw = th.sigmoid(3.5 + ex.gate_head(ex.gate_net(busy[:, 88:93]))
                         - ex.gate_head(ex.gate_net(th.as_tensor(CLEAR_PATH).float().expand(32, 5))))
    blocked = raw <= 0.3
    assert blocked.any()
    assert (g[blocked] <= 0.0).all() and (g[blocked] > -0.03).all()  # off, up to the 0.05 leak


def test_gate_skip_prior_closes_for_a_car_alongside_and_is_inert_when_clear():
    th.manual_seed(4)
    base = 93
    policy = GatedResidualPolicy(spaces.Box(-np.inf, np.inf, (base + 10,), np.float32),
                                 spaces.Box(-3.0, 3.0, (2,), np.float32), lambda _: 3e-4, base_dim=base, prior_dim=87,
                                 net_arch={"pi": [16, 8], "vf": [16, 8]}, use_sde=True, gate_c0=3.5,
                                 gate_deadband=0.3, gate_skip_init=[-10.0, 6.0, 6.0, -3.0, -3.0])
    assert policy.mlp_extractor.gate_skip.weight.requires_grad
    obs = _empty_road_obs(16, np.random.default_rng(5))
    assert th.allclose(policy.lateral_parts(obs)["gate"], th.ones(16, 1))  # clear path: untouched
    busy = obs.clone()
    busy[:, 88:93] = th.tensor([1.0, 1.0, 1.0, 0.0, 0.0])  # a car alongside, nothing else
    assert (policy.lateral_parts(busy)["gate"] <= 0.0).all()  # below the deadband: swerve off
    far = obs.clone()
    far[:, 88:93] = th.tensor([0.0, 0.9, 1.0, 0.0, 0.0])  # a car well ahead on the path
    assert (policy.lateral_parts(far)["gate"] > 0.8).all()
