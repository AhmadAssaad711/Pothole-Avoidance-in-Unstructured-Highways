"""Asymmetric actor-critic: the critic sees privileged trailing features the actor does not.

The pothole observation is ``canonical | slots | [corridor] | CBF context``.
With ``critic_extra_dims = k`` the actor reads the first ``actor_dim`` features
(canonical + slots) and the critic the first ``actor_dim + k`` (adding, e.g.,
the corridor block).  The deployed policy therefore depends on the actor
features only; the extra features shape learning through the value baseline.
"""

from __future__ import annotations

from typing import Any

import torch as th
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

from scripts.common.projected_ppo_cbf import CBFBaseFeaturesExtractor


class _TwoInputMlpExtractor(nn.Module):
    """MlpExtractor with separate input widths for the actor and critic towers."""

    def __init__(self, pi_dim: int, vf_dim: int, pi_arch: list[int], vf_arch: list[int],
                 activation_fn: type[nn.Module], device: Any) -> None:
        super().__init__()

        def tower(width: int, arch: list[int]) -> nn.Sequential:
            layers: list[nn.Module] = []
            for size in arch:
                layers += [nn.Linear(width, size), activation_fn()]
                width = size
            return nn.Sequential(*layers)

        self.policy_net = tower(pi_dim, pi_arch).to(device)
        self.value_net = tower(vf_dim, vf_arch).to(device)
        self.latent_dim_pi = pi_arch[-1] if pi_arch else pi_dim
        self.latent_dim_vf = vf_arch[-1] if vf_arch else vf_dim

    def forward(self, features):
        pi_features, vf_features = features
        return self.forward_actor(pi_features), self.forward_critic(vf_features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class AsymmetricCriticPolicy(ActorCriticPolicy):
    """Actor on the first ``actor_dim`` features, critic on ``actor_dim + critic_extra_dims``."""

    def __init__(self, *args, actor_dim: int, critic_extra_dims: int, **kwargs) -> None:
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(actor_dim) + int(critic_extra_dims)
        if int(critic_extra_dims) <= 0:
            raise ValueError("critic_extra_dims must be positive")
        kwargs["share_features_extractor"] = False
        kwargs["features_extractor_class"] = CBFBaseFeaturesExtractor
        kwargs["features_extractor_kwargs"] = {"base_observation_dim": self.actor_dim}
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        # Replace the critic's extractor (built by the base class with the actor width).
        self.vf_features_extractor = CBFBaseFeaturesExtractor(self.observation_space,
                                                              base_observation_dim=self.critic_dim)
        arch = self.net_arch
        pi_arch = list(arch["pi"]) if isinstance(arch, dict) else list(arch)
        vf_arch = list(arch["vf"]) if isinstance(arch, dict) else list(arch)
        self.mlp_extractor = _TwoInputMlpExtractor(self.actor_dim, self.critic_dim, pi_arch, vf_arch,
                                                   self.activation_fn, self.device)
