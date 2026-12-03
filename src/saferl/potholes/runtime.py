"""Resolve the canonical notebook contract for the pothole study.

The notebook namespace (reward wrapper, ``ENV_CONFIG``, ``REWARD_CONFIG``,
action-box and CBF constants) is loaded exactly the way the PPO progression
runner loads it, then the traffic-free derivation is applied.  Nothing is
redeclared: action bounds, frequencies and the speed target are read back
from the resolved dictionaries and validated here.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

from .config import resolve_reference_speed, traffic_free_env_config


CANONICAL_PHYSICS_HZ = 100
CANONICAL_POLICY_HZ = 20


@dataclass
class PotholeRuntime:
    namespace: dict[str, Any]
    env_config: dict[str, Any]
    reward_config: dict[str, Any]
    project_root: Path
    notebook_path: Path

    @property
    def reference_speed_mps(self) -> float:
        return resolve_reference_speed(self.reward_config, self.env_config)

    @property
    def action_bounds(self) -> dict[str, float]:
        bounds = self.env_config["bounds"]
        return {key: float(bounds[key]) for key in ("ax_min", "ax_max", "ay_min", "ay_max")}

    def notebook_sha256(self) -> str:
        return hashlib.sha256(self.notebook_path.read_bytes()).hexdigest()

    def contract(self) -> dict[str, Any]:
        cfg = self.env_config
        physics = float(cfg["simulation_frequency"])
        policy = float(cfg["policy_frequency"])
        return {
            "physics_hz": physics,
            "policy_hz": policy,
            "physics_frames_per_policy_action": int(round(physics / policy)),
            "dt_s": float(cfg["dt"]),
            "action_bounds_mps2": self.action_bounds,
            "reference_speed_mps": self.reference_speed_mps,
            "road_length_m": float(cfg["road_length"]),
            "road_width_m": float(cfg["road_width"]),
            "vehicles_count": int(cfg["vehicles_count"]),
            "neighbors_count": int(cfg["neighbors_count"]),
            "ego_boundary_force": bool(cfg.get("ego_boundary_force", True)),
            "cbf": "disabled (no projection, no substep filter)",
        }


def load_pothole_runtime(
    project_root: Path | None = None,
    *,
    physics_hz: int | None = None,
    quiet: bool = True,
) -> PotholeRuntime:
    """Load the notebook definitions and derive the traffic-free config.

    ``physics_hz`` is only for the physics-resolution convergence check; the
    study itself always runs the canonical 100 Hz / 20 Hz contract.
    """

    import contextlib
    import io

    import scripts.training.run_cbf_filter_ablation as protocol
    from scripts.training.train_safety_potential_variants import MTM_CONGESTED_UNCERTAIN_UPDATES

    root = protocol.find_project_root(project_root or Path.cwd())
    notebook_path = root / "notebooks" / "lanelessKaralakou.ipynb"
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream) if quiet else contextlib.nullcontext():
        namespace = protocol.bootstrap_notebook_namespace(root)
        protocol.exec_required_notebook_cells(notebook_path, namespace)
    canonical = copy.deepcopy(namespace["ENV_CONFIG"])
    # Same MTM defaults the progression runner applies (missing keys only), so
    # adding traffic later changes vehicles_count alone.
    _set_missing(canonical, copy.deepcopy(MTM_CONGESTED_UNCERTAIN_UPDATES))
    env_config = traffic_free_env_config(canonical)
    if physics_hz is not None:
        env_config["simulation_frequency"] = int(physics_hz)
        env_config["dt"] = 1.0 / float(physics_hz)
    reward_config = protocol.make_base_reward_config(namespace)
    runtime = PotholeRuntime(namespace, env_config, reward_config, root, notebook_path)
    contract = runtime.contract()
    if physics_hz is None and (
        contract["physics_hz"] != CANONICAL_PHYSICS_HZ or contract["policy_hz"] != CANONICAL_POLICY_HZ
    ):
        raise RuntimeError(f"canonical timing changed: {contract}")
    bounds = runtime.action_bounds
    if (tuple(namespace["CBF_AX_BOUNDS"]) != (bounds["ax_min"], bounds["ax_max"])
            or tuple(namespace["CBF_AY_BOUNDS"]) != (bounds["ay_min"], bounds["ay_max"])):
        raise RuntimeError("physical action box disagrees with the simulator bounds")
    return runtime


def _set_missing(base: dict[str, Any], defaults: dict[str, Any]) -> None:
    for key, value in defaults.items():
        if key not in base:
            base[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(base[key], dict):
            _set_missing(base[key], value)
