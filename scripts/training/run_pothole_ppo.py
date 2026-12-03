"""Train one arm / seed of the traffic-free severity-aware pothole PPO study.

The learner is the nominal PPO stack of the laneless experiment
(``LatentActionPPO`` with the context-ignoring MLP policy, the
``Q0_current_aligned`` hyper-parameters, physical acceleration actions and the
CBF disabled).  Only the observation (K pothole slots appended), the scenario
distribution and the arm's damage cost differ from ``ppo_nominal``.

Every run directory is self-contained::

    <output-root>/<run-name>/
        config.json  manifest.json  notes.md  model.zip
        checkpoints/model_<steps>.zip     (fixed-interval checkpoints)
        training_episodes.csv            (one row per finished training episode;
                                          after a resume keep, per segment, rows
                                          below the next segment's start step)
        sb3/progress.csv                 (PPO update statistics)
        monitor/segment_<k>/worker_<i>.monitor.csv
        evaluation/                      (filled by the evaluator)

Resume an interrupted run with ``--resume <run-dir>``: the latest checkpoint
is loaded and training continues to the recorded budget.  The scenario
stream after a resume restarts from the resume segment's seed, so a resumed
run is not bit-identical to an uninterrupted one; the manifest records every
segment.

Example (one full-formulation run, 300k steps, seed 0)::

    python -m scripts.training.run_pothole_ppo --arm full --seed 0 \
        --output-root artifacts/potholes/study_v1
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from saferl.artifacts import validate_manifest, write_json_atomic  # noqa: E402
from saferl.potholes import ARMS, PotholeExperimentConfig  # noqa: E402
from saferl.potholes.config import TaskConfig  # noqa: E402
from saferl.potholes.env import make_pothole_env  # noqa: E402
from saferl.potholes.provenance import (  # noqa: E402
    environment_versions,
    file_sha256,
    git_provenance,
    module_hashes,
)
from saferl.potholes.runtime import load_pothole_runtime  # noqa: E402

DEFAULT_PROTOCOL = WORKSPACE / "configs" / "pothole_severity_v1.json"
EPISODE_COLUMNS = (
    "segment", "num_timesteps", "worker", "episode_return", "episode_length", "status", "family",
    "modeled_damage", "training_cost", "wheel_entries", "progress_m",
)


def load_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("damage_weight", "timesteps", "checkpoint_freq", "n_envs", "ppo_config", "task"):
        if key not in protocol:
            raise ValueError(f"protocol {path} is missing {key!r}")
    return protocol


def experiment_from_protocol(protocol: dict[str, Any], damage_weight: float) -> PotholeExperimentConfig:
    """The experiment a protocol describes.

    Protocols without a ``scenarios`` / ``observation`` block (v1) resolve to
    the v1 layout distribution and the default K = 3 observation.
    """

    from saferl.potholes.config import PotholeObservationConfig
    from saferl.potholes.scenarios import ScenarioSpace

    task = TaskConfig(**protocol["task"])
    scenarios = dict(protocol.get("scenarios", {}))
    distribution = scenarios.pop("distribution", "v1")
    if distribution == "v2":
        space = ScenarioSpace.v2(**scenarios)
    elif distribution == "v3":
        space = ScenarioSpace.v3(**scenarios)
    elif distribution == "v1" and not scenarios:
        space = ScenarioSpace()
    else:
        raise ValueError(f"unsupported scenarios block {protocol.get('scenarios')!r}")
    observation = PotholeObservationConfig(**protocol.get("observation", {}))
    damage = dict(protocol.get("damage", {}))
    exponent = float(damage.pop("speed_exponent", 2.0))
    contact = float(damage.pop("contact_weight", 0.0))
    if damage:
        raise ValueError(f"unsupported damage block keys {sorted(damage)}")
    shaping = dict(protocol.get("shaping", {}))
    shaping_kwargs = {f"avoidance_shaping_{key}": shaping.pop(key)
                      for key in ("mode", "weight", "horizon_m", "margin_m", "gamma") if key in shaping}
    if shaping:
        raise ValueError(f"unsupported shaping block keys {sorted(shaping)}")
    return PotholeExperimentConfig(task=task, observation=observation, scenario_space=space,
                                   damage_weight=float(damage_weight), damage_speed_exponent=exponent,
                                   contact_cost_weight=contact, **shaping_kwargs)


REWARD_OVERRIDE_KEYS = ("reward_mode", "epsilon_r", "wx", "wy", "jerk_penalty_weight", "progress_reward_weight")


def reward_config_from_protocol(base: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    """The notebook reward config plus the protocol's ``reward_overrides``.

    Protocols without the block (v1, v2, v2b) get the notebook reward
    unchanged.  Overrides apply to every arm, so arms stay matched.
    """

    config = copy.deepcopy(dict(base))
    for key, value in dict(protocol.get("reward_overrides", {})).items():
        if key not in REWARD_OVERRIDE_KEYS:
            raise ValueError(f"unsupported reward override {key!r}")
        config[key] = value
    return config


# Opt-in PPO keys absent from the named configurations (absent -> SB3 default:
# no gSDE, no KL early stop), with their casts.
OPTIONAL_PPO_KEYS = {"use_sde": bool, "sde_sample_freq": int, "target_kl": float}


def resolved_ppo_config(name: str, n_envs: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The named nominal PPO configuration plus explicit, recorded overrides."""

    from scripts.training.run_nominal_ppo_parameter_pilot import PPO_CONFIGS

    config = copy.deepcopy(PPO_CONFIGS[name])
    for key, value in (overrides or {}).items():
        if key in OPTIONAL_PPO_KEYS:  # opt-in keys the named configs do not carry
            config[key] = OPTIONAL_PPO_KEYS[key](value)
            continue
        if key not in config:
            raise ValueError(f"unknown PPO override {key!r}")
        config[key] = type(config[key])(value)
    config["overrides"] = dict(overrides or {})
    global_rollout = int(config["n_steps"])
    if global_rollout % n_envs:
        raise ValueError("the global rollout must divide across n_envs")
    config["global_rollout_steps"] = global_rollout
    config["n_steps"] = global_rollout // n_envs
    config["n_envs"] = int(n_envs)
    config["name"] = name
    return config


class CheckpointAndEpisodeLogger(BaseCallback):
    """Fixed-interval checkpoints plus one CSV row per finished episode."""

    def __init__(self, run_dir: Path, freq: int, n_envs: int, segment: int = 0) -> None:
        super().__init__(verbose=0)
        self.segment = int(segment)
        self.run_dir = Path(run_dir)
        self.freq = int(freq)
        self.n_envs = int(n_envs)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.episodes_path = self.run_dir / "training_episodes.csv"
        self._next = None

    def _save(self) -> None:
        path = self.checkpoint_dir / f"model_{self.num_timesteps:07d}.zip"
        self.model.save(str(path))
        write_json_atomic(
            self.run_dir / "progress.json",
            {"num_timesteps": int(self.num_timesteps), "latest_checkpoint": path.name,
             "updated_utc": datetime.now(timezone.utc).isoformat()},
        )

    def _on_training_start(self) -> None:
        done = int(self.model.num_timesteps)
        self._next = (done // self.freq + 1) * self.freq
        if done == 0:
            self._save()
        if not self.episodes_path.exists():
            with self.episodes_path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(EPISODE_COLUMNS)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        rows = []
        for worker, (done, info) in enumerate(zip(dones, infos)):
            if not done or "episode" not in info:
                continue
            rows.append(
                (
                    self.segment, int(self.num_timesteps), worker, float(info["episode"]["r"]), int(info["episode"]["l"]),
                    info.get("pothole_status", ""), info.get("pothole_scenario_family", ""),
                    float(info.get("pothole_episode_modeled_damage", np.nan)),
                    float(info.get("pothole_episode_training_cost", np.nan)),
                    int(info.get("pothole_episode_wheel_entries", -1)),
                    float(info.get("pothole_progress_m", np.nan)),
                )
            )
        if rows:
            with self.episodes_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows(rows)
        if self.num_timesteps >= self._next:
            self._save()
            self._next += self.freq
        return True


class ScenarioCurriculum(BaseCallback):
    """Moves the training scenario space from an easy mix to the protocol's.

    Protocol block ``curriculum``: ``easy`` (v3 scenario overrides on top of
    the protocol's ``scenarios``), ``hold_fraction`` (train on ``easy`` until
    this fraction of the budget) and ``final_fraction`` (linear blend until
    here, then the protocol's space).  Applied at every rollout start, from
    ``num_timesteps``, so a resumed run continues the same schedule.
    Validation and test pools are unaffected.
    """

    def __init__(self, vec_env, protocol: dict[str, Any], total: int) -> None:
        super().__init__(verbose=0)
        from saferl.potholes.env import find_task_wrapper
        from saferl.potholes.scenarios import ScenarioSpace

        block = dict(protocol["curriculum"])
        scenarios = dict(protocol.get("scenarios", {}))
        if scenarios.pop("distribution", None) != "v3":
            raise ValueError("the scenario curriculum is defined for the v3 distribution")
        self.final = ScenarioSpace.v3(**scenarios)
        self.easy = ScenarioSpace.v3(**{**scenarios, **dict(block["easy"])})
        self.hold = float(block.get("hold_fraction", 0.3))
        self.end = float(block.get("final_fraction", 0.7))
        if not 0.0 <= self.hold < self.end <= 1.0:
            raise ValueError("curriculum needs 0 <= hold_fraction < final_fraction <= 1")
        self.total = int(total)
        self.tasks = [find_task_wrapper(env) for env in vec_env.envs]
        self.t = None

    def _apply(self) -> None:
        from saferl.potholes.scenarios import interpolate_space

        frac = self.model.num_timesteps / self.total
        t = min(max((frac - self.hold) / (self.end - self.hold), 0.0), 1.0)
        if t != self.t:
            space = interpolate_space(self.easy, self.final, t)
            for task in self.tasks:
                task.training_space = space
            self.t = t

    def _on_training_start(self) -> None:
        self._apply()

    def _on_rollout_start(self) -> None:
        self._apply()

    def _on_step(self) -> bool:
        return True


def make_vec_env(runtime, experiment, arm: str, n_envs: int, seed: int, monitor_dir: Path) -> DummyVecEnv:
    def factory(rank: int):
        def _make():
            return make_pothole_env(
                runtime.namespace, env_config=runtime.env_config, reward_config=runtime.reward_config,
                experiment=experiment, arm=arm, monitor_path=monitor_dir / f"worker_{rank}.monitor.csv",
            )
        return _make

    vec = DummyVecEnv([factory(rank) for rank in range(n_envs)])
    vec.seed(int(seed))
    return vec


def build_model(vec_env, ppo: dict[str, Any], seed: int, device: str, base_dim: int,
                algorithm_options: dict[str, Any] | None = None):
    from scripts.common.projected_ppo_cbf import LatentActionPPO, context_ignoring_policy_kwargs

    network = {
        "net_arch": {"pi": [256, 128], "vf": [256, 128]},
        "activation_fn": th.nn.Tanh,
        "ortho_init": True,
        "log_std_init": float(ppo["log_std_init"]),
    }
    # Opt-in asymmetric critic: the last ``critic_extra_dims`` features of the
    # base observation (e.g. the corridor block) reach the critic only.
    critic_extra = int((algorithm_options or {}).get("critic_extra_dims", 0))
    gated = (algorithm_options or {}).get("gated_swerve")
    if gated:
        # Gate tower reads the trailing corridor + traffic blocks of the base observation.
        from saferl.potholes.gated import GatedSwervePolicy

        width = int(gated["gate_width"])
        policy: Any = GatedSwervePolicy
        policy_kwargs = {**network, "base_dim": base_dim, "gate_slice": [base_dim - width, base_dim],
                         "gate_arch": list(gated.get("gate_arch", [32, 32])),
                         "gate_init": float(gated.get("gate_init", 0.95))}
    elif (algorithm_options or {}).get("gated_residual") is not None:
        # Frozen pothole-steering prior + traffic-only gate + zero-on-empty-road residual.
        from saferl.potholes.gated_residual import GatedResidualPolicy

        options = dict(algorithm_options["gated_residual"])
        policy = GatedResidualPolicy
        policy_kwargs = {**network, "base_dim": base_dim, **options}
    elif critic_extra:
        from saferl.potholes.asymmetric import AsymmetricCriticPolicy

        policy: Any = AsymmetricCriticPolicy
        policy_kwargs = {**network, "actor_dim": base_dim - critic_extra, "critic_extra_dims": critic_extra}
    else:
        policy = "MlpPolicy"
        policy_kwargs = context_ignoring_policy_kwargs(base_observation_dim=base_dim, policy_kwargs=network)
    return LatentActionPPO(
        policy,
        vec_env,
        policy_kwargs=policy_kwargs,
        learning_rate=float(ppo["learning_rate"]),
        n_steps=int(ppo["n_steps"]),
        batch_size=int(ppo["batch_size"]),
        n_epochs=int(ppo["n_epochs"]),
        gamma=float(ppo["gamma"]),
        gae_lambda=float(ppo["gae_lambda"]),
        clip_range=float(ppo["clip_range"]),
        clip_range_vf=None,
        normalize_advantage=True,
        ent_coef=float(ppo["ent_coef"]),
        vf_coef=float(ppo["vf_coef"]),
        max_grad_norm=float(ppo["max_grad_norm"]),
        use_sde=bool(ppo.get("use_sde", False)),
        sde_sample_freq=int(ppo.get("sde_sample_freq", -1)),
        target_kl=None if ppo.get("target_kl") is None else float(ppo["target_kl"]),
        verbose=0,
        seed=int(seed),
        device=device,
        execution_mode="box",
        cbf_base_observation_dim=int(base_dim),
        cbf_max_constraints=18,
        separate_grad_clip=bool((algorithm_options or {}).get("separate_grad_clip", False)),
        value_loss_fn=str((algorithm_options or {}).get("value_loss_fn", "mse")),
    )


def latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted((run_dir / "checkpoints").glob("model_*.zip"))
    return checkpoints[-1] if checkpoints else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=sorted(ARMS))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--timesteps", type=int, default=None, help="override the protocol budget")
    parser.add_argument("--damage-weight", type=float, default=None, help="override lambda_D")
    parser.add_argument("--gamma", type=float, default=None, help="override the PPO discount (pilot only)")
    parser.add_argument("--boundary-penalty", type=float, default=None,
                        help="override the boundary-failure penalty (pilot only; recorded)")
    parser.add_argument("--separate-grad-clip", action="store_true", default=None,
                        help="clip actor and critic gradients separately (pilot override)")
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="exploratory only: run from a dirty worktree and record it")
    parser.add_argument("--resume", type=Path, default=None, help="continue an existing run directory")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="new run whose policy and value weights start from this checkpoint (.zip); "
                             "hyperparameters, reward and scenarios come from --protocol, the step counter starts at 0")
    args = parser.parse_args()

    th.set_num_threads(1)
    git = git_provenance(WORKSPACE)
    if git.get("git_dirty") and not args.allow_dirty:
        raise SystemExit(
            "refusing a serious run from a dirty worktree; commit first or pass --allow-dirty "
            f"(dirty: {git.get('git_dirty_files')})"
        )
    if git.get("git_dirty"):
        print("[pothole-ppo] WARNING: dirty worktree recorded in the manifest", flush=True)

    if args.resume is not None:
        run_dir = args.resume.resolve()
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        arm, seed = config["arm"], int(config["seed"])
        protocol = config["protocol"]
        total = int(config["timesteps"])
        if args.timesteps is not None and int(args.timesteps) != total:
            # Extend (never shrink) the run's budget; recorded in the manifest.
            if int(args.timesteps) < total:
                parser.error(f"--timesteps {args.timesteps} is below the run's budget {total}")
            manifest.setdefault("budget_extensions", []).append(
                {"from": total, "to": int(args.timesteps), "utc": datetime.now(timezone.utc).isoformat()})
            total = config["timesteps"] = int(args.timesteps)
            write_json_atomic(run_dir / "config.json", config)
            print(f"[pothole-ppo] budget extended to {total} steps", flush=True)
        damage_weight = float(config["damage_weight"])
        n_envs = int(config["ppo"]["n_envs"])
        freq = int(config["checkpoint_freq"])
    else:
        if args.arm is None or args.seed is None or args.output_root is None:
            parser.error("--arm, --seed and --output-root are required for a new run")
        protocol = load_protocol(args.protocol)
        arm, seed = args.arm, int(args.seed)
        total = int(args.timesteps if args.timesteps is not None else protocol["timesteps"])
        damage_weight = float(args.damage_weight if args.damage_weight is not None else protocol["damage_weight"])
        n_envs = int(args.n_envs if args.n_envs is not None else protocol["n_envs"])
        freq = int(args.checkpoint_freq if args.checkpoint_freq is not None else protocol["checkpoint_freq"])
        if args.boundary_penalty is not None:
            protocol = copy.deepcopy(protocol)
            protocol["task"]["boundary_failure_penalty"] = float(args.boundary_penalty)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = args.run_name or f"run_{stamp}_pothole_{arm}_s{seed}"
        run_dir = (args.output_root / run_name).resolve()
        if run_dir.exists():
            raise FileExistsError(f"refusing to reuse existing run directory: {run_dir}")
        run_dir.mkdir(parents=True)
        (run_dir / "evaluation").mkdir()

    runtime = load_pothole_runtime(WORKSPACE)
    runtime.reward_config = reward_config_from_protocol(runtime.reward_config, protocol)
    experiment = experiment_from_protocol(protocol, damage_weight)
    ppo_overrides = dict(protocol.get("ppo_overrides", {}))
    if args.resume is None and args.gamma is not None:
        ppo_overrides["gamma"] = float(args.gamma)
    if args.resume is not None:
        ppo_overrides = dict(config["ppo"].get("overrides", {}))
    ppo = resolved_ppo_config(str(protocol["ppo_config"]), n_envs, ppo_overrides)
    algorithm_options = dict(protocol.get("algorithm_options", {}))
    if args.resume is None and args.separate_grad_clip:
        algorithm_options["separate_grad_clip"] = True
    if args.resume is not None:
        algorithm_options = dict(config.get("algorithm_options", algorithm_options))
    if total % int(ppo["global_rollout_steps"]):
        raise ValueError("timesteps must be a multiple of the global rollout size")
    if freq % n_envs:
        raise ValueError("checkpoint_freq must be divisible by n_envs")

    segment = 0 if args.resume is None else len(manifest.get("segments", []))
    vec_env = make_vec_env(runtime, experiment, arm, n_envs, seed + 7919 * segment,
                           run_dir / "monitor" / f"segment_{segment}")
    from saferl.potholes.env import find_slot_wrapper

    slot = find_slot_wrapper(vec_env.envs[0])
    base_dim = int(slot.observation_space.shape[0])

    if args.resume is None:
        config = {
            "arm": arm,
            "arm_spec": ARMS[arm].as_dict(),
            "seed": seed,
            "timesteps": total,
            "damage_weight": damage_weight,
            "checkpoint_freq": freq,
            "protocol": protocol,
            "protocol_path": str(args.protocol),
            "cli_overrides": {
                k: v for k, v in {
                    "timesteps": args.timesteps, "damage_weight": args.damage_weight,
                    "n_envs": args.n_envs, "checkpoint_freq": args.checkpoint_freq, "gamma": args.gamma,
                    "separate_grad_clip": args.separate_grad_clip, "boundary_penalty": args.boundary_penalty,
                }.items() if v is not None
            },
            "init_from": None if args.init_from is None else {
                "checkpoint": str(args.init_from.resolve()), "sha256": file_sha256(args.init_from)},
            "ppo": ppo,
            "algorithm_options": algorithm_options,
            "experiment": experiment.as_dict(),
            "env_config": runtime.env_config,
            "reward_config": runtime.reward_config,
            "contract": runtime.contract(),
            "policy_observation_dim": base_dim,
            "device": args.device,
        }
        write_json_atomic(run_dir / "config.json", config)
        manifest = {
            "schema_version": 1,
            "status": "running",
            "experiment": {"id": "pothole_severity_v1", "variant": arm,
                           "entrypoint": "scripts.training.run_pothole_ppo"},
            "algorithm": {"name": "PPO", "implementation": "scripts.common.projected_ppo_cbf.LatentActionPPO",
                          "execution_mode": "box", "ppo_config": ppo,
                          "algorithm_options": algorithm_options},
            "environment_config": runtime.env_config,
            "reward_config": runtime.reward_config,
            "pothole_config": experiment.as_dict(),
            "cbf_config": {"enabled": False, "project_inputs": False, "substep_filtering": False},
            "observation_definition": {
                "canonical": "target-y vehicle table (6 rows x 5) + previous executed normalized action",
                "canonical_dim": slot.canonical_dimension,
                "pothole_slots": experiment.observation.as_dict(),
                "policy_dim": base_dim,
                "cbf_context": "appended after policy_dim and sliced off by the policy",
            },
            "seed": seed,
            "randomness": {"training_seed": seed, "worker_seed_base": seed,
                           "scenario_pool": "train", "evaluation_pools": ["validation", "test"]},
            "frequencies": {"physics_hz": 100, "policy_hz": 20, "cbf_hz": None},
            "training_steps": total,
            "training": {"timesteps": total, "n_envs": n_envs, "device": args.device},
            "evaluation_protocol": {
                "selection": protocol.get("checkpoint_selection"),
                "evaluator": "scripts.evaluation.evaluate_pothole_policies",
            },
            "git_commit": git.get("git_commit"),
            "source": {**git, "notebook_sha256": runtime.notebook_sha256(),
                       "module_hashes": module_hashes(WORKSPACE), "versions": environment_versions()},
            "model_path": "model.zip",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "segments": [],
        }
        validate_manifest(manifest)
        write_json_atomic(run_dir / "manifest.json", manifest)
        (run_dir / "notes.md").write_text(
            f"# Pothole PPO run: arm `{arm}`, seed {seed}\n\n"
            f"{ARMS[arm].purpose}.\n\nBudget {total} environment steps, lambda_D = {damage_weight}, "
            f"checkpoints every {freq} steps. lane-free-v0 with "
            f"{'no traffic' if int(protocol.get('task', {}).get('vehicles_count', 1)) == 1 else str(int(protocol['task']['vehicles_count']) - 1) + ' traffic vehicles'}"
            f", CBF disabled, nominal "
            f"PPO ({protocol['ppo_config']}). Created from commit {git.get('git_commit')}"
            f"{' (DIRTY)' if git.get('git_dirty') else ''}.\n",
            encoding="utf-8",
        )
        model = build_model(vec_env, ppo, seed, args.device, base_dim, algorithm_options)
        if args.init_from is not None:
            from scripts.common.projected_ppo_cbf import LatentActionPPO

            source = LatentActionPPO.load(str(args.init_from), device=args.device)
            state = source.policy.state_dict()
            target = model.policy.state_dict()
            widened = []
            if algorithm_options.get("gated_swerve"):
                from saferl.potholes.gated import transfer_flat_policy

                widened = transfer_flat_policy(model, state)
                state = model.policy.state_dict()
            elif algorithm_options.get("gated_residual") is not None:
                from saferl.potholes.gated_residual import transfer_pothole_policy

                widened = transfer_pothole_policy(model, state)
                state = model.policy.state_dict()
            for key, value in list(state.items()):
                want = target[key].shape
                if value.shape == want:
                    continue
                # Observation features appended at the end of the policy input
                # (e.g. the traffic block): keep the old weights, zero the new
                # input columns so the initial policy and value are unchanged.
                if value.ndim == 2 and value.shape[0] == want[0] and value.shape[1] < want[1]:
                    grown = th.zeros(want, dtype=value.dtype, device=value.device)
                    grown[:, : value.shape[1]] = value
                    state[key] = grown
                    widened.append(f"{key} {tuple(value.shape)}->{tuple(want)}")
                else:
                    raise ValueError(f"--init-from: {key} has shape {tuple(value.shape)}, model needs {tuple(want)}")
            model.policy.load_state_dict(state)
            if widened:
                print(f"[pothole-ppo] widened input layers (new columns zero): {'; '.join(widened)}", flush=True)
            print(f"[pothole-ppo] policy and value weights initialised from {args.init_from}", flush=True)
            del source
            if protocol.get("init_reset_log_std"):
                # A converged source policy has shrunk its exploration noise;
                # restore the fresh-run level so fine-tuning can explore.
                # Optional: a different level ("init_reset_log_std_value") and only
                # some action dimensions ("init_reset_log_std_dims", 0 = longitudinal,
                # 1 = lateral), keeping the source's noise on the others.
                level = float(protocol.get("init_reset_log_std_value", ppo["log_std_init"]))
                dims = protocol.get("init_reset_log_std_dims")
                with th.no_grad():
                    if dims is None:
                        model.policy.log_std.fill_(level)
                    else:
                        for d in dims:
                            model.policy.log_std[..., int(d)] = level
                print(f"[pothole-ppo] exploration log_std reset to {level}"
                      f"{'' if dims is None else f' on action dims {list(dims)}'}", flush=True)
    else:
        from scripts.common.projected_ppo_cbf import LatentActionPPO

        checkpoint = latest_checkpoint(run_dir)
        if checkpoint is None:
            raise FileNotFoundError(f"no checkpoint to resume in {run_dir}")
        model = LatentActionPPO.load(str(checkpoint), env=vec_env, device=args.device)
        print(f"[pothole-ppo] resuming {run_dir.name} from {checkpoint.name} "
              f"({model.num_timesteps} steps)", flush=True)

    model.set_logger(configure(str(run_dir / "sb3" / f"segment_{segment}"), ["csv"]))
    callback = CheckpointAndEpisodeLogger(run_dir, freq, n_envs, segment)
    callbacks = [callback]
    if protocol.get("curriculum"):
        callbacks.append(ScenarioCurriculum(vec_env, protocol, total))
    started = time.time()
    start_steps = int(model.num_timesteps)
    segment_record = {"segment": segment, "start_timesteps": start_steps,
                      "started_utc": datetime.now(timezone.utc).isoformat(),
                      "git_commit": git.get("git_commit"), "git_dirty": git.get("git_dirty")}
    manifest["status"] = "running"
    manifest.setdefault("segments", []).append(segment_record)
    write_json_atomic(run_dir / "manifest.json", manifest)
    try:
        remaining = total - start_steps
        if remaining > 0:
            model.learn(total_timesteps=remaining, callback=CallbackList(callbacks),
                        reset_num_timesteps=False, progress_bar=False)
    except BaseException as error:
        segment_record.update({"ended_utc": datetime.now(timezone.utc).isoformat(),
                               "end_timesteps": int(model.num_timesteps), "error": repr(error)})
        manifest["status"] = "interrupted"
        write_json_atomic(run_dir / "manifest.json", manifest)
        raise
    model_path = run_dir / "model.zip"
    model.save(str(model_path))
    runtime_s = time.time() - started
    segment_record.update({"ended_utc": datetime.now(timezone.utc).isoformat(),
                           "end_timesteps": int(model.num_timesteps), "runtime_s": runtime_s})
    manifest.update(
        {
            "status": "complete",
            "actual_timesteps": int(model.num_timesteps),
            "runtime_s_total": float(sum(s.get("runtime_s", 0.0) for s in manifest["segments"])),
            "artifacts": {
                "model_path": "model.zip",
                "model_sha256": file_sha256(model_path),
                "checkpoints": sorted(p.name for p in (run_dir / "checkpoints").glob("model_*.zip")),
            },
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    validate_manifest(manifest)
    write_json_atomic(run_dir / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(run_dir), "timesteps": int(model.num_timesteps),
                      "runtime_s": round(runtime_s, 1)}), flush=True)
    vec_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
