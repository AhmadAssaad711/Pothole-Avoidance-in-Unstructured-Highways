# Pothole avoidance in lane-free traffic

A reinforcement-learning driver that steers around potholes, slows for the ones it cannot avoid, and
shares a highway without lanes with other cars.

**Project page:** https://ahmadassaad711.github.io/Pothole-Avoidance-in-Unstructured-Highways/
(clips and figures of the final policy).

> **Source repository.** This repository is a standalone copy of the pothole code, released together with
> the paper. Development happens in the lab repository
> [AhmadAssaad711/agv_Unstructured_Labs](https://github.com/AhmadAssaad711/agv_Unstructured_Labs)
> (`research/safe-rl/safeRL_workspace/`), which holds the full commit history, the experiment logs and
> later updates. This copy was taken from its `master` at commit `93274f6`, keeping only the pothole code
> and the files it imports; its history starts at that snapshot.

## Abstract

A pothole on a busy road poses a trade-off: steering around it means moving into space that another car
may be about to use. We study this trade-off on a lane-free highway, where vehicles may take any lateral
position. The ego car follows kinematic-bicycle dynamics and is driven by a policy trained with PPO. The
policy sees the potholes ahead (position, size, orientation and severity) and its five nearest vehicles,
and it outputs an acceleration and a target lateral position. Damage is computed per wheel from the length
each tyre travels inside a pothole, and grows linearly with severity and with the square of speed.

We first train a pothole policy on an empty road (stage 1, `S_pen1`) and then extend it to traffic with a
gated-residual architecture (stage 2). The lateral command is
`u = g * u_pothole + (1 - g) * u_hold + d`. The frozen pothole steering `u_pothole` passes through a learned
gate `g` that reads only the cars on the swerve path and can close when one is there. The residual `d` adds
the steering responses to traffic and is exactly zero on a road without other cars, so there the steering
is the pothole policy's own. The surrounding drivers see the potholes and slow down for them. No safety
filter acts on the traffic interaction at deployment.

## Layout

| Path | Contents |
| --- | --- |
| [`src/saferl/potholes/`](src/saferl/potholes/) | Pothole geometry and exact per-wheel contact, scenario pools, task wrappers and reward, pothole-aware traffic, the gated-residual policy (`gated_residual.py`) |
| [`laneless highway env/`](laneless%20highway%20env/) | The `lane-free-v0` simulator: 380 m ring road, lane-free car-following traffic, kinematic-bicycle ego (a highway-env extension; highway-env itself is unmodified) |
| [`notebooks/lanelessKaralakou.ipynb`](notebooks/lanelessKaralakou.ipynb) | Simulator and reward configuration; its definition cells are executed by `saferl.potholes.runtime` |
| [`configs/potholes/`](configs/potholes/) | Protocols: `S_pen1` (stage 1); `A_plain`, `A_gres`, `A_gres_x2`, `A_gres_x4` (stage 2). `A_gres_x2` is the final policy |
| [`scripts/training/`](scripts/training/) | `run_pothole_ppo.py` (one arm and seed), `run_pothole_study.py` (arm x seed matrix) |
| [`scripts/evaluation/`](scripts/evaluation/) | `evaluate_pothole_policies.py` (validation selection, held-out test), `stress_pothole_decisions.py` (hand-built scenes) |
| [`scripts/analysis/`](scripts/analysis/), [`scripts/figures/`](scripts/figures/) | Gate and residual analysis, scenario figures, paper figures and tables |
| [`scripts/rendering/`](scripts/rendering/) | `render_pothole_episode.py` (one route), `render_website_media.py` (every website clip) |
| [`scripts/common/`](scripts/common/) | Shared PPO variant (`LatentActionPPO`), action units and environment helpers |
| [`website/`](website/) | Project page (`index.html`, clips in `media/`, figures in `figures/`); the same files are served from the `gh-pages` branch |
| [`docs/`](docs/) | Experiment logs (`experiments/pothole_*.md`) and the method draft (`paper/pothole_method.tex`) |
| [`tests/`](tests/) | Contact geometry, checkpoint selection, environment protocol, gated-residual policy |

The Python package is named `saferl` because the trained checkpoints store that module path; renaming it
would stop them loading.

## Install

Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q tests          # 50 tests
```

## Final policy

`configs/potholes/A_gres_x2.json` (stage 2, pothole damage weighted x2), initialised from `S_pen1` seed 0 at
1.05M steps. Checkpoints are chosen on the validation pool before testing: seed 0 at 450k steps, seed 1
450k, seed 2 525k, seed 3 600k, seed 4 600k. Most website clips use seed 3 (each clip names its seed).
Closing the gate for a blocked swerve path is learned reliably by seeds 3 and 4 only.

Runs, checkpoints, logs and plots are written to `artifacts/`, which is not versioned.

## Reproduce

Run from the repository root. Training refuses a dirty work tree; commit first (or pass `--allow-dirty`
for a smoke run).

```bash
# Stage 1: pothole policy on an empty road (5 seeds), then validation-based checkpoint selection
python -m scripts.training.run_pothole_ppo --arm full --seed 0 --protocol configs/potholes/S_pen1.json \
    --output-root artifacts/potholes/sev_v1/S_pen1 --run-name run_pothole_full_s0
python -m scripts.evaluation.evaluate_pothole_policies --mode validation --study-dir artifacts/potholes/sev_v1/S_pen1

# Stage 2: gated residual in traffic, initialised from S_pen1 seed 0 (1.05M steps)
python -m scripts.training.run_pothole_ppo --arm full --seed 3 --protocol configs/potholes/A_gres_x2.json \
    --output-root artifacts/potholes/arch_v1/A_gres_x2 --run-name run_pothole_full_s3 \
    --init-from artifacts/potholes/sev_v1/S_pen1/run_pothole_full_s0/checkpoints/model_1050000.zip
python -m scripts.evaluation.evaluate_pothole_policies --mode validation --study-dir artifacts/potholes/arch_v1/A_gres_x2
python -m scripts.evaluation.evaluate_pothole_policies --mode test --study-dir artifacts/potholes/arch_v1/A_gres_x2 \
    --checkpoint selected --output-dir artifacts/potholes/arch_v1/test_A_gres_x2

# Hand-built scenes, figures and the website clips
python -m scripts.evaluation.stress_pothole_decisions --run artifacts/potholes/arch_v1/A_gres_x2/run_pothole_full_s3 \
    --checkpoint model_0600000.zip --case transition_high --label s3 --output-dir artifacts/potholes/stress_final
python -m scripts.analysis.fig_stress_gate --cases transition_high clearing_high handover_high
python -m scripts.analysis.fig_gate_contrast
python -m scripts.rendering.render_website_media
```

Test on the empty road with `--task-override` set to the no-traffic task (see `NO_TRAFFIC` in
`scripts/rendering/render_website_media.py`).
