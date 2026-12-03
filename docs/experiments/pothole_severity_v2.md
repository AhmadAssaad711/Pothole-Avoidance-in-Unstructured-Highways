# pothole_severity_v2: avoid when possible, severity-aware crossing when not

Status: **study_v2b complete** (held-out results in section 6). study_v2 is kept as a documented failure. Protocol frozen in `configs/pothole_severity_v2.json` before any v2 training.
Branch `PotholesIC2AI`. The v1 study and its results are in `pothole_severity_v1.md`.

## 1. Why a second layout distribution

The v1 held-out study found no robust severity-dependent crossing and no bypass gain over highway-only
driving. Looking at the v1 *training* distribution (4,000 sampled episodes) showed why the intended
behaviour was barely rewarded:

| v1 family | share | potholes | what the ego has to do |
|---|---|---|---|
| clean | 0.10 | 0 | nothing |
| easy_bypass | 0.25 | 1 small (median area 0.9 m², 1.1 m lateral) | a ~0.5 m sidestep, or accept a cheap one-wheel hit |
| constrained_bypass | 0.20 | ~3 | thread a corridor whose centre slack is 0.2–0.6 m (median 0.39 m) |
| forced_contact | 0.19 | 1 trench | slow down by severity, **the only family where speed is the lever** |
| multiple | 0.26 | 2–3 small, scattered | small sidesteps |

So avoidable potholes were mostly cheap to hit, the one demanding bypass was needle-threading, and only
about one episode in five contained an unavoidable hazard, with one decision per episode.

## 2. The v2 distribution (`ScenarioSpace.v2`)

Every hazard **event** is one of two kinds, decided geometrically, and all potholes of an event share one
severity:

* **avoidable**: a contact-free corridor with at least 0.6 m of body-centre slack exists.
  * *patch*: one large pothole (2–4 m wide, 1.2–2.8 m long, rotated ±0.3 rad) centred within 0.3 m of the
    ego's starting line, so driving straight hits it;
  * *gate*: damaged surface across the road except one corridor (centre slack 0.6–2.0 m) whose centre is
    at least 1 m from the starting line, so a contact-free pass needs a deliberate lateral move.
* **unavoidable**: a road-spanning band (one ellipse wider than the road, 1–3 m long, ±0.15 rad), as in
  v1's forced-contact trench. Crossing speed is the only lever.

| v2 family | training share | content |
|---|---|---|
| clean | 0.05 | no potholes (clean-road control) |
| avoidable_patch | 0.10 | one patch |
| avoidable_gate | 0.15 | one gate |
| unavoidable_band | 0.15 | one band |
| route | 0.55 | 2–3 events ≥ 55 m apart, **at least one avoidable and one unavoidable**, one severity per event |

Hazards lie 50–280 m after the start (v1: 120–250 m); the route is 340 m with a 750-step limit, as in v1.
The observation has K = 4 pothole slots (v1: 3), so the current event and the next always fit.
Evaluation pools keep matched low / medium / high variants (all events of a layout at one level).
`scripts/reporting/plot_pothole_layouts.py` draws v1 and v2 layouts side by side
(`artifacts/potholes/layouts/layouts_v1_v2.png`).

## 3. Does the reward ask for the intended behaviour? (scripted scoring, before training)

`artifacts/potholes/scripted_scoring_v2dist`: 8 diagnostic layouts per family × 3 severities, scripted
maneuvers including `bypass_brake:<v>` (bypass where a corridor exists, otherwise brake to v). Gain over
holding speed on the time-budget objective, λ_D = 240:

| family | low | medium | high |
|---|---|---|---|
| avoidable_patch | bypass +56 | bypass +106 | bypass +207 |
| avoidable_gate | bypass +34 | bypass +75 | bypass +156 |
| unavoidable_band | hold 16 m/s (brake 14: −0.2) | brake to 10 m/s, +9.8 | brake to 4 m/s, +67 |
| route | bypass, hold through band, +55 | bypass + brake to 10, +126 | bypass + brake to 4, +317 |

Bypass is optimal on every avoidable layout at every severity, the best unavoidable crossing speed falls
with severity, and waiting is last or near-last everywhere. λ_D therefore stays at the v1 value 240.
The medium-severity band gain (+9.8) is the weakest signal in the design.

## 4. Protocol (unchanged from v1 except where noted)

Four arms (highway-only, severity-blind, speed-neutral, full), 3 seeds, **500k steps** (v1 300k; 7 of 12
v1 selected checkpoints were at 275k–300k), checkpoints every 25k, `Q0_current_aligned` PPO with separate
actor/critic gradient clipping, boundary failure −500, γ 0.98, validation-only checkpoint selection
(argmax mean `return_budget`, ties to the later checkpoint), held-out test with 30 base layouts per
family, every arm scored with the full modeled-damage formula. Evaluation and the report group
encounters by **event kind** (`event_kind` column), so route events are analysed with their own kind.

## 5. Commands

```bash
cd research/safe-rl/safeRL_workspace
python -m scripts.evaluation.score_pothole_scripted_maneuvers --output-dir artifacts/potholes/scripted_scoring_v2dist \
    --protocol configs/pothole_severity_v2.json --combined --pool diagnostic --layouts-per-family 8 --workers 10 \
    --lambdas 0 60 120 180 240 360
python -m scripts.training.run_pothole_study --output-root artifacts/potholes/study_v2 \
    --protocol configs/pothole_severity_v2.json --max-parallel 12
python -m scripts.evaluation.evaluate_pothole_policies --mode validation --study-dir artifacts/potholes/study_v2
python -m scripts.evaluation.evaluate_pothole_policies --mode test --study-dir artifacts/potholes/study_v2 \
    --output-dir artifacts/potholes/study_v2/eval_test
python -m scripts.evaluation.evaluate_pothole_policies --mode diagnostic --study-dir artifacts/potholes/study_v2 \
    --output-dir artifacts/potholes/study_v2/eval_diag
python -m scripts.reporting.build_pothole_report --study-dir artifacts/potholes/study_v2 \
    --test-dir artifacts/potholes/study_v2/eval_test --diagnostic-dir artifacts/potholes/study_v2/eval_diag \
    --output-dir artifacts/potholes/study_v2/report
```

## 6. Results

### 6.1 study_v2 (lambda 240, no stall rule): policies learn to wait

Several damage-priced runs learned to **stop in front of unavoidable bands and wait for the time limit**
(full s0: 0% of lone-band training episodes completed, deterministic policy at standstill 40-55 m before the
band at every severity). Cause: the highway reward `0.4 / (0.4 + |v - 16|/16 + 0.65 |y - y_c|/W)` still pays
0.29 per step at standstill, so waiting is a decent policy; timeout episodes returned 234 against 170 for
completed ones. A longer horizon (pilot_v2g, gamma 0.99 / 0.995) made it worse (65-73% timeouts at 300k).

### 6.2 Stall failure and the damage weight (pilots)

* **Stall failure** (`TaskConfig.stall_window_s` 10 s, `stall_min_progress_m` 30 m, penalty -500, every arm):
  stopping on the highway is a failure. Scripted check (1,326 episodes): `wait` always stalls; no brake or
  bypass maneuver (including 2 m/s band crossings) does. Pilot_v2b: timeouts fell from 25-56% to 0-6%.
* **lambda_D** (pilot_v2b_lambda, full arm, 2 seeds, deterministic final checkpoint, 6 validation layouts per
  family): lambda 240 and 120 crossed high-severity bands *faster* than low (+0.7 to +3.0 m/s) with stalling and
  20-25 m/s cruising; **lambda 60** was the only weight where both seeds crossed high slower than low
  (-1.5 m/s, 12/12 pairs each), with 92-100% completion. Frozen: `configs/pothole_severity_v2b.json`.

Why braking needs a large weight: the tracking term has a cusp at the target speed (reward 1.00 at 16 m/s,
0.62 at 12, 0.35 at 4), so the first m/s of slowdown is the most expensive. From the scripted runs, slowing to
12 m/s for a band costs ~15.5 budget points; the damage weight at which that pays is 300 (low), 150 (medium),
75 (high). Bypassing costs ~0.5 points for ~0.44 damage avoided, so it pays at any weight.

### 6.3 study_v2b held-out test (lambda 60, stall rule; 3 seeds x 4 arms, 4,680 episodes)

Tables: `artifacts/potholes/study_v2b/report/tables/*.md`; figures: `.../report/figures/`.

| Arm | Completion | Damage / episode | Avoidable contact | Band entry speed low / med / high (m/s) | Paired high - low (m/s) | Seeds with high slower |
|---|---|---|---|---|---|---|
| Highway-only | 1.000 | 0.516 | 0.63 | 16.0 / 16.0 / 16.0 | 0 | - |
| Severity-blind | 0.985 | 0.487 +- 0.045 | 0.61 | 16.3 / 16.3 / 16.3 | 0 | - |
| Speed-neutral | 0.985 | 0.489 +- 0.024 | 0.60 | 16.5 / 16.2 / 15.8 | -0.7 +- 1.4 | 2 / 3 |
| Full | 1.000 | 0.482 +- 0.098 | 0.61 | 16.1 / 15.5 / 14.5 | **-1.6 +- 1.0** | **3 / 3 (68/68 pairs each)** |

* **Severity-dependent crossing speed: robust in direction, small in size.** Every full-arm seed enters the
  high-severity band slower than the matched low-severity band on all 68 held-out pairs (seed means -2.0,
  -0.5, -2.4 m/s). The speed-neutral control is inconsistent (one seed +0.8). The size (~10% of cruise) is far
  below the scripted optimum at larger weights (brake to ~4 m/s); at lambda 60 the scripted optimum is to hold
  speed, so the learned slowdown exceeds what the time-budget objective strictly rewards.
* **Avoidance not learned.** Avoidable-pothole contact is 0.60-0.61 for every pothole-aware arm against 0.63 for
  highway-only, although bypassing is nearly free. Damage reductions (~7%) are within the seed spread.
* **Driving quality.** Completion 95-100%, no timeouts; one stall seed (severity-blind s2, 4.6%) and one
  off-road seed (speed-neutral s1, 4.4%). Full s0 weaves (mean |a_y| 2.4 m/s^2, jerk 26 m/s^3).
* On the lambda-60 time-budget objective highway-only scores highest (729 vs 664-702): at this weight
  potholes cost too little to pay for the extra steering and speed changes.

Open problems: (1) the size of the slowdown, which the cusp-shaped tracking reward suppresses; (2) avoidance,
which the reward already favours, so the bottleneck is learning (observation or credit assignment).
