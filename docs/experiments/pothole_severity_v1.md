# Traffic-free severity-aware pothole PPO (pothole_severity_v1)

Question: on the laneless highway with no surrounding traffic, how does
pothole severity change the choice between bypassing a pothole and slowing
down to cross it, and does pricing severity and crossing speed in the reward
produce that behaviour?

**Status (2026-11-16): main comparison complete (4 arms x 3 seeds x 300k
steps, commit `f7cb77f`, clean tree); results are preliminary.** At this
budget no arm learns a severity-dependent crossing speed that holds across
seeds. The full formulation's seeds end in three different places (brake to
~5 m/s, hold ~16 m/s, speed through at ~24 m/s); its paired high - low entry
speed is +1.95, -0.23 and -1.91 m/s (mean -0.07 +- 1.94). Removing the speed
term (speed-neutral) removes braking, as designed: it is the most damaging
arm (0.222 +- 0.020 per episode vs 0.183 for highway-only). The lowest
damage comes from single seeds of the full (0.127) and severity-blind
(0.117) arms that slow for trenches, at under 1 s extra travel time.
Bypassing did not improve on the highway-only policy. Section 6 has the
numbers; `artifacts/potholes/study_v1/report/` has every table and figure.

## 1. Set-up (what was reused, what is new)

**Reused unchanged.** `lane-free-v0` (`laneless highway env/lane_free_env.py`),
the canonical notebook configuration (`ENV_CONFIG`, `REWARD_CONFIG`, loaded by
marker exactly as `run_ppo_cbf_progression` loads it), the notebook
`KaralakouRewardWrapper` with the canonical previous-executed-action
observation (`scripts/common/ppo_observation_variants.py`), the nominal
physical-action adapter `CBFContextPhysicalActionWrapper` with
`project_inputs=False` (actuator box only; the CBF is bypassed, not merely
reported as zero), `LatentActionPPO` with the context-ignoring MLP policy
(`pi`/`vf` = [256, 128], tanh), and the `Q0_current_aligned` PPO
hyper-parameters (lr 3e-4, global rollout 1,000, batch 100, 10 epochs,
gamma 0.98, GAE 0.95, clip 0.2, entropy 0.01). One pilot-driven change to the
learner, applied to every arm: the existing `LatentActionPPO`
`separate_grad_clip` option is on (section 5).

**Resolved contract** (read from the resolved config, asserted at start-up
by `saferl.potholes.runtime`): physics 100 Hz (dt 0.01 s), policy 20 Hz,
5 physics frames per action; physical action box a_x, a_y in [-3, 3] m/s^2,
normalised to the simulator with the existing sign-dependent map; ego speed
target 16 m/s (also v_ref); road 380 m x 10.2 m ring; `ego_boundary_force`
false. The executed physical acceleration is logged per step
(`pothole_executed_ax_mps2`, `pothole_executed_ay_mps2`, and the adapter's
`executed_phys`) and per physics frame in traces.

**Traffic-free.** `vehicles_count = 1`; the pothole task wrapper asserts after
every reset and step that the ego is the only vehicle. `neighbors_count`
stays 5 so the canonical 32D features keep their layout (neighbour rows are
zero padding); adding traffic later changes `vehicles_count` alone, and the
MTM defaults the progression runner applies are already in the resolved
config.

**New, opt-in** (`src/saferl/potholes/`, tests in
`tests/unit/test_pothole_contact.py` and `tests/protocol/test_pothole_env.py`):

* `lane_free_env.set_ego_substep_observer` - the physics-substep hook. With
  no observer the step loop is unchanged; ego-only scenes skip the traffic
  model and pair search (2x faster, identical integration).
* Swept wheel contact and the modeled-damage proxy.
* Scenario families, pools and severity variants.
* The four arms, pothole observation slots and the fixed-distance task.

**Existing pothole code.** The ROS message `pothole_interfaces/Pothole.msg`
supplied the parameterisation (id, centre, two semi-axes, yaw, severity),
kept here. The orchestrator's `anomaly_env.Pothole` registers a binary
body-box `hit`, and its `pothole_avoidance` skill encodes the brake-to-a-
crossing-speed versus swerve choice. Neither has swept wheel contact or a
speed-dependent cost, so both are new here.

## 2. Wheel contact and modeled damage

**Ego pose.** The simulator ego is a translating, axis-aligned box: positions
integrate `x += vx dt + a dt^2/2`, collision boxes are axis-aligned, and
`vehicle.heading = atan2(vy, vx)` is set for graphics only. The wheel model
therefore uses a road-aligned body (heading 0) during lateral motion.

**Wheels.** Four wheel-centre points: front axle +1.20 m, rear axle -1.20 m
(2.40 m wheelbase, 0.55 m overhangs) and a 1.50 m track, i.e. city-car
proportions matching the 3.5 m x 1.8 m simulator body. These are separate
from the body dimensions and from the 3.6 m x 1.8 m CBF reference vehicle. A
wheel contacts a pothole when its centre is inside the ellipse; tyre width is
not modelled.

**Swept contact.** In every physics frame each wheel sweeps the straight
segment between its start and end positions; the fraction `f_ijk` of the
segment inside pothole j (an exact quadratic interval) is the fraction of the
frame in contact. The chord ignores the within-frame parabola, which deviates
by at most a dt^2/8 < 4e-5 m. A continuous overlap is one entry however many
frames it spans; each entry records wheel id, pothole id, entry and exit time
and position, entry speed, overlap time and distance, and per-model cost.

**Damage.**
`dD_t = sum_k dt_k sum_ij f_ijk sigma_j (v_ik / v_ref)^2` with
`v_ik = |wheel displacement| / dt` and `v_ref` = 16 m/s, the resolved cruise
target. It is called *modeled damage* everywhere. A steady crossing of chord
L costs `sigma L v / v_ref^2`: proportional to speed. Scenario potholes are
pairwise disjoint (checked at generation).

**Checks** (`scripts.evaluation.check_pothole_contact_model`, report
`artifacts/potholes/contact_checks_v1.json`; all pass): pothole between the
tracks gives no contact; a one-side hit gives separate front-left then
rear-left entries 0.150 s apart at 16 m/s (wheelbase / v) with overlap
2a/v; glancing pass overlap equals the analytic chord to 1e-15 s; a 6 cm
pothole crossed inside one frame (both endpoints outside) gives one entry
with overlap 2r/v; a 45-degree rotated ellipse matches the analytic and a
brute-force sampled chord; clean road gives zero; a 61-frame overlap is one
entry; doubling severity doubles cost exactly; doubling steady speed doubles
the full cost (ratio 2.000) and leaves the speed-neutral cost unchanged
(1.000). Physics resolution: an identical scripted, braking (non-steady)
crossing of a high-severity trench at 100 Hz and at 500 Hz agrees to
2.9e-6 relative in total contact time and 2.7e-6 in modeled damage
(tolerance 1%), with the same four entries.

## 3. Observation, reward and arms

**Observation** (56D learned = 32D canonical + 3 slots x 8): per slot
`present, (near-edge x - front-axle x)/80 m (clipped to [-1, 1]),
(centre y - ego y)/5.1 m, semi-major/2 m, semi-minor/2 m, sin 2theta,
cos 2theta, severity/2`. The doubled angle is used because an ellipse is
unchanged by a half turn; semi-axes are canonicalised (major first, theta in
[0, pi)). A pothole is visible from 80 m ahead of the front axle until the
rear axle passes its far edge; slots are sorted by near-edge distance, then
|lateral offset|, then id; padding is all zeros. The CBF context the adapter
appends is sliced off by the policy as in every nominal run. The protocol
tests check finite observations of the declared shape after reset and step
for every arm.

**Preview.** 80 m covers braking from 16.5 m/s to 2 m/s at the scripted
2.5 m/s^2 comfort rate (53.7 m) plus margin, and a 3 m lateral move at 3 m/s^2
(about 2 s, 33 m). The scripted brake-and-cross controller starts braking
inside the preview on every layout, and the bypass controller reaches its
corridor before every pothole (zero contacts on all constrained layouts).

**Task.** Start at x = 10 m; finish 340 m ahead (x = 350 m, before the 380 m
seam); hazards between 120 m and 250 m from the start, leaving at least 85 m
to recover speed; 750 policy steps (37.5 s) time limit. Progress is the
unwrapped body progress accumulated per physics frame. Status is one of
`completed`, `timeout`, `boundary_failure` (the body was clamped at a road
edge in any physics frame), logged explicitly.

**Highway reward (identical for every arm).** The notebook reward: with no
traffic the lateral target is the road centre, the speed target 16 m/s and
cf = 0, so `r = 0.4 / (0.4 + cx + 0.65 cy) + 0.05 clip(progress/2 m, 0, 1.25)
- 0.02 tanh(|jerk|/10)`. It is positive on every step, which has two
consequences handled here:

* completion and timeout end the episode as *truncations* (SB3 bootstraps
  the final value). A terminal finish would make finishing a loss and teach
  stopping short of the line; the road in fact continues.
* boundary failure is a true termination. Its penalty is -500 (frozen after
  the pilots; it was the reward's -2.5 collision penalty, which made leaving
  the road cheaper than crossing a severe trench - section 5). No timeout
  penalty is used (0.0).

Training reward `r_t = r_highway,t + r_terminal,t - lambda_D C_arm,t`.

**Pre-training scoring** (`scripts.evaluation.score_pothole_scripted_maneuvers`,
`artifacts/potholes/scripted_scoring_v2`, 13 diagnostic-pool families x
severities, 10 layouts each, 10 maneuvers): on clean roads hold-speed scores
376 per episode; waiting for the timeout scores 224 and is last in every
family x severity under the episode total, the discounted return and the time
budget. Because the route length is fixed, the plain undiscounted episode
total *rewards slowness*: crossing the forced trench at 2 m/s scores 370.8
against 358.4 for holding speed, only because it takes 148 more steps. That
total is therefore not used for selection; the time-budget return
(below) is.

**lambda_D.** The pre-training rule picked 120: the smallest grid value at
which, under the learner's own objective (discounted return from preview
onset, gamma 0.98), the per-layout optimal scripted crossing speed on
forced-contact layouts has median >= 14 m/s at low severity and <= 6 m/s at
high severity, waiting is last everywhere, and bypassing is optimal on
constrained and multiple layouts (medians 16 / 14 / 4 m/s). On the
time-budget scale, however, the best scripted crossing of a high-severity
trench beats holding speed by only ~4 points of ~600 at 120, and four pilots
showed no severity response. The frozen value is the next grid value,
**240** (`configs/pothole_severity_v1.json`), where the scripted time-budget
optimum is low: hold 16 m/s, medium ~12 m/s, high 6-8 m/s, with a ~37-point
gain over holding at high severity; under the discounted objective it is
14 / 4 / 2 m/s. On easy layouts the scripted optimum is to bypass at every
severity at 240 under the time budget; under the discounted objective a
low-severity pothole is driven through.

| Arm | Pothole input | Training cost |
|---|---|---|
| highway_only | every slot masked (zeros) | none |
| severity_blind | geometry; severity feature fixed to medium | `dt f 1.0 (v/v_ref)^2` |
| speed_neutral | geometry + true severity | `dt f sigma (v/v_ref)` |
| full | geometry + true severity | `dt f sigma (v/v_ref)^2` |

All arms use lambda_D = 240 (where a cost exists; it also enters every
arm's evaluation and selection objective), boundary penalty -500, separate
gradient clipping, the same 56D observation
width, network, PPO settings, budget, scenario distributions and seeds. Every
arm is evaluated with the full modeled-damage formula; training returns are
reported separately and are not comparable across arms.

## 4. Scenarios, pools and evaluation protocol

Families (`saferl.potholes.scenarios`; every layout is a pure function of
pool, family and index):

* **clean** - no pothole.
* **easy_bypass** - one pothole (semi-axes 0.45-0.9 x 0.3-0.6 m, any
  orientation) on an initial wheel track with ample room.
* **constrained_bypass** - a row of two or three axis-aligned potholes
  covering the reachable wheel band except one corridor whose centre slack is
  0.2-0.6 m; the ego starts at least 1.5 m from the corridor centre. Exactly
  one contact-free corridor is verified.
* **forced_contact** - a SYNTHETIC road-spanning trench: one ellipse with a
  6.5 m lateral semi-axis (wider than the reachable wheel band
  [0.15, 10.05] m), 0.5-1.0 m long, rotated up to 0.15 rad. Contact is
  geometrically unavoidable (the ellipse spans the band, so every wheel path
  crosses it); this is checked per layout.
* **multiple** - two or three disjoint potholes at least 25 m apart, one on
  an initial wheel track.

Initial ego state: x = 10 m, y in [2.5, 7.7] m, v in [13.5, 16.5] m/s,
v_y = 0 - identical across arms and severity variants of one layout.
Severity variants: low / medium / high = 0.5 / 1.0 / 2.0 on every pothole of
a layout. Training draws the family (clean 0.10, easy 0.25, constrained
0.20, forced 0.20, multiple 0.25) and each pothole's severity uniformly from
the three levels, from the `train` pool only. Validation (6 layouts per
family), test (30 per family) and diagnostic (3 per family) pools are
disjoint seed streams. Evaluation is deterministic, with episode seeds set by
the scenario index only.

**Checkpoint selection (predeclared, validation only, every arm).** The
checkpoint (every 25k steps, plus step 0) with the highest mean validation
`return_budget`: `r_highway + r_terminal - 240 x full modeled damage` summed
over the fixed 750-step budget, where the steps left after a completed route
earn the ideal clean-road cruise reward (1.02) and a boundary failure
forfeits them. Ties go to the later checkpoint.

**Encounters.** A pothole is *reached* when the front axle reaches its near
edge; only reached potholes enter contact-rate denominators, and the never-
reached count is reported (`tables/encounter_denominators.csv`). Approach
speed is the body speed when the front axle is 30 m upstream of the near
edge; first-entry speed is the wheel speed at the first wheel entry
(conditional on contact).

## 5. Pilots and pilot-driven protocol changes

All pilots train the full arm, seed 0, and are validated on the validation
pool (6 layouts per family, 78 episodes per checkpoint). Outputs:
`artifacts/potholes/pilot_v1` ... `pilot_v5`.

| Round | Setting | What validation showed | Consequence |
|---|---|---|---|
| 1 | lambda 120, gamma 0.98, 100k | 100% completion; partial bypassing (easy contacts 3/6) and steering to the shorter trench edge; no slowing; speed drift to 18.7 m/s | budget too short? horizon too short? |
| 2 | lambda 120, gamma 0.98 / 0.99 / 0.995, 200k | forced damage per unit severity within 6% across severities in every run; gamma 0.99/0.995 lose completion (0.85-0.97) | gamma alone does not help; scripted analysis shows the time-budget landscape is flat at 120 |
| 3 | lambda 240 / 480, gamma 0.98 / 0.99, 200k, plus highway-only | damage arms enter the trench *faster* (up to 26 m/s at 480); update logs show critic gradient norm 10-67 against a shared 0.5 clip, policy std rising 1.0 -> 1.27 (highway-only: 1.0 -> 0.57) | **separate actor/critic clipping** for every arm |
| 4 | separate clip; lambda 120 / 240 / 480 | damage arms now learn to slow (entry ~11 m/s) but 37-53% boundary failures at 240 | a -2.5 boundary failure plus ~50 lost value is cheaper than lambda x damage of a severe trench: **boundary penalty -500** |
| 5 | separate clip, penalty -500 (-250 at lambda 120); lambda 240 gamma 0.98 / 0.99; lambda 120 | lambda 240, gamma 0.98: from 140k strong braking for the trench with 95-100% completion (entry 3-10 m/s); gamma 0.99 still 24-31% boundary failures; lambda 120 hardly brakes | **freeze lambda 240, gamma 0.98** |

A reward check ran alongside round 4: on validation trench layouts under
the lambda 240 training reward, braking to 8 m/s scores 19.3 against 15.6
for holding speed at high severity (discounted from 4 s before the crossing)
and 28.0 against 33.2 at low severity, so the reward orders the maneuvers
as intended.

Round 5 also exposed the result the main comparison must test: the lambda
240 pilot's braking is *ordered the wrong way* - low-severity trenches are
entered slower than high-severity ones (160k: 4.3 / 6.4 / 10.3 m/s). A
counterfactual probe on the 160k policy (same layouts, only the observed
severity feature changed) shows the mapping is learned from the feature:
observing 0.25 gives a 7 m/s approach and a 4 m/s entry whatever the true
severity, observing 1.0 gives 11 m/s and 10 m/s.

## 6. Results (held-out test pool)

Deterministic selected checkpoints; 30 base layouts per family (clean 30
episodes; other families x low/medium/high = 360), 390 episodes per policy,
4,680 in all. Selected checkpoints (steps): highway-only 275k/175k/250k,
severity-blind 275k/275k/300k, speed-neutral **0** (untrained; no trained
checkpoint beat it on validation)/275k/100k, full 225k/300k/300k. The
trace/contact-log check passes on all 468 diagnostic episodes (1,012 wheel
entries). Tables: `report/tables/*.md`; figures: `report/figures/fig1-4`.

**Overall (mean +- sd over 3 seeds; fractions of started episodes)**

| Arm | Completion | Timeout | Boundary | Damage / episode | Damage / completed | Damage / km | Contacted / reached | Mean speed (m/s) | Travel time (s) | RMS jerk (m/s^3) |
|---|---|---|---|---|---|---|---|---|---|---|
| Highway-only | 1.000 +- 0.000 | 0 | 0 | 0.183 +- 0.000 | 0.183 | 0.537 | 0.419 | 15.98 | 21.30 | 2.4 |
| Severity-blind | 0.992 +- 0.013 | 0.003 | 0.005 | 0.156 +- 0.049 | 0.157 | 0.461 | 0.423 | 15.82 | 21.57 | 8.0 |
| Speed-neutral | 0.997 +- 0.006 | 0 | 0.003 | 0.222 +- 0.020 | 0.222 | 0.652 | 0.510 | 16.36 | 20.98 | 4.9 |
| Full | 0.979 +- 0.033 | 0.020 | 0.001 | 0.166 +- 0.048 | 0.170 | 0.494 | 0.465 | 15.65 | 21.69 | 4.9 |

Per-seed rows are in `report/tables/overall.md`.

**Q1 - forced contact, high vs low severity.** Paired high - low first-entry
speed on the 30 completed forced pairs per seed: full +1.95 (s0: 4.3 -> 6.2
m/s, i.e. high entered *faster*), -0.23 (s1: 16.3 -> 16.1), -1.91 (s2: 25.0
-> 23.0); mean -0.07 +- 1.94 m/s. Severity-blind is 0.00 by construction
(it cannot see severity) at seed-specific speeds of 13.5, 9.4 and 23.9 m/s.
Speed-neutral: +0.01, -0.00, +0.46 at 14.9, 27.2 and 18.2 m/s. Within a seed
the full arm's ordering is consistent across layouts (all 30 pairs share a
sign), but it differs between seeds, so the claim "the full policy enters
high-severity potholes slower" is **not supported** at 300k steps. The
forced-trench damage of full seed 0 (0.27 at high severity vs 0.74 for
highway-only) shows the braking does reduce damage when it is learned.

**Q2 - bypassable layouts.** Contact rate (contacted / reached) on easy
layouts: highway-only 0.30, severity-blind 0.40, speed-neutral 0.59-0.63,
full 0.49 / 0.42 / 0.40 (low / medium / high); on constrained layouts all
arms are at 0.32-0.40. The pothole-aware arms do not bypass more than the
highway-only policy (whose 30% contact comes from its usual line), so this
question's answer is **no** at this budget. Cruise speed and completion are
preserved except full seed 1, which times out on 21 of 90 constrained
layouts (it creeps up to the corridor).

**Q3 - where damage reduction comes from.** Contacts do not fall (contacted
fraction 0.42-0.51 for every arm). The reductions come from slower
crossings: full s0 (0.127, +0.8 s travel time) and severity-blind s0/s1
(0.142, 0.117; +0.5/+0.8 s) brake for forced and other contacts. Full s1's
0.152 includes 5.9% timeouts; on completed routes it is 0.162. Faster
crossings raise damage: speed-neutral s1 (27 m/s entries, 19.6 s travel
time) has 0.242. Damage vs travel time: `report/figures/fig4_tradeoff.png`.

**Q4 - clean roads.** Every arm completes every clean route. Highway-only
and full track 16 m/s within 0.03-0.22 m/s with 0-0.3 braking events per
route. Failures: speed-neutral s0 is the untrained step-0 policy (1.2 m/s
cruise error, 23.0 s travel time); speed-neutral s1 and severity-blind s1
are jerky (15 braking events and 33-42 lateral events per clean route).

**Q5 - robustness.** Holds across seeds: the clean-road control and
completion (>= 0.94 everywhere), the highway-only policy's behaviour
(identical across seeds), and speed-neutral never braking for potholes.
Preliminary or not supported: any severity-dependent crossing speed, any
bypass improvement, and the ranking of the pothole-aware arms by damage
(their seed spread, 0.05 per episode, exceeds the differences between
them).

**Interpretation and next steps.** The pilots and the main runs show PPO
at 300k steps with a 2.5 s discount horizon finds braking for an
unavoidable trench in some seeds, but the mapping from the severity feature
to braking is unstable (and in two seeds inverted). Candidate next steps,
none run: a longer budget (the selected checkpoints of 7 of 12 runs are
at 275k-300k, so curves had not flattened), more forced-contact and
severity-varied episodes per batch, a curriculum, or a severity-conditioned
critic. Each needs the same matched treatment across arms.



## 7. Reproduction

All commands run from `research/safe-rl/safeRL_workspace` with the shared
environment (`..\..\..\.venv\Scripts\python.exe`, written `python` below).

```powershell
# contract tests and pre-training checks
python -m pytest -q tests/unit/test_pothole_contact.py tests/protocol/test_pothole_env.py
python -m scripts.evaluation.check_pothole_contact_model --output artifacts/potholes/contact_checks_v1.json
python -m scripts.evaluation.score_pothole_scripted_maneuvers --output-dir artifacts/potholes/scripted_scoring_v2 --workers 10

# smoke (exploratory) and pilots (round 5 shown; earlier rounds in section 5)
python -m scripts.training.run_pothole_ppo --arm full --seed 0 --output-root artifacts/potholes/smoke_v1 --run-name run_smoke_full_s0 --timesteps 4000 --checkpoint-freq 2000 --allow-dirty
python -m scripts.training.run_pothole_ppo --arm full --seed 0 --output-root artifacts/potholes/pilot_v5 --run-name run_full_l240_b500_g0.98 --timesteps 200000 --checkpoint-freq 20000 --separate-grad-clip --damage-weight 240 --boundary-penalty -500 --gamma 0.98
python -m scripts.evaluation.evaluate_pothole_policies --mode validation --study-dir artifacts/potholes/pilot_v5 --workers 15

# main comparison (4 arms x 3 seeds; re-running resumes / skips)
python -m scripts.training.run_pothole_study --output-root artifacts/potholes/study_v1 --seeds 0 1 2 --max-parallel 12
python -m scripts.evaluation.evaluate_pothole_policies --mode validation --study-dir artifacts/potholes/study_v1 --workers 14
python -m scripts.evaluation.evaluate_pothole_policies --mode test --study-dir artifacts/potholes/study_v1 --output-dir artifacts/potholes/study_v1/eval_test --workers 14
python -m scripts.evaluation.evaluate_pothole_policies --mode diagnostic --study-dir artifacts/potholes/study_v1 --output-dir artifacts/potholes/study_v1/eval_diag --workers 14
python -m scripts.ops.check_pothole_artifacts --eval-dir artifacts/potholes/study_v1/eval_diag
python -m scripts.reporting.build_pothole_report --study-dir artifacts/potholes/study_v1 --test-dir artifacts/potholes/study_v1/eval_test --diagnostic-dir artifacts/potholes/study_v1/eval_diag --output-dir artifacts/potholes/study_v1/report

# resume one interrupted run
python -m scripts.training.run_pothole_ppo --resume artifacts/potholes/study_v1/run_pothole_full_s1
```

`artifacts/` is git-ignored; every run directory holds its own `config.json`,
`manifest.json` (git commit, dirty state, notebook and module hashes,
versions, segments, timesteps, runtime, model checksum), `notes.md`,
checkpoints, `training_episodes.csv` and SB3 update logs. The held-out
evaluation directories hold `scenario_manifest.json` (every pothole's
geometry and severity and every initial state), so the same cases can be
replayed with surrounding traffic by changing `vehicles_count`.
