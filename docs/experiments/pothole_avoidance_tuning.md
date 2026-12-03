# Pothole avoidance: tuning log

Running log of the work to make the traffic-free laneless PPO policy **steer
around avoidable potholes** while keeping the severity-aware slowing it already
learned for unavoidable ones.  Pure RL throughout: no demonstrations, no
behaviour cloning; the policy observation stays the canonical 32 features plus
6 raw pothole slots (80 dims).  Artifacts live (git-ignored) under
`artifacts/potholes/<study>/`.

## Target

Validation pool unchanged: 10 layouts x {low, medium, high, mixed} severity.

| metric | current best (tuning_dense_v5 trial_001, 350k) | target |
|---|---|---|
| avoidable-event contact rate | 0.507 (patch 0.73, gate 0.39) | <= 0.20 |
| modeled damage / straight 16 m/s driver | 0.566 | lower than 0.566 |
| completion | 1.00 | >= 0.95 |
| mean speed | 11.9 m/s | >= 11 m/s |
| band entry-speed gap, severity 0.5 minus 2 | 7.4 m/s | >= 2 m/s |

References: the straight 16 m/s driver hits 0.54 of avoidable events.  A
scripted corridor-seeking driver hits 0.04 at 12 m/s and 0.22 at 16 m/s.

## Starting formulation (trial_001)

r_t = r_highway - lambda * [damage + mu * contact] - low-speed penalty - 500 * (off-road or stall)

* r_highway = eps / (eps + wx |v - 16|/16 + wy |y - y_target|/10.2) + 0.05 * progress - 0.02 * tanh(|jerk|/10)
  * eps = 0.4, wx = 1, wy = 0.417.
  * Without traffic, y_target is the road centre (5.1 m) and the potential-field term is 0.
* damage + mu * contact: per wheel crossing a chord of length L, sigma * L / 16 * ((v/16)^2 + mu).
  * lambda = 58.57, mu = 1.434 (damage speed exponent 3).
* Low-speed penalty: 1.292 * (1 - v/6.97) per step below 6.97 m/s.
* Minimum speed 4 m/s; 1200-step limit.

## Log

### finetune_v1: continue, credit and contact variants from the 350k checkpoint

* Settings: 3 variants x 2 seeds.
* Result: none improved avoidance (0.47-0.58).  Longer training destabilised the policy:
  * the action std collapsed from 1.0 to 0.15;
  * the approximate KL rose to 0.2-0.5;
  * the value loss reached 10-1000.
* The only checkpoint that met every target except avoidance was F3 s0 at 100k (damage 0.523).

### lateral_v1: target-lateral action (commit 91bb702)

The lateral action is now a target position across the road, tracked by a fixed PD law.

* Avoidance-only task, 300k steps: no avoidance; wheel entries flat at about 14.5 per episode.
* L_dense (trial_001 plus target action), 750k steps.
  * Best checkpoint: s0 at 100k — damage 0.481, avoidable contact 0.413 (patch 0.43, gate 0.40), 11.8 m/s, gap 4.3, completion 0.975.
  * Patches improved; gates did not.

### curriculum_v1: easy-to-final scenario-mix curriculum (commit 2f321da)

* Accel action: completion 0.85-0.9 and avoidable contact 0.46-0.55.
* Target action: best feasible checkpoint s0 at 600k — damage 0.548, avoidable contact 0.462.
* Verdict: no gain over lateral_v1.

### Reward inspection (2026-11-18)

**Analytic, per term.**

* Holding 2 m off centre for 3 s costs 10.2 / 4.1 / 2.2 at 16 / 12 / 8 m/s.
* One wheel crossing a 2 m chord at severity 1 costs 17.8 / 14.6 / 12.3 at the same speeds.
* Slowing can remove at most 1 / (1 + mu) = 41% of a crossing's cost; only avoiding removes the rest.
* The reciprocal speed term is sharp: 14 m/s already costs 0.24 per step against 1.02 at 16 m/s.

**Isolated-event sweep** (`scratchpad reward_inspect.py`).

* Setup:
  * 26 avoidable events where the road centre is blocked, from the mixed validation layouts.
  * The driver holds the centre at v, and inside a 35 m-lead window either steers a fraction alpha of the way to the nearest corridor or slows down.
  * Differences against the centre driver are reported per term, undiscounted and discounted (gamma = 0.98) from the step the variant first deviates.

| v | variant | highway | damage | total | discounted total | beats base (discounted) |
|---|---|---|---|---|---|---|
| 12 | steer 25% | -1.03 | +8.08 | +7.05 | +1.97 | 88% |
| 12 | steer 50% | -2.00 | +18.05 | +16.05 | +4.53 | 92% |
| 12 | steer 100% | -3.75 | +36.05 | +32.30 | +9.16 | 92% |
| 12 | slow to 8 | +1.78 | +7.28 | +9.06 | +3.05 | 58% |
| 16 | steer 100% | -6.89 | +44.11 | +37.23 | +14.47 | 92% |
| 16 | slow to 8 | -12.86 | +17.70 | +4.84 | +2.10 | 54% |

The 2 of 26 events where a full dodge loses (patch needing 0.31 m; one gate) are near-ties: the centre driver
only clips the pothole edge (0.6-6 damage saved against 1-6 lateral cost).

**Unavoidable bands: slowing sweep** (`reward_inspect_bands.py`).

* Setup: 20 bands per severity (low / medium / high validation layouts, first 2 bands each).
* The driver cruises at 16 m/s and holds v_slow over the same 35 m-lead window.

| severity | best v_slow under the reward | gain vs holding 16 (undiscounted / discounted) | learned entry speed (trial_001) |
|---|---|---|---|
| 0.5 | hold 16 (every slowdown loses 3-9) | 0 | 15.2 |
| 1 | 6 m/s | +13.9 / +6.0 (12 m/s: +3.3 / +1.8) | 13.3 |
| 2 | 6 m/s | +42.7 / +28.3 | 7.8 |

The reward's optimum is severity-ordered.  The learned policy matches it for low and high severity and
under-slows on medium.

**Findings.**

* The reward already ranks steering far above slowing, locally as well as over the episode:
  * the return rises roughly linearly with the fraction steered, so there is no partial-dodge valley;
  * the lateral-position term costs only 1.4-2.9 of a 9-14 discounted gain.
* The lateral term is nonetheless the one term that pulls the car back to the centre on every step:
  * training patches sit on the home line (±0.3 m), and gate corridors are at least 1 m away from it;
  * so every avoidable event requires leaving the position this term pays for.
* Training returns never improved: L_dense s0 went from -54 at the start to between -57 and -100 over 750k steps.
  * The episode-to-episode spread is about 140, set by layout difficulty, so the per-event signal of about 10 is small against it.

### nolateral_v1: remove the lateral-position term (wy = 0)

* Hypothesis: the always-on pull toward the centre holds the policy at the default position.
* Settings: trial_001 with wy = 0 and nothing else changed; target action (W0_target) and acceleration action (W0_accel); 2 seeds x 750k steps.
* Interim result, training episodes at about 500k of 750k steps:
  * wheel entries stayed at 21-23 per episode, the same as with wy = 0.417;
  * the training return did not improve;
  * with the acceleration action, 7-26% of training episodes still ended off-road at 300-500k, against 0% with the target action, so the term was also what kept that policy on the road.
* Verdict: removing the lateral term does not unlock avoidance.  This matches the sweep (the term costs only 1.4-2.9 per dodge).
* Validation, mean over 2 seeds per checkpoint:
  * W0_target: avoidable contact 0.42-0.48.  Only s0 has checkpoints meeting every target; the best is s0 at 350k (damage 0.625, avoidable contact 0.531, gap 1.3).
  * W0_accel: avoidable contact 0.51-0.56 and completion 0.38-0.81, with no feasible checkpoint.
  * The severity gap fell from 7.4 to 0-3.6 m/s.
* Verdict: rejected.  wy = 0.417 stays.

### Learning-settings diagnosis (2026-11-18)

**Hypothesis (agreed).**

* The reward is right: it ranks avoidance and severity-ordered slowing correctly (sweeps above).
* The observation is sufficient: behaviour cloning of the scripted driver reaches R² 0.975.
* What fails is PPO learning under the inherited `Q0_current_aligned` settings, which were tuned for the traffic study.

**Evidence** (L_dense s0, `sb3/segment_0/progress.csv`).

* Each update uses n_steps 250 x 4 envs = 1000 steps.
  * That is about 1.7 episodes, or 10-15 avoidable events, per update.
  * Episode-to-episode return spread is about 140, while a dodge is worth about +10 of advantage.
* The action std collapses from 0.90 to 0.59, 0.31 and 0.17 over 63k / 311k / 497k / 683k steps (ent_coef 0).
* Late updates are too large: approx KL 0.10-0.18, clip fraction about 0.40.
* gamma 0.98 gives a horizon of about 2.5 s, while a dodge starts 2-3 s before the pothole.

### ppo_v1: PPO learning settings (replaces the queued shaping_v1)

* Fixed for every variant: trial_001 reward, target-lateral action, 2 seeds x 750k steps.
* Variants:

| variant | change |
|---|---|
| P1_big | rollout 7500 steps per update (~13 episodes), batch 500, 5 epochs; total gradient steps about equal to before |
| P2_big_g099 | P1 + gamma 0.99 |
| P3_big_sde | P1 + gSDE (state-dependent exploration), resampled every 20 steps, log_std_init -2 |

* P3 measured at initialisation: effective action std about 0.6 per axis, lag-1 autocorrelation of the lateral noise 0.96.
  * So random sidesteps are held, where the earlier per-step independent noise averaged out through the PD tracker.
* Code: `run_pothole_ppo.OPTIONAL_PPO_KEYS` (use_sde, sde_sample_freq, target_kl) adds opt-in PPO overrides.

**Result (validation).**

* Variant means over seeds, 400-750k:
  * P1_big: damage 0.45-0.58, avoidable contact 0.45-0.50.
  * P2_big_g099: damage 0.56-0.80, avoidable contact 0.48-0.50.  It is slower to learn severity, with a gap of 2.8 only at 750k.
  * **P3_big_sde: damage 0.29-0.33, avoidable contact 0.40-0.45, completion 0.91-1.00, gap 3.9-5.6.**
* Checkpoint details:

| checkpoint | damage | of which avoidable / unavoidable | avoid patch / gate | band entry low / med / high | speed | done |
|---|---|---|---|---|---|---|
| trial_001 350k (previous best) | 0.566 | 0.285 / 0.281 | 0.73 / 0.39 | 15.2 / 13.3 / 7.8 | 11.9 | 1.00 |
| P1_big s0 450k | 0.445 | 0.176 / 0.269 | 0.62 / 0.44 | 12.5 / 11.8 / 10.1 | 12.0 | 1.00 |
| P3_big_sde s0 400k | 0.296 | 0.152 / 0.144 | 0.53 / 0.43 | 11.4 / 9.8 / 6.4 | 11.0 | 0.95 |
| P3_big_sde s1 400k | 0.302 | 0.147 / 0.155 | 0.29 / 0.48 | 12.0 / 10.5 / 6.2 | 11.0 | 1.00 |
| **P3_big_sde s1 600k** | **0.269** | 0.125 / 0.144 | **0.08** / 0.48 | 11.8 / 10.0 / 6.8 | 10.3 | 0.95 |

* Verdict: the learning settings were the main bottleneck.
  * gSDE (temporally correlated, state-dependent exploration) roughly halves damage in both seeds.
  * Seed 1 learns patch avoidance (patch contact 0.73 -> 0.08).
  * Slowing moves toward the reward optimum for medium and high severity (about 6 m/s), but low-severity bands are now also slowed (11-12 m/s, where the optimum is to hold 16).
  * **Gates (one narrow corridor at least 1 m off the home line) are still hit about 45% of the time.**
* Next:
  * corridor_v1 repeated with the P3 learner (C_obs_sde, C_critic_sde);
  * renders in `renders/ppo_v1`.

### shaping_v1: per-step corridor shaping (prepared, on hold behind ppo_v1)

* Settings: trial_001 + target action (wy restored to 0.417), 2 seeds x 750k steps, with one of:
  * S_pot10: potential mode, weight 10, horizon 40 m, gamma_shape 1.  It is policy-invariant, and only moves the credit for an avoidance to the moment the car steers.
  * S_pen1: penalty mode, weight 1.  Each step inside the 40 m horizon costs w * d, where d is the lateral distance to the corridor.  This changes the optimum, but in the intended direction.

## Code

* `PotholeExperimentConfig.avoidance_shaping_*` adds opt-in avoidance shaping through a protocol `shaping` block (mode potential or penalty, weight, horizon_m, margin_m, gamma).
  * Phi = -weight * urgency * (distance to the next group's contact-free corridor).
  * It applies to the training reward only, and is not used yet.

### corridor_v1: information test and privileged critic (2026-11-18)

* Both variants use the P1_big learning settings with the trial_001 reward and the target-lateral action, 2 seeds x 750k steps.
* Both add the existing opt-in corridor block (`corridor_features`, 5 features of the next hazard group):
  * whether a group is present;
  * its distance;
  * whether a contact-free corridor exists;
  * whether the current line is blocked;
  * the offset to the nearest corridor.
* Variants:
  * C_obs: actor and critic both see the block.  This tests whether the raw slots are an information bottleneck: if C_obs dodges and P1_big does not, the corridor is too hard to extract from the slots.
  * C_critic: only the critic sees the block (`algorithm_options.critic_extra_dims = 5`, `saferl.potholes.asymmetric.AsymmetricCriticPolicy`).  The deployed actor still sees the raw slots only; the privileged value baseline should make the advantage of steering less noisy.
* Check: perturbing the corridor features changes the critic value (0.68) and leaves the actor output unchanged (0.0).
* Also run with the P3_big_sde learner (gSDE, n_steps 7500, batch 500, 5 epochs, log_std_init -2): C_obs_sde, C_critic_sde.

Validation (40 validation layouts per checkpoint; seed means; "avoid" = contact rate on avoidable events):

| variant | ckpt | damage | avoid | gate / patch contact | speed | gap | done |
|---|---|---|---|---|---|---|---|
| P1_big (reference) | best | 0.45-0.58 | 0.45-0.50 | | | | |
| P3_big_sde (reference) | 400-600k | 0.27-0.30 | 0.40-0.45 | 0.43-0.48 / 0.08-0.53 | 10.3-11.0 | 3.9-5.6 | 0.95-1.0 |
| C_obs | 700k | 0.461 | 0.463 | | 12.2 | 3.7 | 0.90 |
| C_critic | 700k | 0.463 | 0.452 | | 11.8 | 4.6 | 0.93 |
| C_critic_sde | 700k | 0.287 | 0.333 | 0.45 / 0.18 (s1 600k) | 12.1 | 3.6 | 0.99 |
| **C_obs_sde** | **700k** | **0.197** | **0.281** | **0.32 / 0.18-0.22** | 11.8 | 4.1 | **1.0** |

Best single checkpoints (C_obs_sde): s0 700k damage 0.163, avoid 0.288, speed 11.1, done 1.0; s1 400k damage 0.191, avoid 0.302.

Reading:
* With the P1 learner the corridor block does nothing (C_obs is about P1_big): exploration was the binding constraint.
* With gSDE, putting the corridor in the actor's observation cuts avoidable contact from about 0.42 to 0.28 and damage from about 0.29 to 0.20; both seeds agree.  The gap is partly an information problem: the corridor is hard to extract from 6 raw slots.
* A privileged critic only (C_critic_sde) gives a smaller gain (avoid 0.33-0.36): patch contact drops to about 0.18, gates stay at 0.45.  A better baseline does not teach the actor to see the gate.
* No variant reaches avoid <= 0.20; gates (0.32 at best) remain the main miss.  Avoid was still falling at 750k.
* Renders (`renders/ppo_v1/val3_mixed_path.png`, `val6_mixed_path.png`): P3 600k steers around potholes, but it weaves between y 2 and 9 m on open road and left the road on validation layout 6.  The target-lateral action limits the aim point, not the lateral speed, so swings overshoot.

### long_v1: corridor observation + gSDE, longer training (2026-11-18)

* Decision (user): accept the corridor block in the actor observation, and train longer.
* L_obs_sde: identical to corridor_v1 C_obs_sde, 1.5M steps (200 rollouts of 7500), 3 seeds (0, 1, 2), checkpoints and validation every 100k.
* The lateral-speed limit on the target action is not applied, so this isolates the effect of training length.

Validation, means over 3 seeds ("avoid" is pothole-level contact on avoidable events; band speeds are entry speeds into unavoidable low / medium / high bands):

| ckpt | damage | avoid | gate / patch | speed | band speeds | done |
|---|---|---|---|---|---|---|
| 400k | 0.242 | 0.314 | 0.34 / 0.26 | 11.8 | 12.3 / 10.3 / 7.1 | 0.99 |
| 700k | 0.215 | 0.305 | 0.33 / 0.26 | 11.9 | 11.3 / 9.7 / 6.9 | 0.97 |
| 1000k | 0.188 | 0.267 | 0.29 / 0.23 | 12.0 | 10.7 / 9.2 / 7.0 | 0.99 |
| 1100k | 0.193 | 0.251 | 0.28 / 0.20 | 12.3 | 10.8 / 9.5 / 7.1 | 0.99 |
| 1500k | **0.155** | 0.270 | 0.31 / 0.20 | 11.2 | 9.5 / 8.5 / 6.2 | **1.0** |

Best single checkpoints: s1 1000k (damage 0.197, avoid 0.205, gate 0.25, done 1.0, speed 12.7); s0 1500k (damage 0.135, avoid 0.271).

Reading:
* Damage keeps falling to 1.5M (0.215 -> 0.155), mostly through more slowing: low-severity bands are now entered at 9.5 m/s (the reward optimum is to hold 16), and mean speed (11.2) is close to the 11 m/s floor.
* Avoidance plateaus after about 1M at 0.25-0.27.  Per event (not per pothole), 45-59% of gates and 12-25% of patches are still hit, and 70-80% of those misses touch with two or more wheels.  These are not near misses.
* Seed 0 reproduces corridor_v1 C_obs_sde s0 exactly up to 700k (deterministic training).

Feasibility check (scripted corridor follower, same target-lateral action, validation pool; `scratchpad/oracle_gates.py`):
* It aims at the nearest point of the next event's contact-free corridor (margin 0.3 m) and cruises at 9 or 12 m/s.
* Result: 0% of gates hit, 4-8% of patches, pothole-level avoid 0.014-0.028, no boundary failures, 100% completion.
* So the action interface and vehicle can make every gate, and the corridor block contains the needed offset.  The remaining gap is learning: credit for the steering decision, not information or control.

Evaluation selection rule (bug in the pipeline, not in the tuning):
* `selected_checkpoint.json` (rule `near_best_min_damage`) keeps checkpoints whose validation `return_budget` is within 2% of the best.  The untrained checkpoint (centre line, 15 m/s) maximises that return, so almost every run, in every batch, selects `model_0000000.zip`.
* The tuning comparisons in this log use direct per-checkpoint metrics, so they are unaffected.  The rule must be fixed before any test-pool evaluation.

### shaping_v2: avoidance shaping on top of long_v1 (2026-11-18)

* Base: long_v1 L_obs_sde (corridor observation, gSDE learner), 1.125M steps (150 rollouts), 2 seeds, checkpoints every 75k.
* Shaping (prepared in shaping_v1), training reward only:
  * P_pot10: potential mode, weight 10, horizon 40 m, margin 0.3 m, gamma_shape 1.  Phi = -10 * urgency * gap to the next corridor.  It is policy-invariant (up to the gamma mismatch) and only moves the credit for avoiding to the moment the car starts to steer.
  * P_pen1: penalty mode, weight 1.  Each step inside 40 m costs urgency * gap.  This shifts the optimum toward the corridor.

Interim validation (checkpoints up to 450k, seed means):

| variant | ckpt | damage | avoid | gate / patch (per event) | speed | done |
|---|---|---|---|---|---|---|
| long_v1 (no shaping) | 300-400k | 0.24-0.37 | 0.31-0.36 | 0.61 / 0.26-0.40 | 11.8-12.6 | 0.99-1.0 |
| P_pen1 | 300k | 0.272 | **0.191** | 0.36 / 0.18 | 12.5 | 0.99 |
| P_pot10 | 450k | 0.231 | **0.194** | 0.42 / 0.12 | 13.0 | 0.96 |

* First checkpoints to meet every target.  The best is P_pot10 s1 450k: avoid 0.163, damage 0.177, speed 12.3, band speeds 12.5 / 9.7 / 6.1, done 0.975.  This is a validation-selected checkpoint, so it is optimistic.

### Why avoidable potholes are still hit (P_pot10 s1 450k, 120 validation layouts, `scratchpad/miss_anatomy.py`)

* 564 avoidable events, 150 hit (gates 39%, patches 14%).
* What the car did on the misses:

| what the car did | gates | patches |
|---|---|---|
| reached the corridor line | 41 | 12 |
| overshot | 26 | 3 |
| moved part-way | 20 | 7 |
| was already in the corridor and drifted out | 17 | 7 |
| did not move | 7 | 10 |

* The misses are near misses: on gates the body centre ends a median 0.35 m outside the corridor (64% within 0.5 m).  Successful gate passes have a median margin of only 0.21 m, and the car drifts 0.27 m sideways while crossing.
* The reward is not the cause.  A graze costs a median 13.6 reward per pothole, while holding 0.4 m further off centre for 2 s costs about 0.5.
* The cause is the corridor feature (v1).  `blocked_here` and `free_offset` switch off as soon as the body centre is inside a corridor, even 1 cm from its edge.  The policy cannot tell how deep inside it is, so it moves until the signal says "clear" (the edge) and stops.  The potential shaping (margin 0.3) disagrees with the observation.
* Critic pre-training was considered and not used:
  * the critic sees the same v1 features;
  * potential shaping is already equivalent to initialising the value function with Phi (Wiewiora 2003);
  * a critic pre-trained on early rollouts goes stale as the policy changes, and one pre-trained on a scripted driver's returns would bring in demonstrations.
  * Remaining critic weakness: explained variance 0.45-0.8 through 700k with value-loss spikes from the -500 terminal events.  Return normalisation would target that if needed.

### corridor_v2: corridor feature v2 (commit c338d4b)

* `observation.corridor_version = 2` (opt-in; v1 is unchanged and tested):
  * `blocked_here` is 1 unless the body centre is at least `corridor_margin_m` (0.3) inside a corridor;
  * `corridor_offset` is the signed offset to the centre of the nearest corridor, always given;
  * `corridor_half_width` is that corridor's half-width.
* V2_pot10: P_pot10 with corridor v2, 1.125M steps, 2 seeds, checkpoints every 75k.  It starts when shaping_v2 training ends.

### shaping_v2: final validation (all checkpoints to 1.125M)

* Seed means from 600k on: avoid 0.18-0.23 (both variants); gate events 0.36-0.51 and patch events 0.04-0.22; damage 0.15-0.23; speed 11.7-12.8.
* 17 checkpoints meet every target (avoid <= 0.20, done >= 0.95, speed >= 11, gap >= 2): 9 from P_pen1 s0, 1 from P_pen1 s1, 3 from P_pot10 s0, 4 from P_pot10 s1.
* Best: P_pen1 s0 750k (avoid 0.153, damage 0.186, gate 0.34, patch 0.09, speed 12.4, bands 11.9 / 10.2 / 7.0, done 0.975) and P_pot10 s1 450k (avoid 0.163).
* Gates plateau at about 0.4 per event through 1.125M with either shaping.  That is the edge-clipping failure the corridor v2 run targets.
* P_pen1 s1 is less stable (completion drops to 0.875-0.925 at several checkpoints).

#### corridor_v2 results (seed 0; seed 1 rerun with seed 2 added)

* Seed 1 never started: an import crashed with `OSError: [WinError 10106]` (Windows could not load the network-stack provider for `_overlapped`) while about 30 Python processes were starting.  This is transient and unrelated to the code.  Seeds 1 and 2 were rerun (`run_s12.sh`).
* Seed 0 validation vs P_pot10 (2-seed mean) at the same checkpoints:

| ckpt | V2 avoid | V2 gate / patch | P_pot10 avoid | P_pot10 gate / patch | V2 damage | V2 speed | V2 done |
|---|---|---|---|---|---|---|---|
| 600k | 0.149 | 0.24 / 0.18 | 0.210 | 0.41 / 0.18 | 0.239 | 12.5 | 1.0 |
| 675k | 0.128 | 0.22 / 0.14 | 0.219 | 0.45 / 0.16 | 0.205 | 12.5 | 1.0 |
| 975k | 0.122 | 0.26 / 0.08 | 0.207 | 0.39 / 0.19 | 0.198 | 13.1 | 1.0 |
| 1125k | **0.122** | **0.17** / 0.17 | 0.186 | 0.40 / 0.12 | **0.168** | 12.2 | **1.0** |

* 8 of the seed 0 checkpoints from 525k on meet every target.  At 1125k: band speeds 11.0 / 10.3 / 8.0, no boundary failures.
* Miss anatomy at 1125k (120 layouts) compared with P_pot10 s1 450k:
  * gate events missed 0.39 -> 0.19, patches 0.14 -> 0.12;
  * misses 150 -> 87 of 564 events;
  * median margin on successful gate passes 0.21 -> 0.30 m, which is the margin the v2 feature asks for.
* The remaining misses are still mostly attempts: the car reached the corridor line (23 gates), overshot (13) or moved part-way (11); only 1 gate miss did not move.
* Reading: the edge-clipping diagnosis holds.  Telling the policy how deep inside the corridor it is halves gate misses.

#### corridor_v2 results, 3 seeds

Validation means over checkpoints from 600k on (V2_pot10: 3 seeds; P_pot10 and P_pen1: 2 seeds):

| variant | damage | avoid | gate / patch | speed | band speeds low / med / high | done |
|---|---|---|---|---|---|---|
| P_pen1 | 0.188 | 0.206 | 0.42 / 0.16 | 12.0 | 11.0 / 9.7 / 7.4 | 0.970 |
| P_pot10 | 0.196 | 0.203 | 0.42 / 0.15 | 12.6 | 11.1 / 9.9 / 7.7 | 0.962 |
| **V2_pot10** | 0.210 | **0.166** | **0.31** / 0.16 | 12.9 | 11.8 / 10.6 / 8.4 | **0.987** |

* Per seed (600k+), V2_pot10 avoid is 0.132 / 0.184 / 0.181 and gate misses are 0.23 / 0.36 / 0.33.  Seed 0 was the best of the three.  Every seed is still below the v1 runs (0.20-0.21 avoid, about 0.42 gates).
* Checkpoints from 450k on that meet every target (avoid <= 0.20, damage < 0.566, done >= 0.95, speed >= 11, low-high band gap >= 2):
  * V2_pot10: 8 / 8 / 5 of 10 per seed (21 of 30);
  * P_pot10: 3 / 4 of 10 (7 of 20);
  * P_pen1: 8 / 0 of 10 (8 of 20).
* The 9 lowest-avoid checkpoints that meet every target are all V2.  The best is s0 975k (avoid 0.122, gate 0.26, patch 0.08, damage 0.198, speed 13.1, bands 11.8 / 10.6 / 8.8, done 1.0).
* Damage is slightly higher than with v1 (0.21 vs 0.19-0.20).  The v2 policies drive about 0.5 m/s faster and slow less for the bands (gap 3.4 vs 3.5-3.6).  They are still well under the 0.566 target, and the gap still orders by severity.
* Reading: corridor v2 is a robust improvement, not a lucky seed.  Avoidable contact falls about 18% and gate misses about 25%, with completion up.  Gates are still the main miss (0.31 per event).

#### Next: corridor v2 + penalty shaping (V2_pen1), plan

* The same v2 observation, with the shaping switched from potential (weight 10) to penalty (weight 1).  Among v1 runs, penalty shaping gave the best single seed (P_pen1 s0: avoid 0.168 at 600k+, patches 0.09).
* Penalty shaping keeps paying while the car is short of the margin.  So it should target the remaining "reached the line / part-way" gate misses, where potential shaping gives no reason to go deeper.
* 3 seeds, 1.125M steps, otherwise identical.  Risk: P_pen1 s1 was unstable (completion 0.875-0.925 at several checkpoints).

#### V2_pen1 results (corridor v2 + penalty shaping, 3 seeds)

Means over checkpoints from 600k on:

| variant | damage | avoid | gate / patch | speed | band speeds low / med / high | done |
|---|---|---|---|---|---|---|
| V2_pot10 | 0.210 | 0.166 | 0.31 / 0.16 | 12.9 | 11.8 / 10.6 / 8.4 | 0.987 |
| V2_pen1 | **0.176** | **0.158** | **0.29** / 0.16 | 11.8 | 10.3 / 9.4 / 7.6 | 0.952 |

* The seeds differ a lot.  Avoid by seed (600k+): 0.210 / 0.104 / 0.160; completion 0.94 / 0.99 / 0.93.
* Seed 1 is the best policy so far.  From 825k on it misses 0.07-0.09 of avoidable potholes (gates 0.11-0.15) with damage 0.13-0.16 and completion 1.0.  At 1050k: avoid 0.066, gate 0.125, patch 0.06, damage 0.131, speed 11.6, bands 9.4 / 8.5 / 7.0, done 1.0.
  * Its band speeds are lower and flatter than V2_pot10's, because it slows for low severity too.  The gap is 2.4.
* Only 10 of 30 checkpoints meet every target (V2_pot10: 21 of 30), nearly all because completion drops below 0.95.
* Every failed episode is a boundary failure on a dense route: 46 at 600k+ (V2_pot10: 12).

#### Why the car leaves the road

Traced with `fail_anatomy.py` (V2_pen1 s2 1125k, 5 failures in 40 episodes).  The failures fall into two clusters by progress:

1. **About 250-260 m, a gate whose only corridor is at the road edge** (centre 0.9-2.3 m).
   * The car dives from y = 5 with u = -1 (the target clamp, y* = 1.1 m) and arrives at about 1 m/s lateral.
   * The PD tracker overshoots the 1.1 m target by about 0.2 m and the body leaves the road, after the gate has already been passed.
   * Penalty shaping makes the dive more aggressive.
2. **The last 10-30 m before the finish (313-334 m progress), where there are no potholes left.**
   * The last pothole of each route ends at 290-298 m and the finish is at 350 m.
   * Once nothing is in view, the car accelerates to 17-21 m/s and swerves to an edge.

The empty-road probe (`empty_road.py`: the validation routes with every pothole removed) shows the second cluster is a coverage gap, not a reward choice:

* every checkpoint tested (V2_pen1 s0/s1/s2, V2_pot10 s0/s2) completes, but drives 3.3-3.8 m off-centre on average, at the target limit, peaking at 17-21 m/s;
* the highway reward charges about 29% per step for that offset, so the trained critic has simply never seen these states mid-route;
* on real routes the corridor group is absent on only 6-8% of steps, all of them after the last event, just before the truncation at the finish.

#### clear_v1 plan: clear road mid-route in training

* New opt-in `ScenarioSpace.training_event_drop_prob`.
  * In training draws, each event and its potholes is removed with this probability.
  * Evaluation pools never use it (unit test: identical validation fingerprint), and records without it are unchanged.
* With 0.3, routes lose about 30% of their events, so 80 m stretches of clear road appear mid-route, where leaving the road is still a -500 termination.
* C_pot10 = V2_pot10 + drop 0.3 and C_pen1 = V2_pen1 + drop 0.3, 2 seeds each, 1.125M steps.
* Expected: no end-of-route failures and a centred clear-road cruise.  It also costs some event exposure (about 30% fewer events per episode).
* The edge-gate overshoot (cluster 1) is not addressed by this.

#### Correction: the "end-of-route" failures are edge-gate failures too

* `fail_anatomy.py` listed events only from 15 m behind the car.  With the window widened to 45 m, every failure in V2_pen1 s2 1125k and C_pen1 s1 1125k sits 8-21 m after an edge gate.
  * Validation layout 1 has a corridor at 0.9-2.3 m; layout 6, whose last event is a gate, has 7.8-8.7 m.
  * The car starts the dive late, at full lateral command, clips the gate and keeps going until the body leaves the road.
  * So cluster 2 above is the same mechanism as cluster 1.  The only difference is where layout 6 places its last event.
* The empty-road finding still stands (edge-hugging on clear road), but it was not what caused the validation failures.
* Because the failures come from 2 of the 10 layouts, completion per checkpoint is a noisy, layout-specific number.

#### clear_v1 results (C_pot10 s1, C_pen1 s0/s1; C_pot10 s0 rerun)

* C_pot10 s0 never started: the training script refuses a dirty worktree, and it launched seconds before the event-drop commit.  It is being rerun.
* Empty-road probe: clear-road training fixes the clear-road behaviour.
  * Mean offset from centre is 0.4-1.1 m (before: 3.3-3.8).
  * Speed is about 16 m/s, peaking at 17 m/s (before: peaks of 17-21).
* Validation, means from 600k on:

| variant | damage | avoid | gate / patch | speed | done | boundary failures per episode |
|---|---|---|---|---|---|---|
| V2_pot10 (3 seeds) | 0.210 | 0.166 | 0.31 / 0.16 | 12.9 | 0.987 | 1.3% |
| C_pot10 (s1 only) | 0.199 | 0.181 | 0.29 / 0.22 | 12.0 | 0.988 | 1.3% |
| V2_pen1 (3 seeds) | 0.176 | 0.158 | 0.29 / 0.16 | 11.8 | 0.952 | 4.8% |
| C_pen1 (2 seeds) | 0.207 | 0.222 | 0.41 / 0.21 | 12.4 | 0.973 | 2.7% |

* Dropping 30% of the training events costs avoidance, because there are fewer events to learn from (C_pen1 avoid 0.22 vs 0.16).  Boundary failures are lower but not gone, as expected now that their cause is the edge gates.

#### The action interface lets a legal command leave the road

Open-loop test on an empty road: hold the full lateral command (u = +1) at 14 m/s, no policy.

| interface | from the centre (y = 5.1): max y | from the far edge (y = 1.2): max y | time for 90% of the move |
|---|---|---|---|
| current (kd 2.5, target margin 0.2 m, y* <= 9.1) | 9.23 | **9.28, boundary failure** | 2.05 / 2.60 s |
| target margin 0.4 m (y* <= 8.9) | 9.03 | 9.15 | 2.05 / 2.60 s |
| critically damped (kd 3.46 = 2 sqrt(kp)) | 9.10 | 9.10 | 2.55 / 3.00 s |
| kd 3.46 + margin 0.3 m | 9.00 | 9.00 | 2.55 / 3.00 s |

* With the current PD (damping ratio 0.72), the tracker overshoots the 9.1 / 1.1 m target clamp by 0.13-0.18 m.
* The body leaves the road at about 9.3 / 0.9 m.  So a full command from the centre ends 7 cm from termination, and one from the far side fails outright.
* This is the mechanism behind every validation boundary failure: a late dive toward an edge gate, already moving laterally.
* Either fix keeps every corridor reachable.  Corridors for the body centre start at 0.9 m with at least 0.6 m slack, so a 1.3 m target is still inside the narrowest edge corridor.
  * The 0.4 m margin keeps the response time.
  * Critical damping is about 0.5 s slower.
* Not applied: it changes the vehicle / action interface, so it waits for approval.

#### clear_v1 final (C_pot10 s0 added)

| variant | damage | avoid | gate / patch | speed | done | boundary failures per episode |
|---|---|---|---|---|---|---|
| V2_pot10 (3 seeds) | 0.210 | **0.166** | 0.31 / 0.16 | 12.9 | **0.987** | **1.3%** |
| C_pot10 (2 seeds) | 0.215 | 0.210 | 0.35 / 0.24 | 12.3 | 0.966 | 3.4% |
| V2_pen1 (3 seeds) | 0.176 | 0.158 | 0.29 / 0.16 | 11.8 | 0.952 | 4.8% |
| C_pen1 (2 seeds) | 0.207 | 0.222 | 0.41 / 0.21 | 12.4 | 0.973 | 2.7% |

* C_pot10 s0 is weak: avoid 0.24 at 600k and later, completion 0.82-0.93 at several checkpoints.
* Checkpoints meeting every target: C_pot10 7 of 20 and C_pen1 4 of 20 (V2_pot10 21 of 30).
* Verdict: dropping 30% of training events fixes the clear-road edge-hugging, but costs avoidance (about +0.05) and does not reduce boundary failures, whose cause is the PD overshoot.
* Not adopted for the main line.  If clear-road behaviour matters for deployment, revisit with a smaller drop rate (about 0.1) after the interface fix.
* Main line stays V2_pot10 (most consistent) with V2_pen1 as the higher-variance alternative (its best seed is the best policy so far).

### Decision (2026-11-19): penalty shaping is the main line

* The user chose the penalty-shaping formulation (`shaping.mode = "penalty"`, weight 1, horizon 40 m, margin 0.3 m) on top of corridor v2 as the formulation going forward.
* Per step inside 40 m of an avoidable group the training reward adds `-w * urgency * gap`, where urgency = 1 - d / 40 m and gap = distance to the nearest corridor shrunk by 0.3 m.  It is training-only.  Unlike potential mode, it changes the optimum and keeps pushing until the car is 0.3 m inside the corridor.
* Open points: seed variance (avoid 0.21 / 0.10 / 0.16 over 3 seeds) and boundary failures (4.8% of episodes, from the PD overshoot at edge gates).
* Next: seeds 3 and 4 of V2_pen1 on the unchanged interface, giving a 5-seed estimate comparable to the existing 3.

### Road-edge filter and new checkpoint rule (approved 2026-11-19)

**Road-edge filter** (`task.lateral_boundary_filter`, commit 215b75a):
* Sits in the lateral-target wrapper after the PD law and runs in training and evaluation alike.
* It limits a_y so that, after the current policy step (a_y held for dt = 0.05 s), braking at 2.5 m/s^2 still stops the body centre at least 5 cm inside the road edge (edge = half the vehicle width, 0.9 m, from each side).
* The admissible a_y is an interval, found by bisection, because the stopping point is monotonic in a_y.  The PD command is clipped into it.  `info["pothole_edge_filter_active"]` marks the steps where it intervened.
* Open-loop check: every full-command swerve that used to leave the road (edge to edge, or starting at 2.5-2.8 m/s lateral speed) now completes and stops at 9.25 / 0.95 m.  Covered by a protocol test.
* The -500 boundary penalty is unchanged; it should now be unreachable through the lateral action.

**Checkpoint selection `feasible_min_damage`:**
* Take the lowest mean validation damage among checkpoints with completion >= 0.95, mean speed >= 11 m/s and a low-minus-high band entry speed >= 2 m/s; ties go to the later checkpoint.
* If none qualifies, take the highest completion, then the lowest damage, flagged `feasible: false`.
* `--selection-rule` applies it to older runs without re-evaluating.  Unit tested.
* Re-selected corridor_v2 runs.  All are feasible, and none picks an untrained checkpoint any more:

| run | selected | damage (absolute) | done | speed | band gap |
|---|---|---|---|---|---|
| V2_pen1 s0 | 600k | 0.587 | 0.95 | 11.7 | 3.3 |
| V2_pen1 s1 | 1050k | 0.436 | 1.00 | 11.6 | 2.4 |
| V2_pen1 s2 | 1050k | 0.505 | 0.95 | 11.4 | 3.3 |
| V2_pot10 s0 | 1125k | 0.560 | 1.00 | 12.2 | 3.0 |
| V2_pot10 s1 | 450k | 0.652 | 1.00 | 12.4 | 5.6 |
| V2_pot10 s2 | 1125k | 0.584 | 0.98 | 12.4 | 4.2 |

**filter_v1 (running):**
* F_pen1 = V2_pen1 + the road-edge filter + `feasible_min_damage` selection, seeds 0-4, 1.125M steps.
* The V2_pen1 seed 3-4 runs on the old interface were stopped at about 75k and moved to `corridor_v2/aborted_old_interface/`.

### filter_v1 results (5 seeds, finished 2026-11-19)

F_pen1 = V2_pen1 + road-edge filter + `feasible_min_damage` selection.  Validation pool unchanged (10 layouts per family, 40 episodes per checkpoint).

Means over checkpoints from 600k on:

| study | damage (rel.) | avoid | gate / patch event miss | speed | band entry lo / med / hi | done |
|---|---|---|---|---|---|---|
| V2_pen1 (3 seeds, no filter) | 0.176 | 0.158 | 0.29 / 0.16 | 11.8 | 10.3 / 9.4 / 7.6 | 0.952 |
| **F_pen1 (5 seeds, filter)** | **0.163** | 0.170 | 0.31 / 0.17 | 11.7 | 10.4 / 9.2 / 7.1 | **1.000** |

* **Boundary failures are gone:** completion is 1.000 at every checkpoint from 600k on, in all 5 seeds (V2_pen1 lost 4.8% of episodes off-road).
* **Seed variance is much smaller:** per-seed avoid 0.156-0.188 and damage 0.148-0.195 (V2_pen1: avoid 0.104-0.210).  No seed reproduces V2_pen1 s1's 0.066 avoid, so that seed was partly luck.
* Checkpoints meeting every target: 31 of 50 (V2_pen1: 10 of 30).
* The filter rarely acts: on the selected checkpoints it changes the command on 0.07-0.26% of steps, in 9-18 of 40 episodes; the body centre stays within [0.97, 9.22] m.  The policy is doing the driving; the filter only catches the overshoot at edge gates.

Selected checkpoints (all feasible; 12-15 of 16 checkpoints feasible per seed):

| seed | selected | damage (rel.) | avoid | gate / patch | speed | band gap | done |
|---|---|---|---|---|---|---|---|
| s0 | 750k | 0.133 | 0.174 | 0.39 / 0.09 | 11.1 | 3.6 | 1.0 |
| s1 | 900k | 0.125 | 0.167 | 0.24 / 0.23 | 11.6 | 3.6 | 1.0 |
| s2 | 1050k | 0.127 | 0.125 | 0.23 / 0.12 | 11.0 | 2.6 | 1.0 |
| s3 | 600k | 0.185 | 0.167 | 0.35 / 0.12 | 12.2 | 4.6 | 1.0 |
| s4 | 675k | 0.165 | 0.205 | 0.39 / 0.18 | 11.5 | 3.6 | 1.0 |

* Verdict: adopted.  F_pen1 is the main line (penalty shaping + corridor v2 + road-edge filter).
* Remaining gaps against the goal:
  1. Low-severity bands are still entered too slowly: about 10.4 / 9.2 / 7.1 m/s for severity 0.5 / 1 / 2, against the desired pattern of roughly 15 / 13.3 / 7.8.  The ordering is right but the low end is compressed.
  2. Gate misses (about 0.3 of avoidable gate events) remain the largest avoidance error.
* Next: held-out test evaluation of the five selected checkpoints, then work on the speed profile for low-severity bands.

### F_pen1 held-out test (2026-11-19)

* The five selected checkpoints were run on the test pool: 40 layouts per family, 160 episodes per run, never used for selection.  Outputs are in `filter_v1/test_F_pen1/`.
* Damage is relative to the straight 16 m/s driver on the same pool under the same config: test 3.399 (`filter_v1/baseline_test.json`).
  * Under this config the straight driver scores 3.233 on validation, against the stored 3.333 in `long_v1/baseline.json`, so validation ratios in this doc are about 3% lower than a same-config ratio would be.  This changes no conclusion.

| seed | ckpt | damage (rel.) | avoid | gate / patch | speed | band entry lo / med / hi | done | off-road |
|---|---|---|---|---|---|---|---|---|
| s0 | 750k | 0.130 | 0.132 | 0.26 / 0.12 | 11.0 | 9.8 / 8.0 / 6.1 | 1.0 | 0 |
| s1 | 900k | 0.118 | 0.099 | 0.17 / 0.12 | 11.0 | 9.3 / 8.0 / 5.9 | 1.0 | 0 |
| s2 | 1050k | 0.123 | 0.138 | 0.28 / 0.12 | 10.7 | 8.7 / 7.9 / 6.2 | 1.0 | 0 |
| s3 | 600k | 0.189 | 0.225 | 0.45 / 0.21 | 11.6 | 11.0 / 9.2 / 6.4 | 1.0 | 0 |
| s4 | 675k | 0.199 | 0.152 | 0.33 / 0.11 | 11.6 | 11.4 / 10.0 / 7.7 | 1.0 | 0 |
| **mean** | | **0.152** | **0.149** | 0.30 / 0.13 | 11.2 | 10.0 / 8.6 / 6.5 | **1.0** | **0** |

* Test matches validation (validation mean of the selected checkpoints: damage 0.147, avoid 0.168).  The selection did not overfit the 40 validation episodes.
* Every test target is met on average: avoid <= 0.20, damage < 0.566, done >= 0.95, band gap >= 2 m/s.  Mean speed is 11.2 (target 11), with s2 just below at 10.7.  Seed 3 misses the avoid target (0.225).
* No test episode left the road.

### Why low-severity bands are entered too slowly

* **Reward optimum, re-measured under the F_pen1 reward** (`reward_inspect_bands_F.py`, 20 bands per severity, a centre driver at 16 m/s slowing to v over 35 m before the band; discounted return change against holding 16):

| v_slow | sev 0.5 | sev 1 | sev 2 |
|---|---|---|---|
| 4 | -4.0 | +7.8 | **+31.4** |
| 6 | -2.3 | **+8.9** | +31.2 |
| 8 | -2.4 | +7.6 | +27.6 |
| 10 | -3.0 | +5.4 | +22.1 |
| 12 | -3.3 | +2.9 | +15.3 |
| 14 | -2.5 | +0.9 | +7.6 |

  * For severity 0.5 every slowdown loses, so the optimum is to hold speed.  Severity 1 is best taken at 6-8 m/s and severity 2 at 4-6.
  * The reward does not favour the 15 / 13.3 / 7.8 pattern for medium severity.  It wants a step: hold for low, slow hard for medium and high.

* **The learned policy** (s2 1050k, validation; speed at the band's near edge): 8.9 / 8.0 / 6.2 m/s, slowing from about 13 m/s 30 m out.
  * With every non-band event deleted from the routes (isolated bands): 9.8 / 8.9 / 6.9.  The slowdown for low severity is a reaction to the band itself, not to neighbouring events.
  * Over training all three band speeds fall together: low 15.1 → 12.3 → 10.6 → 9.8 at 0 / 300k / 600k / 1125k.  The same drift appears in long_v1.  The policy learns one shared band response, scaled only weakly by severity.  The +31 signal from high-severity bands drags the low-severity response along, against its own -2 to -4.
* Severity is visible only as one of eight features in each of six per-pothole slots.

### sev_v1: corridor v3, group severity as a feature (running)

* `corridor_version = 3` appends one feature to the v2 block: the next hazard group's max severity / 2 (commit 41c4a02, protocol test added).
* S_pen1 = F_pen1 + corridor v3; nothing else changed.  5 seeds, 1.125M steps, same validation and selection.
* Success criteria:
  * low-severity band entry clearly faster (12 m/s or more), medium and high unchanged or slower;
  * avoid and damage no worse than F_pen1.

### Graze-tolerant contact metric (2026-11-19)

* The contact tracker now records, per wheel entry and per pothole, how far the wheel got from the rim toward the centre: `penetration` / `max_penetration`.
  * The value is 1 minus the smallest normalized ellipse radius along the wheel path, computed exactly per physics frame.  0 is a rim touch, 1 is through the centre.
  * For a round pothole it is the depth as a fraction of the radius.
* The evaluator adds `avoidable_contact_rate` plus `_tol05` and `_tol10`, where a hit counts only beyond 5% or 10% penetration.  Damage and training are unchanged.  Commit 5dd1c7b, unit tested.
* F_pen1 held-out test re-run with depths (`filter_v1/test_F_pen1_depth/`, same episodes):

| seed | strict | ignore <= 2.5% | ignore <= 5% | ignore <= 10% | ignore <= 20% | gate events strict / 5% / 10% | patch events strict / 5% / 10% |
|---|---|---|---|---|---|---|---|
| s0 | 0.132 | 0.112 | 0.099 | 0.079 | 0.051 | 0.26 / 0.21 / 0.16 | 0.12 / 0.08 / 0.07 |
| s1 | 0.099 | 0.086 | 0.074 | 0.057 | 0.033 | 0.17 / 0.12 / 0.09 | 0.12 / 0.10 / 0.08 |
| s2 | 0.138 | 0.126 | 0.115 | 0.090 | 0.055 | 0.28 / 0.24 / 0.19 | 0.12 / 0.09 / 0.07 |
| s3 | 0.225 | 0.208 | 0.191 | 0.158 | 0.104 | 0.44 / 0.37 / 0.31 | 0.21 / 0.18 / 0.15 |
| s4 | 0.152 | 0.146 | 0.138 | 0.118 | 0.082 | 0.32 / 0.29 / 0.25 | 0.11 / 0.11 / 0.09 |
| **mean** | **0.149** | 0.135 | **0.124** | **0.100** | 0.065 | | |

* Depth of the 863 hits:
  * median 0.17; quartiles 0.07 and 0.39; 10% go deeper than 0.69;
  * 17% are at most 5% deep, 33% at most 10% deep.
* Verdict: grazes are a real share of the misses but not the main one.
  * Ignoring hits up to 10% deep lowers the hit rate from 0.149 to 0.100.
  * Two thirds of the hits go more than 10% in, and a quarter more than 39%.  These are real misses, mostly at gates.

### sev_v1 results: corridor v3, group severity as a feature (5 seeds)

Means over checkpoints from 600k on, validation:

| study | damage (rel.) | avoid | gate / patch event miss | speed | band entry lo / med / hi | done |
|---|---|---|---|---|---|---|
| F_pen1 (corridor v2) | 0.163 | 0.170 | 0.31 / 0.17 | 11.7 | 10.4 / 9.2 / 7.1 | 1.0 |
| **S_pen1 (corridor v3)** | **0.149** | **0.158** | **0.27** / 0.18 | 11.7 | 10.3 / 8.9 / 6.6 | 1.0 |

* Selected checkpoints, all feasible:

| seed | ckpt | damage (rel.) | speed | band gap |
|---|---|---|---|---|
| s0 | 1050k | 0.139 | 12.1 | 2.2 |
| s1 | 900k | 0.114 | 11.5 | 4.3 |
| s2 | 825k | 0.121 | 11.3 | 5.8 |
| s3 | 675k | 0.141 | 11.1 | 4.4 |
| s4 | 1125k | 0.123 | 11.4 | 3.9 |

  F_pen1's selected checkpoints ranged 0.125-0.185.
* Better damage and gate avoidance, with tighter seeds.  Adopted as the main line, pending the held-out test.
* **Did not fix the low-severity band speed** (10.3 vs 10.4); high severity is now taken slower (6.6).  The policy has the severity and still slows for low-severity bands.  The cause is therefore not missing information.

**Cause: a valley in the reward over band speed.**  This reads the severity-0.5 row of the F_pen1 sweep again (discounted return change against holding 16):

| v_slow | 16 | 14 | 12 | 10 | 8 | 6 | 4 |
|---|---|---|---|---|---|---|---|
| sev 0.5 | 0 | -2.5 | **-3.3** | -3.0 | -2.4 | **-2.3** | -4.0 |

* The return has two peaks: no slowdown (16, global) and a deep slowdown (6-8, local), with a valley at about 12 between them.
* A policy that slows for bands at all, which it must for severity 1 and 2, sits on the local peak's side.  Raising its low-severity speed from 9 toward 12 lowers the return, so gradient steps push it back down to about 8-10.  That is where it is.
* Why the valley: the highway speed reward is cusp-shaped at 16 (`0.4 / (0.4 + |v - 16| / 16 + ...)`).  The first m/s of slowing costs the most, while the damage saved grows with v² (per crossing, damage ∝ severity · v²).  The cost of slowing is concave and the saving convex, so the optimum is bang-bang (all or nothing), never a speed in between.
* Consequence: under this reward no severity gets a proportional speed (15 / 13.3 / 7.8).  Each band is either not slowed for or slowed hard.  A proportional response needs a speed cost that is convex in the slowdown, e.g. quadratic in (16 - v).  The optimum would then be interior and fall smoothly with severity.  That is a reward change, so it waits for the user's decision.

**S_pen1 held-out test** (`sev_v1/test_S_pen1/`; 160 episodes per run; damage relative to the test-pool straight driver 3.399):

| seed | ckpt | damage | avoid strict / ignore <= 5% / <= 10% | gate / patch events | speed | band entry lo / med / hi | done |
|---|---|---|---|---|---|---|---|
| s0 | 1050k | 0.156 | 0.149 / 0.123 / 0.100 | 0.30 / 0.13 | 11.5 | 9.3 / 8.6 / 7.4 | 1.0 |
| s1 | 900k | 0.122 | 0.112 / 0.089 / 0.074 | 0.22 / 0.10 | 11.3 | 9.7 / 8.5 / 6.0 | 1.0 |
| s2 | 825k | 0.147 | 0.181 / 0.158 / 0.121 | 0.38 / 0.14 | 11.3 | 11.6 / 9.6 / 5.7 | 1.0 |
| s3 | 675k | 0.131 | 0.147 / 0.119 / 0.096 | 0.28 / 0.15 | 10.6 | 9.8 / 8.2 / 5.7 | 1.0 |
| s4 | 1125k | 0.138 | 0.131 / 0.102 / 0.088 | 0.20 / 0.19 | 11.4 | 9.7 / 8.3 / 6.1 | 1.0 |
| **mean** | | **0.139** | **0.144 / 0.118 / 0.096** | 0.28 / 0.14 | 11.2 | 10.0 / 8.6 / 6.2 | 1.0 |

* Against F_pen1 on the same test: damage 0.152 → 0.139, avoid 0.149 → 0.144 (0.124 → 0.118 ignoring 5% grazes).  The worst seed improves from 0.225 to 0.181, so every seed now meets avoid <= 0.20.
* No boundary failures or incomplete episodes.
* Marginal misses: s3 speed 10.6 (target 11), s0 band gap 1.96 (target 2).
* Verdict: S_pen1 (corridor v3) replaces F_pen1 as the main line.  The low-severity band speed waits on the reward decision above.

### Official avoidance metric: 10% graze tolerance (decided 2026-11-19)

* The user chose 10%: an avoidable-pothole hit counts only if a wheel got more than 10% of the way from the rim toward the centre.
* The evaluator reports this as `avoid_rate` (= `avoidable_contact_rate_tol10`); the strict and 5% rates stay alongside.  Unit tested.
* The avoid <= 0.20 target now refers to `avoid_rate`.  Main line S_pen1 on the held-out test: 0.096 mean, 0.074-0.121 per seed.  F_pen1: 0.100.
* Damage, training and checkpoint selection are unchanged; selection uses damage, not avoidance.

## Joining the pothole policy with the highway policy (2026-11-19)

**Highway policy used as the reference:** `nominal_ppo_500k_social_only_20260908_rerun_1814`, seed 307, `model_final`.
* Copied from the old OneDrive CodeBase into `artifacts/highway/nom500k_social/`.
* PPO [256, 128]; 30D traffic table in; normalised [ax, ay] (x 3 m/s^2) out.
* Trained on the 380 m ring with 55 MTM vehicles, no CBF.
* Same simulator, timing and reward config as the pothole runtime, except wy: 0.65 here, 0.417 in the pothole formulation.

**Traffic in the pothole environment** (commits 7fa891b, c35c2f0):
* `task.vehicles_count`: total on the ring, ego included; 1 means traffic-free and leaves earlier records unchanged.
* `task.collision_penalty`: a collision ends the episode with this terminal; None means the boundary penalty.
* With traffic the ego keeps the simulator's CBF-safe spawn state and the route starts there.  Moving the ego to the scenario start broke the CBF reset check, psi_1 < 0.
* The evaluator's `--vehicles-count` runs held-out pools under traffic.  Episodes record `collision`.

### Half density (28 vehicles), test pool, before any traffic training

| policy | done | crash rate / per km | off-road | avoid (10% graze tol.) | damage per km | band entry lo / med / hi |
|---|---|---|---|---|---|---|
| S_pen1, no traffic (reference) | 1.00 | 0 / 0 | 0 | 0.096 | 1.38 | 10.0 / 8.6 / 6.2 |
| **S_pen1, 28 vehicles** (5 seeds) | 0.05 | **0.95 / 8.2** | 0 | 0.098 | 1.88 | 11.9 / 10.8 / 8.6 |
| highway policy, 28 vehicles, soft road edge | 0.51 | 0.49 / 1.9 | - | 0.379 | 7.27 | 15.9 / 16.2 / 16.6 |
| highway policy, 28 vehicles, strict road edge | 0.00 | 0.04 / 1.9 | 0.96 | 0.519 | 2.68 | 17.9 / 18.9 / 16.0 |

* **S_pen1 knows nothing of traffic:** 95% of episodes end in a collision, after 117 m on average.  It still avoids potholes as well as without traffic while it is driving.
* **The highway policy has no notion of potholes:** it hits 38% of avoidable potholes beyond the 10% tolerance and does not slow for bands at all.
  * Under the pothole task's strict road edge it leaves the road in 96% of episodes within about 23 m.  It drives at the edge, which its own environment only clamps.
  * With a clamping edge, as in its training environment, it crashes 1.9 times per km at this density, without a CBF.
* Neither policy does both jobs.  The highway policy's 1.9 crashes per km is the traffic reference for a joint policy.

### traffic_v1: combined reward, 28 vehicles (running)

* **Combined reward.**  The pothole reward already contains the full highway reward (`r_highway`, the Karalakou wrapper), whose traffic terms switch on with traffic: collision -2.5, time gap, overtaking.  On top come damage, penalty shaping, the low-speed price and the terminals.
  * New: a collision ends the episode with -500, like leaving the road.  The highway reward's own -2.5 is negligible against the pothole damage scale (lambda 58.6).
  * wy stays at the pothole value 0.417.
  * Everything else is S_pen1: corridor v3, road-edge filter, gSDE PPO.
* **T_ft:** each seed 0-2 starts from its own S_pen1 selected checkpoint (1050k / 900k / 825k); 750k steps.
* **T_scratch:** seeds 0-1 from scratch; 1.125M steps.  Tests whether the behaviour emerges without pothole pre-training.
* Validation uses the same 40 pothole layouts, now with 28 vehicles, and `feasible_min_damage` selection.

### traffic_v1 result: the combined reward alone does not work

Validation, 40 layouts x 28 vehicles, per checkpoint:

| run | crashes / km (start -> best) | damage / km | avoid (10% tol.) | done |
|---|---|---|---|---|
| T_ft s0-s2 (from S_pen1) | 5.6-7.7 -> 3.7-5.3 | 1.1-2.1 -> 3.7-4.2 | 0.09-0.15 -> 0.17-0.25 | <= 0.275 |
| T_scratch s0-s1 | 4.3-4.4 -> 3.2-4.0 (no trend) | 6-11 | 0.31-0.50 | <= 0.35 |

* Fine-tuning trades pothole skill for a small cut in crashes; from scratch, neither skill emerges in 1.1M steps.
* Crash anatomy (T_scratch 300k, 14 crashes in 24 episodes): 6 rear-ended after the ego braked to 7-10 m/s, 6 into a car ahead / beside while side-stepping at 1.5-2.5 m/s, 2 side by side.  The MTM followers do not brake for a slowing ego.

## Architecture screen: how to combine pothole skill and traffic safety (2026-11-19)

The user asked to explore broadly and keep a list of what works.  The options, by architecture:

1. **Monolithic RL on the combined reward** (traffic_v1): see above.
2. **Training-distribution changes, still monolithic** (traffic_v2): short 120 m training routes (`scenarios.training_task_distance_m`, validation stays 340 m), a density mix 8 / 16 / 28 (`task.traffic_density_choices`), a dense traffic-safety penalty from the CBF (`task.traffic_cbf: penalty`).
3. **Safety filter as the traffic module** (the highway study's HOCBF, `task.traffic_cbf: filter`): projects the executed acceleration (after the lateral PD, edge filter and speed floor) onto the CBF-safe set once per policy step.  Deployment-only first, then trained with the filter in the loop.
4. **Filter variants**: edge priority (`traffic_cbf_edge_priority`: the edge filter's a_y interval bounds the projection), responsibility split (`traffic_cbf_rear: ignore`, optional brake cap).

### Ledger (test pool unless noted, 28 vehicles, S_pen1 5 seeds)

| approach | done | crashes / km | off-road | avoid10 | damage / km | band lo / med / hi | verdict |
|---|---|---|---|---|---|---|---|
| S_pen1 alone | 0.05 | 8.2 | 0 | 0.098 | 1.88 | 11.9 / 10.8 / 8.6 | no traffic skill |
| highway policy alone (soft edge) | 0.51 | 1.9 | - | 0.379 | 7.27 | 15.9 / 16.2 / 16.6 | no pothole skill |
| T_ft / T_scratch (validation) | <= 0.35 | 3.2-6.8 | 0 | 0.17-0.50 | 3.7-11 | - | **does not work** |
| S_pen1 + CBF filter | 0.84 | 0.13 | 0.124 | 0.238 | 6.17 | 15.1 / 14.6 / 14.7 | traffic solved; off-road; pothole skill overridden |
| **S_pen1 + CBF filter, edge priority** | **0.945** | **0.17** | **0** | 0.239 | 6.17 | 15.0 / 14.4 / 14.6 | **traffic + edge solved**; pothole skill still overridden |
| S_pen1 + CBF, rear ignored, brake cap 3 (8-episode smoke) | 2/8 | 6/8 crashed | 0 | - | - | - | **does not work**: MTM followers rear-end the ego |
| S_pen1 + CBF edge priority, highway boundary rows dropped (`traffic_cbf_boundary_rows: false`) | 0.941 | 0.18 | 0 | 0.225 | 5.82 | 14.6 / 14.4 / 14.3 | small gain: at 28 vehicles the vehicle rows dominate |
| same, **1 other vehicle** (s0) | 1.00 | 0 | 0 | 0.126 | 3.11 | 11.1 / 11.3 / 10.2 | road-edge conflict removed; one car still costs 2.2x the traffic-free damage |
| traffic-free S_pen1 (reference, `sev_v1/test_S_pen1`) | 1.00 | 0 | 0 | 0.096 | 1.38 | 10.0 / 8.6 / 6.2 | target behaviour |
| S_pen1 s0 + CBF edge priority (boundary rows on), 14 / 6 vehicles | 0.98 / 1.00 | 0.06 / 0 | 0 | 0.227 / 0.208 | 6.71 / 5.70 | ~15 / ~14 | density is *not* the ceiling: the filter itself was |
| V_short (120 m training routes), V_mix (8/16/28) - validation | <= 0.15 | 5.9-9 | 0 | 0.10-0.21 | 1.4-3.1 | - | **does not work** |
| V_cbf_pen (10 x correction^2, no filter) - test s0 | 0.36 | 3.04 | 0 | 0.159 | 5.02 | 15.5 / 15.1 / 14.9 | only no-filter arm that learns traffic (7.7 -> 2.3/km on validation, still falling); drifts to the highway behaviour |
| V_cbf_pen + filter at test | 0.94 | 0.19 | 0 | 0.259 | 6.92 | 16.1 / 15.8 / 16.0 | no better than S_pen1 + filter |
| V_cbfE_filter / V_cbfE_both (filter in the loop, 600k) - validation | 0.93-0.98 | 0.08-0.23 | 0 | 0.23-0.29 | 5.6-6.7 | ~14-15 | **no learning**: damage flat over 600k (trained with the boundary rows on) |
| S_pen1 s0 + CBF (edge priority, no boundary rows), 28 **cautious-only** MTM drivers (`--env-override`) | 0.97 | 0.09 | 0 | 0.231 | 4.87 | 13.0 / 12.9 / 13.7 | traffic population matters: -16% damage |
| same, cautious **and slower** traffic (desired 10-16 m/s instead of 15-25) | 0.99 | 0.02 | 0 | 0.160 | 2.24 | 9.6 / 9.4 / 9.2 | near the traffic-free skill; bands crossed at the *stream* speed, not by severity |
| V_cbfEN_filter / _both / _mix (filter in the loop, boundary rows dropped, mix = 2/6/14/28 vehicles; 600k from S_pen1 s0) - validation | 0.93-0.98 | 0.08-0.23 | 0 | 0.21-0.29 | 5.2-6.4 | ~14-15 | **no learning** in any of the three: damage and band speeds flat over 600k |
| S_pen1 s0 + CBF (edge priority, no boundary rows), rear `assume_brake` b = 1.5 / 3 m/s^2 | 0.93 / 0.91 | 0.23 / 0.27 | 0 | 0.230 / 0.231 | 5.46 / 5.36 | ~14 / ~13.8 | **marginal**: -7% damage for +30-50% crashes |
| S_pen1 + CBF (edge priority, no boundary rows), **traffic-blind observation** (modular: the policy sees an empty road) | 0.934 | 0.20 | 0 | 0.225 | 5.72 | 14.3 / 14.0 / 14.2 | **no effect**: the policy is not reacting to the cars it sees (1 car: 3.10 vs 3.11) |
| S_pen1 s0, 1 other vehicle, **no filter** | 0.83 | 0.54 | 0 | 0.092 | 1.61 | 9.5 / 9.0 / 7.7 | pothole skill intact, but a single fast car crashes into 17% of routes |

* **Why the filter overrides the pothole skill** (corrected 2026-11-20).  A row-level probe with a *single* other vehicle on the ring (`cbf_rows.py`) shows the filter still acts on 33% of steps, and 92% of those interventions come from the highway CBF's **road-boundary barrier rows** (a_y <= k0 h - k1 v_y), only 11% from the neighbour.  That barrier was tuned for the highway task and caps a_y near 0.2 m/s^2 when the ego is ~2 m from an edge, so pothole side-steps were clipped.  The pothole road-edge filter already guarantees the edge, so `traffic_cbf_boundary_rows: false` (with edge priority) leaves the edge to it.  The earlier reading (followers forcing acceleration, neighbours beside blocking side-steps) is the remaining, real part at 28 vehicles: the pairwise HOCBF with MTM followers (50% aggressive, desired 15-25 m/s) forbids braking, so bands are crossed at ~14.5 m/s.
* The first filter arms without edge priority were stopped at ~150k: 17-21% of training episodes left the road.
* **Traffic speed is the binding constraint, not the policy** (traffic-model screen, eval-only).  With the boundary rows gone, what is left is physics: in a 15-25 m/s MTM stream whose drivers do not see potholes, slowing to 8-10 m/s at a band makes the closing follower a collision, and the CBF correctly forbids it.  When the stream itself flows at 10-16 m/s the same policy and filter reach 2.2 damage/km with 0.02 crashes/km.  Severity-proportional band speeds in traffic therefore need either the other drivers to react to the potholes too (pothole-aware NPCs: an environment-model decision for the user), or an ego that slows earlier and more gently than the followers' reaction limit (what the filter-in-the-loop arms are testing).
* Filter in the loop does not teach the policy to work around the filter (five arms, with and without the boundary rows, penalty and density mix).  Consistent with the traffic-speed reading: in a 15-25 m/s stream there is little the ego can do that the filter allows and that cuts damage.
* **A single fast follower is enough** (`cbf_nbr.py`, 1 other vehicle).  The filter acts on 27% of steps while that car is still 40-100 m behind, closing at ~13 m/s, mostly by moving the ego sideways out of its path (the HOCBF assumes the follower keeps its acceleration and line).  With no filter the same follower hits the ego on 17% of routes, so the CBF is not wrong about this traffic: MTM drivers aimed at 15-25 m/s neither slow for potholes nor reliably for a slow ego.
* **Where this leaves the screen.**  Every policy-side lever tried (reward, training distribution, filter in the loop, penalties, density curricula, traffic-blind observation, gentler rear assumption) stays at 5.2-6 damage/km and ~14 m/s band speeds at 28 vehicles, while changing *only the traffic* to cautious drivers at 10-16 m/s gives 2.2 damage/km and 0.02 crashes/km with the unchanged policy.  The binding constraint is the speed difference between a pothole-aware ego and pothole-blind traffic.  Proportional band slowing in dense traffic needs the other drivers to see the potholes too (pothole-aware MTM: a decision on the environment model, not yet taken).

## Pothole-aware traffic and the ego traffic guard (2026-11-20)

All rows: 28 vehicles, no ego filter (pure RL policy), `traffic_pothole_aware: true` (NPCs slow to 15 / 13.3 / 7.8 m/s for bands in their path).

### traffic_v3 fine-tuning in aware traffic (validation, 40 layouts, 600k from S_pen1 s0)

| arm | crashes / km (start -> best) | damage / km | bands at the best crash checkpoint | verdict |
|---|---|---|---|---|
| W_ft (combined reward) | 4.6 -> 3.9 | 1.1 -> 2.2 | 11.5 / 11.5 / 9.3 | slow; pothole skill erodes |
| W_pen (+ CBF penalty 10, training only) | 4.6 -> 2.9 (450k) | -> 2.7 | 13.3 / 13.1 / 10.1 | best W arm; bands flatten toward the stream speed |
| W_pen30 (penalty 30) | 4.6 -> 3.0 | -> 2.7 | 13.2 / 12.9 / 9.3 | same as W_pen |

* Aware traffic alone does not fix traffic: unchanged S_pen1 s0 on the test pool gives 5.2 crashes/km (done 0.17), damage 1.51, bands 9.5 / 8.8 / 8.2.
* Crash anatomy (validation, 64 episodes each, S_pen1 and W_pen 450k): about 55% of crashes are the ego being **rear-ended** (follower 1.5-3.5 m behind, closing at 2-6 m/s), about 30% the ego running into a car ahead, the rest side by side.

### Root cause of the rear-end crashes: followers ignore the ego

* The simulator's traffic guard (`traffic_safety.dynamics_guard`) keeps NPC-NPC pairs collision-free, but by default (`guard_ego_interactions: false`, the highway study's canonical contract) it skips every pair that involves the ego.  MTM car following also weights a leader by exp(-lateral gap / 0.15 m), so a follower offset by ~1 m practically ignores the ego even while overlapping it.  An ego that slows for a pothole is therefore run into from behind.
* New option `task.traffic_ego_guard` (simulator `guard_ego_interactions`): `off` (default), `followers` (new: NPCs behind the ego brake / yield for it; leaders do not make room, side contact unguarded) or `all` (the existing opt-in: also leaders accelerate away from an ego behind them).  It never changes the ego's action.

| S_pen1 s0, test pool, 28 vehicles, aware traffic | done | crashes / km | avoid10 | damage / km | bands |
|---|---|---|---|---|---|
| ego guard off | 0.169 | 5.22 | 0.068 | 1.51 | 9.5 / 8.8 / 8.2 |
| ego guard **followers** | 0.400 | 2.69 | 0.079 | 1.54 | 9.3 / 8.7 / 7.7 |
| ego guard all | 0.669 | 1.20 | 0.092 | 1.49 | 9.1 / 8.5 / 7.6 |
| traffic-free reference | 1.000 | 0 | 0.096 | 1.38 | 10.0 / 8.6 / 6.2 |

* With followers responsible for rear-ends, half the crashes disappear with the pothole skill untouched; what remains (ego into a leader, side contact) is the ego's own doing and is what the policy must learn.  `followers` is the defensible traffic model (rear responsibility); `all` also protects the ego from its own tailgating.
* traffic_v4 (running): `Y_fpen` / `Y_fbike` = X_cur_ex recipe (exploration reset, density 6/14/28, CBF penalty 10 with rear rows ignored, training only) in followers-guarded aware traffic, 1.2M from S_pen1 s0; point-mass and kinematic-bicycle ego.

## No-filter traffic fine-tuning: what works and what does not (2026-11-20/21)

All rows: followers-guarded, pothole-aware traffic, 28 vehicles at test, pure RL (no filter), initialised from S_pen1 s0 model_1050000.  Test pool = 160 episodes; "empty road" = the same pool with one vehicle (`--task-override`, conflict fraction 0).  avoid10 = share of reachable avoidable potholes hit with > 10% penetration (S_pen1 empty road: 0.096).

| policy | traffic: done | crashes / km | avoid10 | damage / km | bands | empty road: avoid10 | damage / km | bands |
|---|---|---|---|---|---|---|---|---|
| S_pen1 (reference) | 0.40 | 2.69 | 0.079 | 1.54 | 9.3 / 8.7 / 7.7 | 0.096 | 1.38 | 10.0 / 8.6 / 6.2 |
| Y_fbike_reh 300k | 0.57 | 1.82 | 0.293 | 2.03 | 9.4 / 8.4 / 6.6 | 0.347 | 3.84 | 12.1 / 10.7 / 8.4 |
| Z_conf 450k (30% conflict cases) | 0.73 | 0.90 | 0.435 | 2.81 | 10.7 / 9.8 / 6.8 | - | - | - |
| Z_conf_reh 525k | 0.69 | 1.14 | 0.356 | 2.76 | 9.8 / 8.7 / 8.1 | - | - | - |
| T_occ_conf 300k (traffic block + conflict) | 0.77 | 0.82 | 0.324 | 2.98 | 11.0 / 9.9 / 9.0 | 0.342 | 3.93 | 11.8 / 10.1 / 9.4 |
| T_occ 375k (traffic block) | - | 1.09 | 0.351 | 3.55 | - | 0.411 | 6.79 | 15.3 / 14.3 / 11.7 |
| U_lon 225k (exploration reset on a_x only) | 0.50 | 2.15 | 0.107 | 2.19 | 10.5 / 9.9 / 9.0 | 0.164 | 4.01 | 14.2 / 13.3 / 11.2 |
| G_conf 600k (gated swerve, gate on corridor + traffic) | - | (val 2.9) | (val 0.16) | - | - | 0.171 | 2.87 | 10.7 / 10.1 / 8.1 (crawls, 22% timeouts) |
| G6_conf 450k (gate on traffic block only) | - | (val 2.4) | (val 0.16) | - | - | 0.226 | 5.64 | 15.9 / 14.6 / 13.0 |

* **Avoidance erosion.**  Every arm that learned to crash less (Y, Z, T) also unlearned pothole avoidance *on the empty road* (avoid10 0.10 -> 0.34-0.43).  Controls at 300k (validation): exploration reset without traffic (C_reset, 0.06 -> 0.09), bicycle ego without traffic (C_bike, -> 0.11), traffic without the reset (C_occ_noreset, crashes 1.73 -> 1.82, avoid10 -> 0.08).  So neither the reset nor traffic alone erodes the skill; the reset *in traffic* does: noisy swerves into cars are punished, and one lateral output learns "do not swerve" everywhere.  Without the reset nothing is learned.
* **Crash reduction comes from lateral learning.**  U_lon/U_mid (reset on a_x only) keep avoidance (0.14-0.17) but crashes rise (U_lon test 2.15/km, crashes in all six car dilemmas).
* **Stress cases** (`stress_v2`, hand-built, with fillers): Z_conf 450k is the only learned policy that takes the pothole instead of the car in `dilemma_one_high/medium` (enters at 4.7 / 8.2 m/s); it crashes on platoons and creeps at 4 m/s in `dilemma_free` instead of going around.  T_occ_conf 300k and U_lon 225k crash in every car dilemma; all slow to ~4 m/s for high bands with a follower.
* **gated_v1 does not work** (`saferl.potholes.gated`, lateral = g x frozen S_pen1 + (1 - g) x hold, gate learned; a_x learned with reset).  Validation crashes rise in all three arms (G_conf 2.3 -> 2.9, G 2.3 -> 3.3, G6_conf 2.1 -> 2.9).  Crash anatomy (G_conf 600k, 80 episodes): the policy crawls at the 4 m/s floor holding its line and is clipped by passing cars (29 of 59 crashes from behind, |dy| ~ 1.4-1.8 m).  The gate also eroded on the empty road (0.17-0.23): it reads the same inputs on a clear path in traffic and on an empty road, so "suppress" generalised.
* **gres_v1 (running)**: `saferl.potholes.gated_residual` - one policy, lateral mean g u_prior + (1 - g) u_hold + d with the gate reading only the traffic block, normalised so g = sigmoid(3.5) = 0.97 on a clear path, and a bounded residual d on ego + neighbour rows + traffic block minus its value with the cars removed.  Without cars the lateral output is exactly the frozen prior's (unit-tested); in traffic the gate can cancel blocked swerves and the residual can learn lateral responses to cars.  Arms: R_conf (30% conflict, reset both dims), R (no conflict), R_conf_lat (reset lateral only), 600k each.

### gres_v1 results: the first arms that keep the pothole skill and learn traffic (2026-11-21)

Test pool (160 episodes), same conventions as the table above.

| policy | traffic: done | crashes / km | avoid10 | damage / km | bands | empty road: done | avoid10 | damage / km | bands |
|---|---|---|---|---|---|---|---|---|---|
| R_conf 600k | 0.68 | 1.00 | 0.356 | 2.34 | 10.7 / 9.7 / 6.8 | 0.99 | **0.105** | 1.93 | 11.5 / 10.3 / 7.4 |
| R 375k | 0.73 | 0.99 | 0.191 | 2.56 | 11.0 / 10.6 / 9.2 | 1.00 | **0.110** | 3.85 | 15.0 / 14.1 / 11.8 |
| R_conf_lat 225k | 0.77 | **0.81** | 0.280 | 2.89 | 11.3 / 10.9 / 9.4 | 1.00 | **0.100** | 2.39 | 12.1 / 11.2 / 9.5 |
| T_occ_conf 300k (flat, for comparison) | 0.77 | 0.82 | 0.324 | 2.98 | 11.0 / 9.9 / 9.0 | 1.00 | 0.342 | 3.93 | 11.8 / 10.1 / 9.4 |

* Empty-road avoidance stays at S_pen1's level in all three (0.100-0.110 vs 0.096) while traffic crashes fall to the flat arms' level (validation: R_conf 2.03 -> 0.41 crashes/km at 600k, still falling).  The structural guarantee holds in practice; the empty-road speed / damage changes come from the longitudinal tower.
* Stress (`stress_v2`): R_conf 600k is clean in `dilemma_one_high/medium` (squeezes past car and pothole, 0.65 m box gap), takes the pothole at 8.3-8.6 m/s instead of crashing in `dilemma_platoon_*`, crashes only in `dilemma_platoon_tail_*`, crosses low / medium tail bands at 14.4 / 14.2 and the high one at 4.0.  R_conf_lat 225k is the only policy with no crash in any of the 14 cases, but takes every dilemma pothole at 12.7-13.8 m/s.  R 375k crashes in all car dilemmas.
* In traffic avoid10 rises to 0.19-0.36: the gate cancels swerves when a car is on the path (by design), possibly more often than needed.
* Running: R_conf and R_conf_lat extended to 1.2M (`--resume --timesteps`), R_conf seed 1 (600k).

### gres_v2: why avoidance drops in traffic, and what limits the crash rate (2026-11-21)

**Reference correction.**  The S_pen1 empty-road numbers quoted above (avoid10 0.096, 1.38 damage/km, bands 10.0 / 8.6 / 6.2) are the mean over its five seeds.  Every gres arm starts from **seed 0**, whose test result is avoid10 0.102, 1.61 damage/km, bands 9.2 / 8.6 / 7.4.  R3_conf on the empty road reproduces it (0.103, 1.59, 9.2 / 8.6 / 7.4), which confirms that the frozen-prior construction is exact.

| policy | traffic: done | crashes / km | avoid10 | damage / km | bands | empty road: avoid10 | damage / km | bands |
|---|---|---|---|---|---|---|---|---|
| S_pen1 seed 0 (start point) | - | (val 2.0) | (val 0.06) | - | - | 0.102 | 1.61 | 9.2 / 8.6 / 7.4 |
| R_conf 600k (from above) | 0.68 | 1.00 | 0.356 | 2.34 | 10.7 / 9.7 / 6.8 | 0.105 | 1.93 | 11.5 / 10.3 / 7.4 |
| R3_conf 600k (frozen S_pen1 a_x + a_x residual; lateral residual reads the full observation) | 0.61 | 1.56 | 0.237 | 3.25 | 12.0 / 11.9 / 9.9 | 0.103 | 1.59 | 9.2 / 8.6 / 7.4 |
| R4_conf (as R3, lateral residual on cars only, bound 0.15) | validation crashes 2.0 -> 2.3-3.5 /km, never better than step 0 | | | | | | | |

* **Extending R_conf / R_conf_lat to 1.2M does not help.**  Validation peaks at 600k / 225k, then crashes oscillate 0.6-1.1 /km and avoid10 stays at 0.27-0.36.  **R_conf seed 1** is worse (best 1.30 crashes/km at 450k vs 0.41 for seed 0).  So part of seed 0's validation score was luck (its test result was 1.00).
* **Edge-hugging** (gate_probe, 3 validation episodes, 28 vehicles).  The gate is sensible.  Mean gate: path clear 0.97; car 10-30 m on the path 0.88; car < 10 m 0.53; car alongside 0.21.  The residual saturates instead: R_conf's lateral residual has mean |d| 0.79 of its bound 1.0, and the ego sits within 10% of a road edge in 71% of steps (20% at step 0).  The edge share is 54% for R_conf_lat 225k, 28% for R 375k, 14.5% for R3_conf and 30% for R4_conf at 375k.
* **Lateral authority over cars is necessary.**  With the residual bounded to +-0.3 normalised (about 1.2 m, R4_conf), crashes do not fall at all.
* **Hit attribution** (hit_anatomy, 6 validation episodes, 28 vehicles).  Each pothole contact onset is assigned a cause from the 2 s before it:
  * the gate cut a swerve the prior wanted;
  * the residual pushed against the swerve by more than half of it;
  * the swerve was commanded but was too small or too late ("other");
  * the prior did not want to swerve.

  | policy | onsets | gate | residual | other | no swerve wanted |
  |---|---|---|---|---|---|
  | R_conf 600k | 141 | 50 | 14 | 10 | 67 |
  | R_conf_lat 225k | 122 | 37 | 13 | 16 | 56 |
  | R3_conf 600k | 102 | 8 | **48** | 30 | 16 |
  | R4_conf 600k | 103 | 25 | 4 | 29 | 45 |
  | R3_conf 600k, empty road | 137 | 0 | 0 | 92 | 45 |

  Contact onsets include unavoidable potholes and grazes, so only the gate and residual columns are traffic effects.  With a traffic-only residual (R_conf), the gate and edge position (no swerve wanted) drive the hits.  When the residual can see the potholes (R3), it learns to override the swerve itself.
* **Crash anatomy** (40 layouts x 4 families, 28 vehicles):
  * R3_conf: 44 crashes.  26 into a car ahead, 14 from behind, 4 side by side.
  * R_conf: 47 crashes.  20 ahead, 21 behind, 6 side by side.
  * Nearly all are corner contacts at |dy| 1.4-1.8 m (car width 1.8 m).  The ego passes too close to a slower car ahead, or moves sideways in front of a faster car behind, often while slowed for a pothole.
  * About 30% happen in the first 3 s after the CBF-safe spawn, when the ego is still decelerating from up to 22 m/s.
  * These are 2-4 s lateral conflicts.  At gamma 0.98 and 20 Hz the effective horizon is 50 steps = 2.5 s, so a crash 3 s ahead is worth 0.3 of its penalty.
* **Running (gres_v2)**: R3_g995 and R3_g99 (R3_conf at gamma 0.995 / 0.99), and R2_g995 (frozen S_pen1 a_x + a_x residual, cars-only lateral residual bound 0.5, gamma 0.995).  600k from S_pen1 seed 0.
* **gres_v2 gamma arms (validation, 40 episodes)**: a longer horizon does not lower the crash floor.
  * R3_g995: best 1.18 crashes/km (225k), 1.29 at 600k, avoid10 0.23.
  * R3_g99: best 1.37 (450k), avoid10 0.20.
  * R2_g995: best 1.30 (525k), avoid10 0.31.
  * All are inside the 1.0-1.5 /km band of the gamma 0.98 arms.  Note that 40-episode validation crash rates carry about +-0.3 /km of noise, and best-checkpoint selection picks the lucky ones.
* **Missing training signal for cut-ins.**  The dense traffic-CBF penalty in every traffic arm used `traffic_cbf_rear: ignore`, so vehicles entirely behind the ego are left out.  Moving in front of a closing follower therefore costs nothing until the crash, and this pattern causes about 35% of crashes.  The simulator guard does make followers brake for the ego, but not within their stopping distance.
* **Running (gres_v3)**: R_conf_ab (seeds 0 and 1) and R_conf_lat_ab, i.e. R_conf / R_conf_lat with `traffic_cbf_rear: assume_brake` and a 3 m/s^2 cap.  Followers stay in the penalty but are assumed to brake at 3 m/s^2, so ordinary braking for a pothole is not charged and only cut-ins they could not absorb are.

### gres_v3: the rear-aware traffic penalty halves the crash rate (2026-11-22)

Validation (40 episodes):
* R_conf_ab s0 falls steadily: 2.03 -> 0.79 (300k) -> 0.40 (450k) -> 0.15 (525k) -> **0.00** crashes/km (600k).
* R_conf_ab s1 reaches 0.65 (225k / 525k), against 1.30 for R_conf s1.
* R_conf_lat_ab reaches 0.59 (525k).

Test pool (160 episodes):

| policy | traffic: done | crashes / km | avoid10 | damage / km | bands | empty road: avoid10 | damage / km | bands |
|---|---|---|---|---|---|---|---|---|
| R_conf 600k (rear ignore, for reference) | 0.68 | 1.00 | 0.356 | 2.34 | 10.7 / 9.7 / 6.8 | 0.105 | 1.93 | 11.5 / 10.3 / 7.4 |
| **R_conf_ab s0 600k** | **0.88** | **0.40** | 0.310 | 3.58 | 14.1 / 12.8 / 10.7 | **0.093** | 2.47 | 12.0 / 11.7 / 10.0 |
| R_conf_ab s1 525k | 0.75 | 0.89 | 0.226 | 3.80 | 14.2 / 13.0 / 11.4 | 0.128 | 4.06 | 15.2 / 14.0 / 11.9 |
| R_conf_lat_ab 525k | 0.76 | 0.86 | 0.245 | 3.35 | 13.8 / 11.6 / 9.0 | 0.110 | 2.71 | 14.0 / 12.3 / 8.8 |

* The dense penalty now covers cut-ins in front of followers, which is the largest gain of any traffic change so far: on validation, both seeds' crash rates halve against rear-ignore.
* The cost is speed discipline.  The learned a_x tower drives faster everywhere, and on the empty road high severity is entered at 10.0 m/s against a 7.8 target (S_pen1 s0: 7.4).  Braking with a close follower is now charged beyond 3 m/s^2, which also discourages hard slowing for potholes in traffic.
* Running: R2_ab (frozen S_pen1 a_x + a_x residual that is zero without cars, cars-only lateral residual, rear assume_brake) to keep the severity slowing, and R_conf_ab s2.
* **Stress cases for R_conf_ab 600k** (`stress_v2`, label R_conf_ab600k): it crashes in all six car dilemmas, while R_conf 600k was clean in dilemma_one and took the pothole in dilemma_platoon.  The bands are better: free 7.7 / 6.7 / 5.0 m/s, and with a tailgater 14.6 / 12.4 / 7.1.
* **Why (stress_probe trace, dilemma_one_high).**  With the car alongside, the gate sits at 0.22 but the swerve is not cancelled.  u_hold targets the ego's *current* position, so with g > 0 the target stays g (y_prior - y) ahead of the ego and ratchets toward the prior's target: the ego drifts 5.1 -> 6.7 m in 1.4 s into the car.
  * R_conf survived only because its residual happened to push against the swerve (-0.28) and it braked at -3 m/s^2 until the car was past.
  * R_conf_ab's residual pushes with the swerve (+0.13 to +0.33), and it accelerates first.
  * **The gate cannot express "no swerve".**
* **Fix: gate deadband** (`gate_deadband`, commit after 1122508).  g_eff = clamp((g - g0) / (sigmoid(c0) - g0), 0, 1), leaky with slope 0.05 outside [0, 1].
  * For g <= g0 the swerve is fully off; for a clear path g_eff = 1 exactly, so the empty road now matches the prior exactly instead of 0.97.
  * Unit-tested.
* **Running**: R_conf_ab_db (g0 = 0.3, seeds 0 and 1), R2_ab, and R_conf_ab s2.

### gres_v4: deadband, frozen a_x, seed spread and the traffic model (2026-11-22)

Test pool (160 episodes, 28 vehicles; empty road = no-traffic override):

| policy | traffic: done | crashes / km | avoid10 | damage / km | bands | empty road: avoid10 | damage / km | bands |
|---|---|---|---|---|---|---|---|---|
| R_conf_ab s2 525k | 0.86 | 0.45 | 0.280 | 3.80 | 15.4 / 13.2 / 10.0 | 0.131 | 3.93 | 16.0 / 13.9 / 10.5 |
| R2_ab s0 600k (frozen S_pen1 a_x + residual) | 0.70 | 1.08 | 0.296 | 4.04 | 15.4 / 14.2 / 11.5 | 0.103 | 1.59 | 9.2 / 8.6 / 7.4 |
| R_conf_ab_db s0 525k (deadband 0.3) | 0.74 | 0.93 | 0.210 | 3.57 | 14.3 / 12.7 / 11.0 | 0.137 | 2.98 | 12.3 / 11.8 / 10.6 |
| **R_conf_ab_db s1 450k** | **0.88** | **0.38** | 0.295 | 3.57 | 14.0 / 12.4 / 10.9 | 0.112 | 3.02 | 13.4 / 12.2 / 10.3 |
| R_conf_ab_db s1 450k, all NPCs yield (`traffic_ego_guard: all`, diagnostic only) | 0.96 | 0.11 | 0.286 | 3.52 | 14.0 / 12.6 / 10.6 | | | |

* **R2_ab is a dead end.**  It is exactly S_pen1 on the empty road, as designed.  But with 28 cars the a_x residual is always active and drives faster than the free tower (high severity 11.5 m/s), and it crashes more.
* **Seed spread dominates.**  Traffic crashes/km: R_conf_ab 0.40 / 0.89 / 0.45 (s0 / s1 / s2); R_conf_ab_db 0.93 / 0.38.  The deadband does not change the random-traffic crash rate.
* **The stress dilemmas depend on whether the gate learned to close.**  R_conf_ab_db s1 survives 5 of 6 car dilemmas: it takes the pothole at 5.6-6.5 m/s instead of swerving into the car, which is the intended trade.  R_conf_ab_db s0 and R_conf_ab s1 crash in all 6.
  * gate_probe, gate mean with a car alongside the swerve path: db s1 0.000, db s0 0.782, R_conf_ab s0 0.126.  That state is about 5% of swerve steps, so the gate gets little signal and one seed in two never learns to close it.
  * The remaining db s1 crash (dilemma_platoon_high) comes after the dilemma.  It accelerates to 22 m/s and runs into a 12.6 m/s car 1.46 m to the side (overlapping), with no room to brake.
* **Crash geometry (crash_anatomy_aware, 160 validation-pool episodes):**
  * db s1: 26 crashes, 15 of them rear-ended.
  * R_conf_ab s0: 29 crashes, 22 of them ego into a car ahead.
  * In 11 of 26 and 12 of 29 respectively, the other car's own lateral motion closes the gap.
* **The traffic model allows side-swipes.**  With `traffic_ego_guard: followers`, NPC followers brake for the ego but no NPC yields laterally to it (side constraints exclude the ego).  With `all`, the same policy crashes 0.11 /km instead of 0.38, so about 70% of the current crash rate needs an NPC that ignores the ego beside it.  `all` also makes NPC leaders accelerate for an ego behind them, which is less realistic.  A "followers + lateral yield" mode would be the realistic middle.  The benchmark stays at followers until decided.
* **Fix for the gate seed lottery: gate skip prior** (`gate_skip_init`, commit e56ed53).  A trainable linear term w . (t - t_clear) is added to the gate logit, initialised at [-10 alongside, +6 gap ahead, +6 gap behind, -3 closing ahead, -3 closing behind]: a car alongside starts the gate closed, a car 20 m ahead leaves it about 0.8.  It is zero on a clear path, so the empty road is unchanged.  It is trainable and part of the policy, not a filter.  Unit-tested.
* **Running**: R_conf_ab_dbs (deadband + skip prior, s0 and s1), and R_conf_ab_dw15 / dw2 (damage_weight x1.5 / x2, aimed at the 10-11 m/s high-severity entries).
* **Damage weight x1.5 / x2 (R_conf_ab_dw15 / dw2, s0, validation)** does not restore severity slowing.
  * dw2 at 600k: 0.41 crashes/km, damage 3.31 /km, bands 13.1 / 12.3 / 9.7.
  * dw15 at 375k: 0.48, damage 3.80, bands 14.2 / 13.3 / 10.4.
  * Compare R_conf_ab 600k: 0.00, 3.63, 14.8 / 13.1 / 11.0.  The pothole price is not the bottleneck.
* **Where the slowing went (band_follower.py, speed 25 m before each band and at its near edge, 28 vehicles):**
  * S_pen1 (step 0) brakes late and hard: high 11.2 -> 7.8 m/s, low 13.4 -> 9.0 in the last 25 m.
  * R_conf_ab 600k does not brake at all on the approach: high 11.1 -> 11.1 with no follower within 25 m, and 11.1 -> 11.7 with one.  It only cruises slightly slower before high-severity bands.
  * The same holds on the empty road: 10.5 -> 9.8.
  * So training in traffic removes the late hard brake, which gets the ego rear-ended, without replacing it by an earlier gentle one.  From 13 to 7.8 m/s at 2 m/s^2 needs about 30 m, i.e. 2.3 s, beyond the 2.5 s effective horizon of gamma 0.98 once the payoff delay is counted.  R3_g995 (gamma 0.995, rear ignore) reached high 7.75 m/s and 1.97 damage/km at 600k, still improving.
* **Running**: R_conf_ab_dbs_g995 (deadband + gate prior, gamma 0.995, 1.2M, s0 and s1).
* **R_conf_ab_dbs (deadband + gate skip prior)**:
  * Validation: s0 0.40 /km at 525k, s1 0.23 at 450k.  The prior closes swerves near cars from step 0, so avoid10 starts at 0.24 instead of 0.06.
  * Test pool (160): s0 525k 0.74 done, 0.94 crashes/km, avoid10 0.316, damage 4.16, bands 14.9 / 13.2 / 10.8; s1 450k 0.83 done, 0.56 /km, avoid10 0.337, damage 3.83, bands 14.9 / 13.1 / 10.4.
  * Empty road: avoid10 0.126 / 0.115.
  * No better than R_conf_ab on random traffic.  Validation selection again picked lucky checkpoints (0.40 -> 0.94).
* **Stress: the skip prior fixes the decision but not the crash.**  Car-dilemma crashes are 3 / 6 (s0; db s0 had 6 / 6) and 2 / 6 (s1).
  * In the remaining dilemma_one crashes the gate stays at 0 while the car is in the band, and the ego takes the pothole at 9.8 m/s (intended).
  * About 3 s later it goes full throttle (to 19 m/s) and moves right across the lane of the car it was beside, clipping its corner at |dy| 1.78 m.  This is the same post-event pass seen in db s1 dilemma_platoon_high.
* **Running**: R_conf_ab_dbs_p30 (traffic-CBF penalty weight 30, s0) for those tight passes, and R_conf_ab_dbs_g995 (s0, s1, 1.2M).
* **Traffic model decided (user, 2026-11-22): keep `traffic_ego_guard: followers`.**  `all` stays a diagnostic.
* **R_conf_ab_dbs_g995 interim (600k, band_follower, 40 validation layouts per family), stopped at 600k of 1.2M:** band entry on the empty road 14.1 / 12.8 / 10.6 (s0) and 15.1 / 13.9 / 10.0 (s1); in traffic (28 cars) the high band is entered at about 12.3 (s0) and 10.7 (s1) m/s.  gamma 0.995 does not bring the slowing back; see the next finding for why.
* **Root cause of the lost severity slowing: the traffic-CBF penalty dwarfs the pothole terms.**
  * Counterfactual (forced_brake.py, R_conf_ab s0 600k, test pool, 160 episodes, 28 cars, same seeds): a scripted constant-deceleration approach to 7.8 m/s before every high-severity band, lateral untouched.  Crashes 30 -> 27 (8 only without, 5 only with the override), damage 3.59 -> 3.21 /km, high-band entry 10.5 -> 7.9 m/s.  So slowing is not more dangerous under the followers model.
  * But the episode return falls by 154 (-2900 -> -3053): the damage term gains about 1 and the traffic charge loses about 166.
  * Return split (penalty_split.py, 12 test episodes): per episode traffic charge 2617 (corrections asking for more acceleration 1330, braking 579, lateral only 708), damage term 158, highway terms 168.  The traffic charge is 17x the damage term.
  * Per step (penalty_rows.py): the 7.6% of steps with a charge >= 40 (squared normalised correction >= 4, i.e. projections across the whole +-3 m/s^2 box when the CBF is infeasible) carry 59% of the charge.  These are largely state costs (a faster car close behind, assumed to brake at only 3 m/s^2), not responses to the ego's action.
  * This is why damage weight x2, gamma 0.995 and the frozen-a_x residual (R2_ab) all failed: the pothole price is noise next to it, and slowing with a faster follower is charged heavily.  Raising the penalty (p30) can only make it worse.
* **Fix: saturating traffic charge** (`traffic_cbf_charge_cap` c: charge = penalty x c tanh(correction / c), at most penalty x c per step; None keeps the old unbounded charge).  Linear for small corrections, so the dense "approaching unsafe" signal stays, but infeasible states no longer dominate the return.  Unit-tested.
* **Running**: R_conf_ab_dbs_c02 (c 0.2, at most 2 per step, s0 and s1) and R_conf_ab_dbs_c005 (c 0.05, at most 0.5 per step, s0), 600k each.
* **R_conf_ab_dbs_p30 (traffic penalty 30, s0)**: validation selected 600k (0.95 done, 0.15 /km, avoid10 0.351, damage 3.88, bands 13.5 / 12.4 / 9.2).  Test pool (160): 0.80 done, 0.68 /km, avoid10 0.321, damage 3.99, bands 13.4 / 12.7 / 11.0; empty road avoid10 0.119, damage 4.02, bands 14.0 / 13.7 / 11.7.  No better than penalty 10, and severity slowing is gone on the empty road too, as the penalty-dominance diagnosis predicts.  Validation over-selected again (0.15 -> 0.68).
* **Charge-cap arms (validation-selected checkpoints, test pool 160, 28 cars / empty road):**

  | Run | Crashes/km | avoid10 | Damage/km | Bands | Empty road avoid10 / damage / bands |
  |---|---|---|---|---|---|
  | c02 s0 225k | 1.00 | 0.200 | 2.94 | 12.5 / 11.5 / 9.7 | 0.106 / 2.06 / 11.6 / 10.4 / 8.8 |
  | c02 s1 300k | 0.87 | 0.249 | 3.24 | 12.8 / 11.5 / 9.3 | 0.089 / 1.75 / 11.1 / 9.8 / 7.8 |
  | c005 s0 300k | 0.85 | 0.261 | 2.73 | 10.8 / 10.1 / 8.6 | 0.109 / 2.40 / 11.6 / 10.7 / 8.9 |

  * The cap restores severity slowing (high band 8.6-9.7 in traffic vs 10.5-11.0 uncapped) and keeps the empty-road skill close to S_pen1 (c02 s1: avoid10 0.089, damage 1.75 vs 0.102, 1.61), but crashes are 0.85-1.00 /km, against 0.40-0.89 uncapped.  The traffic charge was doing real crash-avoidance work too: capping it whole trades one objective for the other.
  * Validation curves are non-monotone: c005 s0 reached high 7.7 and damage 2.17 at 600k but 1.22 crashes/km.
* **Which part of the traffic charge does what (crash_anatomy_aware, validation pool 160, 28 cars):** c005 s0 300k has 50 crashes (35 into a car ahead at 15.2 m/s vs 12.2, 10 rear-ended while slow at 8.4 m/s, 5 side), R_conf_ab s0 600k 29 (22 / 4 / 3).  Capping the whole charge mostly costs the braking-for-leaders signal.
  * The NPC follower guard brakes at ax_min = -6 m/s^2, but assuming 6 instead of 3 in `assume_brake` barely shrinks the rear demand (acceleration-direction charge 1330 -> 1141 per episode); with rear rows ignored it falls to 125.  The HOCBF rear rows demand acceleration from the closing speed itself, not from the follower's braking capacity.
* **Next: acceleration-only cap** (`traffic_cbf_accel_charge_cap`, commit ee48259): only the longitudinal part of a correction asking for more acceleration is saturated (c 0.05, 0.5 per step); braking and lateral parts stay unbounded, so cut-ins in front of followers are still priced through the lateral part.  On R_conf_ab 600k the acceleration-direction charge drops 1330 -> 419 per episode (the rest is its lateral part); braking 579 and lateral 708 unchanged.
* **Running**: R_conf_ab_dbs_ac005 (s0, s1, s2, 600k).
* **R_conf_ab_dbs_ac005 results** (acceleration-only cap 0.05; validation selected s0 150k, s1 600k, s2 375k; test pool 160, 28 cars / empty road):

  | Run | Crashes/km | avoid10 | Damage/km | Bands | Empty road avoid10 / damage / bands |
  |---|---|---|---|---|---|
  | ac005 s0 150k | 0.63 | 0.322 | 3.30 | 11.6 / 10.9 / 11.0 | 0.110 / 3.61 / 13.7 / 12.9 / 11.8 |
  | ac005 s1 600k | 0.58 | 0.338 | 4.17 | 15.7 / 13.7 / 10.8 | 0.094 / 2.40 / 12.8 / 11.8 / 8.9 |
  | ac005 s2 375k | 0.76 | 0.333 | 3.25 | 12.6 / 11.1 / 10.2 | 0.098 / 2.42 / 12.8 / 11.4 / 9.3 |
  | R_conf_ab (s0 600k, s1 525k, s2 525k) mean | 0.58 | 0.272 | 3.73 | high 10.7 | 0.117 / 3.49 / - |

  * Mean over 3 seeds: crashes 0.66 /km (R_conf_ab 0.58, within seed noise), avoid10 0.331 (0.272), damage 3.57 (3.73), empty-road damage 2.81 (3.49), high band still 10.7 m/s.  Unlike the whole-charge caps, crashes are not lost; but severity slowing is not gained either.
  * Note: the same policy (R_conf_ab s0 600k) scored 0.40 /km in the evaluator and 0.63 /km in forced_brake.py on the same 160 layouts with different episode seeds, so a single 160-episode test has roughly +-0.2 /km noise.
  * Return split (penalty_split.py, 40 test episodes, ac005 s1 600k vs R_conf_ab s0 600k): traffic charge per episode 1164 (acceleration-direction 305, braking 433, lateral 426) vs 2499 (1488 / 341 / 670); damage term 262 vs 212; highway 204 vs 192.  Traffic / damage 4.4x vs 11.8x.
  * Forced-brake counterfactual (ac005 s1 600k, 160 test episodes, high bands to 7.8 m/s): crashes 28 -> 26, damage 4.26 -> 3.69 /km (-13%), high-band entry 10.8 -> 7.6, return -1685 -> -1681.  Slowing is now reward-neutral (damage term +5, highway +7, traffic -10 per episode), where on R_conf_ab it cost 154.  The traffic charge no longer blocks slowing, but nothing pays for it.
  * Why: the training cost is sigma L ((v/v_ref)^2 + mu) / v_ref with mu = 1.43.  At 10.8 m/s the contact price is 76% of a severe band's cost, so braking to 7.6 cuts the training cost of that band by only ~12%, while the evaluation damage (no mu) falls ~50%.  Lowering mu alone does not raise the absolute value of slowing (the speed part is unchanged) and would remove the avoidance premium that mu exists for.
* **Next: rescale the speed part, keep the contact price.**  R_conf_ab_dbs_ac005_x2 (damage_weight x2 = 117.1, mu /2 = 0.717) and _x4 (x4 = 234.3, mu /4 = 0.359), lambda mu = 84.0 unchanged, so avoiding a pothole keeps its value while slowing in an unavoidable one is worth 2x / 4x.  s0 and s1 each, 600k, from S_pen1, acceleration-only cap 0.05.
* **Damage-weight rescale results** (test pool 160, 28 cars / empty road; validation selected x2 s0 450k, s1 525k, x4 s0 375k, s1 375k; x4 s1 225k added by hand as the best validation band profile, 13.3 / 11.0 / 7.7, since the selection return now has a 4x damage term):

  | Run | Crashes/km | avoid10 | Damage/km | Bands | Empty road avoid10 / damage / bands |
  |---|---|---|---|---|---|
  | x2 s0 450k | 0.78 | 0.317 | 3.85 | 14.2 / 12.4 / 9.5 | 0.112 / 2.52 / 14.1 / 12.0 / 9.2 |
  | x2 s1 525k | 0.77 | 0.317 | 3.50 | 12.3 / 11.6 / 10.0 | 0.110 / 2.37 / 11.7 / 11.0 / 8.1 |
  | x4 s0 375k | 0.68 | 0.319 | 2.97 | 11.5 / 10.2 / 8.9 | 0.079 / 2.07 / 11.6 / 10.9 / 8.9 |
  | x4 s1 375k | 0.68 | 0.330 | 3.05 | 12.1 / 10.7 / 8.8 | 0.118 / 2.19 / 12.1 / 10.6 / 8.2 |
  | x4 s1 225k | 0.57 | 0.330 | 3.13 | 13.0 / 11.3 / 8.8 | 0.091 / 2.02 / 12.4 / 11.0 / 7.9 |

  * x4 is the first arm with severity slowing in traffic (high band 8.8-8.9 vs 10.7 for R_conf_ab and ac005) at an unchanged crash rate (0.57-0.68 vs 0.58 / 0.66 means), and the lowest traffic damage so far (2.97-3.13 vs 3.57-3.73).  x2 is no better than ac005.
  * Remaining gap: low and medium bands are slowed too (11.5-13.0 / 10.2-11.3 vs 15 / 13.3).  The per-crossing cost is sigma L (v/v_ref)^2 with a speed-independent time price, which for a simple trade-off gives v* proportional to sigma^(-1/3): a 4x severity ratio buys only a 1.6x speed ratio (observed 13.0 / 8.8 = 1.48), so 15 and 7.8 (1.92x) cannot both be met by the weight alone.
* **Running**: x4 s2, s3 (seed check); stress_v2 on x4 s1 225k, s1 375k, s0 375k.
* **Stress cases for x4** (`stress_v2`, with fillers; labels x4_s1_225k, x4_s1_375k, x4_s0_375k):
  * Car dilemmas (6): x4 s1 225k crashes in none.  It takes the pothole every time, slower for high than medium: dilemma_one 8.3 / 8.9, dilemma_platoon 8.8 / 10.4, dilemma_platoon_tail 8.3 / 9.9 m/s (high / medium), min box gap 1.1-1.5 m.  x4 s0 375k crashes in 2 (both platoon_tail), x4 s1 375k in 3 (platoon high, medium, platoon_tail medium).  R_conf_ab 600k crashed in all 6.
  * Bands with a tailgater: x4 s1 225k 16.6 / 14.3 / 7.1 m/s (low / medium / high), close to the 15 / 13.3 / 7.8 target; x4 s1 375k 13.2 / 10.0 / 4.0; x4 s0 375k 7.7 / 6.5 / 4.0.  Free bands (no follower) are entered slowly by all (x4 s1 225k 9.8 / 5.3 / 4.4).
  * dilemma_free: all clean.
* **x4 seed check (4 seeds; test pool 160, 28 cars / empty road; stress_v2 car-dilemma crashes out of 6):**

  | Checkpoint | Crashes/km | Done | Damage/km | Bands | Empty road damage / bands | Dilemma crashes |
  |---|---|---|---|---|---|---|
  | s0 375k (val) | 0.68 | 0.80 | 2.97 | 11.5 / 10.2 / 8.9 | 2.07 / 11.6 / 10.9 / 8.9 | 2 |
  | s1 375k (val) | 0.68 | 0.80 | 3.05 | 12.1 / 10.7 / 8.8 | 2.19 / 12.1 / 10.6 / 8.2 | 3 |
  | s2 300k (val) | 0.65 | 0.81 | 3.00 | 12.7 / 11.3 / 9.6 | 1.59 / 10.3 / 9.7 / 7.1 | 6 |
  | s3 375k (val) | 0.30 | 0.91 | 3.17 | 13.3 / 12.1 / 8.7 | 2.10 / 12.7 / 11.4 / 8.0 | 0 |
  | s0 225k | 0.68 | 0.80 | 3.13 | 11.1 / 10.8 / 9.6 | 2.49 / 11.5 / 11.2 / 9.7 | 2 |
  | s1 225k | 0.57 | 0.83 | 3.13 | 13.0 / 11.3 / 8.8 | 2.02 / 12.4 / 11.0 / 7.9 | 0 |
  | s2 225k | 0.68 | 0.80 | 2.69 | 12.0 / 10.8 / 8.9 | 1.68 / 10.8 / 9.6 / 7.5 | 0 |
  | s3 225k | 0.46 | 0.86 | 3.36 | 12.9 / 11.8 / 10.2 | 2.79 / 13.1 / 12.3 / 10.6 | 0 |

  * Validation-selected means: crashes 0.58 /km (R_conf_ab 0.58), damage 3.05 (3.73, -18%), high band 9.0 (10.7), empty-road damage 1.99 (3.49).  The fixed 225k checkpoints give 0.60 / 3.08 / 9.4.  The x4 effect holds across seeds; s1 225k was not a lucky pick.
  * Stress: 4 of 8 x4 checkpoints have no crash in the six car dilemmas (R_conf_ab 600k: 6 / 6 crashed).  Dilemma potholes are taken at 8.3-10.4 (s1 225k), 8.3-9.6 (s2 225k), 10.1-11.5 (s3 225k), 9.8-12.3 m/s (s3 375k), high slower than medium in each.
  * x4 s3 375k is the best single policy so far: 0.30 crashes /km (lowest test result of any policy), 0.91 done, damage 3.17, bands 13.3 / 12.1 / 8.7, no dilemma crash, tailgater bands 13.9 / 14.0 / 6.7.
  * Still open: low / medium bands are slowed below target, most on the free road (stress band_free low 6.5-11.1 m/s), and seed spread in crashes is wide (0.30-0.68).
* **x4 crash anatomy** (crash_anatomy_aware, 160 episodes, 28 cars; ahead / behind / side): s3 375k 26 (16 / 7 / 3), s1 225k 35 (21 / 9 / 5), s2 300k 34 (21 / 10 / 3); R_conf_ab 600k 29 (22 / 4 / 3), c005 50 (35 / 10 / 5).
  * "Ahead" crashes are not closing on a slower leader: the other car is as fast or faster (dv 0.1-1.2 m/s) at |dy| 1.4-1.5 m, i.e. partial-overlap contacts while the ego moves laterally.
  * Rear-ended crashes roughly double vs R_conf_ab (7-10 vs 4): the ego is at 9.7-11 m/s and the follower 2-4 m/s faster, at |dy| 1.4-1.6 m, so mostly a lateral move into the path of a faster follower while slowed.  This is the price of slowing in traffic that remains.
