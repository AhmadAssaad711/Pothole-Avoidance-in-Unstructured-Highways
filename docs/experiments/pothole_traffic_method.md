# Problem formulation and method (draft)

Draft section for the pothole-avoidance + laneless-highway write-up. Every
number below was checked against the code and the `S_pen1` run configuration
(`artifacts/potholes/sev_v1/S_pen1/run_pothole_full_s0/config.json`) on
2026-11-20. Notes marked **[check]** flag places where the wording you planned
does not match the implementation.

---

## 1. Reinforcement learning and why PPO

We cast driving as a Markov decision process $(\mathcal S,\mathcal A,P,r,\gamma)$.
At each decision step the agent observes $s_t$, applies $a_t\sim\pi_\theta(\cdot\mid s_t)$
and receives $r_t$. It maximises the expected discounted return
$J(\theta)=\mathbb E_{\pi_\theta}\big[\sum_t\gamma^t r_t\big]$.

We use Proximal Policy Optimization (PPO). It is an on-policy actor-critic
method that maximises the clipped surrogate

$$
L^{\text{CLIP}}(\theta)=\mathbb E_t\Big[\min\big(\rho_t(\theta)\hat A_t,\ \operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\Big],
\qquad \rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_\text{old}}(a_t\mid s_t)},
$$

with generalised advantage estimates $\hat A_t$.

We chose PPO mainly for stability. The clipped ratio bounds how far one update
can move the policy. This matters here because the reward mixes terms of very
different scales: a dense tracking reward of order 1 per step, a pothole-damage
price of order 10–100 per contact, and terminal penalties of −500. PPO also
learns reliably with continuous actions, so the same algorithm and settings
serve the traffic-free and traffic tasks. It is also the algorithm of the
laneless-highway study, so the two policies stay comparable.

Exploration uses generalised state-dependent exploration (gSDE). The noise is a
function of the state, resampled every 20 steps, so exploratory actions are
smooth over time rather than white noise. This matters for the lateral
manoeuvres in Section 3.

Settings:
- $\gamma=0.98$, GAE $\lambda=0.95$, clip $\epsilon=0.2$, learning rate $3\cdot10^{-4}$.
- 4 parallel environments × 1875 steps per rollout; minibatch 500; 5 epochs.
- Separate actor and critic MLPs, [256, 128] each.
- gSDE with $\log\sigma_0=-2$; no entropy bonus.

---

## 2. Simulator and vehicle dynamics

### 2.1 The laneless highway environment

The environment is the lab's lane-free highway (`lane-free-v0`), built on the
highway-env rendering and road classes:
- A **380 m ring road, 10.2 m wide, with no lanes**. Vehicles can take any
  lateral position.
- Physics runs at 100 Hz ($\Delta t=0.01$ s). The policy acts at 20 Hz, and
  each action is held for 5 physics steps.
- Surrounding traffic follows the **MTM** lane-free driver model:
  - car-following plus lateral interaction forces;
  - each driver has a persistent personality: 50% aggressive, 25% normal, 25% cautious;
  - desired speeds are drawn from 15–25 m/s;
  - drivers sense leaders up to 90 m away.
- Initial scenes are spawned collision-free, and a collision ends the episode.
- All vehicles are 3.5 m × 1.8 m.
- The highway study ran 55 vehicles. The joint task uses 28 (half density).

### 2.2 Ego dynamics: planar point mass, not a kinematic bicycle **[check]**

The simulator does **not** use highway-env's kinematic bicycle model. Every
vehicle, ego included, is a **planar point mass (double integrator)** driven
directly by longitudinal and lateral accelerations in the road frame
(`LaneFreeVehicle.step`, `_integrate`):

$$
\begin{aligned}
x_{k+1}&=x_k+v_{x,k}\Delta t+\tfrac12 a_{x,k}\Delta t^2, & v_{x,k+1}&=v_{x,k}+a_{x,k}\Delta t,\\
y_{k+1}&=y_k+v_{y,k}\Delta t+\tfrac12 a_{y,k}\Delta t^2, & v_{y,k+1}&=v_{y,k}+a_{y,k}\Delta t,
\end{aligned}
$$

subject to:
- $a_x,a_y\in[-3,3]$ m/s²;
- $0\le v_x\le 45$ m/s;
- $|v_y|\le 0.3\max(v_x,1)$;
- $x$ taken modulo $L=380$ m;
- the body kept inside $y\in[w/2,\,W-w/2]$.

The heading $\psi=\operatorname{atan2}(v_y,v_x)$ is only derived, for rendering.
The lateral-speed cap bounds it at $|\psi|\le\arctan 0.3\approx16.7^\circ$.

So the paper should say "planar point-mass (double-integrator) dynamics with
bounded accelerations and a lateral-speed constraint", not "kinematic bicycle".
The traffic CBF of the highway study assumes the same double integrator.

To keep a bicycle-model narrative, introduce the bicycle as the
*interpretation* of the actions (Section 3.3), not as the simulated dynamics.
Alternatively, change the simulator, which would invalidate the existing
results.

### 2.3 Wheel trajectories

The damage model needs where the tyres go, not just the body centre. We attach
four "assumed" wheel centres to the body at fixed offsets $o_i$. They match a
3.5 m city car:
- wheelbase $\ell=2.4$ m, centred, so 0.55 m overhangs;
- track $b=1.5$ m.

$$
o_i\in\{(+1.2,+0.75),\ (+1.2,-0.75),\ (-1.2,+0.75),\ (-1.2,-0.75)\}\ \text{m},\qquad
p_i(t)=\begin{bmatrix}x(t)\\y(t)\end{bmatrix}+R(\psi)\,o_i .
$$

**[check]** The contact tracker currently uses $\psi=0$: the wheel pattern
translates with the body but does not rotate. The geometry code supports a
heading, but the tracker does not pass one. At the typical heading
($|v_y|/v_x$ of a few percent) the error is centimetres. At the 16.7° bound a
front wheel would shift by $1.2\sin16.7^\circ\approx0.34$ m. State this as an
assumption, or pass $\psi$ to the tracker; that is a one-line change, but it
would need re-evaluation.

During one physics frame each wheel centre sweeps the straight segment from
$p_i(t_k)$ to $p_i(t_{k+1})$. Its speed is $v_{ik}=\|p_i(t_{k+1})-p_i(t_k)\|/\Delta t$.

---

## 3. Observation, action and reward

### 3.1 Observation (87 features)

1. **Traffic table**, 6 rows × 5 features: the ego and its 5 nearest neighbours.
   - Neighbour rows: $[\Delta x/90,\ \Delta y/W,\ v_x/24,\ v_y/7.2,\ v_d/24]$, where $v_d$ is the neighbour's desired speed.
   - Ego row: its unused $\Delta x,\Delta y$ slots carry the normalised ego $y$ and the highway reward's target $y^*$, followed by $v_x,v_y$ and the target speed.
2. **Previous executed action** (2).
3. **Pothole slots**, 6 × 8, for the visible potholes sorted by distance. A pothole is visible from 80 m ahead of the front axle until the rear axle passes it. Per slot:
   - presence;
   - near-edge distance / preview;
   - lateral offset / ($W/2$);
   - semi-axes / 2 m;
   - $\sin2\theta$ and $\cos2\theta$ (the doubled angle, because an ellipse is symmetric under a half turn);
   - severity / 2.
4. **Corridor block** (7) for the next hazard group, i.e. the potholes overlapping the nearest one longitudinally:
   - group present;
   - group distance;
   - whether a contact-free constant-$y$ corridor exists;
   - whether the current $y$ is blocked;
   - signed offset to the nearest corridor centre;
   - corridor half-width;
   - the group's maximum severity.

(Implementation note: the buffer stores a further 72 CBF-context values. The
feature extractor drops them, so the networks see 87.)

### 3.2 Action

The policy outputs $a=(u_x,u_y)\in[-1,1]^2$.

**Longitudinal (throttle/brake).** $a_x=3u_x$ m/s². A speed floor stops the
policy braking below $v_{\min}=4$ m/s:
$a_x\leftarrow\max\big(a_x,\min(0,(v_{\min}-v_x)/\Delta t_\pi)\big)$, with
$\Delta t_\pi=0.05$ s.

**Lateral (steering).** $u_y$ is a *target lateral position*, not an
acceleration:
$y^*=y_{lo}+\tfrac12(u_y+1)(y_{hi}-y_{lo})$, with $y_{lo}=w/2+0.2$ and
$y_{hi}=W-y_{lo}$. A fixed PD law tracks it:

$$
a_y=\operatorname{clip}\big(k_p(y^*-y)-k_d v_y,\ -3,\ 3\big),\qquad k_p=3,\ k_d=2.5 .
$$

Why a position target: with acceleration actions, independent Gaussian noise
averages out and never produces a held 1.5–3 m side-step, so PPO never sees
an avoided pothole.

**Road-edge filter.** $a_y$ is limited to the interval for which, after
holding it for one policy step, braking at $d=2.5$ m/s² still stops the body
0.05 m inside the edge:

$$
y_s(a)=y+v_y\Delta t_\pi+\tfrac12 a\Delta t_\pi^2+\frac{v_1|v_1|}{2d}\in[y_{\min},y_{\max}],\qquad v_1=v_y+a\Delta t_\pi .
$$

$y_s$ is monotone in $a$, so the admissible set is an interval, found by
bisection. This filter acts only on the road edge, never on traffic.

### 3.3 Tying the actions to steering and throttle

The executed command is the acceleration pair $(a_x,a_y)$:
- $a_x$ is the **throttle/brake** command;
- $a_y$ is the **steering** command.

Under a kinematic bicycle with wheelbase $\ell$ and small slip, the lateral
acceleration at speed $v$ is $a_{\text{lat}}\approx v^2\tan\delta/\ell$. The
equivalent front steering angle of a commanded $a_y$ is therefore

$$
\delta\approx\arctan\!\Big(\frac{\ell\,a_y}{v_x^2}\Big),\qquad
a_{\text{lat}}\approx a_y\cos\psi-a_x\sin\psi\ \ (\text{road}\to\text{body frame}).
$$

At 15 m/s the full $a_y=3$ m/s² corresponds to $\delta\approx1.8^\circ$. The
lateral-speed cap $|v_y|\le0.3v_x$ plays the role of a maximum course angle.

This is the bridge to use in the paper:
- the policy commands accelerations;
- a real vehicle would realise them through a longitudinal controller and a steering law of the form above;
- the simulator integrates the accelerations directly.

### 3.4 Reward

$$
r_t=r^{\text{hw}}_t+r^{\text{dmg}}_t+r^{\text{shape}}_t+r^{\text{low}}_t+r^{\text{term}}_t .
$$

**Highway term.** Reward of the laneless-highway study, after Karalakou et al.:

$$
r^{\text{hw}}=\frac{\varepsilon}{\varepsilon+w_x c_x+w_y c_y+w_f c_f}+w_p\,\operatorname{clip}(\text{progress})-w_j\,c_{\text{jerk}}
\ \big[-2.5\ \text{on collision},\ +0.5\ \text{on an overtake}\big],
$$

where:
- $c_x=|v_x-v_d|/v_d$;
- $c_y=|y-y^*|/W$;
- $c_f$ is a potential-field cost from the neighbours.

Weights: $\varepsilon=0.4$, $w_x=1$, $w_y=0.417$ (0.65 in the highway study),
$w_f=1$, $v_d=16$ m/s, $w_p=0.05$, $w_j=0.02$.

**Damage term.** $r^{\text{dmg}}=-\lambda_D C_t$, with $\lambda_D=58.57$ and
$C_t$ the training cost of Section 4.

**Avoidance shaping.** $r^{\text{shape}}=-\,\operatorname{clip}(1-d_g/40,0,1)\cdot d_c$:
- $d_g$ is the distance to the next hazard group;
- $d_c$ is the lateral distance from the body centre to the nearest contact-free corridor, shrunk by 0.3 m.

**Low-speed price.** $r^{\text{low}}=-1.29\,(1-v_x/6.97)$ below 6.97 m/s.

**Terminals.**
- −500 for leaving the road;
- −500 for a stall (less than 30 m progress in 10 s);
- −500 for a collision (traffic task).

Completing the 340 m route or timing out is a truncation, and the critic
bootstraps through it.

---

## 4. The pothole damage model

Each pothole $j$ is an ellipse with centre $c_j$, semi-axes $a_j\ge b_j$,
orientation $\theta_j$ and severity $\sigma_j\in\{0.5,1,2\}$ (low, medium,
high). A wheel centre is inside when

$$
\big(R(-\theta_j)(p-c_j)\big)^\top\operatorname{diag}(a_j^{-2},b_j^{-2})\,\big(R(-\theta_j)(p-c_j)\big)\le1 .
$$

For every physics frame $k$, wheel $i$ and pothole $j$, the exact
segment–ellipse intersection gives the fraction $f_{ijk}\in[0,1]$ of the wheel's
swept segment that lies inside. The frame's modeled damage is

$$
D_k=\Delta t\sum_{i=1}^{4}\sum_j f_{ijk}\,\sigma_j\left(\frac{v_{ik}}{v_{\text{ref}}}\right)^{p},\qquad v_{\text{ref}}=16\ \text{m/s}.
$$

For a steady crossing of chord length $\ell_c$ at speed $v$, one wheel accrues

$$
D=\sigma\,\ell_c\,\frac{v^{\,p-1}}{v_{\text{ref}}^{\,p}} .
$$

The main line uses $p=3$, so the damage of a crossing grows with the square of
the speed. Two levers reduce damage: avoiding the pothole (driving round it)
removes it entirely, while slowing down reduces it quadratically.
**[check]** The evaluator's manifest text still says $p=2$; the computed
damage uses each run's $p$ (3 for S_pen1).

**Training cost.** A speed-independent contact price $\mu=1.434$ is added:

$$
C=\sum_{i,j}\Delta t\,f_{ijk}\,\sigma_j\Big[\Big(\frac{v_{ik}}{v_{\text{ref}}}\Big)^{p}+\mu\,\frac{v_{ik}}{v_{\text{ref}}}\Big],
$$

i.e. $\sigma\ell_c[(v/v_\text{ref})^{p-1}+\mu]/v_\text{ref}$ per crossing.
Slowing shrinks only the first part, and only avoidance removes the second. So
avoidance has a value that slowing cannot replace, while unavoidable bands
still reward slowing in proportion to severity. Evaluation reports the
uncharged $D$ only.

**Metrics.**
- Modeled damage per km.
- Avoid rate: the share of avoidable potholes hit more than 10% deep, measured from the rim toward the centre; shallower grazes are ignored.
- Mean entry speed into unavoidable bands, per severity.

**Scenarios.** Dense 340 m routes with three kinds of hazard group:
- avoidable gates and patches;
- road-spanning bands that cannot be avoided;
- randomised orientations.

Validation and test pools are fixed and disjoint from training draws.

---

## 5. Joining pothole avoidance with the laneless highway

### 5.1 What changes in the formulation

- **Traffic.** 28 vehicles on the ring, ego included: half the highway study's
  density. They are the same MTM drivers as in the highway study.
- **Collision terminal.** A collision ends the episode with −500, the same as
  leaving the road. The highway reward's own −2.5 is negligible next to the
  damage scale ($\lambda_D\approx59$).
- **Route frame.** With traffic the ego keeps the simulator's collision-free
  spawn state. Moving it to the scenario start broke the spawn safety check.
  The potholes live in route coordinates offset to wherever the ego spawned.
- **Combined reward.** The pothole reward already contains the full highway
  reward. Its traffic terms (time gap, potential field, overtakes) switch on
  when neighbours are present.
- **Pothole-aware traffic** (user decision, 2026-11-20). Each surrounding
  driver $n$ lowers its desired speed ahead of any pothole whose lateral span
  overlaps its footprint (±0.3 m). It approaches no faster than its comfortable
  deceleration $b=2$ m/s²:

$$
v^{d}_{n}=\min\Big(v^{d,0}_n,\ \min_{j\in\text{ahead}}\sqrt{v_{\sigma_j}^{*2}+2b\,d_{nj}}\Big),\qquad
v^*_\sigma=\operatorname{interp}(\sigma;\ 0.5,1,2\ \mapsto\ 15,13.3,7.8\ \text{m/s}),
$$

  where $d_{nj}$ is the distance from its front bumper to the pothole's near
  edge (0 while over it). The followers react through ordinary car-following.

### 5.2 What we had to fix, and what we learned

1. **Policies trained for one task fail the other.**
   - S_pen1 (pothole policy) at 28 vehicles: 95% of routes end in a collision (8.2 per km). Its pothole skill is intact.
   - The highway policy hits 38% of avoidable potholes and does not slow for bands.
   - Under the pothole task's strict road edge the highway policy leaves the road in 96% of episodes, because it rides the edge its own environment only clamps.
2. **Training on the combined reward alone did not work.**
   - Fine-tuned from S_pen1 or trained from scratch: 3–7 crashes per km.
   - Fine-tuning eroded the pothole skill: damage rose from 1.1 to about 4 per km.
   - Short routes, density mixes and a dense safety penalty did not fix it.
3. **The binding constraint was the traffic, not the policy.**
   - With the original MTM drivers (blind to potholes, aiming for 15–25 m/s), slowing to pothole speed makes the closing followers a hazard.
   - Diagnostics with a safety filter showed this. A single follower at 40–100 m, closing at about 13 m/s, already forces the ego out of the way. Without a filter that one car hits the ego on 17% of routes.
   - Changing only the traffic (cautious drivers at 10–16 m/s) brought the unchanged policy close to its traffic-free damage.
   - So the fix belongs in the traffic model: pothole-aware drivers, Section 5.1.
   - (Two smaller issues found along the way: the highway CBF's road-edge barrier blocked pothole side-steps, and the original MTM followers rear-end a braking ego. The final method uses no filter.)
4. **No safety filter at deployment.** The deployed controller is the RL policy alone.
5. **Exploration collapse when fine-tuning.**
   - S_pen1 ends its training with gSDE noise $\log\sigma\approx-3.4$, against −2 at initialisation, and fine-tuning shrinks it further.
   - The joint runs reset it to −2 after loading S_pen1 (`init_reset_log_std`), so the policy can explore traffic behaviours.

Current status: no-filter fine-tuning in pothole-aware traffic is running
(arms W_*, X_*; see `pothole_avoidance_tuning.md`). With aware traffic, the
traffic-free S_pen1 already crashes less (5.2 per km against 8.2) and keeps its
pothole skill: 1.5 damage per km, bands entered at 9.5 / 8.8 / 8.2 m/s.
