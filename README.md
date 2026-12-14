# Drone Racing with Reinforcement Learning in JAX

A simulated Crazyflie quadrotor learns, purely through reinforcement learning, to race through 6-gate tracks it has never seen. It completes 2 laps without crashing on **92.9%** of 16,384 unseen random tracks at ~4 m/s. On the fixed training track, **100%** of 16,384 drones finish the race, with a median lap of **4.38 s**.

<p align="center">
  <img src="figures/stage4_final_lap.gif" width="49%" alt="Final policy racing on the fixed track">
  <img src="figures/stage5_unseen_track.gif" width="49%" alt="Generalist policy on a never-seen track">
</p>
<p align="center"><em>Left: final policy on the fixed track (next gate in green). Right: generalist policy on a track generated on the spot.</em></p>

Everything runs on a **free Google Colab T4 GPU**. Physics, neural networks and the PPO update are compiled into a single JAX program, which reaches up to 300 M simulation steps in under 10 minutes.

---

## 1. Introduction

### The problem

In drone racing, a quadrotor has to fly through a sequence of gates as fast as possible without hitting them. The task is hard for classical control for three reasons:

- **Fast, unstable dynamics.** A quadrotor is underactuated. To move sideways it has to tilt, and to brake it has to tilt the other way.
- **Speed versus safety.** The fastest line cuts corners, but the gate opening leaves only 25 cm of clearance to the frame.
- **Planning ahead.** To keep its speed, the drone has to reach each gate already pointed toward the next one.

Reinforcement learning (RL) avoids designing a trajectory planner and a tracking controller by hand. The agent learns a policy $\pi(a \mid o)$ that maps what it observes directly to control commands, by trial and error, guided only by a reward signal.

### The application

The project is a sequence of **Jupyter notebooks for Google Colab**. Each one adds a single new difficulty, and the same PPO implementation is reused unchanged throughout:

| Notebook | Environment | Main result | Training |
|---|---|---|---|
| `00_setup_jax_crazyflow` | simulator benchmark | GPU saturates at ~16k parallel drones (8–9.5 M steps/s) | — |
| `01_ppo_jax` | point mass → target | final error 3.2 cm | 30 M steps, 25 s |
| `02_drone_2d` | planar drone with attitude | reaches targets by tilting and braking on its own | 60 M steps, 40 s |
| `03_crazyflie_3d` | Crazyflie physics → target | 100% success, median error 3.8 cm | 100 M steps, 110 s |
| `04_drone_racing` | fixed 6-gate track | **100% complete 2 laps, 4.38 s median lap** | 200 M steps, 6.6 min |
| `05_pistas_aleatorias` | new random track every episode | **92.9% on unseen tracks** (specialist: 5.5%) | 300 M steps, 9.6 min |

**Stack:** JAX, [Crazyflow](https://github.com/utiasDSL/crazyflow) (a Crazyflie simulator written in JAX), Optax, MuJoCo for rendering, and Google Colab (T4 GPU).

---

## 2. Development / Techniques Used

### 2.1 Reinforcement learning formulation

Each stage is a Markov Decision Process. At every control step (50 Hz, 20 ms), the agent receives an observation $o_t$ and outputs an action $a_t$. The simulator then advances and returns the next observation and a reward $r_t$. The goal is to maximize the expected discounted return:

$$
J(\pi) = \mathbb{E}_\pi\left[\sum_{t=0}^{\infty} \gamma^t r_t\right], \qquad \gamma = 0.99
$$

With $\gamma = 0.99$ the effective horizon is $1/(1-\gamma) = 100$ steps, or 2 s. Discounting also creates the pressure to be fast, because the same reward is worth more when it comes earlier.

```mermaid
flowchart LR
    A["Agent<br/>policy π (MLP)"] -- "action a: roll, pitch, thrust" --> E["Environment<br/>Crazyflow simulator"]
    E -- "every 20 ms: new observation o + reward r" --> A
    E -- "experience (o, a, r)" --> P["PPO update"]
    P -- "new weights" --> A
```

| Concept | Meaning in this project |
|---|---|
| **State** $s$ | Everything that defines the world: drone position, velocity, orientation, angular velocity, and the gate positions |
| **Observation** $o$ | The state rewritten from the drone's point of view, which is what the network sees |
| **Action** $a$ | `[roll, pitch, thrust]`; the Crazyflie's onboard attitude controller turns this into motor commands |
| **Reward** $r$ | The score of one step: progress, gate bonus, smoothness penalties, crash penalty |

### 2.2 PPO (Proximal Policy Optimization)

PPO was written from scratch in JAX. It is an actor-critic policy-gradient method.

**Gaussian policy.** The actions are continuous, so the actor MLP outputs the mean $\mu_\theta(o)$ of a Gaussian, and the standard deviation $\sigma = e^{\log\sigma}$ is a learned, state-independent parameter:

$$
a \sim \mathcal{N}\big(\mu_\theta(o),\ \sigma^2\big)
$$

$\sigma$ starts at 1, which gives broad exploration, and shrinks as the policy becomes confident: down to 0.17 on the fixed track and 0.09 on random tracks. At evaluation time only the mean is used, so the policy is deterministic.

**Advantage estimation (GAE).** A critic $V_\phi(o)$ estimates the expected return. Advantages are computed backwards over each rollout:

$$
\delta_t = r_t + \gamma (1-d_t)\, V(o_{t+1}) - V(o_t), \qquad
\hat A_t = \sum_{k \ge 0} (\gamma\lambda)^k \delta_{t+k}, \quad \lambda = 0.95
$$

**Clipped objective.** PPO reuses each batch for several gradient passes without letting the policy drift too far from the one that collected the data:

$$
\rho_t = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\text{old}}(a_t \mid o_t)}, \qquad
L^{\text{CLIP}} = \mathbb{E}\Big[\min\big(\rho_t \hat A_t,\ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\Big], \quad \epsilon = 0.2
$$

The total loss adds the critic's squared error $c_v (V - \hat R)^2$ with $c_v = 0.5$. Other details:

- advantage normalization per minibatch;
- orthogonal initialization, with the last actor layer scaled by 0.01 so the drone starts near hover;
- Adam with learning rate 3·10⁻⁴, decaying linearly to 0;
- gradient clipping at norm 0.5.

**Why PPO fits this problem**

- It handles continuous actions naturally.
- It is on-policy and needs many samples, but the GPU simulator makes samples almost free: 262k transitions per update.
- It needs no replay buffer, so the whole algorithm is fixed-shape tensor operations that compile into one JIT program.
- It is stable with default hyperparameters, which worked for every stage without tuning.
- It is the standard choice in RL drone racing (e.g. the Swift system, *Nature* 2023).

### 2.3 Massively parallel training on the GPU with JAX

For RL to actually load the GPU, the **simulator** has to run there too, not just the network. In the usual PyTorch + CPU simulator setup, the GPU mostly waits for small batches.

| Tool | Role |
|---|---|
| `jax.jit` | compiles the entire training loop (rollout + GAE + update) into one XLA program |
| `jax.vmap` | turns single-drone code into batched code; also trains 8 seeds at once |
| `jax.lax.scan` | compiled loops for rollouts and chained updates, with no return to Python |

Python calls `train()` once, and the data never leaves the GPU. The notebook 00 benchmark showed that throughput saturates between 16k and 65k drones. **16,384 parallel environments** was chosen as the knee of the curve: about 85% of peak throughput with a quarter of the memory.

Each PPO update collects 16 steps × 16,384 drones = **262,144 transitions**, then runs 4 epochs × 8 minibatches = **32 gradient steps**. In stage 4 that is 762 updates and ~24k gradient steps, equivalent to roughly 46 days of simulated flight and at least 500k episodes, in under 7 minutes of wall-clock time.

### 2.4 Curriculum of environments

**Stage 1 – point mass.** The action is a 3D acceleration. This validates PPO in isolation: if the agent failed here, the bug would be in the algorithm, not the physics.

![Stage 1 training curves](figures/stage1_training_curves.png)
![Stage 1 evaluation](figures/stage1_evaluation.png)
*Stage 1: before training (grey) the point masses fall or drift; the trained policy reaches all 8 targets in under 1.5 s.*

**Stage 2 – planar drone.** The drone has thrust and attitude, and an inner PD loop runs at 500 Hz. The policy commands collective thrust and a desired angle, which is the same interface as the Crazyflie's *attitude mode*. The action is centered on hover, so the small initial actions keep the drone in the air.

![Stage 2 training curves](figures/stage2_training_curves.png)
![Stage 2 attitude and thrust](figures/stage2_attitude_thrust.png)
*Stage 2: the drone discovers on its own to tilt to the ±34° limit to accelerate and brake, with thrust at 2× hover (near bang-bang control).*

<img src="figures/stage2_animation_frame.png" width="50%" alt="Stage 2 animation frame">

*The 4 planar drones hovering at their targets (stars) after the manoeuvres.*

**Stage 3 – Crazyflie 3D, reach a target.** Crazyflow simulates rigid-body dynamics at 500 Hz, and the policy acts at 50 Hz.

| Element | Choice |
|---|---|
| Observation (21) | target − position, velocity, rotation matrix (9), 0.1·ω, previous action |
| Action (3) | roll, pitch ≤ 0.5 rad; thrust 0.2–1.8 × hover |
| Episode | random length 200–300 steps; ends on ground, leaving the arena, or NaN |
| Network | actor and critic MLPs, 2 × 128, tanh |

The rotation matrix is used instead of a quaternion because it is continuous and unique ($q$ and $-q$ describe the same rotation). The previous action is in the observation because the smoothness penalty depends on it. Episode lengths are randomized to desynchronize resets; with synchronized resets, the critic produced periodic error spikes in stages 1–2.

Reward for stage 3, with $d$ the distance to the target:

$$
r = 5\,(d_{t-1} - d_t) \;+\; 0.5\,e^{-d_t} \;-\; 0.01\,\|a\|^2 \;-\; 0.05\,\|a_t - a_{t-1}\|^2 \;-\; 5\cdot\text{crashed}
$$

**Stage 4 – racing on a fixed track.** The track has 6 square gates of 50 × 50 cm on a 17.6 m loop, at heights of 1.0–1.8 m.

- *Gate crossing.* For gate center $c$ and direction $n$, the signed distance $s = (p - c)\cdot n$ tells which side of the gate plane the drone is on. A crossing happens when $s$ goes from negative to non-negative. The crossing point is interpolated (the drone moves ~10 cm per step at 5 m/s):
  - inside the opening (|offset| < 25 cm) → **passed**, and the target advances to the next gate;
  - on the frame (< 35 cm) → **hit**, and the episode ends.

  Only crossings in the correct direction count, and only for the current target gate, so the drone cannot farm the bonus by going back and forth.
- *Observation (30).* Relative position and direction of the **next two gates**, plus velocity, rotation matrix, ω and the previous action. Seeing the second gate lets the drone exit each gate already turning.
- *Reward.* Compared with stage 3, the proximity bonus is replaced by a gate bonus:

$$
r = 5\,(d_{t-1} - d_t) \;+\; \mathbf{2\cdot\text{passed}} \;-\; 0.01\,\|a\|^2 \;-\; 0.05\,\|a_t - a_{t-1}\|^2 \;-\; 5\cdot\text{hit}
$$

  Here $d$ is the distance to the center of the current target gate. With no reward for staying close, hovering earns nothing, and discounting makes reaching gates sooner worth more.
- *Episodes.* Each episode starts at a random point along the track before a random gate, so every section is trained equally, and runs 300–500 steps (6–10 s).
- *Training.* Roll and pitch up to ~34°, MLPs of 2 × 256, 200 M steps.

**Stage 5 – random tracks.** Each episode uses a new track. The 6 gates are placed on an ellipse with semi-axes of 2–3.8 m, with perturbed angles (±0.25 rad) and radius (×0.8–1.1), heights of 0.8–2.2 m, random rotation and random direction. Laps range from ~13 to ~21 m. The track becomes part of each environment's state and is resampled on reset. Action limits were raised to ~46° of tilt and 0.2–2.2 × hover thrust, and training ran for 300 M steps. The stage 4 track was kept out of training and used only as a test.

![Stage 3 waypoints](figures/stage3_waypoints.gif)
*Stage 3: the Crazyflie flying to a sequence of waypoints (green sphere = current waypoint). It nearly stops at each one.*

### 2.5 Rendering

Evaluation rollouts are replayed in MuJoCo with a chase camera and gate markers (the next gate is shown in green), and recorded to video with `mediapy`.

---

## 3. Results

### 3.1 Stage 3 – reaching a target (Crazyflie 3D)

- **100%** of 16,384 evaluation episodes reach the target with no crashes; median final error **3.8 cm**.
- The median distance drops below 25 cm in ~1.1 s, and 95% of episodes are within 10 cm after ~2 s.
- Training curves show three phases: crashes dominate until ~5 M steps (negative reward), the drone learns to fly to the target between 5 and 15 M, and it refines up to 100 M.
- **Critic loss increases during training** (right panel below): as drones stop crashing, episodes get longer and returns grow in scale and variance. The squared-error loss is not normalized, so its absolute value is not a quality measure; the reward still converges.

![Stage 3 training curves](figures/stage3_training_curves.png)
![Stage 3 evaluation](figures/stage3_evaluation.png)
*Distance to target over 16,384 evaluation episodes (median and 5–95% band).*

- **Critical observation.** Flying through 5 waypoints in sequence, the drone **nearly stops at each one**. This is correct for the trained task, because the $0.5\,e^{-d}$ term rewards staying close, but wrong for racing. It motivated the reward change in stage 4.

![Stage 3 waypoint trajectory](figures/stage3_waypoints_trajectory.png)
*Distance to the current waypoint drops almost to zero before every switch: the drone stops at each point.*

### 3.2 Stage 4 – racing on a fixed track

| Metric (16,384 drones, deterministic policy) | Value |
|---|---|
| Completed 2 laps without crashing | **100%** |
| Median lap time | **4.38 s** |
| Lap time range | 4.26 – 4.68 s |
| Average / peak speed | ~4 m/s / 5.5 m/s |

![Stage 4 trajectory and lap times](figures/stage4_trajectory_lap_times.png)
*Left: trajectory coloured by speed (stars = gates). Right: distribution of the 2nd-lap time over 16,384 drones.*

**Training dynamics**

![Stage 4 training curves](figures/stage4_training_curves.png)

| Phase | Steps | What happens |
|---|---|---|
| Learn to fly | 0–15 M | gates/s ≈ 0; crashes and gate hits dominate |
| Learn to pass | 15–50 M | gates/s rises from 0.05 to 1.1 |
| Refine speed | 50–200 M | gates/s goes from 1.11 to 1.25; σ falls to 0.17 |

<p align="center"><img src="figures/stage4_training_evolution.gif" width="60%" alt="Training evolution"></p>
<p align="center"><em>8 drones flying the policy from 6 moments of training (updates 0, 22, 76, 190, 380, 761). Drones that crash disappear.</em></p>

![Stage 4 evolution frames](figures/stage4_training_evolution_frames.png)
*At update 0 no drone survives 3.6 s; at update 761 all 8 race together.*

**Analysis**

- **The racing line looks like a pilot's.** The drone repeats almost the same line every lap and cuts corners instead of crossing each gate dead-center. It is fastest (~5.5 m/s) on the straight between gates 5 and 0 and slowest (~2 m/s) at gate 4, where it has to turn and climb at the same time.
- **Distance-to-gate rises late in training (1.2 m → 1.58 m), and this is not a regression.** Mid-training, drones hovered near gates without crossing. Once they race continuously, the mean distance becomes the time average along each segment. For straight segments at constant speed this is $\sum L_i^2 / (2\sum L_i) \approx 1.48$ m for this track, which matches the observed plateau.
- **Smooth, near bang-bang control.** Tilt and thrust are used close to their limits, which is the optimum of a reward that values time. The smoothness term only removes abrupt extreme-to-extreme switches.

### 3.3 Stage 5 – generalization to unseen tracks

| Policy / tracks | Success (2 laps) | Crashed within 20 s | Speed |
|---|---|---|---|
| Generalist, stage 4 track (never trained on it) | **100%** | 0% | lap **4.28 s** |
| Generalist, 16,384 unseen tracks | **92.9%** | 10.7% | 4.01 m/s (median) |
| Stage 4 specialist, same unseen tracks | 5.5% | 71.4% | 2.99 m/s |

The success and crash columns measure different things: success means finishing 2 laps, while a crash counts at any point in 20 s (~4–5 laps). The failure rate within the first 2 laps is 7.1%. During training, gates/s reached **1.30**, higher than the 1.25 of the fixed track, even though the track changes every episode.

![Stage 5 training curves](figures/stage5_training_curves.png)

![Stage 5 unseen tracks](figures/stage5_unseen_tracks.png)
*Four unseen tracks seen from above, trajectory coloured by speed. On tracks 0 and 2 the drone crashes (tight turn; bad entry angle). Right: mean lap speed over 16k unseen tracks.*

![Stage 5 evolution frames](figures/stage5_training_evolution_frames.png)
*Training evolution evaluated on the stage 4 track, which the generalist never trained on.*

**Analysis**

- **The specialist memorized its track.** A relative observation is not enough to generalize; training on varied tracks is. This is the strongest result of the project.
- **Where the generalist fails:**
  - tight turns with short segments (< 2 m), where it misses a gate, loops back and crashes; recovering from a missed gate almost never appears in training;
  - poor entry angles relative to the gate direction, with only 25 cm of clearance.

  Both kinds of track are rare in the sampling distribution.
- **Confounding factor.** Stage 5 changed both the track distribution and the action limits. The faster lap on the stage 4 track is probably due to the larger limits, and an ablation is needed to separate the two effects.

### 3.4 Training efficiency

| | 01 | 02 | 03 | 04 | 05 |
|---|---|---|---|---|---|
| Parallel envs | 4,096 | 16,384 | 16,384 | 16,384 | 16,384 |
| Total steps | 30 M | 60 M | 100 M | 200 M | 300 M |
| PPO updates | 228 | 228 | 381 | 762 | 1,144 |
| Network (actor/critic) | 2×64 | 2×64 | 2×128 | 2×256 | 2×256 |
| Obs / action dims | 6 / 3 | 7 / 2 | 21 / 3 | 30 / 3 | 30 / 3 |
| Training time (T4, incl. compile) | 25 s | 40 s | 110 s | 395 s | 579 s |
| Throughput | 1.20 M steps/s | 1.48 M | 0.91 M | 0.51 M | 0.52 M |

Shared hyperparameters: γ = 0.99, λ = 0.95, ε = 0.2, $c_v$ = 0.5, no entropy bonus, 4 epochs × 8 minibatches, Adam 3·10⁻⁴ with linear decay, gradient norm 0.5.

Eight seeds trained simultaneously with `vmap(train)` gave nearly identical curves, so the results are robust and not seed luck.

![Stage 1, 8 seeds](figures/stage1_8_seeds.png)
*8 seeds trained at once with `vmap`: the min–max band is barely visible. The periodic spikes come from synchronized episode resets, which were fixed by randomizing episode length from stage 3 on.*

### 3.5 Limitations

- **No domain randomization.** Mass, thrust and motor delay are fixed, so the policy is not robust to the variations of a real drone.
- **Perfect state observation.** There is no sensor noise and no state estimator.
- **Geometric gates.** Collisions are a rule, not physics, and only the current target gate is checked.
- **Exploration at the end of training.** σ is very low and the learning rate reaches 0, which limits further gains.

### 3.6 Conclusions

- PPO with simple, well-shaped rewards produced a racing policy that finishes **100%** of runs on its track and **92.9%** of unseen tracks, trained in **under 10 minutes on a free GPU**.
- **The agent does exactly what the reward asks.** Replacing one term (the proximity bonus $0.5e^{-d}$ with the gate bonus $2\cdot\text{passed}$) turned a drone that stops at every point into one that races, without changing a line of PPO.
- **Generalization has to be trained.** The specialist fails on 94.5% of new tracks, and track randomization fixes this.
- **Running physics and learning together on the GPU (JAX + Crazyflow) is what makes it practical:** millions of steps per second, with the whole loop as one compiled program.

**Future work**
- Ablation of action limits versus track randomization.
- A curriculum that oversamples hard tracks, and observing 3 gates ahead.
- Domain randomization and sensor noise toward sim-to-real on a real Crazyflie.
- Body-rate control mode and a small entropy bonus to keep exploring.

> Figure labels are in Portuguese, as generated by the notebooks (*recompensa* = reward, *portões/s* = gates/s, *distância* = distance, *std da política* = policy std, *loss do crítico* = critic loss, *M passos* = M steps).

---

## How to run

1. Open a notebook in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run the cells in order. The first cell installs `crazyflow`, `optax` and `mediapy` and configures MuJoCo for headless EGL rendering.
   - Install `crazyflow` **without** the `[gpu]` extra. Colab's JAX already ships with CUDA, and the extra installs a conflicting second CUDA plugin.
3. The first training call compiles for 1–2 minutes (stages 3–5) before the first update is logged.
4. Policies and videos are saved to `MyDrive/dronerl`. Notebook 05 loads the stage 4 policy from there for the specialist comparison.
