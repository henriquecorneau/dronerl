"""Ambientes Gymnasium da serie, do mais simples ao mais completo.

| Classe            | Dinamica                 | Tarefa                                | Notebook |
|-------------------|--------------------------|---------------------------------------|----------|
| PointMassGoTo     | ponto de massa 1D/2D/3D  | ir ate um alvo e parar                | 01, 02   |
| PointMassRace     | ponto de massa 2D/3D     | atravessar portoes (1, varios, pista) | 02, 03, 05 |
| PlanarQuadGoTo    | quadrotor planar (x-z)   | ir ate um alvo e pairar               | 04       |
| QuadGoTo3D        | quadrotor 3D (CTBR)      | ir ate um alvo e pairar               | 07       |
| QuadRace3D        | quadrotor 3D (CTBR)      | corrida por portoes 3D                | 08       |

Todos seguem a mesma receita: acao normalizada em [-1, 1], observacao com grandezas relativas
ao drone (escaladas para ~1), `terminated` para batida/fim e `truncated` para limite de tempo.
"""
from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .physics import (G, quat_from_euler, quat_to_rotmat, step_planar_quad, step_point_mass,
                      step_quadrotor, thrust_from_action)
from .tracks import HIT_FRAME, PASSED, gate_crossing, make_track, track_is_random


def _sample_range(rng: np.random.Generator, value) -> float:
    """Aceita um numero fixo ou um intervalo [lo, hi] (sorteado uniformemente)."""
    if np.isscalar(value):
        return float(value)
    return float(rng.uniform(value[0], value[1]))


# ========================================================================================
# Tarefa "ir ate o alvo"
# ========================================================================================
class _GoToBase(gym.Env):
    """Base das tarefas de ir ate um alvo e ficar la.

    Recompensa por passo (sempre >= 0 antes das penalidades, entao bater nunca "compensa"):
        r = dt * [ w_far * (1 - min(d / d_clip, 1))  +  w_near * exp(-(d / sigma)^2) ]
            - penalidades de comando
    O termo "far" puxa o drone de longe; o termo "near" premia precisao perto do alvo.
    """

    metadata = {"render_modes": []}
    dim = 2
    act_dim = 2

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.dt = self.cfg["dt"]
        self.max_steps = int(round(self.cfg["max_time"] / self.dt))
        self.arena_lo = np.asarray(self.cfg["arena_lo"], dtype=np.float64)
        self.arena_hi = np.asarray(self.cfg["arena_hi"], dtype=np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.act_dim,), dtype=np.float32)
        obs_dim = len(self._get_obs_from(np.zeros(self.dim), np.zeros(self.dim), dummy=True))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    # ---------- hooks das subclasses ----------
    def _reset_dynamics(self):
        raise NotImplementedError

    def _integrate(self, action: np.ndarray):
        raise NotImplementedError

    def _dyn_obs(self, dummy: bool = False) -> np.ndarray:
        return np.zeros(0)

    def _extra_penalty(self, action: np.ndarray) -> float:
        return 0.0

    # ---------- helpers ----------
    def _get_obs_from(self, err, vel, dummy=False) -> np.ndarray:
        P, V = self.cfg["obs_pos_scale"], self.cfg["obs_vel_scale"]
        prev = np.zeros(self.act_dim) if dummy else self.prev_action
        return np.concatenate([err / P, vel / V, self._dyn_obs(dummy), prev]).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        return self._get_obs_from(self.target - self.p, self.v)

    def set_target(self, target):
        """Troca o alvo no meio do episodio (para seguir uma sequencia de waypoints)."""
        self.target = np.asarray(target, dtype=np.float64)

    def get_state(self) -> dict:
        return {"p": self.p.copy(), "v": self.v.copy()}

    # ---------- API Gymnasium ----------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        self.target = rng.uniform(self.cfg["target_lo"], self.cfg["target_hi"])
        self._reset_dynamics()
        self.prev_action = np.zeros(self.act_dim)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        rw = self.cfg["reward"]
        self._integrate(action)
        self.steps += 1

        d = float(np.linalg.norm(self.target - self.p))
        reward = self.dt * (rw["far"] * (1.0 - min(d / rw["d_clip"], 1.0))
                            + rw["near"] * np.exp(-(d / rw["sigma"]) ** 2))
        reward -= rw["action"] * self.dt * float(action @ action)
        reward -= rw["smooth"] * self.dt * float((action - self.prev_action) @ (action - self.prev_action))
        reward -= self._extra_penalty(action)

        crashed = bool(np.any(self.p < self.arena_lo) or np.any(self.p > self.arena_hi))
        if crashed:
            reward -= rw["crash"]
        terminated = crashed
        truncated = (not terminated) and self.steps >= self.max_steps
        self.prev_action = action
        info = {"dist": d, "crashed": crashed, "time": self.steps * self.dt}
        return self._get_obs(), float(reward), terminated, truncated, info


class PointMassGoTo(_GoToBase):
    """Ponto de massa em `dim` dimensoes (1, 2 ou 3) que escolhe a propria aceleracao."""

    def __init__(self, cfg: dict):
        self.dim = self.act_dim = int(cfg["dim"])
        super().__init__(cfg)

    def _reset_dynamics(self):
        self.p = np.asarray(self.cfg["spawn"], dtype=np.float64) \
            + self.np_random.normal(0, self.cfg["spawn_noise"], self.dim)
        self.v = np.zeros(self.dim)

    def _integrate(self, action):
        self.p, self.v = step_point_mass(self.p, self.v, self.cfg["a_max"] * action,
                                         self.dt, self.cfg["k_drag"])


class PlanarQuadGoTo(_GoToBase):
    """Quadrotor no plano vertical (x, z). Acao: [empuxo coletivo, velocidade de arfagem]."""

    dim, act_dim = 2, 2

    def _reset_dynamics(self):
        rng, c = self.np_random, self.cfg
        self.p = np.asarray(c["spawn"], dtype=np.float64) + rng.uniform(-1, 1, 2) * c["spawn_noise"]
        self.v = rng.uniform(-1, 1, 2) * c["spawn_vel"]
        self.theta = float(rng.uniform(-1, 1) * c["spawn_tilt"])
        self.omega = 0.0

    def _integrate(self, action):
        c = thrust_from_action(action[0], self.cfg["c_max"])
        omega_cmd = action[1] * self.cfg["omega_max"]
        self.p, self.v, self.theta, self.omega = step_planar_quad(
            self.p, self.v, self.theta, self.omega, c, omega_cmd,
            self.dt, self.cfg["k_drag"], self.cfg["tau"])

    def _dyn_obs(self, dummy=False):
        if dummy:
            return np.zeros(3)
        return np.array([np.sin(self.theta), np.cos(self.theta), self.omega / self.cfg["omega_max"]])

    def _extra_penalty(self, action):
        return self.cfg["reward"]["rate"] * self.dt * self.omega ** 2

    def get_state(self):
        return {"p": self.p.copy(), "v": self.v.copy(), "theta": self.theta}


class QuadGoTo3D(_GoToBase):
    """Quadrotor 3D com acao CTBR: [empuxo coletivo, wx, wy, wz] (body rates no frame FLU)."""

    dim, act_dim = 3, 4

    def _reset_dynamics(self):
        rng, c = self.np_random, self.cfg
        self.p = np.asarray(c["spawn"], dtype=np.float64) + rng.uniform(-1, 1, 3) * c["spawn_noise"]
        self.v = rng.uniform(-1, 1, 3) * c["spawn_vel"]
        roll, pitch = rng.uniform(-1, 1, 2) * c["spawn_tilt"]
        yaw = rng.uniform(-np.pi, np.pi)
        self.q = quat_from_euler(roll, pitch, yaw)
        self.w = np.zeros(3)

    def _integrate(self, action):
        c = thrust_from_action(action[0], self.cfg["c_max"])
        w_cmd = action[1:] * np.asarray(self.cfg["omega_max"], dtype=np.float64)
        self.p, self.v, self.q, self.w = step_quadrotor(
            self.p, self.v, self.q, self.w, c, w_cmd, self.dt, self.cfg["k_drag"], self.cfg["tau"])

    def _dyn_obs(self, dummy=False):
        if dummy:
            return np.zeros(12)
        R = quat_to_rotmat(self.q)
        return np.concatenate([R.flatten(), self.w / np.asarray(self.cfg["omega_max"])])

    def _extra_penalty(self, action):
        return self.cfg["reward"]["rate"] * self.dt * float(self.w @ self.w)

    def get_state(self):
        return {"p": self.p.copy(), "v": self.v.copy(), "q": self.q.copy(),
                "R": quat_to_rotmat(self.q)}


# ========================================================================================
# Corrida por portoes
# ========================================================================================
class _GateRaceBase(gym.Env):
    """Base das corridas por portoes (ponto de massa ou quadrotor, 2D ou 3D).

    Observacao (tudo relativo ao drone, escalado para ~1):
        [ v/V, (c1 - p)/P, n1, (c2 - c1)/P, n2, <estado extra da dinamica>, ultima acao ]
    onde c1, n1 sao o centro e a normal do proximo portao e c2, n2 os do portao seguinte.

    Recompensa (Song et al., 2021):
        r = progress * (d_{t-1} - d_t) + gate * [passou] - crash * [bateu]
            - action * |a|^2 - smooth * |a - a_prev|^2 - <penalidade extra>
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.dt = self.cfg["dt"]
        self.n_laps = self.cfg.get("n_laps", 1)
        self.max_steps = int(round(self.cfg["max_time"] / self.dt))
        self.arena_lo = np.asarray(self.cfg["arena_lo"], dtype=np.float64)
        self.arena_hi = np.asarray(self.cfg["arena_hi"], dtype=np.float64)
        self.track = make_track(self.cfg["track"], rng=np.random.default_rng(self.cfg.get("track_seed", 0)))
        self.dim = self.track.dim
        self.act_dim = self._act_dim()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.act_dim,), dtype=np.float32)
        obs_dim = 5 * self.dim + len(self._dyn_obs(dummy=True)) + self.act_dim
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    # ---------- hooks das subclasses ----------
    def _act_dim(self) -> int:
        raise NotImplementedError

    def _reset_dynamics(self, n0: np.ndarray):
        raise NotImplementedError

    def _integrate(self, action: np.ndarray):
        raise NotImplementedError

    def _dyn_obs(self, dummy: bool = False) -> np.ndarray:
        return np.zeros(0)

    def _extra_penalty(self, action: np.ndarray) -> float:
        return 0.0

    # ---------- helpers ----------
    @property
    def gates_to_finish(self) -> int:
        n = self.track.n_gates
        return self.n_laps * n if self.track.loop else n

    def _gate_index(self, k: int) -> int:
        n = self.track.n_gates
        return (self.start_gate + k) % n if self.track.loop else min(k, n - 1)

    def _gate(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        i = self._gate_index(k)
        return self.track.centers[i], self.track.normals[i], self.track.axes[i]

    def _get_obs(self) -> np.ndarray:
        c1, n1, _ = self._gate(self.gates_passed)
        c2, n2, _ = self._gate(self.gates_passed + 1)
        P, V = self.cfg["obs_pos_scale"], self.cfg["obs_vel_scale"]
        return np.concatenate([self.v / V, (c1 - self.p) / P, n1, (c2 - c1) / P, n2,
                               self._dyn_obs(), self.prev_action]).astype(np.float32)

    def _dist_to_next_gate(self) -> float:
        c, _, _ = self._gate(self.gates_passed)
        return float(np.linalg.norm(c - self.p))

    def set_gate_width(self, width: float):
        """Usado pelo curriculum: muda a abertura dos portoes (vale ja no proximo passo)."""
        self.cfg["track"]["width"] = float(width)
        self.track.width = float(width)

    def get_state(self) -> dict:
        return {"p": self.p.copy(), "v": self.v.copy()}

    # ---------- API Gymnasium ----------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng, c = self.np_random, self.cfg
        if track_is_random(c["track"]):
            self.track = make_track(c["track"], rng=rng)
        n = self.track.n_gates
        self.start_gate = int(rng.integers(n)) if (c.get("random_start_gate") and self.track.loop) else 0
        c0, n0, ax0 = self._gate(0)
        dist = _sample_range(rng, c["start_dist"])
        lateral = ax0.T @ rng.uniform(-1, 1, self.dim - 1) * c.get("start_lateral", 0.0)
        p0 = c0 - dist * n0 + lateral + rng.normal(0, c.get("start_noise", 0.0), self.dim)
        self.p = np.clip(p0, self.arena_lo + 0.5, self.arena_hi - 0.5)
        self._reset_dynamics(n0)
        self.prev_action = np.zeros(self.act_dim)
        self.gates_passed = 0
        self.steps = 0
        self.prev_dist = self._dist_to_next_gate()
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        rw = self.cfg["reward"]
        p_prev = self.p.copy()
        self._integrate(action)
        self.steps += 1

        dist = self._dist_to_next_gate()
        reward = rw["progress"] * (self.prev_dist - dist)
        reward -= rw["action"] * float(action @ action)
        reward -= rw["smooth"] * float((action - self.prev_action) @ (action - self.prev_action))
        reward -= self._extra_penalty(action)

        terminated, crashed, finished = False, False, False
        c, n, ax = self._gate(self.gates_passed)
        result = gate_crossing(p_prev, self.p, c, n, ax, self.track.width, self.track.frame)
        if result == PASSED:
            self.gates_passed += 1
            reward += rw["gate"]
            if self.gates_passed >= self.gates_to_finish:
                terminated, finished = True, True
        elif result == HIT_FRAME:
            terminated, crashed = True, True
        if np.any(self.p < self.arena_lo) or np.any(self.p > self.arena_hi):
            terminated, crashed = True, True
        if crashed:
            reward -= rw["crash"]

        truncated = (not terminated) and self.steps >= self.max_steps
        self.prev_dist = self._dist_to_next_gate()
        self.prev_action = action
        info = {"gates_passed": self.gates_passed, "crashed": crashed, "finished": finished,
                "time": self.steps * self.dt}
        return self._get_obs(), float(reward), terminated, truncated, info


class PointMassRace(_GateRaceBase):
    """Ponto de massa (2D ou 3D, conforme a pista) que escolhe a propria aceleracao."""

    def _act_dim(self):
        return self.dim                # acao = aceleracao desejada em cada eixo

    def _reset_dynamics(self, n0):
        self.v = np.zeros(self.dim)

    def _integrate(self, action):
        self.p, self.v = step_point_mass(self.p, self.v, self.cfg["a_max"] * action,
                                         self.dt, self.cfg["k_drag"])


class QuadRace3D(_GateRaceBase):
    """Quadrotor 3D (CTBR) correndo por portoes 3D. Acao: [empuxo, wx, wy, wz] em [-1, 1]."""

    def _act_dim(self):
        return 4

    def _reset_dynamics(self, n0):
        rng, c = self.np_random, self.cfg
        yaw = np.arctan2(n0[1], n0[0]) + rng.uniform(-1, 1) * c.get("spawn_yaw_noise", 0.0)
        roll, pitch = rng.uniform(-1, 1, 2) * c.get("spawn_tilt", 0.0)
        self.q = quat_from_euler(roll, pitch, yaw)
        self.v = c.get("start_speed", 0.0) * n0
        self.w = np.zeros(3)

    def _integrate(self, action):
        c = thrust_from_action(action[0], self.cfg["c_max"])
        w_cmd = action[1:] * np.asarray(self.cfg["omega_max"], dtype=np.float64)
        self.p, self.v, self.q, self.w = step_quadrotor(
            self.p, self.v, self.q, self.w, c, w_cmd, self.dt, self.cfg["k_drag"], self.cfg["tau"])

    def _dyn_obs(self, dummy=False):
        if dummy:
            return np.zeros(12)
        R = quat_to_rotmat(self.q)
        return np.concatenate([R.flatten(), self.w / np.asarray(self.cfg["omega_max"])])

    def _extra_penalty(self, action):
        return self.cfg["reward"]["rate"] * self.dt * float(self.w @ self.w)

    def get_state(self):
        return {"p": self.p.copy(), "v": self.v.copy(), "q": self.q.copy(),
                "R": quat_to_rotmat(self.q)}


# ========================================================================================
# Utilitario: rodar um episodio com qualquer politica
# ========================================================================================
def run_episode(env: gym.Env, policy, seed: int | None = None, on_step=None) -> dict:
    """Roda um episodio. `policy(obs) -> action`. Devolve trajetoria e metricas.

    on_step(env, k): funcao opcional chamada a cada passo (ex.: trocar o alvo).
    Retorna dict com arrays empilhados de cada chave de env.get_state() (p, v, R, ...),
    alem de "action", "reward", "speed", "return" e o ultimo `info`.
    """
    base = env.unwrapped
    obs, info = env.reset(seed=seed)
    states = [base.get_state()]
    actions, rewards, done, k = [], [], False, 0
    while not done:
        if on_step is not None:
            on_step(base, k)
            obs = base._get_obs()
        a = np.asarray(policy(obs), dtype=np.float64)
        obs, r, terminated, truncated, info = env.step(a)
        states.append(base.get_state())
        actions.append(np.clip(a, -1, 1)); rewards.append(r)
        done = terminated or truncated
        k += 1
    out = {key: np.array([s[key] for s in states]) for key in states[0]}
    out["action"] = np.array(actions)
    out["reward"] = np.array(rewards)
    out["speed"] = np.linalg.norm(out["v"], axis=-1)
    out["traj"] = out["p"]
    out["return"] = float(np.sum(rewards))
    out.update(info)
    out.setdefault("finished", False)
    return out
