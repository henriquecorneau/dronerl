"""Corrida 3D com N quadrotores simulados em lote, inteiramente na GPU (PyTorch).

`VecQuadRace3D` reproduz exatamente o `dronerl.envs.QuadRace3D` (mesma dinamica, mesma recompensa,
mesma observacao de 31 numeros), so que com todos os N drones como tensores de shape (N, ...).
Um passo de simulacao e um punhado de operacoes de tensor, independente de N: com milhares de
drones a GPU fica ocupada e o custo por drone despenca.

Detalhes de projeto pensados para GPU:
- nada de laços em Python sobre drones e nenhuma sincronizacao GPU->CPU dentro de step();
- o reset automatico e feito com `torch.where`: geramos um estado inicial novo para todos e so
  aplicamos onde o episodio acabou (formas fixas, sem indexacao dinamica);
- a observacao final antes do reset vai em info["final_obs"], para o PPO fazer bootstrap do valor
  quando o episodio e truncado por tempo.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from .physics import G
from .tracks import make_track


# ----------------------------------------------------------------------------------------
# Quaternions em lote: q tem shape (..., 4) no formato (w, x, y, z)
# ----------------------------------------------------------------------------------------
def quat_mul_b(q, r):
    w1, x1, y1, z1 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    w2, x2, y2, z2 = r[..., 0], r[..., 1], r[..., 2], r[..., 3]
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)


def quat_exp_b(rv):
    """Quaternion do vetor de rotacao rv (..., 3)."""
    ang = torch.sqrt((rv * rv).sum(-1))
    small = ang < 1e-8
    safe = torch.where(small, torch.ones_like(ang), ang)
    k = torch.where(small, 0.5 * torch.ones_like(ang), torch.sin(0.5 * safe) / safe)
    return torch.cat([torch.cos(0.5 * ang)[..., None], k[..., None] * rv], -1)


def quat_integrate_b(q, w_body, dt: float):
    qn = quat_mul_b(q, quat_exp_b(w_body * dt))
    return qn / torch.sqrt((qn * qn).sum(-1))[..., None]


def quat_to_rotmat_b(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1)
    return R.reshape(tuple(q.shape[:-1]) + (3, 3))


def quat_from_euler_b(roll, pitch, yaw):
    """Euler ZYX: R = Rz(yaw) Ry(pitch) Rx(roll). Entradas de shape (...)."""
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    return torch.stack([cr * cp * cy + sr * sp * sy,
                        sr * cp * cy - cr * sp * sy,
                        cr * sp * cy + sr * cp * sy,
                        cr * cp * sy - sr * sp * cy], -1)


# ----------------------------------------------------------------------------------------
# Ambiente vetorizado
# ----------------------------------------------------------------------------------------
class VecQuadRace3D:
    """N quadrotores (CTBR) correndo na mesma pista 3D, simulados em lote no `device`.

    API (tudo em tensores no device):
        obs = env.reset()                                   # (N, 31)
        obs, reward, terminated, truncated, info = env.step(action)   # action (N, 4) em [-1, 1]
    Episodios que terminam sao reiniciados automaticamente; `obs` ja e do episodio novo.
    info: final_obs (N, 31), finished, crashed (N,) bool, gates_passed (N,), time (N,), ep_return (N,)
    """

    obs_dim, act_dim = 31, 4

    def __init__(self, cfg: dict, n_envs: int, device: str = "cuda", seed: int = 0, dtype=None):
        self.cfg = copy.deepcopy(cfg)
        c = self.cfg
        self.n = int(n_envs)
        self.device = torch.device(device)
        self.dtype = dtype if dtype is not None else torch.float32
        self.track = make_track(c["track"], rng=np.random.default_rng(c.get("track_seed", 0)))
        assert self.track.loop and self.track.dim == 3, "o ambiente em GPU usa pistas 3D fechadas"
        self.G = self.track.n_gates
        self.centers, self.normals = self._t(self.track.centers), self._t(self.track.normals)
        self.axes = self._t(self.track.axes)                     # (G, 2, 3)
        self.width, self.frame = float(self.track.width), float(self.track.frame)

        self.dt, self.c_max, self.k_drag = c["dt"], c["c_max"], c["k_drag"]
        self.alpha = 1.0 - float(np.exp(-c["dt"] / c["tau"]))
        self.omega_max = self._t(c["omega_max"])
        self.g_vec = self._t([0.0, 0.0, G])
        self.arena_lo, self.arena_hi = self._t(c["arena_lo"]), self._t(c["arena_hi"])
        self.max_steps = int(round(c["max_time"] / self.dt))
        self.gates_to_finish = c.get("n_laps", 1) * self.G
        sd = c["start_dist"]
        self.start_dist = (float(sd), float(sd)) if np.isscalar(sd) else (float(sd[0]), float(sd[1]))

        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        N = self.n
        self.p = torch.zeros((N, 3), dtype=self.dtype, device=self.device)
        self.v = torch.zeros((N, 3), dtype=self.dtype, device=self.device)
        self.q = torch.zeros((N, 4), dtype=self.dtype, device=self.device)
        self.w = torch.zeros((N, 3), dtype=self.dtype, device=self.device)
        self.prev_action = torch.zeros((N, 4), dtype=self.dtype, device=self.device)
        self.prev_dist = torch.zeros((N,), dtype=self.dtype, device=self.device)
        self.ep_return = torch.zeros((N,), dtype=self.dtype, device=self.device)
        self.start_gate = torch.zeros((N,), dtype=torch.long, device=self.device)
        self.gates_passed = torch.zeros((N,), dtype=torch.long, device=self.device)
        self.steps = torch.zeros((N,), dtype=torch.long, device=self.device)

    # ---------- helpers ----------
    def _t(self, x):
        return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=self.dtype, device=self.device)

    def _rand(self, *shape):
        return torch.rand(shape, generator=self.gen, dtype=self.dtype, device=self.device)

    def _randn(self, *shape):
        return torch.randn(shape, generator=self.gen, dtype=self.dtype, device=self.device)

    def _gate(self, k):
        i = (self.start_gate + k) % self.G
        return self.centers[i], self.normals[i], self.axes[i]

    def _dist(self):
        c1, _, _ = self._gate(self.gates_passed)
        d = c1 - self.p
        return torch.sqrt((d * d).sum(-1))

    def _obs(self):
        c1, n1, _ = self._gate(self.gates_passed)
        c2, n2, _ = self._gate(self.gates_passed + 1)
        P, V = self.cfg["obs_pos_scale"], self.cfg["obs_vel_scale"]
        R = quat_to_rotmat_b(self.q).reshape((self.n, 9))
        return torch.cat([self.v / V, (c1 - self.p) / P, n1, (c2 - c1) / P, n2, R,
                          self.w / self.omega_max, self.prev_action], -1)

    def set_gate_width(self, width: float):
        self.width = float(width)

    def _spawn(self):
        """Estado inicial novo para TODOS os drones (o reset escolhe onde aplicar)."""
        c, N = self.cfg, self.n
        if c.get("random_start_gate"):
            sg = torch.randint(0, self.G, (N,), generator=self.gen, device=self.device)
        else:
            sg = torch.zeros((N,), dtype=torch.long, device=self.device)
        c0, n0, ax0 = self.centers[sg], self.normals[sg], self.axes[sg]
        lo, hi = self.start_dist
        dist = lo + (hi - lo) * self._rand(N)
        lat = (2 * self._rand(N, 2) - 1) * c.get("start_lateral", 0.0)
        lateral = (lat[..., None] * ax0).sum(1)
        p = c0 - dist[:, None] * n0 + lateral + self._randn(N, 3) * c.get("start_noise", 0.0)
        p = torch.maximum(torch.minimum(p, self.arena_hi - 0.5), self.arena_lo + 0.5)
        yaw = torch.atan2(n0[:, 1], n0[:, 0]) + (2 * self._rand(N) - 1) * c.get("spawn_yaw_noise", 0.0)
        rp = (2 * self._rand(N, 2) - 1) * c.get("spawn_tilt", 0.0)
        q = quat_from_euler_b(rp[:, 0], rp[:, 1], yaw)
        v = c.get("start_speed", 0.0) * n0
        return sg, p, v, q

    def _apply_reset(self, m):
        """Reinicia os drones com m = True (m: (N,) bool), sem sincronizar com a CPU."""
        sg, p, v, q = self._spawn()
        m1 = m[:, None]
        keep = ~m1
        self.start_gate = torch.where(m, sg, self.start_gate)
        self.p = torch.where(m1, p, self.p)
        self.v = torch.where(m1, v, self.v)
        self.q = torch.where(m1, q, self.q)
        self.w = self.w * keep
        self.prev_action = self.prev_action * keep
        self.ep_return = self.ep_return * (~m)
        self.gates_passed = torch.where(m, torch.zeros_like(self.gates_passed), self.gates_passed)
        self.steps = torch.where(m, torch.zeros_like(self.steps), self.steps)
        self.prev_dist = self._dist()

    # ---------- API ----------
    def reset(self):
        self._apply_reset(torch.ones((self.n,), dtype=torch.bool, device=self.device))
        return self._obs()

    def step(self, action):
        rw = self.cfg["reward"]
        a = torch.clamp(action, -1.0, 1.0)
        p_prev = self.p

        # dinamica (identica a dronerl.physics.step_quadrotor)
        a0 = a[:, 0]
        c = torch.where(a0 >= 0, G + a0 * (self.c_max - G), G * (1.0 + a0))
        self.w = self.w + self.alpha * (a[:, 1:] * self.omega_max - self.w)
        self.q = quat_integrate_b(self.q, self.w, self.dt)
        R = quat_to_rotmat_b(self.q)
        acc = c[:, None] * R[:, :, 2] - self.g_vec - self.k_drag * self.v
        self.v = self.v + self.dt * acc
        self.p = self.p + self.dt * self.v
        self.steps = self.steps + 1

        # recompensa densa
        dist = self._dist()
        da = a - self.prev_action
        reward = rw["progress"] * (self.prev_dist - dist) - rw["action"] * (a * a).sum(-1) \
            - rw["smooth"] * (da * da).sum(-1) - rw["rate"] * self.dt * (self.w * self.w).sum(-1)

        # passagem pelo portao (mesma logica de dronerl.tracks.gate_crossing, em lote)
        c1, n1, ax1 = self._gate(self.gates_passed)
        s_prev = ((p_prev - c1) * n1).sum(-1)
        s_now = ((self.p - c1) * n1).sum(-1)
        crossed = (s_prev < 0) & (s_now >= 0)
        denom = torch.where(crossed, s_prev - s_now, -torch.ones_like(s_prev))
        p_cross = p_prev + (s_prev / denom)[:, None] * (self.p - p_prev)
        lateral = torch.amax(torch.abs(((p_cross - c1)[:, None, :] * ax1).sum(-1)), -1)
        passed = crossed & (lateral <= self.width / 2)
        hit = crossed & (~passed) & (lateral <= self.width / 2 + self.frame)

        self.gates_passed = self.gates_passed + passed
        reward = reward + rw["gate"] * passed
        finished = self.gates_passed >= self.gates_to_finish
        out = torch.any((self.p < self.arena_lo) | (self.p > self.arena_hi), -1)
        crashed = hit | out
        reward = reward - rw["crash"] * crashed
        terminated = finished | crashed
        truncated = (~terminated) & (self.steps >= self.max_steps)

        self.prev_dist = self._dist()
        self.prev_action = a
        self.ep_return = self.ep_return + reward
        info = {"final_obs": self._obs(), "finished": finished, "crashed": crashed,
                "gates_passed": self.gates_passed, "time": self.steps * self.dt, "ep_return": self.ep_return}
        self._apply_reset(terminated | truncated)
        return self._obs(), reward, terminated, truncated, info


def benchmark_env(cfg: dict, n_envs: int, device: str = "cuda", n_steps: int = 200, seed: int = 0) -> float:
    """Passos de simulacao por segundo (somando todos os drones) com acoes aleatorias."""
    import time
    env = VecQuadRace3D(cfg, n_envs, device=device, seed=seed)
    env.reset()
    a = torch.zeros((n_envs, 4), device=env.device)
    for _ in range(10):                                    # aquecimento
        env.step(a.uniform_(-1, 1))
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(a.uniform_(-1, 1))
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    return n_envs * n_steps / (time.perf_counter() - t0)
