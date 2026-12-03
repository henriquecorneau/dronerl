"""Controladores classicos usados como linha de base (e como teste de que a tarefa e viavel).

Todos seguem a mesma interface de uma politica de RL: `policy(obs) -> action` em [-1, 1].
Por simplicidade eles leem o estado direto do ambiente (env.unwrapped), que e o que um
controlador classico com estimador de estado perfeito faria.
"""
from __future__ import annotations

import numpy as np

from .physics import G, action_from_thrust, quat_to_rotmat, yaw_from_rotmat


def _clip_norm(x: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(x))
    return x if n <= max_norm else x * (max_norm / n)


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


# ----------------------------------------------------------------------------------------
# Ponto de massa
# ----------------------------------------------------------------------------------------
class PDGoTo:
    """PD de posicao para o ponto de massa: a = kp * erro - kd * v (+ compensacao do arrasto)."""

    def __init__(self, env, kp: float = 2.0, kd: float = 2.5):
        self.env, self.kp, self.kd = env.unwrapped, kp, kd

    def __call__(self, obs):
        e = self.env
        a = self.kp * (e.target - e.p) - self.kd * e.v + e.cfg["k_drag"] * e.v
        return np.clip(a / e.cfg["a_max"], -1, 1)


def _gate_velocity_ref(env, v_ref: float, lead: float = 0.4) -> np.ndarray:
    """Velocidade desejada para atravessar o proximo portao pelo centro.

    Mira num ponto sobre a reta normal do portao, a uma fracao `lead` da distancia atual
    ao plano: longe do portao o drone converge para a reta normal; perto, mira o centro.
    """
    c, n, _ = env._gate(env.gates_passed)
    s = float((env.p - c) @ n)                  # < 0 antes do portao
    aim = c + n * np.clip(lead * s, -6.0, 0.0) if s < -0.5 else c + 2.0 * n
    direction = aim - env.p
    return v_ref * direction / (np.linalg.norm(direction) + 1e-9)


class PointMassGateFollower:
    """Segue os portoes com uma referencia de velocidade (ponto de massa, 2D ou 3D)."""

    def __init__(self, env, v_ref: float = 8.0, k_v: float = 3.0):
        self.env, self.v_ref, self.k_v = env.unwrapped, v_ref, k_v

    def __call__(self, obs):
        e = self.env
        v_des = _gate_velocity_ref(e, self.v_ref)
        a = self.k_v * (v_des - e.v) + e.cfg["k_drag"] * e.v
        return _clip_norm(a, e.cfg["a_max"]) / e.cfg["a_max"]


# ----------------------------------------------------------------------------------------
# Quadrotor planar
# ----------------------------------------------------------------------------------------
class PlanarQuadCascade:
    """Controle em cascata do quadrotor planar.

    1) malha externa (posicao): aceleracao desejada a_des = kp e - kd v + (0, g)
    2) a direcao de a_des da a arfagem desejada theta_des; o empuxo e a projecao de a_des
    3) malha interna (atitude): omega_cmd = k_theta * (theta_des - theta)
    """

    def __init__(self, env, kp: float = 2.0, kd: float = 3.0, k_theta: float = 8.0,
                 max_tilt: float = np.deg2rad(45), a_lim: float = 8.0):
        self.env, self.kp, self.kd, self.k_theta = env.unwrapped, kp, kd, k_theta
        self.max_tilt, self.a_lim = max_tilt, a_lim

    def __call__(self, obs):
        e, cfg = self.env, self.env.cfg
        a_xy = _clip_norm(self.kp * (e.target - e.p) - self.kd * e.v + cfg["k_drag"] * e.v, self.a_lim)
        a_des = a_xy + np.array([0.0, G])
        theta_des = float(np.clip(np.arctan2(a_des[0], a_des[1]), -self.max_tilt, self.max_tilt))
        c = float(a_des @ np.array([np.sin(e.theta), np.cos(e.theta)]))
        omega_cmd = self.k_theta * (theta_des - e.theta)
        return np.array([action_from_thrust(c, cfg["c_max"]),
                         np.clip(omega_cmd / cfg["omega_max"], -1, 1)])


# ----------------------------------------------------------------------------------------
# Quadrotor 3D
# ----------------------------------------------------------------------------------------
def ctbr_from_accel(env, a_des: np.ndarray, yaw_des: float, k_att: float = 8.0,
                    k_yaw: float = 3.0, max_tilt: float = np.deg2rad(50)) -> np.ndarray:
    """Converte uma aceleracao desejada (mundo, ja com +g) em acao CTBR normalizada.

    - b3_des = a_des / |a_des| (com limite de inclinacao): para onde o empuxo deve apontar
    - empuxo c = a_des . b3 (projecao no eixo z atual do corpo)
    - wx, wy: proporcionais ao erro de inclinacao b3 x b3_des, expresso no corpo
    - wz: proporcional ao erro de guinada
    """
    cfg = env.cfg
    a_des = np.array(a_des, dtype=np.float64)
    a_des[2] = max(a_des[2], 0.5 * G)
    max_xy = a_des[2] * np.tan(max_tilt)
    a_des[:2] = _clip_norm(a_des[:2], max_xy)
    R = quat_to_rotmat(env.q)
    b3, b3_des = R[:, 2], a_des / np.linalg.norm(a_des)
    c = float(a_des @ b3)
    err_body = R.T @ np.cross(b3, b3_des)
    w_cmd = np.array([k_att * err_body[0], k_att * err_body[1],
                      k_yaw * _wrap(yaw_des - yaw_from_rotmat(R))])
    w_max = np.asarray(cfg["omega_max"], dtype=np.float64)
    return np.concatenate([[action_from_thrust(c, cfg["c_max"])], np.clip(w_cmd / w_max, -1, 1)])


class QuadPositionController:
    """Controle de posicao do quadrotor 3D (PD + atitude geometrica), alvo = env.target."""

    def __init__(self, env, kp: float = 2.0, kd: float = 3.0, a_lim: float = 8.0, yaw_des: float = 0.0):
        self.env, self.kp, self.kd, self.a_lim, self.yaw_des = env.unwrapped, kp, kd, a_lim, yaw_des

    def __call__(self, obs):
        e = self.env
        a_xyz = _clip_norm(self.kp * (e.target - e.p) - self.kd * e.v + e.cfg["k_drag"] * e.v, self.a_lim)
        return ctbr_from_accel(e, a_xyz + np.array([0.0, 0.0, G]), self.yaw_des)


class QuadGateFollower:
    """Quadrotor 3D seguindo portoes com referencia de velocidade (mesma ideia do ponto de massa)."""

    def __init__(self, env, v_ref: float = 6.0, k_v: float = 3.0, a_lim: float = 12.0):
        self.env, self.v_ref, self.k_v, self.a_lim = env.unwrapped, v_ref, k_v, a_lim

    def __call__(self, obs):
        e = self.env
        v_des = _gate_velocity_ref(e, self.v_ref)
        a_xyz = _clip_norm(self.k_v * (v_des - e.v) + e.cfg["k_drag"] * e.v, self.a_lim)
        yaw_des = float(np.arctan2(v_des[1], v_des[0]))
        return ctbr_from_accel(e, a_xyz + np.array([0.0, 0.0, G]), yaw_des)
