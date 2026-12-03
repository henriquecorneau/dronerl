"""Modelos dinamicos usados ao longo da serie de notebooks.

Convencoes (iguais em todas as etapas):
- Frame do mundo ENU (x leste, y norte, z para cima). No 2D horizontal usamos (x, y);
  no quadrotor planar usamos o plano vertical (x, z).
- Frame do corpo FLU (x frente, y esquerda, z para cima). O empuxo aponta para +z do corpo.
- Quaternions no formato (w, x, y, z), convencao de Hamilton, rotacao corpo -> mundo.
- Unidades SI: m, s, m/s, m/s^2, rad, rad/s. Empuxo "coletivo" normalizado pela massa [m/s^2].
"""
from __future__ import annotations

import numpy as np

G = 9.81  # gravidade [m/s^2]


# ----------------------------------------------------------------------------------------
# Ponto de massa (qualquer dimensao: 1D, 2D ou 3D)
# ----------------------------------------------------------------------------------------
def step_point_mass(p: np.ndarray, v: np.ndarray, a_cmd: np.ndarray,
                    dt: float, k_drag: float) -> tuple[np.ndarray, np.ndarray]:
    """Integra um passo da dinamica de ponto de massa (Euler semi-implicito).

    p, v, a_cmd: shape (d,), float64, em m, m/s e m/s^2 (d = 1, 2 ou 3).
    Modelo:  dv/dt = a_cmd - k_drag * v ;  dp/dt = v
    """
    v_next = v + dt * (a_cmd - k_drag * v)
    p_next = p + dt * v_next          # usa v_next -> "semi-implicito" (mais estavel)
    return p_next, v_next


# ----------------------------------------------------------------------------------------
# Mapeamento de acao -> empuxo coletivo
# ----------------------------------------------------------------------------------------
def thrust_from_action(a: float, c_max: float, g: float = G) -> float:
    """Converte a acao normalizada a em [-1, 1] no empuxo coletivo c em [0, c_max] (m/s^2).

    O mapeamento e linear por partes e centrado no hover: a = 0 -> c = g.
    Assim uma rede recem-inicializada (que da acoes perto de 0) ja comeca "pairando".
    """
    a = float(np.clip(a, -1.0, 1.0))
    return g + a * (c_max - g) if a >= 0.0 else g * (1.0 + a)


def action_from_thrust(c: float, c_max: float, g: float = G) -> float:
    """Inversa de thrust_from_action (util para controladores classicos)."""
    c = float(np.clip(c, 0.0, c_max))
    return (c - g) / (c_max - g) if c >= g else c / g - 1.0


def first_order_alpha(dt: float, tau: float) -> float:
    """Ganho da discretizacao exata de um sistema de 1a ordem dx/dt = (u - x) / tau."""
    return 1.0 - np.exp(-dt / tau)


# ----------------------------------------------------------------------------------------
# Quadrotor planar (plano vertical x-z)
# ----------------------------------------------------------------------------------------
def step_planar_quad(p: np.ndarray, v: np.ndarray, theta: float, omega: float,
                     c: float, omega_cmd: float, dt: float, k_drag: float, tau: float,
                     g: float = G) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Um passo do quadrotor planar com comando de empuxo coletivo + velocidade angular.

    p = (x, z), v = (vx, vz): shape (2,).  theta: arfagem [rad] (rotacao em torno de +y).
    theta > 0 inclina o empuxo para +x: direcao do empuxo = (sin theta, cos theta).
    A malha de velocidade angular e modelada como 1a ordem com constante de tempo tau.
        d omega/dt = (omega_cmd - omega) / tau
        d theta/dt = omega
        dv/dt      = c * (sin theta, cos theta) - (0, g) - k_drag * v
    """
    omega_next = omega + first_order_alpha(dt, tau) * (omega_cmd - omega)
    theta_next = theta + dt * omega_next
    acc = c * np.array([np.sin(theta_next), np.cos(theta_next)]) - np.array([0.0, g]) - k_drag * v
    v_next = v + dt * acc
    p_next = p + dt * v_next
    return p_next, v_next, theta_next, omega_next


# ----------------------------------------------------------------------------------------
# Quaternions (w, x, y, z)
# ----------------------------------------------------------------------------------------
def quat_mul(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Produto de Hamilton q (x) r."""
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Euler ZYX (yaw, depois pitch, depois roll): R = Rz(yaw) Ry(pitch) Rx(roll)."""
    qz = quat_from_axis_angle([0, 0, 1], yaw)
    qy = quat_from_axis_angle([0, 1, 0], pitch)
    qx = quat_from_axis_angle([1, 0, 0], roll)
    return quat_mul(quat_mul(qz, qy), qx)


def quat_exp(rotvec: np.ndarray) -> np.ndarray:
    """Quaternion de uma rotacao "vetor de rotacao" (eixo * angulo)."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        q = np.concatenate([[1.0], 0.5 * rotvec])
        return q / np.linalg.norm(q)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * rotvec / angle])


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Matriz de rotacao 3x3 (corpo -> mundo). As colunas sao os eixos do corpo no mundo."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_integrate(q: np.ndarray, omega_body: np.ndarray, dt: float) -> np.ndarray:
    """Integra dq/dt = 0.5 q (x) [0, omega_body] supondo omega constante no passo (exato)."""
    q_next = quat_mul(q, quat_exp(omega_body * dt))
    return q_next / np.linalg.norm(q_next)


def yaw_from_rotmat(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


# ----------------------------------------------------------------------------------------
# Quadrotor 3D: corpo rigido com comando de empuxo coletivo + body rates (CTBR)
# ----------------------------------------------------------------------------------------
def step_quadrotor(p: np.ndarray, v: np.ndarray, q: np.ndarray, w: np.ndarray,
                   c: float, w_cmd: np.ndarray, dt: float, k_drag: float, tau: float,
                   g: float = G) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Um passo do quadrotor 3D.

    p, v: (3,) no mundo ENU.  q: (4,) atitude corpo->mundo.  w: (3,) body rates no frame FLU.
    c: empuxo coletivo normalizado [m/s^2].  w_cmd: body rates comandadas [rad/s].
        dw/dt = (w_cmd - w) / tau              (malha interna de velocidade angular)
        dq/dt = 0.5 q (x) [0, w]
        dv/dt = c * R(q) e_z - g e_z - k_drag * v
    """
    w_next = w + first_order_alpha(dt, tau) * (w_cmd - w)
    q_next = quat_integrate(q, w_next, dt)
    R = quat_to_rotmat(q_next)
    acc = c * R[:, 2] - np.array([0.0, 0.0, g]) - k_drag * v
    v_next = v + dt * acc
    p_next = p + dt * v_next
    return p_next, v_next, q_next, w_next
