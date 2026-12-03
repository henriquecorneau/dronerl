"""Pistas de portoes (2D e 3D) e deteccao de passagem por portao.

Um portao e um "plano" (reta, no 2D) com:
- center: posicao do centro (d,)
- normal: vetor unitario no sentido em que ele deve ser atravessado (d,)
- axes:   (d-1, d) eixos laterais da abertura (2D: a tangente; 3D: "direita" e "cima")
A abertura e quadrada (lado `width`) e a trave tem espessura `frame` de cada lado.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NO_CROSS, PASSED, HIT_FRAME = 0, 1, -1


@dataclass
class Track:
    centers: np.ndarray   # (N, d) posicao do centro de cada portao [m]
    normals: np.ndarray   # (N, d) direcao em que o portao deve ser atravessado (unitario)
    axes: np.ndarray      # (N, d-1, d) eixos laterais da abertura (unitarios)
    width: float          # abertura do portao [m]
    frame: float          # espessura da "trave" de cada lado [m]
    loop: bool = True     # pista fechada (voltas) ou aberta (sequencia que termina)

    @property
    def n_gates(self) -> int:
        return len(self.centers)

    @property
    def dim(self) -> int:
        return self.centers.shape[1]


def gate_crossing(p_prev: np.ndarray, p_now: np.ndarray, center: np.ndarray,
                  normal: np.ndarray, axes: np.ndarray, width: float, frame: float) -> int:
    """Verifica se o segmento p_prev -> p_now atravessou o portao (2D ou 3D).

    s = (p - c) . n  e a distancia com sinal ao plano do portao.
    Atravessar no sentido certo = s passa de negativo para >= 0. Interpolamos o ponto de
    cruzamento e medimos o deslocamento lateral em cada eixo da abertura (norma infinito,
    ou seja, abertura quadrada).
    """
    s_prev = float((p_prev - center) @ normal)
    s_now = float((p_now - center) @ normal)
    if not (s_prev < 0.0 <= s_now):
        return NO_CROSS
    alpha = s_prev / (s_prev - s_now)              # fracao do passo onde cruzou
    p_cross = p_prev + alpha * (p_now - p_prev)
    lateral = float(np.max(np.abs(axes @ (p_cross - center))))
    if lateral <= width / 2:
        return PASSED
    if lateral <= width / 2 + frame:
        return HIT_FRAME
    return NO_CROSS


def _axes_2d(normals: np.ndarray) -> np.ndarray:
    """Eixo lateral no 2D: a normal girada de +90 graus. Shape (N, 1, 2)."""
    return np.stack([-normals[:, 1], normals[:, 0]], axis=1)[:, None, :]


def _axes_3d(normals: np.ndarray) -> np.ndarray:
    """Eixos (direita, cima) de portoes 3D, com "cima" o mais proximo possivel de +z."""
    ez = np.array([0.0, 0.0, 1.0])
    up = ez - (normals @ ez)[:, None] * normals
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    right = np.cross(normals, up)
    return np.stack([right, up], axis=1)


# ----------------------------------------------------------------------------------------
# Geradores de pista
# ----------------------------------------------------------------------------------------
def make_ellipse_track(n_gates: int = 6, a: float = 20.0, b: float = 12.0,
                       width: float = 2.0, frame: float = 0.5, jitter: float = 0.0,
                       rng: np.random.Generator | None = None) -> Track:
    """Pista 2D: portoes numa elipse, atravessados no sentido anti-horario."""
    rng = rng if rng is not None else np.random.default_rng()
    theta = np.linspace(0.0, 2 * np.pi, n_gates, endpoint=False)
    r_scale = 1.0 + jitter * rng.uniform(-1, 1, size=n_gates)
    centers = np.stack([a * r_scale * np.cos(theta), b * r_scale * np.sin(theta)], axis=1)
    tangents = np.stack([-a * np.sin(theta), b * np.cos(theta)], axis=1)
    normals = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
    return Track(centers, normals, _axes_2d(normals), width, frame, loop=True)


def make_ellipse_track_3d(n_gates: int = 8, a: float = 20.0, b: float = 12.0,
                          z0: float = 4.0, dz: float = 2.0, width: float = 2.0,
                          frame: float = 0.5, jitter: float = 0.0,
                          rng: np.random.Generator | None = None) -> Track:
    """Pista 3D: elipse no plano horizontal com altitude ondulada z = z0 + dz sin(2 theta).

    A normal de cada portao e a tangente 3D da curva (o portao "inclina" na subida/descida).
    """
    rng = rng if rng is not None else np.random.default_rng()
    theta = np.linspace(0.0, 2 * np.pi, n_gates, endpoint=False)
    r_scale = 1.0 + jitter * rng.uniform(-1, 1, size=n_gates)
    z_off = jitter * dz * rng.uniform(-1, 1, size=n_gates)
    centers = np.stack([a * r_scale * np.cos(theta), b * r_scale * np.sin(theta),
                        z0 + dz * np.sin(2 * theta) + z_off], axis=1)
    tangents = np.stack([-a * np.sin(theta), b * np.cos(theta), 2 * dz * np.cos(2 * theta)], axis=1)
    normals = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
    return Track(centers, normals, _axes_3d(normals), width, frame, loop=True)


def make_random_chain_track(n_gates: int = 3, dim: int = 2, dist: tuple = (6.0, 12.0),
                            max_turn_deg: float = 45.0, max_climb_deg: float = 15.0,
                            z0: float = 4.0, width: float = 2.0, frame: float = 0.5,
                            rng: np.random.Generator | None = None) -> Track:
    """Pista aberta aleatoria: cada portao fica a uma distancia aleatoria do anterior,
    numa direcao que gira no maximo `max_turn_deg` (e sobe/desce `max_climb_deg` no 3D).

    O primeiro portao fica a `dist` metros da origem, apontando aproximadamente para +x.
    """
    rng = rng if rng is not None else np.random.default_rng()
    heading = np.deg2rad(rng.uniform(-max_turn_deg, max_turn_deg))
    climb = 0.0
    pos = np.zeros(dim) if dim == 2 else np.array([0.0, 0.0, z0])
    centers, normals = [], []
    for _ in range(n_gates):
        d = rng.uniform(*dist)
        if dim == 2:
            direction = np.array([np.cos(heading), np.sin(heading)])
        else:
            direction = np.array([np.cos(climb) * np.cos(heading),
                                  np.cos(climb) * np.sin(heading), np.sin(climb)])
        pos = pos + d * direction
        centers.append(pos.copy())
        # a normal aponta para a direcao seguinte (media entre chegada e saida)
        heading_next = heading + np.deg2rad(rng.uniform(-max_turn_deg, max_turn_deg))
        climb_next = (np.deg2rad(rng.uniform(-max_climb_deg, max_climb_deg)) if dim == 3 else 0.0)
        h, c = 0.5 * (heading + heading_next), 0.5 * (climb + climb_next)
        if dim == 2:
            normals.append(np.array([np.cos(h), np.sin(h)]))
        else:
            normals.append(np.array([np.cos(c) * np.cos(h), np.cos(c) * np.sin(h), np.sin(c)]))
        heading, climb = heading_next, climb_next
    centers, normals = np.array(centers), np.array(normals)
    axes = _axes_2d(normals) if dim == 2 else _axes_3d(normals)
    return Track(centers, normals, axes, width, frame, loop=False)


TRACK_MAKERS = {
    "ellipse": make_ellipse_track,
    "ellipse3d": make_ellipse_track_3d,
    "chain": make_random_chain_track,
}


def make_track(cfg: dict, rng: np.random.Generator | None = None) -> Track:
    """Cria uma pista a partir de um dict de configuracao com a chave "kind"."""
    cfg = dict(cfg)
    kind = cfg.pop("kind", "ellipse")
    return TRACK_MAKERS[kind](**cfg, rng=rng)


def track_is_random(cfg: dict) -> bool:
    """A pista deve ser sorteada de novo a cada episodio?"""
    return cfg.get("kind", "ellipse") == "chain" or cfg.get("jitter", 0.0) > 0
