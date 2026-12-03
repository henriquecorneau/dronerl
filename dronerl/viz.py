"""Graficos e animacoes (2D, quadrotor planar e 3D) usados nos notebooks."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

from .tracks import Track

plt.rcParams["animation.embed_limit"] = 100   # MB. O padrao (20 MB) cortaria animacoes maiores


def show_animation(anim, gif_path: str | Path | None = None, fps: int = 10):
    """Mostra a animacao no notebook (player HTML) e opcionalmente salva um GIF."""
    from IPython.display import HTML
    if gif_path is not None:
        anim.save(str(gif_path), writer=animation.PillowWriter(fps=fps))
    return HTML(anim.to_jshtml())


def episode_status(ep: dict) -> str:
    return "completou" if ep.get("finished") else ("bateu" if ep.get("crashed") else "tempo esgotado")


# ----------------------------------------------------------------------------------------
# 2D (plano horizontal x-y ou vertical x-z)
# ----------------------------------------------------------------------------------------
def plot_track(track: Track, ax=None, arena=None, labels=("x [m]", "y [m]")):
    """Desenha uma pista 2D. arena = (lo, hi), cada um shape (2,)."""
    ax = ax or plt.gca()
    for i, (c, n, axs) in enumerate(zip(track.centers, track.normals, track.axes)):
        t = axs[0]
        w, f = track.width / 2, track.frame
        ax.plot(*np.stack([c + t * w, c + t * (w + f)]).T, "k-", lw=4)   # traves
        ax.plot(*np.stack([c - t * w, c - t * (w + f)]).T, "k-", lw=4)
        ax.plot(*np.stack([c + t * w, c - t * w]).T, "g:", lw=1)         # abertura
        ax.arrow(*c, *(1.5 * n), head_width=0.6, color="g", length_includes_head=True)
        ax.annotate(str(i), c + 2.0 * t * (w + f), ha="center", va="center", fontsize=9)
    if arena is not None:
        _plot_box(ax, arena)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1])
    return ax


def _plot_box(ax, arena, **kw):
    (x0, y0), (x1, y1) = arena
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "r--", lw=1, label="limite da arena", **kw)


def plot_episode_2d(ep: dict, track: Track | None = None, ax=None, title: str = "", arena=None,
                    target=None, labels=("x [m]", "y [m]")):
    """Trajetoria 2D colorida pela velocidade."""
    ax = ax or plt.gca()
    if track is not None:
        plot_track(track, ax, arena=arena, labels=labels)
    else:
        if arena is not None:
            _plot_box(ax, arena)
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1])
    traj = ep["traj"]
    sc = ax.scatter(traj[:, 0], traj[:, 1], c=ep["speed"], cmap="viridis", s=6, vmin=0)
    ax.plot(*traj[0], "ro", label="inicio")
    if target is not None:
        ax.plot(*np.asarray(target)[:2], "k*", ms=14, label="alvo")
    plt.colorbar(sc, ax=ax, label="velocidade [m/s]", shrink=0.8)
    info = f"t={ep['time']:.1f}s | retorno={ep['return']:.1f}"
    if "gates_passed" in ep:
        info = f"{episode_status(ep)} | portoes: {ep['gates_passed']} | " + info
    ax.set_title(f"{title}\n{info}", fontsize=10)
    return ax


def animate_panels(panels: list[dict], track: Track, dt: float, arena, skip: int = 2,
                   tail: int = 40, ncols: int | None = None, panel_size=(5.0, 3.8),
                   suptitle: str = ""):
    """Anima N drones por painel (2D). Cada painel e um dict com:
        pos    : (T, N, 2) posicoes [m]
        ep_id  : (T, N) int, opcional. Muda quando o drone reinicia o episodio (corta o rastro)
        ended  : (T, N) int, opcional. 0 = correndo, 1 = completou, -1 = bateu
        colors, labels : listas de N itens, opcionais
        title  : titulo do painel
    """
    n = len(panels)
    ncols = ncols or min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                            squeeze=False, dpi=80)
    T = max(p["pos"].shape[0] for p in panels)
    (x0, y0), (x1, y1) = arena
    state = []
    for ax, pnl in zip(axs.flat, panels):
        pos = pnl["pos"]
        Tp, N, _ = pos.shape
        ep_id = pnl.get("ep_id", np.zeros((Tp, N), int))
        ended = pnl.get("ended", np.zeros((Tp, N), int))
        colors = pnl.get("colors") or [plt.cm.tab10(j % 10) for j in range(N)]
        labels = pnl.get("labels") or [None] * N
        plot_track(track, ax, arena=arena)
        ax.set_xlim(x0 - 1, x1 + 1); ax.set_ylim(y0 - 1, y1 + 1)
        ax.set_title(pnl.get("title", ""), fontsize=10)
        trails = [ax.plot([], [], "-", color=colors[j], lw=1.5, alpha=0.6)[0] for j in range(N)]
        dots = [ax.plot([], [], "o", color=colors[j], ms=7, mec="k", mew=0.5, label=labels[j])[0]
                for j in range(N)]
        if pnl.get("labels"):
            ax.legend(loc="center", fontsize=8, framealpha=0.7)
        state.append((pos, ep_id, ended, trails, dots))
    for ax in axs.flat[n:]:
        ax.axis("off")
    header = fig.suptitle("")
    fig.tight_layout()

    def update(i):
        k = i * skip
        for pos, ep_id, ended, trails, dots in state:
            kk = min(k, len(pos) - 1)
            lo = max(0, kk - tail)
            for j, (tr, dot) in enumerate(zip(trails, dots)):
                same_ep = ep_id[lo:kk + 1, j] == ep_id[kk, j]
                tr.set_data(*pos[lo:kk + 1, j][same_ep].T)
                dot.set_data([pos[kk, j, 0]], [pos[kk, j, 1]])
                e = ended[kk, j]
                dot.set_marker({1: "*", -1: "X"}.get(e, "o"))
                dot.set_markersize({1: 15, -1: 10}.get(e, 7))
        header.set_text(f"{suptitle}   t = {k * dt:.1f} s")

    anim = animation.FuncAnimation(fig, update, frames=(T - 1) // skip + 1, interval=1000 * dt * skip)
    plt.close(fig)
    return anim


# ----------------------------------------------------------------------------------------
# Quadrotor planar (plano x-z)
# ----------------------------------------------------------------------------------------
def planar_quad_segments(p: np.ndarray, theta: float, arm: float = 0.6):
    """Pontos para desenhar o quadrotor planar: corpo (linha) e vetor de empuxo."""
    body = np.array([np.cos(theta), -np.sin(theta)])      # eixo x do corpo no plano x-z
    up = np.array([np.sin(theta), np.cos(theta)])         # eixo z do corpo (empuxo)
    return np.stack([p - arm * body, p + arm * body]), np.stack([p, p + 0.8 * up])


def animate_planar_quad(eps: list[dict], dt: float, arena, targets=None, labels=None,
                        skip: int = 2, tail: int = 60, figsize=(8, 5.5), title: str = ""):
    """Anima um ou mais episodios do quadrotor planar, desenhando a atitude."""
    fig, ax = plt.subplots(figsize=figsize, dpi=80)
    _plot_box(ax, arena)
    (x0, z0), (x1, z1) = arena
    ax.set_xlim(x0 - 1, x1 + 1); ax.set_ylim(z0 - 1, z1 + 1)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.axhspan(z0 - 1, z0, color="saddlebrown", alpha=0.3)
    colors = [plt.cm.tab10(j % 10) for j in range(len(eps))]
    tgt_artist = ax.plot([], [], "k*", ms=14, label="alvo")[0]
    arts = []
    for j, ep in enumerate(eps):
        tr = ax.plot([], [], "-", color=colors[j], lw=1.2, alpha=0.6)[0]
        body = ax.plot([], [], "-", color=colors[j], lw=4, solid_capstyle="round",
                       label=labels[j] if labels else None)[0]
        thrust = ax.plot([], [], "-", color="orange", lw=2)[0]
        arts.append((ep, tr, body, thrust))
    if labels:
        ax.legend(loc="upper right", fontsize=8)
    T = max(len(ep["p"]) for ep in eps)
    header = ax.set_title("")

    def update(i):
        k = i * skip
        if targets is not None:
            tg = targets(k) if callable(targets) else targets
            tgt_artist.set_data([tg[0]], [tg[1]])
        for ep, tr, body, thrust in arts:
            kk = min(k, len(ep["p"]) - 1)
            tr.set_data(*ep["p"][max(0, kk - tail):kk + 1].T)
            b, t = planar_quad_segments(ep["p"][kk], ep["theta"][kk])
            body.set_data(*b.T); thrust.set_data(*t.T)
        header.set_text(f"{title}   t = {k * dt:.1f} s")

    anim = animation.FuncAnimation(fig, update, frames=(T - 1) // skip + 1, interval=1000 * dt * skip)
    plt.close(fig)
    return anim


# ----------------------------------------------------------------------------------------
# 3D
# ----------------------------------------------------------------------------------------
def set_axes_3d(ax, lo, hi):
    """Limites fixos e escala igual nos 3 eixos."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")


def plot_track_3d(track: Track, ax, show_normals: bool = True, numbers: bool = True):
    """Desenha portoes 3D (moldura quadrada) e a normal de cada um."""
    for i, (c, n, (r, u)) in enumerate(zip(track.centers, track.normals, track.axes)):
        h = track.width / 2 + track.frame / 2
        corners = np.array([c + h * (sr * r + su * u) for sr, su in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]])
        ax.plot(*corners.T, "k-", lw=2.5)
        if show_normals:
            ax.quiver(*c, *(1.5 * n), color="g", lw=1.5, arrow_length_ratio=0.3)
        if numbers:
            ax.text(*(c + 1.3 * h * u), str(i), fontsize=8, ha="center")
    return ax


def plot_episode_3d(ep: dict, track: Track | None = None, ax=None, title: str = "",
                    arena=None, target=None):
    if ax is None:
        ax = plt.figure(figsize=(8, 6)).add_subplot(projection="3d")
    if track is not None:
        plot_track_3d(track, ax)
    traj = ep["traj"]
    sc = ax.scatter(*traj.T, c=ep["speed"], cmap="viridis", s=4, vmin=0)
    ax.plot(*traj[0], "ro")
    if target is not None:
        ax.plot(*np.asarray(target), "k*", ms=14)
    if arena is not None:
        set_axes_3d(ax, *arena)
    plt.colorbar(sc, ax=ax, label="velocidade [m/s]", shrink=0.6, pad=0.1)
    info = f"t={ep['time']:.1f}s | retorno={ep['return']:.1f}"
    if "gates_passed" in ep:
        info = f"{episode_status(ep)} | portoes: {ep['gates_passed']} | " + info
    ax.set_title(f"{title}\n{info}", fontsize=10)
    return ax


def quad_arms_3d(p: np.ndarray, R: np.ndarray, arm: float = 0.8):
    """Segmentos do "X" do quadrotor (bracos a 45 graus) e do eixo de empuxo, no mundo."""
    d = np.array([[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]]) * arm / np.sqrt(2)
    tips = p + d @ R.T
    return (tips[[0, 1]], tips[[2, 3]], np.stack([p, p + 1.0 * R[:, 2]]),
            np.stack([p, p + 0.6 * arm * R[:, 0]]))


def animate_3d(eps: list[dict], dt: float, arena, track: Track | None = None, targets=None,
               labels=None, colors=None, skip: int = 3, tail: int = 60, figsize=(9, 6.5),
               title: str = "", elev: float = 35, azim: float = -60, rotate: bool = False,
               arm: float = 0.8):
    """Anima um ou mais episodios em 3D. Se o episodio tiver "R" (quadrotor), desenha a atitude:
    bracos em X (preto), frente do corpo (vermelho) e empuxo (laranja)."""
    fig = plt.figure(figsize=figsize, dpi=80)
    ax = fig.add_subplot(projection="3d")
    set_axes_3d(ax, *arena)
    ax.view_init(elev=elev, azim=azim)
    if track is not None:
        plot_track_3d(track, ax)
    colors = colors or [plt.cm.tab10(j % 10) for j in range(len(eps))]
    tgt_artist = ax.plot([], [], [], "k*", ms=14)[0]
    arts = []
    for j, ep in enumerate(eps):
        tr = ax.plot([], [], [], "-", color=colors[j], lw=1.5, alpha=0.7,
                     label=labels[j] if labels else None)[0]
        dot = ax.plot([], [], [], "o", color=colors[j], ms=5)[0]
        extra = None
        if "R" in ep:
            extra = [ax.plot([], [], [], "-", color="k", lw=2)[0],
                     ax.plot([], [], [], "-", color="k", lw=2)[0],
                     ax.plot([], [], [], "-", color="orange", lw=2)[0],
                     ax.plot([], [], [], "-", color="r", lw=2.5)[0]]
        arts.append((ep, tr, dot, extra))
    if labels:
        ax.legend(loc="upper left", fontsize=8)
    T = max(len(ep["p"]) for ep in eps)
    header = ax.set_title("")

    def update(i):
        k = i * skip
        if targets is not None:
            tg = targets(k) if callable(targets) else targets
            tgt_artist.set_data_3d([tg[0]], [tg[1]], [tg[2]])
        for ep, tr, dot, extra in arts:
            kk = min(k, len(ep["p"]) - 1)
            seg = ep["p"][max(0, kk - tail):kk + 1]
            tr.set_data_3d(seg[:, 0], seg[:, 1], seg[:, 2])
            p = ep["p"][kk]
            dot.set_data_3d([p[0]], [p[1]], [p[2]])
            if extra is not None:
                for art, s in zip(extra, quad_arms_3d(p, ep["R"][kk], arm)):
                    art.set_data_3d(s[:, 0], s[:, 1], s[:, 2])
        if rotate:
            ax.view_init(elev=elev, azim=azim + 0.3 * i)
        header.set_text(f"{title}   t = {k * dt:.1f} s")

    anim = animation.FuncAnimation(fig, update, frames=(T - 1) // skip + 1, interval=1000 * dt * skip)
    plt.close(fig)
    return anim
