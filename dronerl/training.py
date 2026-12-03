"""Atalhos de treino/avaliacao com Stable-Baselines3 (escritos e explicados no notebook 01).

O import do SB3 e feito dentro das funcoes para o resto do pacote nao depender dele.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .envs import run_episode


def make_vec(env_cls, env_cfg: dict, n_envs: int, seed: int):
    """n_envs copias do ambiente (cada uma com Monitor) num DummyVecEnv."""
    from stable_baselines3.common.env_util import make_vec_env
    return make_vec_env(lambda: env_cls(env_cfg), n_envs=n_envs, seed=seed)


def make_ppo(cfg: dict, train_env, run_dir: str | Path, verbose: int = 0):
    """PPO com MLP separada para ator e critico, rodando na CPU (mais rapida para MLPs pequenas)."""
    from stable_baselines3 import PPO
    policy_kwargs = dict(net_arch=dict(pi=cfg["net_arch"], vf=cfg["net_arch"]))
    if "log_std_init" in cfg:
        policy_kwargs["log_std_init"] = cfg["log_std_init"]
    return PPO("MlpPolicy", train_env, policy_kwargs=policy_kwargs, seed=cfg["seed"], device="cpu",
               verbose=verbose, tensorboard_log=str(Path(run_dir) / "tb"), **cfg["ppo"])


def make_eval_callback(eval_env, cfg: dict, run_dir: str | Path, eval_freq: int = 10_000,
                       n_eval_episodes: int = 5):
    """Avalia a politica deterministica a cada `eval_freq` passos (somando todos os ambientes)
    e salva o melhor modelo em run_dir/best_model.zip."""
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor
    return EvalCallback(Monitor(eval_env), eval_freq=max(eval_freq // cfg["n_envs"], 1),
                        n_eval_episodes=n_eval_episodes, deterministic=True,
                        best_model_save_path=str(run_dir), log_path=str(run_dir), verbose=0)


def plot_evaluations(run_dir: str | Path, dt: float, title: str = ""):
    """Curvas de retorno e duracao dos episodios salvas pelo EvalCallback."""
    ev = np.load(Path(run_dir) / "evaluations.npz")
    steps, R, L = ev["timesteps"], ev["results"], ev["ep_lengths"] * dt
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
    axs[0].plot(steps, R.mean(1)); axs[0].fill_between(steps, R.min(1), R.max(1), alpha=0.2)
    axs[0].set_xlabel("passos de treino"); axs[0].set_ylabel("retorno"); axs[0].set_title("Retorno na avaliacao")
    axs[1].plot(steps, L.mean(1)); axs[1].set_xlabel("passos de treino"); axs[1].set_ylabel("duracao [s]")
    axs[1].set_title("Duracao do episodio")
    for a in axs:
        a.grid(alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout(); plt.show()


def sb3_policy(model, deterministic: bool = True):
    """Transforma um modelo SB3 em `policy(obs) -> action`."""
    return lambda obs: model.predict(obs, deterministic=deterministic)[0]


def evaluate(env, policies: dict, n_episodes: int = 20, seed0: int = 1000, **kw) -> dict:
    """Roda cada politica nos mesmos `n_episodes` (mesmas seeds) e imprime um resumo.

    Retorna {nome: lista de episodios}.
    """
    results = {}
    for name, pol in policies.items():
        eps = [run_episode(env, pol, seed=seed0 + i, **kw) for i in range(n_episodes)]
        results[name] = eps
        R = np.array([e["return"] for e in eps])
        line = f"{name:>16s} | retorno {R.mean():7.2f} +- {R.std():5.2f} | batidas {sum(e['crashed'] for e in eps):2d}/{n_episodes}"
        if "gates_passed" in eps[0]:
            ok = [e for e in eps if e["finished"]]
            line += f" | completou {len(ok):2d}/{n_episodes}"
            if ok:
                line += f" | tempo {np.mean([e['time'] for e in ok]):5.2f} s"
        if "dist" in eps[0]:
            line += f" | dist. final {np.mean([e['dist'] for e in eps]):5.2f} m"
        print(line)
    return results
