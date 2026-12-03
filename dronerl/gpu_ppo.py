"""PPO com tudo na GPU: ambiente, buffer de rollout, GAE e atualizacao, sem passar pelo numpy.

Segue a receita usada com simuladores massivamente paralelos (Isaac Gym / legged_gym, rl_games):
milhares de ambientes, rollouts curtos (dezenas de passos), lotes enormes, poucas epocas e
taxa de aprendizado adaptativa pelo KL.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

PPO_GPU_DEFAULTS = {
    "rollout_steps": 32,        # passos por ambiente antes de cada atualizacao (N x 32 transicoes)
    "n_epochs": 5,
    "n_minibatches": 4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "learning_rate": 3e-4,
    "adaptive_lr": True,        # ajusta a lr para manter o KL perto de desired_kl
    "desired_kl": 0.01,
    "ent_coef": 0.0,
    "vf_coef": 1.0,
    "max_grad_norm": 1.0,
    "hidden": [256, 256],
    "log_std_init": -0.5,
}


class ActorCritic(nn.Module):
    """Ator (media da Gaussiana) e critico em MLPs separadas; desvio-padrao aprendido por dimensao."""

    def __init__(self, obs_dim: int, act_dim: int, hidden=(256, 256), log_std_init: float = -0.5):
        super().__init__()

        def mlp(out_dim: int, last_gain: float) -> nn.Sequential:
            layers, d = [], obs_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ELU()]
                d = h
            last = nn.Linear(d, out_dim)
            nn.init.orthogonal_(last.weight, gain=last_gain)
            nn.init.zeros_(last.bias)
            return nn.Sequential(*layers, last)

        self.actor = mlp(act_dim, 0.01)          # saida pequena no inicio: acoes ~0 = hover
        self.critic = mlp(1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def dist(self, obs) -> Normal:
        mu = self.actor(obs)
        return Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def numpy_policy(model: ActorCritic):
    """Copia a politica para a CPU e devolve `policy(obs_numpy) -> acao` deterministica (a media).
    Serve para rodar o agente treinado na GPU nos ambientes numpy (dronerl.envs) e nas animacoes."""
    m = copy.deepcopy(model).to("cpu").eval()

    def policy(obs):
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32))[None]
            return m.actor(x)[0].numpy()
    return policy


def train_ppo_gpu(env, cfg: dict, total_timesteps: int, max_minutes: float | None = None,
                  model: ActorCritic | None = None, curriculum=None, log_every: int = 10,
                  seed: int = 0):
    """Treina um ActorCritic no ambiente vetorizado `env` (VecQuadRace3D).

    curriculum(global_step) -> largura dos portoes (opcional).
    Retorna (model, history), history = lista de dicts com metricas por iteracao.
    """
    h = dict(PPO_GPU_DEFAULTS, **cfg)
    dev, N, T = env.device, env.n, h["rollout_steps"]
    torch.manual_seed(seed)
    if model is None:
        model = ActorCritic(env.obs_dim, env.act_dim, h["hidden"], h["log_std_init"])
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=h["learning_rate"], eps=1e-5)
    lr = h["learning_rate"]

    batch = N * T
    mb_size = batch // h["n_minibatches"]
    n_iters = max(1, total_timesteps // batch)
    obs_buf = torch.zeros((T, N, env.obs_dim), device=dev)
    act_buf = torch.zeros((T, N, env.act_dim), device=dev)
    logp_buf = torch.zeros((T, N), device=dev)
    val_buf = torch.zeros((T, N), device=dev)
    rew_buf = torch.zeros((T, N), device=dev)
    done_buf = torch.zeros((T, N), device=dev)

    obs = env.reset()
    history, global_step, t_start = [], 0, time.time()
    for it in range(n_iters):
        if curriculum is not None:
            env.set_gate_width(curriculum(global_step))
        n_done = torch.zeros((), device=dev)
        n_fin = torch.zeros((), device=dev)
        ret_sum = torch.zeros((), device=dev)
        time_fin = torch.zeros((), device=dev)
        gates_sum = torch.zeros((), device=dev)
        t_it = time.time()

        # ---------- 1) coleta: T passos em N ambientes, tudo na GPU ----------
        with torch.no_grad():
            for t in range(T):
                d = model.dist(obs)
                a = d.sample()
                obs_buf[t], act_buf[t] = obs, a
                logp_buf[t] = d.log_prob(a).sum(-1)
                val_buf[t] = model.value(obs)
                obs, r, term, trunc, info = env.step(a)
                # truncado por tempo: o futuro existiria, entao somamos gamma * V(obs final)
                r = r + h["gamma"] * model.value(info["final_obs"]) * trunc
                done = term | trunc
                rew_buf[t], done_buf[t] = r, done.float()
                fin = info["finished"] & done
                n_done += done.sum(); n_fin += fin.sum()
                ret_sum += (info["ep_return"] * done).sum()
                time_fin += (info["time"] * fin).sum()
                gates_sum += (info["gates_passed"] * done).sum()
            last_val = model.value(obs)

            # ---------- 2) vantagens com GAE ----------
            adv = torch.zeros_like(rew_buf)
            last = torch.zeros((N,), device=dev)
            for t in reversed(range(T)):
                next_val = last_val if t == T - 1 else val_buf[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + h["gamma"] * next_val * nonterm - val_buf[t]
                last = delta + h["gamma"] * h["gae_lambda"] * nonterm * last
                adv[t] = last
            ret = adv + val_buf

        # ---------- 3) atualizacao: epocas x mini-batches ----------
        b_obs, b_act = obs_buf.reshape(batch, -1), act_buf.reshape(batch, -1)
        b_logp, b_adv, b_ret = logp_buf.reshape(batch), adv.reshape(batch), ret.reshape(batch)
        kls, pg_losses, v_losses = [], [], []
        for _ in range(h["n_epochs"]):
            perm = torch.randperm(batch, device=dev)
            for start in range(0, batch, mb_size):
                idx = perm[start:start + mb_size]
                d = model.dist(b_obs[idx])
                logp = d.log_prob(b_act[idx]).sum(-1)
                log_ratio = logp - b_logp[idx]
                ratio = log_ratio.exp()
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * ratio.clamp(1 - h["clip_range"], 1 + h["clip_range"])).mean()
                v_loss = 0.5 * ((model.value(b_obs[idx]) - b_ret[idx]) ** 2).mean()
                entropy = d.entropy().sum(-1).mean()
                loss = pg_loss + h["vf_coef"] * v_loss - h["ent_coef"] * entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                # clip separado para ator e critico: o gradiente do critico (retornos grandes)
                # nao pode "encolher" o do ator num clip global
                nn.utils.clip_grad_norm_(list(model.actor.parameters()) + [model.log_std], h["max_grad_norm"])
                nn.utils.clip_grad_norm_(model.critic.parameters(), h["max_grad_norm"])
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean()
                kls.append(kl); pg_losses.append(pg_loss.detach()); v_losses.append(v_loss.detach())
                if h["adaptive_lr"]:                      # KL adaptativo (legged_gym / rl_games)
                    kl_v = kl.item()
                    if kl_v > 2.0 * h["desired_kl"]:
                        lr = max(1e-5, lr / 1.5)
                    elif kl_v < 0.5 * h["desired_kl"]:
                        lr = min(1e-2, lr * 1.5)
                    for g in opt.param_groups:
                        g["lr"] = lr

        global_step += batch
        # ---------- 4) metricas (uma sincronizacao por iteracao) ----------
        nd, nf = max(n_done.item(), 1.0), n_fin.item()
        rec = {"step": global_step, "sps": batch / (time.time() - t_it), "minutes": (time.time() - t_start) / 60,
               "ep_return": ret_sum.item() / nd, "success": nf / nd, "episodes": int(n_done.item()),
               "race_time": time_fin.item() / nf if nf > 0 else float("nan"), "gates": gates_sum.item() / nd,
               "kl": torch.stack(kls).mean().item(), "pg_loss": torch.stack(pg_losses).mean().item(),
               "v_loss": torch.stack(v_losses).mean().item(), "lr": lr,
               "std": model.log_std.exp().mean().item(), "gate_width": env.width}
        history.append(rec)
        if it % log_every == 0 or it == n_iters - 1:
            print(f"[{it + 1:4d}/{n_iters}] passos {global_step / 1e6:7.1f}M | {rec['sps'] / 1e3:7.0f}k passos/s | "
                  f"retorno {rec['ep_return']:7.1f} | sucesso {rec['success']:5.1%} | portões {rec['gates']:5.1f} | "
                  f"tempo {rec['race_time']:5.1f}s | largura {env.width:.2f} | lr {lr:.1e}")
        if max_minutes is not None and rec["minutes"] > max_minutes:
            print(f"tempo limite de {max_minutes} min atingido")
            break
    return model, history


@torch.no_grad()
def evaluate_gpu(env, model: ActorCritic, deterministic: bool = True, max_steps: int | None = None) -> dict:
    """Roda o PRIMEIRO episodio de cada um dos N drones e devolve as metricas agregadas."""
    model.eval()
    obs = env.reset()
    N = env.n
    done_once = torch.zeros((N,), dtype=torch.bool, device=env.device)
    finished = torch.zeros_like(done_once)
    crashed = torch.zeros_like(done_once)
    race_time = torch.zeros((N,), device=env.device)
    gates = torch.zeros((N,), device=env.device)
    for _ in range(max_steps or env.max_steps + 1):
        d = model.dist(obs)
        a = d.mean if deterministic else d.sample()
        obs, r, term, trunc, info = env.step(a)
        new = (term | trunc) & ~done_once
        finished |= new & info["finished"]
        crashed |= new & info["crashed"]
        race_time = torch.where(new, info["time"].float(), race_time)
        gates = torch.where(new, info["gates_passed"].float(), gates)
        done_once |= new
        if bool(done_once.all()):
            break
    model.train()
    fin = finished.float()
    return {"success": fin.mean().item(), "crash": crashed.float().mean().item(),
            "race_time": (race_time * fin).sum().item() / max(fin.sum().item(), 1.0),
            "race_time_best": race_time[finished].min().item() if finished.any() else float("nan"),
            "gates": gates.mean().item()}


@torch.no_grad()
def record_swarm(env, model: ActorCritic, n_steps: int, n_record: int = 256, deterministic: bool = False):
    """Grava posicoes (n_steps, n_record, 3) e a flag de reset dos primeiros n_record drones."""
    obs = env.reset()
    pos, dones = [env.p[:n_record].float().cpu().numpy()], [np.zeros(n_record, bool)]
    for _ in range(n_steps):
        d = model.dist(obs)
        obs, r, term, trunc, info = env.step(d.mean if deterministic else d.sample())
        pos.append(env.p[:n_record].float().cpu().numpy())
        dones.append((term | trunc)[:n_record].cpu().numpy())
    return np.array(pos), np.array(dones)
