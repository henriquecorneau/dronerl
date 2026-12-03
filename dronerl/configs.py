"""Configuracoes padrao de cada etapa (os notebooks mostram e explicam cada uma).

Convencao: cada CONFIG tem "env" (passado ao construtor do ambiente), "ppo" (kwargs do PPO),
"net_arch", "n_envs" e "total_timesteps". Unidades SI.
"""
from .physics import G

# --- PPO "de bolso": bons valores iniciais para ambientes pequenos ---------------------------
PPO_SMALL = {
    "n_steps": 256,             # passos coletados por ambiente antes de cada atualizacao
    "batch_size": 256,          # tamanho do mini-batch do gradiente
    "n_epochs": 10,             # quantas vezes reutilizamos cada lote de dados
    "gamma": 0.99,              # fator de desconto
    "gae_lambda": 0.95,         # suavizacao da estimativa de vantagem (GAE)
    "learning_rate": 3e-4,
    "clip_range": 0.2,          # o "clip" do PPO: limita o tamanho de cada atualizacao
    "ent_coef": 0.0,            # bonus de entropia (exploracao extra)
}

# --- Etapa 1: ponto de massa 1D indo ate um alvo ---------------------------------------------
GOTO_1D = {
    "seed": 0,
    "env": {
        "dim": 1,                   # 1D: o drone so anda numa linha
        "dt": 0.05,                 # passo de simulacao [s] (20 Hz)
        "a_max": 5.0,               # aceleracao maxima [m/s^2]
        "k_drag": 0.2,              # arrasto linear [1/s]
        "max_time": 10.0,           # duracao do episodio [s] -> 200 passos
        "spawn": [0.0], "spawn_noise": 0.5,           # posicao inicial ~ N(0, 0.5) [m]
        "target_lo": [-10.0], "target_hi": [10.0],    # alvo sorteado em [-10, 10] m
        "arena_lo": [-20.0], "arena_hi": [20.0],      # sair da arena = batida
        "obs_pos_scale": 10.0, "obs_vel_scale": 10.0,
        "reward": {
            "far": 0.5, "d_clip": 10.0,   # termo largo: 0.5 * (1 - d/10) por segundo
            "near": 0.5, "sigma": 1.0,    # termo de precisao: 0.5 * exp(-(d/1 m)^2) por segundo
            "action": 0.05,               # penalidade por |a|^2 (por segundo)
            "smooth": 0.1,                # penalidade por |a_t - a_(t-1)|^2 (por segundo)
            "crash": 10.0,                # penalidade por sair da arena
        },
    },
    "ppo": dict(PPO_SMALL),
    "net_arch": [64, 64],
    "n_envs": 8,
    "total_timesteps": 100_000,
}

# --- Etapa 2a: o mesmo ambiente, agora em 2D ---------------------------------------------------
GOTO_2D = {
    "seed": 0,
    "env": dict(GOTO_1D["env"], dim=2, spawn=[0.0, 0.0],
                target_lo=[-10.0, -10.0], target_hi=[10.0, 10.0],
                arena_lo=[-20.0, -20.0], arena_hi=[20.0, 20.0]),
    "ppo": dict(PPO_SMALL),
    "net_arch": [64, 64],
    "n_envs": 8,
    "total_timesteps": 200_000,
}

# --- Recompensa e PPO das corridas com ponto de massa (iguais as da Etapa 3) --------------------
RACE_REWARD = {
    "progress": 1.0,        # por metro de aproximacao do proximo portao
    "gate": 10.0,           # bonus por atravessar um portao
    "crash": 10.0,          # penalidade por bater
    "action": 0.01,         # penalidade por |a|^2 (por passo)
    "smooth": 0.05,         # penalidade por |a_t - a_(t-1)|^2 (por passo)
}
PPO_RACE = dict(PPO_SMALL, n_steps=512)

# --- Etapa 2b: um portao aleatorio ----------------------------------------------------------------
GATE_2D = {
    "seed": 0,
    "env": {
        "dt": 0.05, "a_max": 15.0, "k_drag": 0.5, "max_time": 10.0,
        "track": {"kind": "chain", "n_gates": 1, "dim": 2, "dist": [6.0, 12.0],
                  "max_turn_deg": 45.0, "width": 2.0, "frame": 0.5},
        "start_dist": [3.0, 10.0],  # o drone nasce de 3 a 10 m antes do portao...
        "start_lateral": 4.0,       # ...deslocado ate 4 m para o lado (chega de lado!)
        "start_noise": 0.0,
        "arena_lo": [-25.0, -25.0], "arena_hi": [25.0, 25.0],
        "obs_pos_scale": 10.0, "obs_vel_scale": 10.0,
        "reward": dict(RACE_REWARD),
    },
    "ppo": dict(PPO_RACE),
    "net_arch": [128, 128],
    "n_envs": 8,
    "total_timesteps": 150_000,
}

# --- Etapa 2c: sequencia aleatoria de 3 portoes -----------------------------------------------------
CHAIN_2D = {
    "seed": 0,
    "env": dict(GATE_2D["env"], max_time=15.0, start_dist=[3.0, 6.0], start_lateral=2.0,
                track={"kind": "chain", "n_gates": 3, "dim": 2, "dist": [6.0, 12.0],
                       "max_turn_deg": 45.0, "width": 2.0, "frame": 0.5},
                arena_lo=[-25.0, -40.0], arena_hi=[45.0, 40.0]),
    "ppo": dict(PPO_RACE),
    "net_arch": [128, 128],
    "n_envs": 8,
    "total_timesteps": 300_000,
}

# --- Etapa 3: pista eliptica 2D (o notebook 03 tem a versao "escrita a mao" deste ambiente) -------
RACE_2D = {
    "seed": 42,
    "env": {
        "dt": 0.05, "a_max": 15.0, "k_drag": 0.5, "n_laps": 2, "max_time": 40.0,
        "track": {"kind": "ellipse", "n_gates": 6, "a": 20.0, "b": 12.0, "width": 2.0, "frame": 0.5},
        "arena_lo": [-30.0, -20.0], "arena_hi": [30.0, 20.0],
        "start_dist": 4.0, "start_noise": 0.5, "random_start_gate": True,
        "obs_pos_scale": 10.0, "obs_vel_scale": 10.0,
        "reward": dict(RACE_REWARD),
    },
    "ppo": dict(PPO_RACE),
    "net_arch": [128, 128],
    "n_envs": 8,
    "total_timesteps": 300_000,
}

# --- Etapa 4: quadrotor planar (plano vertical x-z) indo ate um alvo ------------------------------
PLANAR_GOTO = {
    "seed": 0,
    "env": {
        "dt": 0.02,                 # 50 Hz: a atitude muda rapido, precisamos de um passo menor
        "c_max": 2.5 * G,           # empuxo maximo = 2.5 x peso (relacao empuxo/peso 2.5)
        "omega_max": 6.0,           # velocidade de arfagem maxima [rad/s]
        "tau": 0.05,                # constante de tempo da malha de velocidade angular [s]
        "k_drag": 0.3,
        "max_time": 10.0,           # 500 passos
        "arena_lo": [-15.0, 0.0], "arena_hi": [15.0, 20.0],   # z < 0 = bateu no chao
        "spawn": [0.0, 6.0], "spawn_noise": [3.0, 2.0],       # [m] (uniforme +-)
        "spawn_vel": 1.0, "spawn_tilt": 0.3,                  # [m/s], [rad]
        "target_lo": [-8.0, 3.0], "target_hi": [8.0, 12.0],
        "obs_pos_scale": 10.0, "obs_vel_scale": 10.0,
        "reward": dict(GOTO_1D["env"]["reward"], rate=0.01),  # + penalidade por omega^2
    },
    "ppo": dict(PPO_SMALL, n_steps=512, batch_size=512),
    "net_arch": [64, 64],
    "log_std_init": -0.5,       # ruido inicial menor: quadrotor e instavel, ruido grande so derruba
    "n_envs": 8,
    "total_timesteps": 800_000,
}

# --- Etapa 5: corrida 3D com ponto de massa ---------------------------------------------------------
POINTMASS_RACE_3D = {
    "seed": 0,
    "env": {
        "dt": 0.05, "a_max": 15.0, "k_drag": 0.5, "n_laps": 2, "max_time": 40.0,
        "track": {"kind": "ellipse3d", "n_gates": 8, "a": 20.0, "b": 12.0, "z0": 5.0, "dz": 2.0,
                  "width": 2.0, "frame": 0.5},
        "arena_lo": [-30.0, -20.0, 0.0], "arena_hi": [30.0, 20.0, 12.0],
        "start_dist": 4.0, "start_noise": 0.5, "random_start_gate": True,
        "obs_pos_scale": 10.0, "obs_vel_scale": 10.0,
        "reward": dict(RACE_REWARD),
    },
    "ppo": dict(PPO_RACE),
    "net_arch": [128, 128],
    "n_envs": 8,
    "total_timesteps": 500_000,
}

# --- Etapa 7: quadrotor 3D indo ate um alvo e pairando ----------------------------------------------
QUAD_GOTO_3D = {
    "seed": 0,
    "env": {
        "dt": 0.02, "c_max": 3.0 * G, "omega_max": [6.0, 6.0, 3.0], "tau": 0.05, "k_drag": 0.3,
        "max_time": 10.0,
        "arena_lo": [-15.0, -15.0, 0.0], "arena_hi": [15.0, 15.0, 20.0],
        "spawn": [0.0, 0.0, 6.0], "spawn_noise": [4.0, 4.0, 2.0], "spawn_vel": 1.0, "spawn_tilt": 0.4,
        "target_lo": [-8.0, -8.0, 3.0], "target_hi": [8.0, 8.0, 12.0],
        "obs_pos_scale": 10.0, "obs_vel_scale": 10.0,
        "reward": dict(GOTO_1D["env"]["reward"], rate=0.01),
    },
    "ppo": dict(PPO_SMALL, n_steps=512, batch_size=1024),
    "net_arch": [128, 128],
    "log_std_init": -0.5,
    "n_envs": 8,
    "total_timesteps": 2_000_000,
}

# --- Etapa 8: corrida 3D com quadrotor ---------------------------------------------------------------
QUAD_RACE_3D = {
    "seed": 0,
    "env": {
        "dt": 0.02,
        "c_max": 4.0 * G,                   # drone de corrida: empuxo/peso = 4
        "omega_max": [10.0, 10.0, 4.0],     # [rad/s]
        "tau": 0.04, "k_drag": 0.3,
        "n_laps": 2, "max_time": 40.0,
        "track": {"kind": "ellipse3d", "n_gates": 8, "a": 20.0, "b": 12.0, "z0": 5.0, "dz": 2.0,
                  "width": 2.0, "frame": 0.5},
        "arena_lo": [-30.0, -20.0, 0.0], "arena_hi": [30.0, 20.0, 12.0],
        "start_dist": [3.0, 6.0], "start_lateral": 0.5, "start_noise": 0.2, "start_speed": 2.0,
        "random_start_gate": True, "spawn_yaw_noise": 0.3, "spawn_tilt": 0.1,
        "obs_pos_scale": 10.0, "obs_vel_scale": 10.0,
        "reward": {"progress": 1.0, "gate": 10.0, "crash": 10.0,
                   "action": 0.002, "smooth": 0.01, "rate": 0.02},
    },
    "curriculum": {"width_start": 4.0, "width_end": 2.0, "until_frac": 0.5},
    "ppo": dict(PPO_SMALL, n_steps=512, batch_size=2048),
    "net_arch": [128, 128],
    "log_std_init": -0.5,
    "n_envs": 16,
    "total_timesteps": 4_000_000,
}
