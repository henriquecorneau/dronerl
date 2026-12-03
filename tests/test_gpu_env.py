"""O ambiente vetorizado (GPU) precisa ser identico ao QuadRace3D de referencia (numpy).

Roda na CPU com torch em float64. Copiamos o estado inicial de cada drone do ambiente vetorizado
para um QuadRace3D, aplicamos as mesmas acoes e comparamos observacoes, recompensas e terminacoes.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dronerl import configs  # noqa: E402
from dronerl.controllers import QuadGateFollower  # noqa: E402
from dronerl.envs import QuadRace3D  # noqa: E402
from dronerl.gpu_env import VecQuadRace3D, quat_from_euler_b  # noqa: E402
from dronerl.physics import quat_from_euler  # noqa: E402


def _np(x):
    return np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x, dtype=np.float64)


def _sync(ref, vec, i):
    """Copia o estado do drone i do ambiente vetorizado para o ambiente de referencia."""
    ref.start_gate = int(_np(vec.start_gate)[i])
    ref.p, ref.v, ref.q, ref.w = (_np(x)[i].copy() for x in (vec.p, vec.v, vec.q, vec.w))
    ref.prev_action = _np(vec.prev_action)[i].copy()
    ref.gates_passed, ref.steps = 0, 0
    ref.prev_dist = ref._dist_to_next_gate()


def test_quat_from_euler_batch():
    rng = np.random.default_rng(0)
    e = rng.uniform(-1.5, 1.5, (50, 3))
    qb = _np(quat_from_euler_b(*(torch.as_tensor(e[:, k], dtype=torch.float64) for k in range(3))))
    for k in range(50):
        assert np.allclose(qb[k], quat_from_euler(*e[k]))


def test_vec_env_matches_reference():
    cfg = dict(configs.QUAD_RACE_3D["env"], max_time=8.0)   # episodios curtos: testa truncamento tambem
    N = 8
    vec = VecQuadRace3D(cfg, N, device="cpu", seed=0, dtype=torch.float64)
    obs = _np(vec.reset())
    refs = [QuadRace3D(cfg) for _ in range(N)]
    for i, r in enumerate(refs):
        r.reset(seed=i)
        _sync(r, vec, i)
        assert np.allclose(obs[i], r._get_obs(), atol=1e-9)
    followers = [QuadGateFollower(r, v_ref=10.0) for r in refs]
    rng = np.random.default_rng(1)
    n_pass = n_crash = n_trunc = 0
    for k in range(1200):
        if k == 300:
            vec.set_gate_width(3.0)
            for r in refs:
                r.set_gate_width(3.0)
        acts = np.stack([followers[i](None) if i < N // 2 else rng.uniform(-0.6, 0.6, 4) for i in range(N)])
        obs, rew, term, trunc, info = vec.step(torch.as_tensor(acts, dtype=torch.float64))
        obs, rew, term, trunc = _np(obs), _np(rew), _np(term).astype(bool), _np(trunc).astype(bool)
        final = _np(info["final_obs"])
        for i, r in enumerate(refs):
            o_ref, r_ref, te_ref, tr_ref, inf_ref = r.step(acts[i])
            assert np.allclose(final[i], o_ref, atol=1e-6), (k, i)
            assert abs(rew[i] - r_ref) < 1e-6, (k, i, rew[i], r_ref)
            assert term[i] == te_ref and trunc[i] == tr_ref, (k, i)
            if te_ref or tr_ref:
                n_crash += int(inf_ref["crashed"]); n_trunc += int(tr_ref); n_pass += inf_ref["gates_passed"]
                r.reset(seed=1000 + k)
                _sync(r, vec, i)
                assert np.allclose(obs[i], r._get_obs(), atol=1e-9)
            else:
                assert np.allclose(obs[i], o_ref, atol=1e-6)
    assert n_crash > 0 and n_trunc > 0 and n_pass > 0, (n_crash, n_trunc, n_pass)   # cobriu todos os casos
