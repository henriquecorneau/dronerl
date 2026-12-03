"""Testes de fumaca dos ambientes + controladores classicos (a tarefa precisa ser viavel)."""
import numpy as np

from dronerl import configs
from dronerl.controllers import (PDGoTo, PlanarQuadCascade, PointMassGateFollower, QuadGateFollower,
                                 QuadPositionController)
from dronerl.envs import PlanarQuadGoTo, PointMassGoTo, PointMassRace, QuadGoTo3D, QuadRace3D, run_episode


def _check_api(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and obs.dtype == np.float32
    o2, _ = env.reset(seed=0)
    assert np.array_equal(obs, o2)                 # mesma seed -> mesmo estado inicial
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert obs.shape == env.observation_space.shape and isinstance(r, float)


def _goto_stats(env, policy, n=10):
    eps = [run_episode(env, policy, seed=100 + i) for i in range(n)]
    return eps, np.mean([e["dist"] for e in eps]), np.mean([e["return"] for e in eps]), sum(e["crashed"] for e in eps)


def test_goto_1d_2d():
    for cfg in [configs.GOTO_1D, configs.GOTO_2D]:
        env = PointMassGoTo(cfg["env"]); _check_api(env)
        _, d, R, crashes = _goto_stats(env, PDGoTo(env))
        _, _, R_rand, _ = _goto_stats(env, lambda o: env.action_space.sample())
        print(cfg["env"]["dim"], "D: PD dist", d, "ret", R, "random ret", R_rand)
        assert d < 0.2 and crashes == 0 and R > R_rand + 2


def test_planar_quad_goto():
    env = PlanarQuadGoTo(configs.PLANAR_GOTO["env"]); _check_api(env)
    _, d, R, crashes = _goto_stats(env, PlanarQuadCascade(env))
    print("planar: dist", d, "ret", R, "crashes", crashes)
    assert d < 0.2 and crashes == 0


def test_quad_goto_3d():
    env = QuadGoTo3D(configs.QUAD_GOTO_3D["env"]); _check_api(env)
    _, d, R, crashes = _goto_stats(env, QuadPositionController(env))
    print("quad3d: dist", d, "ret", R, "crashes", crashes)
    assert d < 0.2 and crashes == 0


def _race_stats(env, policy, n=10):
    eps = [run_episode(env, policy, seed=200 + i) for i in range(n)]
    return eps, sum(e["finished"] for e in eps)


def test_point_mass_races():
    for name in ["GATE_2D", "CHAIN_2D", "RACE_2D", "POINTMASS_RACE_3D"]:
        cfg = getattr(configs, name)
        env = PointMassRace(cfg["env"]); _check_api(env)
        eps, ok = _race_stats(env, PointMassGateFollower(env))
        print(name, "finished", ok, "/ 10; times", [round(e["time"], 1) for e in eps])
        assert ok >= 9


def test_quad_race_3d():
    cfg = configs.QUAD_RACE_3D
    env = QuadRace3D(cfg["env"]); _check_api(env)
    eps, ok = _race_stats(env, QuadGateFollower(env))
    print("quad race finished", ok, [(e["gates_passed"], round(e["time"], 1), e["crashed"]) for e in eps])
    assert ok >= 9
