import numpy as np

from dronerl.physics import (G, action_from_thrust, quat_from_axis_angle, quat_from_euler, quat_integrate,
                             quat_to_rotmat, step_planar_quad, step_point_mass, step_quadrotor,
                             thrust_from_action, yaw_from_rotmat)


def test_point_mass_terminal_velocity():
    dt, k, a = 0.05, 0.5, 15.0
    p, v = np.zeros(2), np.zeros(2)
    for i in range(200):
        p, v = step_point_mass(p, v, np.array([a, 0.0]), dt, k)
    t = 200 * dt
    assert abs(v[0] - a / k * (1 - np.exp(-k * t))) < 0.5


def test_thrust_mapping():
    c_max = 3 * G
    assert thrust_from_action(0.0, c_max) == G
    assert thrust_from_action(1.0, c_max) == c_max
    assert thrust_from_action(-1.0, c_max) == 0.0
    for a in np.linspace(-1, 1, 11):
        assert abs(action_from_thrust(thrust_from_action(a, c_max), c_max) - a) < 1e-12


def test_planar_hover_and_free_fall():
    p, v, th, om = np.array([0.0, 5.0]), np.zeros(2), 0.0, 0.0
    for _ in range(500):
        p, v, th, om = step_planar_quad(p, v, th, om, G, 0.0, 0.02, 0.0, 0.05)
    assert np.allclose(p, [0, 5]) and np.allclose(v, 0)
    p, v = np.array([0.0, 50.0]), np.zeros(2)
    for _ in range(100):
        p, v, th, om = step_planar_quad(p, v, 0.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.05)
    assert abs(v[1] + G * 2.0) < 1e-9
    assert abs(p[1] - (50 - 0.5 * G * 2.0 ** 2)) < 0.25   # Euler semi-implicito: erro O(dt)


def test_quaternion_conventions():
    # pitch +theta em torno de +y inclina o empuxo (eixo z do corpo) para +x
    R = quat_to_rotmat(quat_from_axis_angle([0, 1, 0], 0.3))
    assert np.allclose(R[:, 2], [np.sin(0.3), 0, np.cos(0.3)])
    # roll +phi em torno de +x inclina o empuxo para -y
    R = quat_to_rotmat(quat_from_axis_angle([1, 0, 0], 0.3))
    assert np.allclose(R[:, 2], [0, -np.sin(0.3), np.cos(0.3)])
    # yaw de ZYX
    R = quat_to_rotmat(quat_from_euler(0.1, -0.2, 1.0))
    assert abs(yaw_from_rotmat(R) - 1.0) < 1e-12
    assert np.allclose(R @ R.T, np.eye(3))


def test_quaternion_integration_constant_rate():
    q, w, dt = np.array([1.0, 0, 0, 0]), np.array([0.0, 0.0, 0.7]), 0.01
    for _ in range(300):
        q = quat_integrate(q, w, dt)
    assert abs(yaw_from_rotmat(quat_to_rotmat(q)) - 0.7 * 3.0) < 1e-9
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        q = quat_integrate(q, rng.normal(0, 5, 3), 0.02)
    assert abs(np.linalg.norm(q) - 1) < 1e-12


def test_quadrotor_matches_planar_in_xz_plane():
    rng = np.random.default_rng(1)
    p2, v2, th, om = np.array([0.0, 5.0]), np.zeros(2), 0.0, 0.0
    p3, v3, q, w = np.array([0.0, 0.0, 5.0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3)
    for _ in range(300):
        c, wc = rng.uniform(0, 2 * G), rng.uniform(-3, 3)
        p2, v2, th, om = step_planar_quad(p2, v2, th, om, c, wc, 0.02, 0.3, 0.05)
        p3, v3, q, w = step_quadrotor(p3, v3, q, w, c, np.array([0, wc, 0]), 0.02, 0.3, 0.05)
    assert np.allclose(p3[[0, 2]], p2, atol=1e-8) and abs(p3[1]) < 1e-12
