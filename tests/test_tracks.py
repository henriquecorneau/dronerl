import numpy as np

from dronerl.tracks import (HIT_FRAME, NO_CROSS, PASSED, gate_crossing, make_ellipse_track,
                            make_ellipse_track_3d, make_random_chain_track)


def test_gate_crossing_2d():
    c, n, ax = np.zeros(2), np.array([1.0, 0.0]), np.array([[0.0, 1.0]])
    cases = [((-1, 0.0), (1, 0.0), PASSED), ((-1, 0.9), (1, 0.9), PASSED), ((-1, 1.2), (1, 1.2), HIT_FRAME),
             ((-1, 5.0), (1, 5.0), NO_CROSS), ((1, 0.0), (-1, 0.0), NO_CROSS), ((-2, 0.0), (-1, 0.0), NO_CROSS),
             ((-1, -1.5), (1, 1.5), PASSED)]
    for p0, p1, exp in cases:
        assert gate_crossing(np.array(p0, float), np.array(p1, float), c, n, ax, 2.0, 0.5) == exp


def test_gate_crossing_3d_square():
    c, n = np.zeros(3), np.array([1.0, 0, 0])
    ax = np.array([[0, -1.0, 0], [0, 0, 1.0]])
    f = lambda y, z: gate_crossing(np.array([-1, y, z]), np.array([1, y, z]), c, n, ax, 2.0, 0.5)
    assert f(0, 0) == PASSED and f(0.9, 0.9) == PASSED     # canto: abertura quadrada
    assert f(0, 1.2) == HIT_FRAME and f(1.2, 0) == HIT_FRAME and f(0, 3) == NO_CROSS


def test_track_axes_orthonormal():
    for tr in [make_ellipse_track(), make_ellipse_track_3d(),
               make_random_chain_track(5, dim=3, rng=np.random.default_rng(0))]:
        for n, axs in zip(tr.normals, tr.axes):
            B = np.vstack([n[None], axs])
            assert np.allclose(B @ B.T, np.eye(tr.dim))
    tr = make_ellipse_track_3d()
    assert np.all(tr.axes[:, 1, 2] > 0.9)     # "cima" do portao ~ +z
    # direita = n x cima: no portao 0 (theta = 0) a normal e +y, entao direita = +x
    tr = make_ellipse_track_3d(n_gates=4, dz=0)
    assert np.allclose(tr.normals[0], [0, 1, 0]) and np.allclose(tr.axes[0, 0], [1, 0, 0])
