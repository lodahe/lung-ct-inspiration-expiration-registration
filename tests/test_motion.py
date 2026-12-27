"""Checks of ctbd_motion on fields with a known answer (no elastix, no data)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import ctbd_motion as M
rng = np.random.default_rng(0)


def lung():
    lab = np.zeros((60, 70, 90), np.uint8)
    lab[30:55, 10:60, 50:80] = 1; lab[5:30, 10:60, 50:80] = 2
    lab[35:55, 10:60, 10:40] = 3; lab[25:35, 10:35, 10:40] = 4; lab[5:25, 10:60, 10:40] = 5
    return lab, (2., 2., 4.)


def test_ladder_recovers_lobe_motion():
    lab, sp = lung(); P, L, _ = M.analysis_grid(lab, sp)
    p, l = P[L > 0], L[L > 0]
    true = {k: (p[l == k].mean(0), rng.normal(0, .1, (3, 3)), rng.normal(0, 10, 3)) for k in range(1, 6)}
    u = M.eval_lobes(true, p, l); lad = M.fit_ladder(p, u, l)
    e = {k: np.sqrt(((M.eval_lobes(m, p, l) - u) ** 2).sum(1).mean()) for k, m in lad.items()}
    assert e['lobe_affine'] < 1e-8 < e['lobe_rigid'] < e['none'] and e['global_affine'] < e['none']
    f = M.lobe_frames(p, l); back = M.motion_from_vector(M.motion_vector(lad['lobe_affine'], f), f)
    assert np.allclose(M.eval_lobes(back, p, l), u)


def test_rigid_and_rotation():
    a = np.radians(12); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    p = rng.normal(0, 40, (500, 3)); u = p @ R.T + [1, 2, 3] - p
    m = M.fit_rigid_disp(p, u)
    assert np.allclose(M.eval_disp(m, p), u) and abs(M.rotation_deg(m[1]) - 12) < 1e-6
    v, _ = M.remove_lung_pose(p, u)
    assert np.allclose(v, 0)


def test_jacobian_axes():
    lab, sp = lung(); P, _, _ = M.analysis_grid(lab, sp)
    A = np.array([[.9, .1, 0], [0, .8, .05], [.02, 0, .7]])
    F, J = M.jacobian(P @ A.T - P, 4.0)
    assert np.allclose(F, A) and np.allclose(J, np.linalg.det(A))


def test_leave_one_out():
    c = rng.uniform(.2, .6, 12); d = rng.normal(size=60)
    V = c[:, None] * d; o = M.leave_one_out(V, np.ones(60), c, [1, 2])
    assert np.allclose(o['volume'], V) and np.allclose(o['code_1'], V) and not np.allclose(o['mean'], V)


def test_airway_tree():
    Z, Y, X = np.meshgrid(np.arange(100), np.arange(60), np.arange(100), indexing='ij'); G = np.stack([X, Y, Z], -1).astype(float)
    def tube(a, b, r):
        a, b = np.array(a, float), np.array(b, float); d = b - a
        t = np.clip(((G - a) @ d) / (d @ d), 0, 1)
        return np.linalg.norm(G - a - t[..., None] * d, axis=-1) < r
    car, L, R = (50, 30, 60), (75, 30, 40), (28, 30, 42)
    aw = tube((50, 30, 97), car, 6) | tube(car, L, 4) | tube(car, R, 4)
    for s, sg in ((L, 1), (R, -1)):
        aw |= tube(s, np.add(s, (sg * 5, 0, -30)), 2.5) | tube(s, np.add(s, (sg * 18, 10, -8)), 2.5)
    t = M.airway_tree(aw, (1., 1., 1.)); g = sorted(b['gen'] for b in t)
    assert g == [0, 1, 1, 2, 2, 2, 2], g
    S = np.array([1, 1, .7]); r = M.branch_changes(t, [b['pts'] * S for b in t])
    tr = [x for x in r if x['gen'] == 0][0]
    assert abs(tr['length_ratio'] - .7) < .02 and tr['turn_deg'] < 5


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
