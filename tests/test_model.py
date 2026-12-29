"""Checks of ctbd_model on fields with a known answer (CPU, no data)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import ctbd_model as D
rng = np.random.default_rng(0); torch.manual_seed(0)


def test_pack_scan_keeps_positions():
    lung = np.zeros((100, 90, 110), bool); lung[20:80, 15:70, 10:95] = 1
    z = np.mgrid[:100, :90, :110][0]; ct = (-900 + 4. * z).astype(np.int16)
    x, ctr, half = D.pack_scan(ct, lung, (1.5, 1.5, 2.), (32, 32, 48))
    assert np.allclose(ctr, [(10 + 94) / 2 * 1.5, (15 + 69) / 2 * 1.5, (20 + 79) / 2 * 2])
    P = D.grid_points(ctr, (32, 32, 48)); w = x[2] > .99
    hu = x[0].astype(float) * 300 - 700; want = -900 + 4 * P[..., 2] / 2
    assert w.sum() > 3000 and np.abs(hu - want)[w].max() < 3        # a 2-voxel mean is centred half a voxel off


def test_half_turn():
    lung = np.zeros((60, 60, 70), bool); lung[10:50, 5:50, 8:60] = 1
    ct = np.where(lung, rng.normal(-800, 50, lung.shape), 0); g = (32, 32, 40); p = rng.uniform(40, 120, (50, 3)); v = rng.normal(0, 5, (50, 3))
    a, ca, h = D.pack_scan(ct, lung, (3., 3., 3.), g, 8.); r = lambda q: q[:, ::-1, ::-1]; n = np.array([69 * 3, 59 * 3, 0]); s = np.array([-1, -1, 1])
    b, cb, _ = D.pack_scan(r(ct), r(lung), (3., 3., 3.), g, 8.); d = dict(scan=b, ctr=cb, p=p * s + n, v=v * s, lm_t=p * s + n)
    D.half_turn(d)
    assert np.abs(d['scan'] - a).max() < .02 and np.allclose(d['p'] - cb, p - ca) and np.allclose(d['v'], v) and np.allclose(d['lm_t'], d['p'])


def test_orientation_and_outliers():
    m = np.zeros((60, 70, 80), bool); m[5:40, 8:50, 20:75] = 1; m[5:20, 8:30, 20:40] = 0
    v = np.argwhere(m)[rng.permutation(m.sum())[:3000], ::-1].astype(float); n = np.array([80, 70, 60])
    raw = v.copy(); raw[:, :2] = n[:2] - 1 - raw[:, :2]
    a, b, inside, flip = D.orient_points(raw, raw, m, m)
    assert flip == 'xy' and inside == 1 and np.allclose(a, v) and np.allclose(b, v)
    q = v * [.9, .95, .8] + 3; bad = rng.permutation(3000)[:60]; q[bad] += 25
    ok = D.consistent(v, q); assert not ok[bad].any() and ok.mean() > .9


def test_average_motion_and_pose_free_error():
    B = rng.normal(0, .1, (20, 3)); cases = []
    for c in (.1, .3, .5):
        p = rng.uniform(-1, 1, (2000, 3)); half = rng.uniform(80, 150, 3); ctr = rng.uniform(0, 200, 3); p = p * half + ctr
        cases.append(dict(p=p, c=c, ctr=ctr, half=half, v=D.eval_average(B, p, ctr, half, c)))
    assert np.allclose(D.fit_average(cases, 1e-12), B, atol=1e-6)
    d = cases[1]; t = np.radians(10); R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    moved = (d['p'] + d['v']) @ R.T + 5 - d['p']
    assert D.pose_free_error(d['p'], d['v'], moved).max() < 1e-6


def test_warp_moves_field_and_points_together():
    g = (32, 24, 40); P = torch.tensor(D.grid_points(np.zeros(3), g)); G = torch.tensor(rng.normal(0, .1, (3, 3)))
    u = (P @ G.T).permute(3, 0, 1, 2)[None]; p = torch.tensor(rng.uniform(-25, 25, (1, 200, 3)))
    assert torch.allclose(D.sample(u, p), p @ G.T, atol=1e-6)
    s = torch.ones(1, 3, *g, dtype=u.dtype)
    _, u2, pos, p2, v2 = D.warp_batch(s, u, P.permute(3, 0, 1, 2)[None], p, p @ G.T)
    assert not torch.allclose(p2, p, atol=1) and torch.allclose(D.sample(u2, p2), v2, atol=1e-6)
    assert torch.allclose(D.sample(pos, p2), p, atol=1e-6)


def test_network_zero_motion_and_learning():
    g = (32, 32, 32); net = D.MotionNet(8, drop=0.); pos = torch.tensor(D.grid_points(np.zeros(3), g) / 64, dtype=torch.float32).permute(3, 0, 1, 2)[None].repeat(2, 1, 1, 1, 1)
    scan = torch.rand(2, 3, *g); avg = 20 * pos; f = lambda c: net(scan, avg, pos, torch.tensor(c))
    assert torch.allclose(f([.2, .4]), torch.tensor([.2, .4]).view(-1, 1, 1, 1, 1) * avg)
    p = 100 * torch.rand(2, 300, 3) - 50; v = torch.stack([6 * torch.sin(p[..., 2] / 30), 0 * p[..., 0], p[..., 0] / 10], -1)
    opt = torch.optim.Adam(net.parameters(), 3e-3); e = []
    for _ in range(40):
        u = f([.2, .4]); loss = (D.sample(u, p) - v).norm(dim=2).mean() + D.roughness(u, scan[:, 2]) * .01
        opt.zero_grad(); loss.backward(); opt.step(); e.append(float(loss))
    assert e[-1] < .4 * e[0] and float(f([0., 0.]).detach().abs().max()) == 0


def test_jacobian():
    P = D.grid_points(np.zeros(3), (10, 12, 14)); u = np.moveaxis(P * [-.1, -.2, -.3], -1, 0)
    assert np.allclose(D.jacobian_det(u), .9 * .8 * .7)


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('ok', n)
