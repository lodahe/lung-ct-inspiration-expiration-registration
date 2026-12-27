"""TLC scan + breathing level -> deformation field (TLC -> target level).

Points and displacements are (x, y, z) in mm, arrays are (z, y, x), LPS. Level = target lung volume / input lung
volume; c = 1 - level is the contraction. Every field is c * (something), so level 1 gives no motion.
Displacements have the pose of the whole lung removed (ctbd_motion.remove_lung_pose)."""
import itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

GRID = (96, 80, 96)          # network grid (z, y, x), centred on the lung box
STEP = 4.0                   # mm


# ---------------------------------------------------------------- data
def pack_scan(ct, lung, sp, grid=GRID, step=STEP):
    """CT (HU) and lung mask -> network input: mean HU, max HU (vessels and airway walls stay visible) and lung
    fraction per grid voxel. Returns (3-channel float16 array, centre of the grid in mm, half size of the lung in mm)."""
    sp = np.asarray(sp, float)
    lo, hi = [], []
    for ax in (2, 1, 0):
        w = np.where(lung.any(tuple(a for a in range(3) if a != ax)))[0]
        lo.append(w[0]); hi.append(w[-1])
    lo, hi = np.array(lo) * sp, np.array(hi) * sp
    ctr, half = (lo + hi) / 2, (hi - lo) / 2
    if (2 * half > np.array(grid[::-1]) * step).any():
        raise ValueError('lung box %s mm is larger than the network grid' % np.round(2 * half))
    k = np.maximum(1, np.round(step / sp[::-1]).astype(int))
    ax = [(ctr[2 - a] + (np.arange(grid[a]) - (grid[a] - 1) / 2) * step) / sp[2 - a] for a in range(3)]
    g = np.meshgrid(*ax, indexing='ij')
    v = np.clip(ct, -1000, 200).astype(np.float32)
    take = lambda a, fill: ndi.map_coordinates(a, g, order=1, mode='constant', cval=fill)
    x = [take(ndi.uniform_filter(v, k), -1000), take(ndi.maximum_filter(v, k), -1000),
         take(ndi.uniform_filter(lung.astype(np.float32), k), 0)]
    return np.stack([(x[0] + 700) / 300, (x[1] + 700) / 300, x[2]]).astype(np.float16), ctr, half


def half_turn(d):
    """Turn a packed case by 180 degrees about the head-foot axis through the grid centre (in place)."""
    s = np.array([-1, -1, 1]); f = lambda q: (q - d['ctr']) * s + d['ctr']
    d['scan'] = d['scan'][:, :, ::-1, ::-1].copy(); d['v'] = d['v'] * s
    for n in ('p', 'lm_t', 'lm_f'):
        if n in d:
            d[n] = f(d[n])


def orient_points(vox_t, vox_f, lung_t, lung_f):
    """The dataset's correspondences are voxel indices of the original files, whose axes can run the other way.
    Returns both sets on our LPS grid, using the axis flips that put the points inside both lung masks."""
    def side(v, m, f):
        n = np.array(m.shape[::-1])
        v = np.where(f, n - 1 - v, v); i = np.round(v).astype(int)
        ok = ((i >= 0) & (i < n)).all(1); i = np.clip(i, 0, n - 1)
        return v, float((ok & m[i[:, 2], i[:, 1], i[:, 0]]).mean())
    r = []
    for f in itertools.product((False, True), repeat=3):
        (a, x), (b, y) = side(vox_t, lung_t, f), side(vox_f, lung_f, f)
        r.append((min(x, y), f, a, b))
    r.sort(key=lambda t: -t[0])
    if r[0][0] < .85 or r[0][0] - r[1][0] < .03:
        raise ValueError('orientation of the correspondences is unclear: inside lungs %.2f, next best %.2f' % (r[0][0], r[1][0]))
    return r[0][2], r[0][3], r[0][0], ''.join('xyz'[i] for i in range(3) if r[0][1][i]) or 'none'


def consistent(p, q, k=24, tol=5.0):
    """True where a correspondence p -> q lies within tol mm of the affine motion of its k neighbours."""
    i = cKDTree(p).query(p, k + 1)[1][:, 1:]
    X = np.concatenate([p[i] - p[:, None], np.ones((len(p), k, 1))], 2)
    B = np.linalg.pinv(X) @ q[i]
    return np.linalg.norm(B[:, 3] - q, axis=1) <= tol


# ---------------------------------------------------------------- baseline: average motion x contraction
def cubic(p, ctr, half, deg=3):
    x = (p - ctr) / half
    return np.stack([np.ones(len(x))] + [np.prod(x[:, t], 1) for d in range(1, deg + 1)
                                         for t in itertools.combinations_with_replacement(range(3), d)], 1)


def fit_average(cases, ridge=1e-4):
    """Average motion of the training cases: one smooth (cubic) field in lung-box units, scaled by the contraction.
    cases: dicts with p, v (mm), c, ctr, half. Each case has the same weight."""
    G = H = 0
    for d in cases:
        f = cubic(d['p'], d['ctr'], d['half']) * d['c']
        G = G + f.T @ f / len(f); H = H + f.T @ (d['v'] / d['half']) / len(f)
    return np.linalg.solve(G + ridge * len(cases) * np.eye(len(G)), H)


def eval_average(B, p, ctr, half, c):
    return c * cubic(p, ctr, half) @ B * half


def grid_points(ctr, grid=GRID, step=STEP):
    g = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * step for n in grid], indexing='ij')
    return np.stack(g[::-1], -1) + ctr


# ---------------------------------------------------------------- scores
def pose_free_error(p, pred, true):
    """Distance (mm) per point after the best rigid alignment of the true to the predicted target points:
    the pose of the patient in the second scan cannot be known from the first."""
    a, b = p + true, p + pred
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return np.linalg.norm((a - ca) @ R.T + cb - b, axis=1)


def jacobian_det(u, step=STEP):
    """u: (3, z, y, x) displacement in mm, component order x, y, z."""
    J = np.stack([np.stack([np.gradient(u[i], step, axis=2 - j) + (i == j) for j in range(3)], -1) for i in range(3)], -2)
    return np.linalg.det(J)


# ---------------------------------------------------------------- network
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(a, b):
    return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
                         nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())


class MotionNet(nn.Module):
    """3D U-Net. Input: scan (3), average motion (3), position in the lung box (3), contraction (1).
    Output: c * (average motion + correction), mm. use_ct=False hides the HU channels (lung shape only)."""
    def __init__(self, width=16, use_ct=True, drop=0.1):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.use_ct = use_ct
        self.down = nn.ModuleList([_block(a, b) for a, b in zip([10] + w[:-1], w)])
        self.up = nn.ModuleList([_block(w[i + 1] + w[i], w[i]) for i in range(4)])
        self.drop = nn.Dropout3d(drop)
        self.out = nn.Conv3d(w[0], 3, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)       # starts as the average motion

    def forward(self, scan, avg, pos, c):
        """avg: average motion per unit contraction (mm); c: (batch,)."""
        if not self.use_ct:
            scan = torch.cat([torch.zeros_like(scan[:, :2]), scan[:, 2:]], 1)
        z = c.view(-1, 1, 1, 1, 1)
        h, skip = torch.cat([scan, avg / 50, pos, z.expand(-1, 1, *scan.shape[2:])], 1), []
        for i, b in enumerate(self.down):
            h = b(F.max_pool3d(h, 2) if i else h); skip.append(h)
        h = self.drop(h)
        for i in (3, 2, 1, 0):
            h = self.up[i](torch.cat([F.interpolate(h, scale_factor=2, mode='trilinear', align_corners=False), skip[i]], 1))
        return z * (avg + 50 * self.out(h))


def sample(u, p, step=STEP):
    """Field u (batch, 3, z, y, x) at points p (batch, n, 3) in mm from the grid centre -> (batch, n, 3)."""
    half = torch.tensor([n * step / 2 for n in u.shape[:1:-1]], device=u.device, dtype=u.dtype)
    return F.grid_sample(u, (p / half)[:, :, None, None], align_corners=False, padding_mode='border')[..., 0, 0].transpose(1, 2)


def warp_batch(scan, avg, pos, p, v, size=.08, shift=8., step=STEP):
    """Random small affine change of the patient: images, points and displacement vectors change together."""
    n, d, t = len(scan), scan.device, scan.dtype
    A = torch.eye(3, device=d, dtype=t) + size * (2 * torch.rand(n, 3, 3, device=d, dtype=t) - 1)      # new = A old + b
    b = shift * (2 * torch.rand(n, 3, device=d, dtype=t) - 1); Ai = torch.linalg.inv(A)
    half = torch.tensor([k * step / 2 for k in scan.shape[:1:-1]], device=d, dtype=t)
    th = torch.cat([Ai * half / half[:, None], (-(Ai @ b[..., None])[..., 0] / half)[..., None]], 2)
    g = F.affine_grid(th, scan.shape, align_corners=False)
    w = lambda x, m='border': F.grid_sample(x, g, align_corners=False, padding_mode=m)
    turn = lambda x: torch.einsum('nij,njzyx->nizyx', A, x)
    hu = w(scan[:, :2]) + .1 * torch.randn(n, 1, 1, 1, 1, device=d, dtype=t)
    return (torch.cat([hu, w(scan[:, 2:], 'zeros')], 1), turn(w(avg)), w(pos), p @ A.transpose(1, 2) + b[:, None], v @ A.transpose(1, 2))


def roughness(u, lung, step=STEP):
    """Mean size of the second derivative inside the lungs (keeps the field smooth between the points)."""
    s = 0
    for a in (2, 3, 4):
        n = u.shape[a]; g = lambda i, k: u.narrow(a, i, k)
        s = s + ((g(0, n - 2) - 2 * g(1, n - 2) + g(2, n - 2)).abs().sum(1) * lung.narrow(a - 1, 1, n - 2)).sum() / lung.sum()
    return s / step
