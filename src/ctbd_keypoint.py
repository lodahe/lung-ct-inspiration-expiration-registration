# ==== CTBD keypoint registration: corrField correspondences for TLC -> FRC ====
# corrField (Heinrich et al., MICCAI 2015; PyTorch version by Hansen & Heinrich 2021) finds
# correspondences for ~thousands of Foerstner keypoints inside the fixed (TLC) lungs by a discrete
# search over a dense displacement grid (MIND-SSC patch costs), regularised by belief propagation on
# a minimum spanning tree of the keypoints, with a forward/backward symmetry check. It is the
# keypoint stage of Ruehaak et al. 2017 (0.82 mm mean TRE on DIR-Lab COPDGene).
# The corrField code is used unchanged from github.com/multimodallearning/Lung250M-4B (Apache-2.0),
# pinned to CORRFIELD_COMMIT; only its driver loop is re-written here (device-agnostic).
#
# Coordinates follow ctbd_core: physical mm = voxel index * spacing, origin 0, identity direction,
# arrays (z, y, x), points (x, y, z). corrField runs on a 1 mm isotropic grid over the TLC lungs, with
# the FRC image pre-aligned by an affine A (TLC mm -> FRC mm, e.g. rigid ICP + elastix affine).
import os, sys, subprocess
import numpy as np

CORRFIELD_REPO = 'https://github.com/multimodallearning/Lung250M-4B.git'
CORRFIELD_COMMIT = '53598ca8f64b13aeb774bc6e6ace486f78d73688'

# corrField defaults (Lung250M-4B pseudo ground truth, 1 mm grid): two levels, search radius 16 x 2 mm
# then 8 x 1 mm, keypoint non-maximum suppression cube 6 / 3 voxels, patch radius 3 / 2.
CF_PARAMS = dict(alpha=2.5, beta=150., gamma=5., delta=1, lambd=0., sigma=1.4, sigma1=1.,
                 L=(16, 8), N=(6, 3), Q=(2, 1), R=(3, 2), T=('n', 'n'), max_kpts=12000)


def get_corrfield(dest):
    """Clone the pinned corrField code (once) and import its modules."""
    repo = os.path.join(dest, 'Lung250M-4B')
    if not os.path.isdir(repo):
        subprocess.run(['git', 'clone', '-q', CORRFIELD_REPO, repo], check=True)
        subprocess.run(['git', '-C', repo, 'checkout', '-q', CORRFIELD_COMMIT], check=True)
    d = os.path.join(repo, 'corrfield')
    if d not in sys.path:
        sys.path.insert(0, d)
    import types, importlib
    cf = types.SimpleNamespace()
    for m in ('utils', 'filters', 'foerstner', 'mindssc', 'similarity', 'belief_propagation', 'graphs', 'thin_plate_spline'):
        mod = importlib.import_module(m)
        assert os.path.dirname(os.path.abspath(mod.__file__)) == os.path.abspath(d), 'module clash: ' + m
        for k, v in vars(mod).items():
            if not k.startswith('_'):
                setattr(cf, k, v)
    return cf


def fit_affine(src, dst):
    """Least-squares 4x4 A with dst ~= src @ A[:3,:3].T + A[:3,3]; returns A and the max residual (mm)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    X = np.c_[src, np.ones(len(src))]
    B, *_ = np.linalg.lstsq(X, dst, rcond=None)
    A = np.eye(4); A[:3, :3] = B[:3].T; A[:3, 3] = B[3]
    return A, float(np.abs(X @ B - dst).max())


def apply_affine(A, p):
    return np.asarray(p, float) @ A[:3, :3].T + A[:3, 3]


def affine_from_transformix(transform_points, param_file, run_dir, extent_mm):
    """A (TLC mm -> FRC mm) of a rigid/affine elastix transform chain, read back through transformix on
    a 4x4x4 grid of points (exact for any composition of linear transforms)."""
    g = np.stack(np.meshgrid(*[np.linspace(0, e, 4) for e in extent_mm], indexing='ij'), -1).reshape(-1, 3)
    A, res = fit_affine(g, transform_points(g, param_file, run_dir))
    if res > 0.05:
        raise RuntimeError('transform is not affine (fit residual %.3f mm)' % res)
    return A


def lung_grid(mask_zyx, spacing_xyz, step=1.0, margin_mm=15.0):
    """Origin (x, y, z mm) and shape (D, H, W) of a `step` mm isotropic grid over the mask bounding box."""
    sp = np.asarray(spacing_xyz, float)
    zz, yy, xx = np.nonzero(mask_zyx)
    lo = np.array([xx.min(), yy.min(), zz.min()]) * sp - margin_mm
    hi = np.array([xx.max(), yy.max(), zz.max()]) * sp + margin_mm
    ext = (np.array(mask_zyx.shape[::-1]) - 1) * sp
    lo, hi = np.maximum(lo, 0), np.minimum(hi, ext)
    n = np.floor((hi - lo) / step).astype(int) + 1          # x, y, z
    return lo, (int(n[2]), int(n[1]), int(n[0]))


def grid_points(origin, shape, step, device):
    import torch
    D, H, W = shape
    z, y, x = torch.meshgrid(torch.arange(D, device=device, dtype=torch.float32),
                             torch.arange(H, device=device, dtype=torch.float32),
                             torch.arange(W, device=device, dtype=torch.float32), indexing='ij')
    o = torch.tensor(origin, dtype=torch.float32, device=device)
    return torch.stack([x, y, z], -1) * step + o              # (D, H, W, 3) mm, (x, y, z)


def sample_volume(vol_t, spacing_xyz, pts, mode='bilinear', outside=0.):
    """vol_t: torch (1, 1, nz, ny, nx); pts: torch (..., 3) mm (x, y, z) -> values (...)."""
    import torch, torch.nn.functional as F
    nz, ny, nx = vol_t.shape[2:]
    size = torch.tensor([nx - 1, ny - 1, nz - 1], dtype=pts.dtype, device=pts.device)
    g = pts / torch.tensor(spacing_xyz, dtype=pts.dtype, device=pts.device) / size * 2 - 1
    out = F.grid_sample(vol_t - outside, g.reshape(1, 1, 1, -1, 3), mode=mode, padding_mode='zeros',
                        align_corners=True) + outside
    return out.reshape(pts.shape[:-1])


def run_corrfield(cf, img_fix, mask_fix, img_mov, p=CF_PARAMS, log=print):
    """corrField driver (as corrfield.py's corrfield(), without CUDA-only calls).
    Tensors (1, 1, D, H, W). Returns keypoints (1, N, 3) and their displacement (1, N, 3), both in
    grid_sample units, and the dense displacement (1, D, H, W, 3) in the same units."""
    import time, torch, torch.nn.functional as F
    dev = img_fix.device
    _, _, D, H, W = img_fix.shape

    def marginals_for(kpts, mf, mm, i):
        cost = p['alpha'] * cf.ssd(kpts, mf, mm, p['L'][i], p['Q'][i], p['R'][i])
        k = 32
        while True:
            k *= 2
            try:
                dist = cf.kpts_dist(kpts, img_fix, p['beta'], k)
                edges, level = cf.minimum_spanning_tree(dist)
                break
            except Exception:
                if k > 4096:
                    raise
        return cf.tbp(cost, edges, level, dist)

    mind_fix = cf.mindssc(img_fix, p['delta'], p['sigma1'])
    dense = torch.zeros((1, D, H, W, 3), device=dev)
    ident = F.affine_grid(torch.eye(3, 4, device=dev).unsqueeze(0), (1, 1, D, H, W), align_corners=True)
    warped = img_mov
    for i in range(len(p['L'])):
        t = time.time()
        disp = cf.get_disp(p['Q'][i], p['L'][i], (D, H, W), device=dev)
        mind_mov = cf.mindssc(warped, p['delta'], p['sigma1'])
        kpts = cf.foerstner_kpts(img_fix, mask_fix, p['sigma'], p['N'][i])
        if kpts.shape[1] > p.get('max_kpts', 1e9):      # bounds the N x N keypoint graph (GPU memory)
            g = torch.Generator(device='cpu').manual_seed(0)
            sel = torch.randperm(kpts.shape[1], generator=g)[:int(p['max_kpts'])].to(dev)
            log('    level %d: %d Foerstner keypoints, random subset of %d used' % (i + 1, kpts.shape[1], len(sel)))
            kpts = kpts[:, sel]
        n = kpts.shape[1]
        mf = marginals_for(kpts, mind_fix, mind_mov, i)
        flow = (F.softmax(-p['gamma'] * mf.view(1, n, -1, 1), dim=2) * disp.view(1, 1, -1, 3)).sum(2)
        mb = marginals_for(kpts + flow, mind_mov, mind_fix, i)       # symmetric backward pass
        m = 0.5 * (mf.view(1, n, -1) + mb.view(1, n, -1).flip(2))
        flow = (F.softmax(-p['gamma'] * m.view(1, n, -1, 1), dim=2) * disp.view(1, 1, -1, 3)).sum(2)
        if p['T'][i] == 'r':
            rigid = cf.compute_rigid_transform(kpts, kpts + flow)
            dense = dense + F.affine_grid(rigid[:, :3, :] - torch.eye(3, 4, device=dev).unsqueeze(0), (1, 1, D, H, W), align_corners=True)
        else:
            dense = dense + cf.thin_plate_dense(kpts, flow, (D, H, W), 3, p['lambd'])
        warped = F.grid_sample(img_mov, ident + dense, align_corners=True)
        log('    corrField level %d: %d keypoints, search +-%d mm, %.1f s' % (i + 1, n, p['L'][i] * p['Q'][i], time.time() - t))
    flow = F.grid_sample(dense.permute(0, 4, 1, 2, 3), kpts.view(1, 1, 1, -1, 3), align_corners=True).view(1, 3, -1).permute(0, 2, 1)
    return kpts, flow, dense


class KeypointField(object):
    """corrField on the TLC lung grid. Maps TLC points (mm) to FRC points (mm):
    q = p + u(p) in the pre-aligned space, then FRC = A q."""

    def __init__(self, cf, tlc, frc, spacing_xyz, lung_tlc, A, step=1.0, margin_mm=15.0, device='cpu',
                 params=CF_PARAMS, hu_min=-1000., log=print):
        import torch
        self.cf, self.A, self.step, self.dev = cf, np.asarray(A, float), float(step), device
        self.origin, self.shape = lung_grid(lung_tlc, spacing_xyz, step, margin_mm)
        log('  corrField grid: %s voxels of %.1f mm, origin %s mm' % (self.shape, step, np.round(self.origin, 1)))
        P = grid_points(self.origin, self.shape, step, device)
        At = torch.tensor(self.A, dtype=torch.float32, device=device)
        vol = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None].to(device)
        fix = sample_volume(vol(tlc), spacing_xyz, P, outside=hu_min).clamp_(min=hu_min)
        mov = sample_volume(vol(frc), spacing_xyz, P @ At[:3, :3].T + At[:3, 3], outside=hu_min).clamp_(min=hu_min)
        msk = sample_volume(vol(lung_tlc), spacing_xyz, P, mode='nearest') > 0.5
        del P
        self.kpts, self.flow, self.dense = run_corrfield(cf, fix[None, None], msk[None, None].float(), mov[None, None], params, log)
        self.fixed, self.moving_prealigned = fix, mov                   # (D, H, W) HU, for QC
        k_idx = cf.kpts_world(self.kpts.clone(), self.shape, align_corners=True)[0].cpu().numpy()
        m_idx = cf.kpts_world((self.kpts + self.flow).clone(), self.shape, align_corners=True)[0].cpu().numpy()
        self.kpts_tlc_mm = self.origin + k_idx[:, ::-1] * self.step     # zyx index -> xyz mm
        self.kpts_pre_mm = self.origin + m_idx[:, ::-1] * self.step     # in the pre-aligned space
        self.kpts_frc_mm = apply_affine(self.A, self.kpts_pre_mm)

    def _pt(self, p_mm):
        import torch
        D, H, W = self.shape
        idx = (np.asarray(p_mm, float) - self.origin) / self.step       # x, y, z
        g = idx / np.array([W - 1, H - 1, D - 1]) * 2 - 1
        return torch.tensor(g, dtype=torch.float32, device=self.dev)

    def _to_mm(self, flow_pt):
        D, H, W = self.shape
        return flow_pt.cpu().numpy() / 2 * np.array([W - 1, H - 1, D - 1]) * self.step

    def inside(self, p_mm):
        g = self._pt(p_mm).cpu().numpy()
        return (np.abs(g) <= 1).all(1)

    def map_dense(self, p_mm):
        """corrField's own dense field (sum of the per-level thin-plate splines, lambda 0)."""
        import torch.nn.functional as F
        g = self._pt(p_mm)
        u = F.grid_sample(self.dense.permute(0, 4, 1, 2, 3), g.view(1, 1, 1, -1, 3), align_corners=True).view(3, -1).t()
        return apply_affine(self.A, np.asarray(p_mm, float) + self._to_mm(u))

    def map_tps(self, p_mm, lambd=0.01):
        """Thin-plate spline through the final keypoint correspondences (as Lung250M-4B evaluate.py)."""
        TPS = self.cf.TPS
        theta = TPS.fit(self.kpts[0], self.flow[0], lambd)
        u = TPS.z(self._pt(p_mm), self.kpts[0], theta)
        return apply_affine(self.A, np.asarray(p_mm, float) + self._to_mm(u))


def write_points(path, pts_mm):
    """elastix/transformix point file in physical coordinates."""
    pts = np.asarray(pts_mm, float).reshape(-1, 3)
    with open(path, 'w') as fh:
        fh.write('point\n%d\n' % len(pts))
        np.savetxt(fh, pts, fmt='%.4f')
    return path
