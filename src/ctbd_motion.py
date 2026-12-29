# ==== CTBD motion analysis: what changes between TLC and FRC ====
# The registration gives a dense map TLC mm -> FRC mm. The rigid airway ICP (patient position in the
# scanner) is undone first, so u(p) = R^-1(q - t) - p is breathing motion relative to the trachea and
# main bronchi, in TLC coordinates. u is then explained by models of growing size:
#   none (0 numbers) -> one affine for both lungs (12) -> 5 lobe rigid (30) -> 5 lobe affine (60) -> full DVF
# Coordinates follow ctbd_core: mm = voxel * spacing, arrays (z, y, x), points (x, y, z), LPS (z -> head).
import heapq
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

LOBES = ['lung_upper_lobe_left', 'lung_lower_lobe_left', 'lung_upper_lobe_right', 'lung_middle_lobe_right', 'lung_lower_lobe_right']
LOBE_SHORT = ['LUL', 'LLL', 'RUL', 'RML', 'RLL']          # label 1..5


# ---------------------------------------------------------------- linear maps
def fit_affine_disp(p, u):
    """Least squares u ~= (p - c) G + b; returns (c, G, b), G[a] = du/dx_a."""
    c = p.mean(0)
    X = np.c_[p - c, np.ones(len(p))]
    B, *_ = np.linalg.lstsq(X, u, rcond=None)
    return c, B[:3], B[3]


def fit_rigid_disp(p, u):
    """Best rigid motion (Kabsch) written as the same (c, G, b) displacement."""
    c, q = p.mean(0), p + u
    U, _, Vt = np.linalg.svd((p - c).T @ (q - q.mean(0)))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return c, R.T - np.eye(3), q.mean(0) - c


def eval_disp(m, p):
    c, G, b = m
    return (p - c) @ G + b


def remove_lung_pose(p, u):
    """Take the best rigid motion of the whole lung out of u. Returns (u without pose, (c, G, b) of the pose).
    The airway ICP leaves a lung-wide tilt (up to 16 deg on the 25 cases) that is pose, not breathing."""
    c, G, b = m = fit_rigid_disp(p, u)
    return (p + u - c - b) @ (G.T + np.eye(3)) + c - p, m


def rotation_deg(G):
    """Rotation angle of the polar decomposition of I + G^T."""
    U, _, Vt = np.linalg.svd(np.eye(3) + G.T)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# ---------------------------------------------------------------- model ladder
def fit_ladder(p, u, lobe):
    """p, u: points (N, 3) and displacement; lobe: labels 1..5. Every model is a dict lobe -> (c, G, b)."""
    labs = np.unique(lobe)
    g = fit_affine_disp(p, u)
    zero = (np.zeros(3), np.zeros((3, 3)), np.zeros(3))
    return {'none': {l: zero for l in labs}, 'global_affine': {l: g for l in labs},
            'lobe_rigid': {l: fit_rigid_disp(p[lobe == l], u[lobe == l]) for l in labs},
            'lobe_affine': {l: fit_affine_disp(p[lobe == l], u[lobe == l]) for l in labs}}


def eval_lobes(model, p, lobe):
    out = np.zeros((len(p), 3))
    for l in np.unique(lobe):
        out[lobe == l] = eval_disp(model[l], p[lobe == l])
    return out


# ---------------------------------------------------------------- motion vector comparable between patients
def lobe_frames(p, lobe):
    """Per lobe: centroid, standard deviation along x, y, z (mm) and share of the lung points."""
    return {l: (p[lobe == l].mean(0), p[lobe == l].std(0), (lobe == l).mean()) for l in range(1, 6)}


def motion_vector(model, frames):
    """5 lobes x (mean displacement, displacement change over one lobe SD in x, y, z) = 60 numbers in mm.
    In these units the squared norm of a lobe's 12 numbers approximates its mean squared displacement."""
    v = []
    for l in range(1, 6):
        c, s, _ = frames[l]
        v += [eval_disp(model[l], c[None])[0]] + [model[l][1][a] * s[a] for a in range(3)]
    return np.concatenate(v)


def motion_from_vector(v, frames):
    v = np.asarray(v).reshape(5, 4, 3)
    return {l: (frames[l][0], v[l - 1, 1:] / frames[l][1][:, None], v[l - 1, 0]) for l in range(1, 6)}


def leave_one_out(V, W, contraction, ks):
    """V (n, 60) motion vectors, W (60,) weights, contraction (n,) = 1 - FRC/TLC lung volume.
    For each case, using only the other cases, returns the predicted vectors:
      mean       average motion (0 numbers known about the patient)
      volume     motion proportional to the contraction (1 number)
      code_k     mean + projection on the k main modes of the other cases (best possible k-number code)"""
    n, w = len(V), np.sqrt(W)
    out = {'mean': np.zeros_like(V), 'volume': np.zeros_like(V), **{'code_%d' % k: np.zeros_like(V) for k in ks}}
    for i in range(n):
        o = np.arange(n) != i
        mu, r = V[o].mean(0), contraction[o]
        out['mean'][i] = mu
        out['volume'][i] = (r @ V[o]) / (r @ r) * contraction[i]
        _, _, Vt = np.linalg.svd((V[o] - mu) * w, full_matrices=False)
        for k in ks:
            M = Vt[:k]
            out['code_%d' % k][i] = mu + (((V[i] - mu) * w) @ M.T @ M) / w
    return out


# ---------------------------------------------------------------- dense field on a regular grid
def lung_label_volume(masks):
    lab = np.zeros(masks[0].shape, np.uint8)
    for i, m in enumerate(masks):
        lab[m] = i + 1
    return lab


def analysis_grid(lab, sp, step=4.0, margin=8.0):
    """Regular grid over the lung bounding box: points (D, H, W, 3) mm, lobe label per point, origin."""
    sp = np.asarray(sp, float)
    b = ndi.find_objects((lab > 0).astype(np.uint8))[0]
    lo = np.array([b[2].start, b[1].start, b[0].start]) * sp - margin
    hi = np.array([b[2].stop - 1, b[1].stop - 1, b[0].stop - 1]) * sp + margin
    lo = np.maximum(lo, 0); hi = np.minimum(hi, (np.array(lab.shape[::-1]) - 1) * sp)
    n = np.floor((hi - lo) / step).astype(int) + 1
    ax = [lo[a] + step * np.arange(n[a]) for a in range(3)]
    Z, Y, X = np.meshgrid(ax[2], ax[1], ax[0], indexing='ij')
    P = np.stack([X, Y, Z], -1)
    return P, label_at(lab, sp, P.reshape(-1, 3)).reshape(P.shape[:3]), lo


def label_at(vol, sp, p):
    i = np.round(np.asarray(p) / np.asarray(sp)).astype(int)
    i = np.clip(i, 0, np.array(vol.shape[::-1]) - 1)
    return vol[i[:, 2], i[:, 1], i[:, 0]]


def jacobian(u, step):
    """u (D, H, W, 3) mm -> deformation gradient F (D, H, W, 3, 3), F[i, j] = d q_i / d x_j, and det F."""
    F = np.stack([np.stack(np.gradient(u[..., i], step), -1)[..., ::-1] for i in range(3)], -2) + np.eye(3)
    return F, np.linalg.det(F)


# ---------------------------------------------------------------- airway tree
def airway_tree(aw, sp, spur_mm=6.0, merge_mm=3.0):
    """Branches of the airway skeleton as a rooted tree (root = highest point, LPS so z -> head).
    Returns a list of dicts: pts (mm, proximal to distal), parent (index or -1), gen (trachea = 0)."""
    from skimage.morphology import skeletonize
    sp = np.asarray(sp, float)
    lab, n = ndi.label(aw, np.ones((3, 3, 3)))
    aw = lab == 1 + int(np.argmax(ndi.sum(aw, lab, range(1, n + 1))))
    b = ndi.find_objects(aw.astype(np.uint8))[0]
    off = np.array([b[2].start, b[1].start, b[0].start]) - 1
    zz, yy, xx = np.nonzero(skeletonize(np.pad(aw[b], 1)))
    P = (np.stack([xx, yy, zz], 1) + off) * sp
    nb = cKDTree(np.stack([xx, yy, zz], 1)).query_ball_point(np.stack([xx, yy, zz], 1), 1.8)
    root = int(np.argmax(P[:, 2])); N = len(P)
    dist, par, h = np.full(N, np.inf), np.full(N, -1), [(0.0, root)]; dist[root] = 0
    while h:
        d, i = heapq.heappop(h)
        if d > dist[i]:
            continue
        for j in nb[i]:
            w = d + np.linalg.norm(P[i] - P[j])
            if j != i and w < dist[j]:
                dist[j], par[j] = w, i; heapq.heappush(h, (w, j))
    kids, height = [[] for _ in range(N)], np.zeros(N)
    for i in np.argsort(-dist):
        if np.isfinite(dist[i]) and par[i] >= 0:
            kids[par[i]].append(i); height[par[i]] = max(height[par[i]], height[i] + dist[i] - dist[par[i]])
    sig = lambda i: [c for c in kids[i] if height[c] + dist[c] - dist[i] >= spur_mm]
    out, todo = [], [(root, [root], -1, 0)]
    while todo:
        cur, path, parent, gen = todo.pop()
        s = sig(cur)
        while len(s) == 1:
            cur = s[0]; path.append(cur); s = sig(cur)
        if not s:                                   # last branch: continue to its tip
            while kids[cur]:
                cur = max(kids[cur], key=lambda c: height[c] + dist[c]); path.append(cur)
        if s and parent >= 0 and dist[path[-1]] - dist[path[0]] < merge_mm:
            todo += [(c, path + [c], parent, gen) for c in s]       # skeleton junction cluster, not a branch
            continue
        out.append(dict(pts=P[path], parent=parent, gen=gen))
        todo += [(c, [cur, c], len(out) - 1, gen + 1) for c in s]
    return out


def path_length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))


def branch_changes(tree, mapped, min_len=8.0):
    """mapped[i] = branch i's points moved by the DVF, rigid part removed. One row per branch >= min_len:
    length ratio FRC/TLC (chord), change of direction, and change of the angle to the parent branch."""
    rows, ch = [], lambda p: p[-1] - p[0]
    for i, b in enumerate(tree):
        a, m = b['pts'], mapped[i]
        if np.linalg.norm(ch(a)) < min_len:
            continue
        r = dict(branch=i, gen=b['gen'], length_tlc=path_length(a),
                 length_ratio=float(np.linalg.norm(ch(m)) / np.linalg.norm(ch(a))),
                 turn_deg=angle_deg(ch(a), ch(m)), disp_mm=float(np.linalg.norm(m - a, axis=1).mean()),
                 parent_angle_change=np.nan)
        j = b['parent']
        if j >= 0 and np.linalg.norm(ch(tree[j]['pts'])) >= min_len:
            r['parent_angle_change'] = angle_deg(ch(m), ch(mapped[j])) - angle_deg(ch(a), ch(tree[j]['pts']))
        rows.append(r)
    return rows
