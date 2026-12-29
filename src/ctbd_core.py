# ==== CTBD core: a line-by-line port of TLC2FRC_Mapper step 0 (registration) ====
# Sources ported: tlc2frc/registration/{case.py, icp.py, euler.py, elastix_reg.py},
# tlc2frc/surface.py, tlc2frc/elastix.py (transform_points).
# Coordinates follow the tool: physical mm = voxel index * spacing, origin 0,
# identity direction. Case 1 = fixed = TLC, case 2 = moving = FRC.
import os, re, shutil, subprocess, time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- elastix binaries
ELASTIX = TRANSFORMIX = None

def set_elastix_dir(d):
    """d = extracted elastix-5.0.1-linux folder (bin/ + lib/), same version as the tool."""
    global ELASTIX, TRANSFORMIX
    ELASTIX, TRANSFORMIX = os.path.join(d, 'bin', 'elastix'), os.path.join(d, 'bin', 'transformix')
    for e in (ELASTIX, TRANSFORMIX):
        os.chmod(e, 0o755)

def _env_for(exe):
    env = dict(os.environ)
    lib = os.path.join(os.path.dirname(os.path.dirname(exe)), 'lib')
    if os.path.isdir(lib):
        env['LD_LIBRARY_PATH'] = lib + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    return env

# ---------------------------------------------------------------- elastix_reg.py
# melx::Main::WriteBSplineRegistrationParameters - unchanged (copied from elastix_reg.py)
BSPLINE_PARAMETERS = """(FixedInternalImagePixelType "float")
(MovingInternalImagePixelType "float")
(UseDirectionCosines "true")
(Registration "MultiResolutionRegistration")
(Interpolator "BSplineInterpolator")
(ResampleInterpolator "FinalBSplineInterpolator")
(Resampler "DefaultResampler")
(FixedImagePyramid "FixedRecursiveImagePyramid")
(MovingImagePyramid "MovingRecursiveImagePyramid")
(Optimizer "AdaptiveStochasticGradientDescent")
(Transform "BSplineTransform")
(Metric "AdvancedMattesMutualInformation")
(FinalGridSpacingInPhysicalUnits 16)
(HowToCombineTransforms "Compose")
(NumberOfHistogramBins 32)
(ErodeMask "false")
(NumberOfResolutions 4)
(MaximumNumberOfIterations 500)
(NumberOfSpatialSamples 2048)
(NewSamplesEveryIteration "true")
(ImageSampler "Random")
(RequiredRatioOfValidSamples 0.05)
(BSplineInterpolationOrder 1)
(WriteResultImage "false")
"""

# Ablation only (not in the tool's step 0): an affine stage between rigid and B-spline, same metric,
# optimiser, pyramid and sampling as the B-spline parameters above.
AFFINE_PARAMETERS = BSPLINE_PARAMETERS.replace('(Transform "BSplineTransform")', '(Transform "AffineTransform")') \
    .replace('(FinalGridSpacingInPhysicalUnits 16)\n', '') + '(AutomaticTransformInitialization "false")\n(AutomaticScalesEstimation "true")\n'

def write_mhd(arr_zyx, spacing_xyz, path, met='MET_SHORT', dtype=np.int16):
    """MetaImage with Origin 0 and identity direction (exactly like mhd_for_hdr / mhd_for_mask)."""
    raw = os.path.splitext(path)[0] + '.raw'
    np.ascontiguousarray(arr_zyx, dtype).tofile(raw)
    nz, ny, nx = arr_zyx.shape
    sx, sy, sz = spacing_xyz
    with open(path, 'w') as fh:
        fh.write("ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
                 "CompressedData = False\nTransformMatrix = 1 0 0 0 1 0 0 0 1\nOffset = 0 0 0\n"
                 "CenterOfRotation = 0 0 0\nAnatomicalOrientation = RAI\n"
                 "ElementSpacing = %.10f %.10f %.10f\nDimSize = %d %d %d\nHeaderSize = 0\n"
                 "ElementType = %s\nElementDataFile = %s\n"
                 % (sx, sy, sz, nx, ny, nz, met, os.path.basename(raw)))
    return path

def write_mask_mhd(mask_zyx, spacing_xyz, path):
    return write_mhd(mask_zyx.astype(np.uint8), spacing_xyz, path, 'MET_UCHAR', np.uint8)

def run_elastix(fixed_mhd, moving_mhd, out_dir, param_file, t0=None, fmask=None, mmask=None, fpoints=None, mpoints=None, log=print):
    """param_file: one file or a list (stages run in order; the last TransformParameters.N.txt chains them).
    fpoints/mpoints: corresponding point files (physical mm) for CorrespondingPointsEuclideanDistanceMetric."""
    os.makedirs(out_dir, exist_ok=True)
    pfs = [param_file] if isinstance(param_file, str) else list(param_file)
    cmd = [ELASTIX, '-f', fixed_mhd, '-m', moving_mhd, '-out', out_dir]
    for pf in pfs:
        cmd += ['-p', pf]
    if t0:
        cmd += ['-t0', t0]
    if fmask:
        cmd += ['-fMask', fmask]
    if mmask:
        cmd += ['-mMask', mmask]
    if fpoints:
        cmd += ['-fp', fpoints, '-mp', mpoints]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=_env_for(ELASTIX))
    if r.returncode != 0:
        lg = os.path.join(out_dir, 'elastix.log')
        tail = ''.join(open(lg, errors='replace').readlines()[-30:]) if os.path.exists(lg) else r.stdout[-3000:]
        raise RuntimeError('elastix failed (exit %s)\n%s' % (r.returncode, tail))
    log('  elastix finished in %.1f min' % ((time.time() - t) / 60))
    return os.path.join(out_dir, 'TransformParameters.%d.txt' % (len(pfs) - 1))

# ---------------------------------------------------------------- elastix.py: transform_points
_OUT = re.compile(r"OutputPoint\s*=\s*\[\s*([^\]]+?)\s*\]")

def transform_points(points_mm, param_file, run_dir):
    """TLC physical points (mm) -> FRC physical points (mm), via transformix -def."""
    pts = np.asarray(points_mm, np.float64).reshape(-1, 3)
    os.makedirs(run_dir, exist_ok=True)
    in_txt = os.path.join(run_dir, 'inputpoints.txt')
    with open(in_txt, 'w') as fh:
        fh.write('point\n%d\n' % len(pts))
        np.savetxt(fh, pts, fmt='%.6f')
    out_txt = os.path.join(run_dir, 'outputpoints.txt')
    if os.path.exists(out_txt):
        os.remove(out_txt)
    r = subprocess.run([TRANSFORMIX, '-def', in_txt, '-out', run_dir, '-tp', param_file],
                       capture_output=True, text=True, env=_env_for(TRANSFORMIX))
    if r.returncode != 0 or not os.path.exists(out_txt):
        raise RuntimeError('transformix failed (exit %s)\n%s' % (r.returncode, r.stdout[-2000:]))
    vals = _OUT.findall(open(out_txt).read())
    if len(vals) != len(pts):
        raise RuntimeError('transformix returned %d points for %d inputs' % (len(vals), len(pts)))
    return np.array([v.split() for v in vals], np.float64)

# ---------------------------------------------------------------- icp.py (unchanged)
def rigid_landmark(src, dst):
    """Least-squares rigid transform (vtkLandmarkTransform RigidBody): 4x4 mapping src->dst."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ D @ U.T
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = cd - R @ cs
    return M

def apply(M, p):
    return np.asarray(p, float) @ M[:3, :3].T + M[:3, 3]

def icp(source, target, max_iterations=1000, max_landmarks=1000, max_mean_distance=0.01,
        init='landmarks', src_landmarks=None, dst_landmarks=None, log=print):
    """Point-to-point ICP, closest target POINT (the tool's _PointLocator, used with main-tree points)."""
    source = np.asarray(source, float)
    tree = cKDTree(np.asarray(target, float)); tgt = np.asarray(target, float)
    step = max(1, len(source) // max_landmarks) if len(source) > max_landmarks else 1
    nb = len(source) // step
    sub = source[::step][:nb]
    if init == 'centroids':
        acc = np.eye(4); acc[:3, 3] = tgt.mean(0) - source.mean(0)
    else:
        acc = rigid_landmark(src_landmarks[:3], dst_landmarks[:3])
    a = apply(acc, sub)
    n_iter, mean_d = 0, None
    while True:
        cp = tgt[tree.query(a)[1]]
        L = rigid_landmark(a, cp)
        acc = L @ acc
        n_iter += 1
        if n_iter >= max_iterations:
            break
        b = apply(L, a)
        mean_d = float(np.sqrt(((b - a) ** 2).sum(1).mean()))   # VTK_ICP_MODE_RMS
        if mean_d <= max_mean_distance:
            break
        a = b
    final = apply(acc, sub)
    res = float(np.sqrt(((tgt[tree.query(final)[1]] - final) ** 2).sum(1).mean()))
    log('  ICP: %d source points (step %d), %d iterations, RMS closest-point distance %.3f mm'
        % (nb, step, n_iter, res))
    return acc, n_iter, res

# ---------------------------------------------------------------- euler.py (unchanged)
def euler_from_matrix(M, center=(0, 0, 0)):
    """ComputeZYX false: R = Rz(az) Rx(ax) Ry(ay)."""
    m = np.asarray(M, float)
    ax = np.arcsin(np.clip(m[2, 1], -1, 1))
    A = np.cos(ax)
    if abs(A) > 5e-5:
        ay = np.arctan2(-m[2, 0] / A, m[2, 2] / A)
        az = np.arctan2(-m[0, 1] / A, m[1, 1] / A)
    else:
        az, ay = 0.0, np.arctan2(m[1, 0], m[0, 0])
    c = np.asarray(center, float)
    t = m[:3, 3] + m[:3, :3] @ c - c
    return np.array([ax, ay, az]), t

def write_euler_parameters(path, angles, t, center, size_xyz, spacing_xyz):
    nx, ny, nz = size_xyz; sx, sy, sz = spacing_xyz
    lines = ['(Transform "EulerTransform")', '(NumberOfParameters 6)',
             '(TransformParameters %.10f %.10f %.10f %.10f %.10f %.10f)' % (tuple(angles) + tuple(t)),
             '(InitialTransformParametersFileName "NoInitialTransform")', '(HowToCombineTransforms "Compose")',
             '(FixedImageDimension 3)', '(MovingImageDimension 3)', '(FixedInternalImagePixelType "float")',
             '(MovingInternalImagePixelType "float")', '(Size %d %d %d)' % (nx, ny, nz), '(Index 0 0 0)',
             '(Spacing %.10f %.10f %.10f)' % (sx, sy, sz), '(Origin 0 0 0)', '(Direction 1 0 0 0 1 0 0 0 1)',
             '(UseDirectionCosines "true")', '(CenterOfRotationPoint %.10f %.10f %.10f)' % tuple(center),
             '(ComputeZYX "false")', '(ResampleInterpolator "FinalBSplineInterpolator")',
             '(FinalBSplineInterpolationOrder 3)', '(Resampler "DefaultResampler")', '(DefaultPixelValue 0)',
             '(ResultImageFormat "mhd")', '(ResultImagePixelType "short")']
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    return path

# ---------------------------------------------------------------- surface.py (unchanged)
def mask_surface_mm(m, spacing_xyz, sigma=0.6):
    from skimage import measure
    zz, yy, xx = np.nonzero(m)
    z0, y0, x0 = max(zz.min() - 3, 0), max(yy.min() - 3, 0), max(xx.min() - 3, 0)
    sub = np.pad(m[z0:zz.max() + 4, y0:yy.max() + 4, x0:xx.max() + 4].astype(np.float32), 1)
    if sigma > 0:
        sub = ndi.gaussian_filter(sub, sigma)
    v, f, _, _ = measure.marching_cubes(sub, level=0.5)
    idx = np.stack([v[:, 2] + x0 - 1, v[:, 1] + y0 - 1, v[:, 0] + z0 - 1], axis=1)
    return idx * np.asarray(spacing_xyz, float), f.astype(np.int64)

# ---------------------------------------------------------------- centerline (replaces the VNS .npth)
# The tool reads branch topology from a VNS .npth centerline. TotalSegmentator gives only a mask,
# so the centerline comes from a 3D skeleton. Only three branches are needed: branch 0 (trachea,
# top -> main carina) and its two children (main carina -> next bifurcation), exactly what
# TreeAnalyzer::DetectMainBranches uses. Side spurs shorter than SPUR_MM are ignored.
SPUR_MM = 8.0
CARINA_MIN_RATIO = 0.2   # smaller main-bronchus subtree must hold >= 20% of the larger one's skeleton

def largest_cc(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask.astype(bool)
    return lab == (1 + int(np.argmax(ndi.sum(mask, lab, range(1, n + 1)))))

def clean_airway(aw, spacing_xyz, max_area_mm2=1500.0, log=print):
    """TotalSegmentator sometimes labels a whole slice at the top edge of the scan as airway, which
    gives a fake bifurcation (wrong carina -> ICP fails). Drop axial slices whose airway area is far
    larger than any trachea/bronchi cross-section, then keep the largest connected component."""
    aw = aw.copy()
    area = aw.reshape(aw.shape[0], -1).sum(1) * spacing_xyz[0] * spacing_xyz[1]
    bad = np.nonzero(area > max_area_mm2)[0]
    if len(bad):
        aw[bad] = False
        log('  [clean] removed %d axial slice(s) with airway area > %d mm2: %s' % (len(bad), max_area_mm2, list(bad)))
    return largest_cc(aw)

def superior_is_low_z(aw):
    """Trachea end = the end of the airway z-range with the larger cross-section: one wide tube
    (trachea, ~2-3 cm2) against a few thin bronchi at the lung base. (Counting components alone
    fails when only one basal bronchus reaches the last slices.)"""
    zs = np.nonzero(aw.any(axis=(1, 2)))[0]
    def biggest(z):
        lab, n = ndi.label(aw[z])
        return ndi.sum(aw[z], lab, range(1, n + 1)).max() if n else 0
    lo = np.mean([biggest(z) for z in zs[:10]]); hi = np.mean([biggest(z) for z in zs[-10:]])
    return lo >= hi

def _skeleton(aw):
    from skimage.morphology import skeletonize
    try:
        return skeletonize(aw) > 0
    except Exception:
        from skimage.morphology import skeletonize_3d
        return skeletonize_3d(aw) > 0

def airway_centerline(aw, spacing_xyz, spur_mm=SPUR_MM):
    """Returns branch site lists (voxel xyz) for trachea / child A / child B, plus all skeleton voxels."""
    sp = np.asarray(spacing_xyz, float)
    sk = _skeleton(aw)
    zz, yy, xx = np.nonzero(sk)
    vox = np.stack([xx, yy, zz], 1)
    index = {tuple(v): i for i, v in enumerate(vox)}
    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    nbr = [[] for _ in range(len(vox))]
    for i, v in enumerate(vox):
        for o in offs:
            j = index.get((v[0] + o[0], v[1] + o[1], v[2] + o[2]))
            if j is not None:
                nbr[i].append((j, float(np.linalg.norm(np.asarray(o) * sp))))
    # root = most superior skeleton voxel of the largest skeleton component
    low = superior_is_low_z(aw)
    root = int(np.argmin(vox[:, 2]) if low else np.argmax(vox[:, 2]))
    # shortest-path tree from the root (Dijkstra)
    import heapq
    dist = np.full(len(vox), np.inf); par = np.full(len(vox), -1); dist[root] = 0
    h = [(0.0, root)]
    while h:
        d, i = heapq.heappop(h)
        if d > dist[i]:
            continue
        for j, w in nbr[i]:
            if d + w < dist[j]:
                dist[j] = d + w; par[j] = i; heapq.heappush(h, (d + w, j))
    reach = np.isfinite(dist)
    children = [[] for _ in range(len(vox))]
    for j in np.nonzero(reach)[0]:
        if par[j] >= 0:
            children[par[j]].append(j)
    height = np.zeros(len(vox))                    # longest path down to a leaf (mm)
    for i in np.argsort(-dist):
        if reach[i] and par[i] >= 0:
            height[par[i]] = max(height[par[i]], height[i] + (dist[i] - dist[par[i]]))
    size = np.ones(len(vox))                       # skeleton voxels in each subtree
    for i in np.argsort(-dist):
        if reach[i] and par[i] >= 0:
            size[par[i]] += size[i]

    def significant(i):
        return [c for c in children[i] if height[c] + (dist[c] - dist[i]) >= spur_mm]

    def walk(start, prefix=()):
        path = list(prefix) + [start]; cur = start
        while True:
            s = significant(cur)
            if len(s) != 1:
                return path, s
            cur = s[0]; path.append(cur)

    def walk_trachea(start):
        # The main carina is the first split whose two largest subtrees are both lung-sized
        # (each main bronchus carries a whole lung tree). Smaller side branches off the trachea
        # (segmentation bumps, a tracheal bronchus, edge artefacts) are walked past.
        path = [start]; cur = start
        while True:
            s = sorted(significant(cur), key=lambda c: -size[c])
            if not s:
                return path, s
            if len(s) >= 2 and size[s[1]] >= CARINA_MIN_RATIO * size[s[0]]:
                return path, s
            cur = s[0]; path.append(cur)

    trachea, kids = walk_trachea(root)
    if len(kids) < 2:
        raise RuntimeError('main carina not found (airway skeleton has no bifurcation)')
    if len(kids) > 2:
        kids = kids[:2]                      # already sorted by subtree size
        print('  [WARN] trifurcation at the carina; using the two longest children')
    branches = [trachea]
    for k in kids:
        p, _ = walk(k)
        branches.append(p)
    return vox, branches, sk

class AirwayCase(object):
    """Port of registration/case.py for a TotalSegmentator airway mask (no .npth)."""

    def __init__(self, label, airway_zyx, spacing_xyz, sigma=0.6, log=print):
        self.label, self.sp = label, np.asarray(spacing_xyz, float)
        self.tree_mask = clean_airway(airway_zyx > 0, self.sp, log=log)
        self.verts, self.faces = mask_surface_mm(self.tree_mask, self.sp, sigma)
        vox, br, self.skeleton = airway_centerline(self.tree_mask, self.sp)
        # global site numbering: main-branch sites first (branch 0 trachea, 1, 2), then all other
        # skeleton voxels as one "other" branch (-1), which never counts as main tree
        on_main = np.zeros(len(vox), bool)
        sites, site_branch = [], []
        for b, p in enumerate(br):
            sites += list(p); site_branch += [b] * len(p); on_main[p] = True
        rest = np.nonzero(~on_main)[0]
        sites += list(rest); site_branch += [-1] * len(rest)
        self.site_xyz = vox[np.asarray(sites)]
        self.site_branch = np.asarray(site_branch)
        self.branch_sites, k = [], 0
        for p in br:
            self.branch_sites.append(list(range(k, k + len(p)))); k += len(p)
        # DetectMainBranches: branch 0 = trachea; the child whose last site has the smaller x = RIGHT
        x1 = self.site_xyz[self.branch_sites[1][-1]][0]; x2 = self.site_xyz[self.branch_sites[2][-1]][0]
        self.left, self.right = (1, 2) if x1 >= x2 else (2, 1)
        self.vertex_site = associate_vertices(self.tree_mask, self.verts, self.site_xyz, self.sp)
        self.update_main_tree()
        log('  %s: tree %d voxels, surface %d vertices, trachea %.1f mm, left main %.1f mm, right main %.1f mm'
            % (label, self.tree_mask.sum(), len(self.verts), self.branch_length(0),
               self.branch_length(self.left), self.branch_length(self.right)))

    def main_ids(self):
        return [0, self.right, self.left]

    def main_branch_points(self):
        """Main carina, left and right main-bronchus ends (last site of each branch), mm."""
        return np.array([self.site_xyz[self.branch_sites[b][-1]] * self.sp for b in (0, self.left, self.right)])

    def update_main_tree(self):
        vb = np.full(len(self.verts), -1)
        ok = self.vertex_site >= 0
        vb[ok] = self.site_branch[self.vertex_site[ok]]
        self.vertex_branch = vb
        sc = np.where(vb < 0, -1, 0)
        sc[np.isin(vb, self.main_ids())] = 1
        self.main_scalars = sc
        self.mbp = self.main_branch_points()
        self.main_points = self.verts[sc > 0]

    def branch_length(self, b):
        p = self.site_xyz[self.branch_sites[b]] * self.sp
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0

    def trachea_sites_upward(self, threshold):
        s = self.branch_sites[0]
        p = self.site_xyz[s] * self.sp
        length, last = 0.0, 0
        for i in range(len(s) - 2, -1, -1):
            last = i
            length += float(np.linalg.norm(p[i] - p[i + 1]))
            if length > threshold:
                last = i + 1
                break
        return s[last:]

    def trim_trachea(self, threshold):
        keep = set(self.trachea_sites_upward(threshold))
        on_tr = self.vertex_branch == 0
        inc = np.array([s in keep for s in self.vertex_site[on_tr]], bool)
        sc = self.main_scalars.copy()
        sc[np.where(on_tr)[0]] = inc.astype(int)
        self.main_scalars = sc
        self.main_points = self.verts[sc > 0]

def adjust_main_trees(c1, c2, log=print):
    """TreeRegister::AdjustMainTree: keep 90% of the shorter trachea above the carina, in both cases."""
    l1, l2 = c1.branch_length(0), c2.branch_length(0)
    thr = min(l1, l2) * 0.9
    c1.update_main_tree(); c2.update_main_tree()
    c1.trim_trachea(thr); c2.trim_trachea(thr)
    log('  Adjust trachea: lengths %.1f / %.1f mm -> keep %.1f mm above the carina; main-tree points %d / %d'
        % (l1, l2, thr, len(c1.main_points), len(c2.main_points)))

def associate_vertices(mask, verts_mm, site_xyz, sp_xyz):
    """TopoDist association (copied from case.py): geodesic flood from all sites inside the tree."""
    from skimage.segmentation import watershed
    zz, yy, xx = np.nonzero(mask)
    lo = np.maximum(np.array([zz.min(), yy.min(), xx.min()]) - 2, 0)
    hi = np.array([zz.max(), yy.max(), xx.max()]) + 3
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    vox = np.stack([zz, yy, xx], axis=1) - lo
    sp_zyx = np.asarray(sp_xyz, float)[::-1]
    tree = cKDTree(vox * sp_zyx)
    markers = np.zeros(sub.shape, np.int32)
    s_mm = site_xyz[:, ::-1] * sp_zyx - lo * sp_zyx
    _, nearest = tree.query(s_mm)
    for k, j in enumerate(nearest):
        z, y, x = vox[j]
        if markers[z, y, x] == 0:
            markers[z, y, x] = k + 1
    lab = watershed(np.zeros(sub.shape, np.float32), markers=markers, mask=sub, connectivity=1)
    v_mm = verts_mm[:, ::-1] - lo * sp_zyx
    _, nv = tree.query(v_mm)
    z, y, x = vox[nv].T
    return lab[z, y, x].astype(np.int64) - 1

# ---------------------------------------------------------------- full step 0 for one case pair
def register_pair(tlc, frc, sp, aw_t, aw_f, mask_t, mask_f, wd, param_file=None, affine=False, log=print):
    """tlc/frc: CT arrays (z,y,x); aw_*: airway masks; mask_*: registration masks. Returns paths + info.
    Same order as the tool: Load (+Adjust Trachea) -> Rigid Register -> Update -> Parameters -> Register.
    affine=True (ablation): rigid -> affine -> B-spline in one elastix call."""
    os.makedirs(wd, exist_ok=True)
    c1 = AirwayCase('Case 1 (fixed, TLC)', aw_t, sp, log=log)
    c2 = AirwayCase('Case 2 (moving, FRC)', aw_f, sp, log=log)
    adjust_main_trees(c1, c2, log=log)
    M, n_iter, res = icp(c1.main_points, c2.main_points, init='landmarks',
                         src_landmarks=c1.mbp, dst_landmarks=c2.mbp, log=log)
    center = c1.mbp[0].copy()                       # the tool's default centre = case-1 main carina
    ang, t = euler_from_matrix(M, center)
    nz, ny, nx = tlc.shape
    init = write_euler_parameters(os.path.join(wd, 'InitialTransformParameters.txt'), ang, t, center,
                                  (nx, ny, nz), sp)
    f_mhd = write_mhd(tlc, sp, os.path.join(wd, 'fixed_case1.mhd'))
    m_mhd = write_mhd(frc, sp, os.path.join(wd, 'moving_case2.mhd'))
    fm = write_mask_mhd(mask_t, sp, os.path.join(wd, 'fixed_mask_Thoracic.mhd'))
    mm = write_mask_mhd(mask_f, sp, os.path.join(wd, 'moving_mask_Thoracic.mhd'))
    pfile = os.path.join(wd, 'RegistrationParameters.txt')
    if param_file and os.path.exists(param_file):     # your own edited parameter file, if any
        shutil.copy2(param_file, pfile); log('  using parameters from %s' % param_file)
    else:
        open(pfile, 'w').write(BSPLINE_PARAMETERS)    # the tool's default (Parameters button)
    pfiles = [pfile]
    if affine:
        afile = os.path.join(wd, 'AffineParameters.txt'); open(afile, 'w').write(AFFINE_PARAMETERS)
        pfiles = [afile, pfile]
    out = run_elastix(f_mhd, m_mhd, wd, pfiles, t0=init, fmask=fm, mmask=mm, log=log)
    final = os.path.join(wd, 'TransformParameters.0.Thoracic.txt')
    shutil.copy2(out, final)
    for f in (f_mhd, m_mhd):                        # big images are not kept
        os.remove(f); os.remove(f[:-4] + '.raw')
    return dict(rigid=init, final=final, icp_iter=n_iter, icp_rms=res, c1=c1, c2=c2, M=M)

def tre(a, b):
    d = np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)
    return dict(mean=float(d.mean()), std=float(d.std()), median=float(np.median(d)),
                p95=float(np.percentile(d, 95)), max=float(d.max()))
