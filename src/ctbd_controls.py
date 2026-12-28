# ==== CTBD method review: control experiments mask x B-spline grid x keypoints, and corrField ====
# Every elastix run here starts from the rigid + affine transform saved by part 1 (notebook 14) for the same mask,
# so two runs that differ in one setting differ only in that setting (and in elastix's random sampling).
import os, re, shutil, time
import numpy as np, pandas as pd
import ctbd_review as rv
from ctbd_core import BSPLINE_PARAMETERS, run_elastix, transform_points, tre

# method -> (registration mask on TLC and FRC, final grid in mm, keypoint term)
CONTROLS = {
    'Baseline (thoracic) + affine, 8 mm': ('thoracic', 8, False),
    'Baseline (lung) + affine, 8 mm': ('lung', 8, False),
    'corrField': ('corrfield', None, True),
    'kp16_thor': ('thoracic', 16, True),
    'kp16_lung': ('lung', 16, True),
    'kp8_thor': ('thoracic', 8, True),
    'kp8_lung': ('lung', 8, True),
}
# the full design: (mask, grid, keypoints) -> method; the 16 mm runs without keypoints come from part 1
DESIGN = {('thoracic', 16, False): 'Baseline (thoracic) + affine', ('lung', 16, False): 'Baseline (lung) + affine'}
DESIGN.update({spec: m for m, spec in CONTROLS.items() if m != 'corrField'})
rv.ALL_METHODS.update(CONTROLS)                  # so that rv.summarise and rv.plot_methods know them

def bspline_parameters(grid_mm, keypoints):
    """The baseline B-spline parameters; only the final grid and the keypoint metric change (same as notebook 08)."""
    swaps = [('(FinalGridSpacingInPhysicalUnits 16)', '(FinalGridSpacingInPhysicalUnits %g)' % grid_mm)]
    if keypoints:
        swaps += [('(Registration "MultiResolutionRegistration")', '(Registration "MultiMetricMultiResolutionRegistration")'),
                  ('(Metric "AdvancedMattesMutualInformation")', '(Metric "AdvancedMattesMutualInformation" "CorrespondingPointsEuclideanDistanceMetric")')]
    s = BSPLINE_PARAMETERS
    for a, b in swaps:
        assert a in s; s = s.replace(a, b)
    return s + ('(UseRelativeWeights "true")\n(Metric0RelativeWeight 1.0)\n(Metric1RelativeWeight 1.0)\n' if keypoints else '')

def write_points(path, pts):
    with open(path, 'w') as fh:
        fh.write('point\n%d\n' % len(pts)); np.savetxt(fh, pts, fmt='%.4f')
    return path

def load_corrfield(kp_dir, st, turned, shape_tlc, shape_frc):
    """Keypoint pairs and landmark errors of the corrField run in 07, moved to the orientation of ctbd22.
    Fails if its landmarks are not the ones evaluated here, i.e. if the two frames do not agree."""
    k = pd.read_csv(os.path.join(kp_dir, 'corrfield_kpts.csv')).values
    lm = pd.read_csv(os.path.join(kp_dir, 'landmarks_tre.csv'))
    flip = lambda p, shape: rv.half_turn_points(p, shape, st['sp']) if turned else np.array(p, float)
    t, mapped, f = (flip(lm[[a + b for b in 'xyz']].values, s) for a, s in (('f', shape_tlc), ('r', shape_frc), ('m', shape_frc)))
    if len(t) != len(st['p_t']) or max(np.abs(t - st['p_t']).max(), np.abs(f - st['p_f']).max()) > 0.01:
        raise ValueError('landmarks of the corrField run do not match this dataset')
    return dict(kt=flip(k[:, :3], shape_tlc), kf=flip(k[:, 3:], shape_frc), mapped=mapped)

def start_transform(part1_case, mask, out_dir):
    """Rigid + affine of part 1 for this mask, copied so that the chain is complete inside out_dir."""
    src = os.path.join(part1_case, rv.slug(DESIGN[(mask, 16, False)]))
    rigid = shutil.copy2(os.path.join(src, 'rigid_icp.txt'), os.path.join(out_dir, 'rigid_icp.txt'))
    txt = open(os.path.join(src, 'TransformParameters.0.txt')).read()
    if '(Transform "AffineTransform")' not in txt:
        raise ValueError('not an affine transform: ' + src)
    out = os.path.join(out_dir, 'affine.txt')
    with open(out, 'w') as fh:
        fh.write(re.sub(r'\(InitialTransformParametersFileName "[^"]*"\)', lambda m: '(InitialTransformParametersFileName "%s")' % rigid, txt))
    return out

def folded_percent(transform, lung, sp, wd, step=4.0):
    """Percent of the TLC lung (sampled every `step` mm) where the transform folds, i.e. Jacobian determinant <= 0."""
    n = [np.arange(0, (s - 1) * v + 1e-6, step) for s, v in zip(lung.shape[::-1], sp)]      # x, y, z in mm
    G = np.stack(np.meshgrid(*n, indexing='ij'), -1)
    i = np.round(G / np.asarray(sp)).astype(int)
    m = lung[i[..., 2], i[..., 1], i[..., 0]]
    need = m.copy()                              # lung points and their +x, +y, +z neighbours
    for a in range(3):
        need |= np.roll(m, 1, axis=a)
    q = np.full(G.shape, np.nan); q[need] = transform_points(G[need], transform, wd)
    J = np.stack([np.roll(q, -1, axis=a) - q for a in range(3)], -1) / step
    for a in range(3):                           # no neighbour beyond the last sample
        J[tuple(slice(None) if b != a else -1 for b in range(3))] = np.nan
    d = np.linalg.det(J[m]); d = d[np.isfinite(d)]
    return float(100 * (d <= 0).mean())

def run_control(st, method, out_dir, part1_case, cf, masks, log=print):
    """One method on one case. cf: load_corrfield(...); masks: dict of TLC masks (z, y, x)."""
    t0 = time.time(); os.makedirs(out_dir, exist_ok=True)
    mask, grid, keypoints = CONTROLS[method]
    extra = {}
    if method == 'corrField':
        mapped = cf['mapped']; extra['n_keypoints'] = len(cf['kt'])
    else:
        wd = os.path.join(st['wd'], rv.slug(method)); shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)
        try:
            pfile = os.path.join(wd, 'BSplineParameters.txt')
            with open(pfile, 'w') as fh:
                fh.write(bspline_parameters(grid, keypoints))
            pts = {}
            if keypoints:
                m = masks[mask]
                i = np.clip(np.round(cf['kt'] / np.asarray(st['sp'])).astype(int), 0, np.array(m.shape[::-1]) - 1)
                keep = m[i[:, 2], i[:, 1], i[:, 0]]
                kt, kf = cf['kt'][keep], cf['kf'][keep]
                pts = dict(fpoints=write_points(os.path.join(wd, 'kp_fixed.txt'), kt), mpoints=write_points(os.path.join(wd, 'kp_moving.txt'), kf))
            final = run_elastix(st['files']['fixed'], st['files']['moving'], wd, pfile, t0=start_transform(part1_case, mask, out_dir),
                                fmask=st['files'][f'tlc_{mask}'], mmask=st['files'][f'frc_{mask}'], log=log, **pts)
            mapped = transform_points(st['p_t'], final, os.path.join(wd, 'points'))
            extra['folded_pct'] = folded_percent(final, masks['lung'], st['sp'], os.path.join(wd, 'grid'))
            if keypoints:
                r = np.linalg.norm(transform_points(kt, final, os.path.join(wd, 'kp')) - kf, axis=1)
                extra.update(n_keypoints=len(kt), kp_residual=float(r.mean()))
        finally:
            for f in ('TransformParameters.0.txt', 'BSplineParameters.txt', 'elastix.log'):
                if os.path.exists(os.path.join(wd, f)):
                    shutil.copy2(os.path.join(wd, f), out_dir)
            shutil.rmtree(wd, ignore_errors=True)
    err = np.linalg.norm(mapped - st['p_f'], axis=1)
    cols = [f'{a}_{b}' for a in ('tlc', 'mapped', 'frc') for b in 'xyz']
    pd.DataFrame(np.c_[st['p_t'], mapped, st['p_f'], err], columns=cols + ['err_mm']).to_csv(os.path.join(out_dir, 'landmarks_tre.csv'), index=False)
    return dict(tre(mapped, st['p_f']), minutes=(time.time() - t0) / 60, **extra)

def effects(per_case):
    """One setting changed at a time, same cases. change = second minus first (mm), negative = the second is better."""
    pairs = [('keypoints: no -> yes', (k, g, False), (k, g, True)) for k in ('thoracic', 'lung') for g in (16, 8)]
    pairs += [('grid: 16 -> 8 mm', (k, 16, p), (k, 8, p)) for k in ('thoracic', 'lung') for p in (False, True)]
    pairs += [('mask: thoracic -> lung', ('thoracic', g, p), ('lung', g, p)) for g in (16, 8) for p in (False, True)]
    pairs = [(n, DESIGN[a], DESIGN[b]) for n, a, b in pairs] + [('corrField -> elastix + keypoints', 'corrField', m) for m in CONTROLS if m.startswith('kp')]
    rows = []
    for name, a, b in pairs:
        if a in per_case and b in per_case:
            d = (per_case[b] - per_case[a]).dropna()
            rows.append(dict(change=name, first=a, second=b, cases=len(d), better=int((d < 0).sum()), worse=int((d > 0).sum()),
                             mean_change=d.mean(), median_change=d.median(), wilcoxon_p=rv.wilcoxon_p(d)))
    return pd.DataFrame(rows)
