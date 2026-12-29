"""Runs every cell of notebooks 14 to 17 on small synthetic scans with a known motion: one normal case and one
case stored turned by 180 degrees. Needs ELASTIX_DIR (extracted elastix-5.0.1-linux)."""
import contextlib, io, json, os, re, shutil, sys, tempfile
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg')
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get('TEST_OUT') or tempfile.mkdtemp()
ROOT = os.path.join(TMP, 'root'); shutil.rmtree(ROOT, ignore_errors=True)

def scan(seed):
    rng = np.random.default_rng(seed)
    nx, ny, nz = 120, 100, 80; sp = (1.6, 1.6, 2.8)
    Z, Y, X = np.meshgrid(np.arange(nz) * sp[2], np.arange(ny) * sp[1], np.arange(nx) * sp[0], indexing='ij')
    cx, cy, cz = nx * sp[0] / 2, ny * sp[1] / 2, nz * sp[2] / 2
    P = np.stack([X, Y, Z], -1)
    def seg(a, b, r):
        a, d = np.array(a, float), np.subtract(b, a).astype(float)
        t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
        return np.linalg.norm(P - (a + t[..., None] * d), axis=-1) < r
    cav = ((X - cx) / 88) ** 2 + ((Y - cy) / 72) ** 2 + ((Z - cz) / 102) ** 2 < 1
    heart = ((X - cx - 15) / 28) ** 2 + ((Y - cy + 35) / 24) ** 2 + ((Z - cz + 20) / 35) ** 2 < 1      # in front (y < centre), left
    car, L, R = (cx, cy, cz + 20), (cx + 35, cy, cz - 5), (cx - 25, cy, cz + 2)
    aw = seg((cx, cy, nz * sp[2] - 3), car, 8) | seg(car, L, 5.5) | seg(car, R, 6)
    for e, dirs in ((L, [(20, 10, -25), (15, -10, -30)]), (R, [(-20, 10, -25), (-15, -10, -30)])):
        for d in dirs:
            aw |= seg(e, np.add(e, d), 3.5)
    lung = cav & ~heart & ~aw & (abs(X - cx) > 12)
    ves = ndi.gaussian_filter(rng.normal(size=X.shape), 3) > 0.12
    ct = np.where(cav, -850 + 300 * ndi.gaussian_filter(rng.normal(size=X.shape), 1.5) + 500 * ves, 40).astype(np.float32)
    ct[cav & ~lung] = 40; ct[aw] = -1000
    # FRC(y) = TLC(psi(y)): shift, head-foot stretch, smooth bump
    psi = lambda x, y, z: (x - 14 + 3 * np.sin(z / 40), y + 9 + 2 * np.cos(x / 50), cz + (z - cz) * 1.1 + 5 + 3 * np.sin(x / 35))
    q = psi(X, Y, Z); co = [q[2] / sp[2], q[1] / sp[1], q[0] / sp[0]]
    warp = lambda a, o, c: ndi.map_coordinates(a.astype(np.float32), co, order=o, cval=c)
    tlc = dict(img=ct, lung=lung, heart=heart, cav=cav, aw=aw)
    frc = dict(img=warp(ct, 1, 40), **{k: warp(tlc[k], 1, 0) > 0.5 for k in ('lung', 'heart', 'cav', 'aw')})
    i = np.argwhere(ndi.binary_erosion(lung, iterations=2)); i = i[rng.choice(len(i), 650, replace=False)]      # 150 landmarks, 500 keypoints
    pt = i[:, ::-1] * np.array(sp); y = pt.copy()
    for _ in range(60):
        y = y - (np.stack(psi(*y.T), 1) - pt)
    return sp, tlc, frc, pt, y

def store(ds, case, source, seed, turned):
    sp, tlc, frc, pt, pf = scan(seed)
    d = os.path.join(ROOT, 'data', 'cases', ds, case); os.makedirs(d)
    aff = np.diag([-sp[0], -sp[1], sp[2], 1.0])
    n = np.array(tlc['img'].shape[::-1])
    flip = (lambda a: a[:, ::-1, ::-1]) if turned else (lambda a: a)
    if turned:
        for p in (pt, pf):
            p[:, 0] = (n[0] - 1) * sp[0] - p[:, 0]; p[:, 1] = (n[1] - 1) * sp[1] - p[:, 1]
    def save(a, path, t):
        nib.save(nib.Nifti1Image(np.ascontiguousarray(flip(a).transpose(2, 1, 0)).astype(t), aff), path)
    for ph, s in (('tlc', tlc), ('frc', frc)):
        save(s['img'], os.path.join(d, ph + '.nii.gz'), np.int16)
        g = os.path.join(ROOT, 'seg', ds, case, ph.upper()); os.makedirs(g)
        for name, k in (('lung', 'lung'), ('pericardium', 'heart'), ('thoracic_cavity', 'cav'), ('mediastinum', 'heart'), ('lung_airways', 'aw')):
            save(s[k], os.path.join(g, name + '.nii.gz'), np.uint8)
    # a stand-in for the corrField output of 07 (true positions with 0.5 mm noise), in the orientation of data/cases
    g = os.path.join(ROOT, 'results', 'keypoint', ds, case); os.makedirs(g)
    noisy = pf + np.random.default_rng(1).normal(0, 0.5, pf.shape)
    pd.DataFrame(np.c_[pt, noisy][150:], columns=['tx', 'ty', 'tz', 'fx', 'fy', 'fz']).to_csv(os.path.join(g, 'corrfield_kpts.csv'), index=False)
    pt, pf, noisy = pt[:150], pf[:150], noisy[:150]
    pd.DataFrame(np.c_[pt, noisy, pf, np.linalg.norm(noisy - pf, axis=1)], columns=['fx', 'fy', 'fz', 'rx', 'ry', 'rz', 'mx', 'my', 'mz', 'err_mm']).to_csv(
        os.path.join(g, 'landmarks_tre.csv'), index=False)
    pd.DataFrame(np.c_[pt, pf], columns=['tlc_x', 'tlc_y', 'tlc_z', 'frc_x', 'frc_y', 'frc_z']).to_csv(os.path.join(d, 'landmarks.csv'), index=False)
    json.dump(dict(spacing_xyz=sp, source=source), open(os.path.join(d, 'meta.json'), 'w'))
    return dict(dataset=ds, case=case, dir=d)

index = [store('dirlab_copdgene', 'copd1', 'DIR-Lab COPDgene', 0, False), store('lung250m4b', 'case_114', 'Lung250M-4B TCIA-NLST', 0, True)]
pd.DataFrame(index).to_csv(os.path.join(ROOT, 'data', 'cases', 'index.csv'), index=False)
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
pd.DataFrame([dict(case='copd1', rigid=1.0, final=1.0)]).to_csv(os.path.join(ROOT, 'results', 'tre_summary.csv'), index=False)

def notebook_cells(name):
    nb = json.load(open(os.path.join(HERE, '..', 'notebooks', name)))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert 'runtime.unassign()' in cells[-1]
    for mod in ('ctbd_core', 'ctbd_review') + (('ctbd_controls',) if name[:2] in ('16', '17') else ()):     # the notebook must carry the current source files
        src = open(os.path.join(HERE, '..', 'src', mod + '.py')).read()
        assert any(c.startswith(f'%%writefile /content/{mod}.py') and c.split('\n', 1)[1].strip() == src.strip() for c in cells), f'{mod} in {name} is out of date'
    return cells

def run_notebook(name='14_CTBD_review_part1.ipynb', settings=''):
    env = dict(display=lambda x: print(x.to_string() if hasattr(x, 'to_string') else x))
    for c in notebook_cells(name)[1:-1]:         # without the Drive mount and the auto-stop
        if c.startswith('%%writefile'):
            path, body = c.split('\n', 1); open(os.path.join(TMP, os.path.basename(path)), 'w').write(body); continue
        if c.startswith('# 3)'):
            env['ELX_DIR'] = os.environ['ELASTIX_DIR']; continue
        c = c.replace("'/content/work'", repr(os.path.join(TMP, 'work'))).replace("'/content'", repr(TMP))
        if c.startswith('# 2)'):
            c = 'ROOT = %r\n' % ROOT + c + "\nDATASET = {'dirlab_copdgene': ['copd1', 'copd2'], 'lung250m4b': ['case_114']}" + settings   # copd2 does not exist
        exec(compile(c, c.split('\n')[0], 'exec'), env)
    return env

env = run_notebook()
P = env['per_case']; print(P.T)
assert [f[0] for f in env['failed']] == ['copd2']                     # reported, and did not stop the run
m = P.mean()
none, rigid = m['No registration (carina aligned)'], m['Rigid airway ICP']
assert none < 12 and rigid < none + 1
assert (P[[k for k in P if k.startswith('Baseline')]] < 2.0).all().all()
# the turned copy holds the same scan, so every method must agree with the normal one
assert (abs(P.iloc[0] - P.iloc[1]) < 0.4).all(), 'turned case differs'
a, b = (pd.read_csv(os.path.join(ROOT, 'data', 'ctbd22', c, 'landmarks.csv')).values for c in ('copd1', 'case_114'))
assert np.abs(a - b).max() < 1e-6
# saved transform chains still work from the results folder (needed for part 2)
core = env['core']
for k in P.columns:
    d = os.path.join(ROOT, 'results', 'review_part1', 'copd1', env['rv'].slug(k)); t = pd.read_csv(os.path.join(d, 'landmarks_tre.csv'))
    f = [f for f in ('TransformParameters.1.txt', 'TransformParameters.0.txt', 'rigid_icp.txt', 'carina_shift.txt') if os.path.exists(os.path.join(d, f))][0]
    q = core.transform_points(t[['tlc_x', 'tlc_y', 'tlc_z']].values, os.path.join(d, f), os.path.join(TMP, 'pts'))
    assert np.abs(q - t[['mapped_x', 'mapped_y', 'mapped_z']].values).max() < 0.01, (k, f)
# a second run must skip everything that is finished
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    run_notebook()
assert '=====' not in buf.getvalue() and 'built in' not in buf.getvalue()
# notebook 15 on top of part 1: two more methods, and no FRC mask is passed to elastix
env = run_notebook('15_CTBD_review_lung_tlc_only.ipynb')
P = env['per_case']; print(P.T)
new = list(env['rv'].TLC_ONLY)
assert list(P.columns) == list(env['rv'].ALL_METHODS) and (P[new] < 2.0).all().all()
log = lambda part, m: open(os.path.join(ROOT, 'results', part, 'copd1', env['rv'].slug(m), 'elastix.log')).read()
assert '-mMask    unspecified' in log('review_part1b', new[0]) and '-mMask    unspecified' not in log('review_part1', 'Baseline (lung)')
assert '-fMask    unspecified' not in log('review_part1b', new[0])
with contextlib.redirect_stdout(io.StringIO()) as buf:
    run_notebook('15_CTBD_review_lung_tlc_only.ipynb')
assert '=====' not in buf.getvalue()
# notebook 16: control experiments
env = run_notebook('16_CTBD_review_controls.ipynb')
P, R, ct, rv, core = (env[k] for k in ('per_case', 'runs', 'ct', 'rv', 'core')); print(P.T)
assert R['mean'].notna().all() and set(ct.CONTROLS) | set(rv.METHODS) == set(P.columns) and len(env['E']) == 16
assert (P[list(ct.CONTROLS)] < 2.0).all().all() and (abs(P.iloc[0] - P.iloc[1]) < 0.4).all()      # normal and turned case agree
new = lambda m, f: open(os.path.join(ROOT, 'results', 'review_controls', 'copd1', rv.slug(m), f)).read()
for m, (mask, grid, kp) in ct.CONTROLS.items():
    if m == 'corrField':
        continue
    p, l = new(m, 'BSplineParameters.txt'), new(m, 'elastix.log')
    assert '(FinalGridSpacingInPhysicalUnits %d)' % grid in p and ('CorrespondingPoints' in p) == kp and ('kp_fixed.txt' in l) == kp, m
    assert f'tlc_{mask}.mhd' in l and f'frc_{mask}.mhd' in l, m
    d = os.path.join(ROOT, 'results', 'review_controls', 'copd1', rv.slug(m)); t = pd.read_csv(os.path.join(d, 'landmarks_tre.csv'))
    q = core.transform_points(t[['tlc_x', 'tlc_y', 'tlc_z']].values, os.path.join(d, 'TransformParameters.0.txt'), os.path.join(TMP, 'pts'))
    assert np.abs(q - t[['mapped_x', 'mapped_y', 'mapped_z']].values).max() < 0.01, m
# starting from the saved affine must repeat part 1 up to elastix's random sampling (the random sequence differs), so that its 16 mm runs can be reused
case = os.path.join(ROOT, 'data', 'ctbd22', 'copd1'); p1 = os.path.join(ROOT, 'results', 'review_part1', 'copd1')
st = rv.prepare_case(case, os.path.join(TMP, 'work', 'repeat'), log=lambda *a: None)
lung = rv.read_vol(os.path.join(case, 'tlc_lung.nii.gz')) > 0
ct.CONTROLS['repeat'] = ('lung', 16, False)
r = ct.run_control(st, 'repeat', os.path.join(TMP, 'repeat'), p1, None, dict(lung=lung), log=lambda *a: None)
del ct.CONTROLS['repeat']
print('repeat of part 1:', r['mean'], 'part 1:', P['Baseline (lung) + affine'].iloc[0]); assert abs(r['mean'] - P.loc[('DIR-Lab COPDGene', 'copd1'), 'Baseline (lung) + affine']) < 0.1
# folding check: none for an affine, some for a transform with a wild control point
a = ct.start_transform(p1, 'lung', os.path.join(TMP, 'repeat')); assert ct.folded_percent(a, lung, st['sp'], os.path.join(TMP, 'pts')) == 0
f = os.path.join(TMP, 'repeat', 'TransformParameters.0.txt'); s = open(f).read()
v = re.search(r'\(TransformParameters ([^)]*)\)', s).group(1).split(); v[::7] = ['80'] * len(v[::7])
open(f, 'w').write(re.sub(r'\(TransformParameters [^)]*\)', '(TransformParameters ' + ' '.join(v) + ')', s))
assert ct.folded_percent(f, lung, st['sp'], os.path.join(TMP, 'pts')) > 1
with contextlib.redirect_stdout(io.StringIO()) as buf:
    run_notebook('16_CTBD_review_controls.ipynb')
assert '=====' not in buf.getvalue()
# notebook 17: kp8_thor on extra cases; here copd1 plays the added case, so the result must repeat notebook 16
kp16 = P.loc[('DIR-Lab COPDGene', 'copd1'), 'kp8_thor']
before = open(os.path.join(ROOT, 'results', 'review_controls', 'runs.csv')).read()
env = run_notebook('17_CTBD_review_kp8_copd2_copd5.ipynb', "\nCASES = ['copd1']")
assert set(env['runs'].method) == {'corrField', 'kp8_thor'} and abs(env['runs'].set_index('method')['mean']['kp8_thor'] - kp16) < 1e-6
assert abs(env['means'].loc['kp8_thor'].iloc[2] - P['kp8_thor'].mean()) < 1e-6 and list(env['ctrl_cases']) == ['case_114']
assert open(os.path.join(ROOT, 'results', 'review_controls', 'runs.csv')).read() == before
print('notebooks 14 to 17: all checks passed')
