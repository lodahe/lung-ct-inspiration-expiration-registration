# ==== CTBD method review, part 1: 22-case dataset, carina alignment, rigid, four elastix variants ====
# Uses ctbd_core (same rigid ICP and elastix parameters as notebooks 02 and 05).
import glob, json, os, re, shutil, time
import numpy as np, pandas as pd, nibabel as nib
from ctbd_core import (AFFINE_PARAMETERS, BSPLINE_PARAMETERS, AirwayCase, adjust_main_trees, apply, euler_from_matrix,
                       icp, run_elastix, transform_points, tre, write_euler_parameters, write_mask_mhd, write_mhd)

# method -> (registration mask, affine stage); the first two need no elastix
METHODS = {
    'No registration (carina aligned)': None,
    'Rigid airway ICP': None,
    'Baseline (thoracic)': ('thoracic', False),
    'Baseline (lung)': ('lung', False),
    'Baseline (lung) + affine': ('lung', True),
    'Baseline (thoracic) + affine': ('thoracic', True),
}
# notebook 15: lung mask on TLC only, no mask on FRC
TLC_ONLY = {
    'Baseline (lung, TLC only)': ('lung', False),
    'Baseline (lung, TLC only) + affine': ('lung', True),
}
ALL_METHODS = {**METHODS, **TLC_ONLY}
SCANS = {'tlc': 'TLC', 'frc': 'FRC'}

def slug(method):
    return re.sub(r'[^a-z0-9]+', '_', method.lower()).strip('_')

# ---------------------------------------------------------------- dataset
def read_vol(path, dtype=None):
    """NIfTI (x,y,z) -> array (z,y,x)."""
    a = np.asarray(nib.load(path).dataobj)
    return (a if dtype is None else a.astype(dtype)).transpose(2, 1, 0)

def save_vol(arr_zyx, sp, path):
    """Array in LPS voxel order -> NIfTI whose header says so (NIfTI world axes are RAS)."""
    nib.save(nib.Nifti1Image(np.ascontiguousarray(arr_zyx.transpose(2, 1, 0)), np.diag([-sp[0], -sp[1], sp[2], 1.0])), path)

def half_turn(arr_zyx):
    """180 degrees about the head-foot axis."""
    return arr_zyx[:, ::-1, ::-1]

def half_turn_points(p, shape_zyx, sp):
    p = np.array(p, float)
    p[:, 0] = (shape_zyx[2] - 1) * sp[0] - p[:, 0]
    p[:, 1] = (shape_zyx[1] - 1) * sp[1] - p[:, 1]
    return p

def heart_offset(heart, lung, sp):
    """Heart centre minus lung centre in mm (x, y). In LPS the heart is in front of the lung centre: y < 0."""
    c = [np.array([np.mean(i) for i in np.nonzero(m)])[::-1] * np.asarray(sp) for m in (heart, lung)]
    return (c[0] - c[1])[:2]

def airway_file(d):
    for name in ('lung_trachea_bronchia.nii.gz', 'lung_airways.nii.gz'):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError('no airway mask in ' + d)

def build_case(ix, seg_root, out_dir, turn):
    """Collect one case in out_dir: tlc/frc images, airway/thoracic/lung masks, landmarks.csv, meta.json."""
    src, ds, case = ix['dir'], ix['dataset'], ix['case']
    os.makedirs(out_dir, exist_ok=True)
    old = json.load(open(os.path.join(src, 'meta.json')))
    sp = tuple(old['spacing_xyz'])
    lm = pd.read_csv(os.path.join(src, 'landmarks.csv')).values.astype(float)
    row = dict(case=case, dataset=ds, source=old['source'], spacing_xyz=list(sp), turned_180=bool(turn), n_landmarks=len(lm))
    new_lm = []
    for k, (ph, folder) in enumerate(SCANS.items()):
        seg = os.path.join(seg_root, ds, case, folder)
        masks = dict(airway=read_vol(airway_file(seg)) > 0,
                     thoracic=(read_vol(os.path.join(seg, 'thoracic_cavity.nii.gz')) > 0) | (read_vol(os.path.join(seg, 'mediastinum.nii.gz')) > 0),
                     lung=read_vol(os.path.join(seg, 'lung.nii.gz')) > 0)
        heart = read_vol(os.path.join(seg, 'pericardium.nii.gz')) > 0
        img = read_vol(os.path.join(src, ph + '.nii.gz'), np.int16)
        for name, m in masks.items():
            if m.shape != img.shape:
                raise ValueError(f'{case} {folder}: {name} mask {m.shape} does not match the image {img.shape}')
            if not m.any():
                raise ValueError(f'{case} {folder}: {name} mask is empty')
        p = lm[:, 3 * k:3 * k + 3]
        if turn:
            p, img, heart = half_turn_points(p, img.shape, sp), half_turn(img), half_turn(heart)
            masks = {n: half_turn(m) for n, m in masks.items()}
        new_lm.append(p)
        off = heart_offset(heart, masks['lung'], sp) if heart.any() else (np.nan, np.nan)
        if not off[1] < 0:
            raise ValueError(f'{case} {folder}: heart is not in front of the lung centre (y offset {off[1]:.1f} mm); check TURN_180')
        save_vol(img, sp, os.path.join(out_dir, ph + '.nii.gz'))
        for name, m in masks.items():
            save_vol(m.astype(np.uint8), sp, os.path.join(out_dir, f'{ph}_{name}.nii.gz'))
        i = np.round(p / np.asarray(sp)).astype(int)
        inside = ((i >= 0) & (i < np.array(img.shape[::-1]))).all(1)
        if not inside.all():
            raise ValueError(f'{case} {folder}: {int((~inside).sum())} landmarks outside the image')
        row[ph + '_shape_zyx'] = list(img.shape)
        row[ph + '_lung_litre'] = round(float(masks['lung'].sum() * np.prod(sp) / 1e6), 2)
        row[ph + '_lung_air_fraction'] = round(float((img[masks['lung']] < -500).mean()), 3)
        row[ph + '_landmarks_in_lung'] = round(float(masks['lung'][i[:, 2], i[:, 1], i[:, 0]].mean()), 3)
        row[ph + '_heart_front_mm'] = round(float(-off[1]), 1)
    pd.DataFrame(np.hstack(new_lm), columns=['tlc_x', 'tlc_y', 'tlc_z', 'frc_x', 'frc_y', 'frc_z']).to_csv(os.path.join(out_dir, 'landmarks.csv'), index=False)
    row['orientation'] = 'LPS'
    with open(os.path.join(out_dir, 'meta.json'), 'w') as fh:      # written last: marks the case as complete
        json.dump(row, fh, indent=1)
    return row

# ---------------------------------------------------------------- one case: steps shared by all methods
def prepare_case(case_dir, wd, log=print):
    """Main carina (lower end of the trachea) in both scans, airway ICP, elastix input files."""
    shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)
    sp = tuple(json.load(open(os.path.join(case_dir, 'meta.json')))['spacing_xyz'])
    vol = lambda name: read_vol(os.path.join(case_dir, name + '.nii.gz'))
    c1 = AirwayCase('TLC', vol('tlc_airway'), sp, log=log)
    c2 = AirwayCase('FRC', vol('frc_airway'), sp, log=log)
    carina_t, carina_f = c1.mbp[0].copy(), c2.mbp[0].copy()
    adjust_main_trees(c1, c2, log=log)
    M, n_iter, rms = icp(c1.main_points, c2.main_points, src_landmarks=c1.mbp, dst_landmarks=c2.mbp, log=log)
    tlc = vol('tlc')
    ang, t = euler_from_matrix(M, carina_t)
    rigid = write_euler_parameters(os.path.join(wd, 'rigid_icp.txt'), ang, t, carina_t, tlc.shape[::-1], sp)
    files = dict(fixed=write_mhd(tlc, sp, os.path.join(wd, 'tlc.mhd')), moving=write_mhd(vol('frc'), sp, os.path.join(wd, 'frc.mhd')))
    for m in ('thoracic', 'lung'):
        for ph in SCANS:
            files[f'{ph}_{m}'] = write_mask_mhd(vol(f'{ph}_{m}') > 0, sp, os.path.join(wd, f'{ph}_{m}.mhd'))
    # evaluated landmarks: inside the TLC thoracic mask (as in 02), the same points for every method
    lm = pd.read_csv(os.path.join(case_dir, 'landmarks.csv')).values
    cav = vol('tlc_thoracic') > 0
    i = np.clip(np.round(lm[:, :3] / np.asarray(sp)).astype(int), 0, np.array(cav.shape[::-1]) - 1)
    keep = cav[i[:, 2], i[:, 1], i[:, 0]]
    info = dict(carina_tlc=carina_t.tolist(), carina_frc=carina_f.tolist(), carina_shift=(carina_f - carina_t).tolist(),
                icp_iterations=n_iter, icp_rms_mm=rms,
                # large = the two scans may not use the same bifurcation, or the ICP slid along the trachea
                icp_carina_gap_mm=float(np.linalg.norm(apply(M, carina_t[None])[0] - carina_f)),
                n_evaluated=int(keep.sum()), corner_aligned_mm=tre(lm[keep, :3], lm[keep, 3:])['mean'])
    return dict(sp=sp, wd=wd, files=files, rigid=rigid, M=M, p_t=lm[keep, :3], p_f=lm[keep, 3:], info=info)

def write_translation(path, shift, size_xyz, sp):
    return write_euler_parameters(path, (0, 0, 0), shift, (0, 0, 0), size_xyz, sp)

def run_method(st, method, out_dir, lung_fixed_only=False, log=print):
    """Map the TLC landmarks to FRC with one method. Saves the transform(s) and per-landmark errors."""
    t0 = time.time(); os.makedirs(out_dir, exist_ok=True)
    spec, shift = ALL_METHODS[method], np.array(st['info']['carina_shift'])
    if spec is None:
        if method.startswith('No registration'):
            mapped = st['p_t'] + shift
            nx_ny_nz = [int(v) for v in re.search(r'DimSize = (.*)', open(st['files']['fixed']).read()).group(1).split()]
            write_translation(os.path.join(out_dir, 'carina_shift.txt'), shift, nx_ny_nz, st['sp'])
        else:
            mapped = apply(st['M'], st['p_t'])
            shutil.copy2(st['rigid'], os.path.join(out_dir, 'rigid_icp.txt'))
    else:
        mask, affine = spec
        wd = os.path.join(st['wd'], slug(method)); shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)
        stages = [('AffineParameters.txt', AFFINE_PARAMETERS)] if affine else []
        pfiles = []
        for name, text in stages + [('BSplineParameters.txt', BSPLINE_PARAMETERS)]:
            pfiles.append(os.path.join(wd, name))
            with open(pfiles[-1], 'w') as fh:
                fh.write(text)
        mm = None if method in TLC_ONLY or (mask == 'lung' and lung_fixed_only) else st['files'][f'frc_{mask}']
        try:
            final = run_elastix(st['files']['fixed'], st['files']['moving'], wd, pfiles, t0=st['rigid'],
                                fmask=st['files'][f'tlc_{mask}'], mmask=mm, log=log)
            mapped = transform_points(st['p_t'], final, os.path.join(wd, 'points'))
        finally:
            save_transforms(wd, st['rigid'], out_dir)
            shutil.rmtree(wd, ignore_errors=True)
    err = np.linalg.norm(mapped - st['p_f'], axis=1)
    cols = [f'{a}_{b}' for a in ('tlc', 'mapped', 'frc') for b in 'xyz']
    pd.DataFrame(np.c_[st['p_t'], mapped, st['p_f'], err], columns=cols + ['err_mm']).to_csv(os.path.join(out_dir, 'landmarks_tre.csv'), index=False)
    return dict(tre(mapped, st['p_f']), minutes=(time.time() - t0) / 60)

def save_transforms(wd, rigid, out_dir):
    """Copy the transform chain and logs; the links between the files then point into out_dir."""
    shutil.copy2(rigid, os.path.join(out_dir, 'rigid_icp.txt'))
    for f in glob.glob(os.path.join(wd, 'TransformParameters.*.txt')):
        fix = lambda m: '(InitialTransformParametersFileName "%s")' % os.path.join(out_dir, os.path.basename(m.group(1)))
        with open(os.path.join(out_dir, os.path.basename(f)), 'w') as fh:
            fh.write(re.sub(r'\(InitialTransformParametersFileName "([^"]+)"\)', fix, open(f).read()))
    for f in glob.glob(os.path.join(wd, '*Parameters.txt')) + [os.path.join(wd, 'elastix.log')]:
        if os.path.exists(f):
            shutil.copy2(f, out_dir)

# ---------------------------------------------------------------- summary
def summarise(runs):
    """runs: one row per case x method. Returns the per-case table, the group summary and the paired comparison."""
    order = [m for m in ALL_METHODS if m in set(runs.method)]
    runs = runs.assign(failed=runs['mean'].isna())
    per_case = runs.pivot(index=['group', 'case'], columns='method', values='mean').reindex(columns=order)
    # only cases where every method ran, so that all means cover the same cases
    done = per_case.dropna().index
    ok = runs[runs.set_index(['group', 'case']).index.isin(done)]
    # a deformable result that is worse than the rigid start is a failed registration
    rigid = per_case.get('Rigid airway ICP')
    rows = []
    for g in list(dict.fromkeys(ok.group)) + ['All']:
        for m in order:
            d = ok[(ok.method == m) & ((ok.group == g) | (g == 'All'))].set_index(['group', 'case'])
            if len(d):
                worse = int((d['mean'] > rigid.loc[d.index]).sum()) if rigid is not None and ALL_METHODS[m] else np.nan
                rows.append(dict(group=g, method=m, cases=len(d), mean=d['mean'].mean(), median_of_cases=d['mean'].median(),
                                 landmark_median=d['median'].mean(), p95=d['p95'].mean(), worst_case=d['mean'].max(), worse_than_rigid=worse))
    paired = []
    base = 'Baseline (thoracic)'
    if base in order:
        for m in [m for m in order if ALL_METHODS[m] and m != base]:
            d = (per_case.loc[done, m] - per_case.loc[done, base])
            paired.append(dict(method=m, cases=len(d), better=int((d < 0).sum()), worse=int((d > 0).sum()),
                               median_change=d.median(), mean_change=d.mean(), wilcoxon_p=wilcoxon_p(d)))
    return per_case, pd.DataFrame(rows), pd.DataFrame(paired)

def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else np.nan

def plot_carinas(case_dirs, infos, path, cols=4):
    """QC: coronal CT slice through the detected carina of each scan, airway outline and carina marked."""
    import matplotlib.pyplot as plt
    rows = int(np.ceil(len(case_dirs) / cols))
    fig, ax = plt.subplots(rows, 2 * cols, figsize=(4.2 * cols, 2.5 * rows), squeeze=False)
    for a in ax.ravel():
        a.axis('off')
    for k, (d, info) in enumerate(zip(case_dirs, infos)):
        sp = json.load(open(os.path.join(d, 'meta.json')))['spacing_xyz']
        for j, ph in enumerate(SCANS):
            a = ax[k // cols, 2 * (k % cols) + j]
            c = np.array(info['carina_' + ph]) / np.asarray(sp)
            img, aw = nib.load(os.path.join(d, ph + '.nii.gz')), read_vol(os.path.join(d, ph + '_airway.nii.gz')) > 0
            sl = np.asarray(img.dataobj)[:, int(round(c[1])), :].T
            a.imshow(sl, cmap='gray', vmin=-1000, vmax=400, origin='lower', aspect=sp[2] / sp[0])
            a.contour(aw.max(1), [0.5], colors='#2a78d6', linewidths=0.7)
            a.plot(c[0], c[2], '+', color='#e34948', ms=11, mew=2)
            a.set_title(f'{os.path.basename(d)} {SCANS[ph]}', fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); return fig

def plot_methods(runs, path):
    """One dot per case, black bar = median of the cases, log scale."""
    import matplotlib.pyplot as plt
    order = [m for m in ALL_METHODS if m in set(runs.method)]
    r = runs.dropna(subset=['mean'])
    r = r.assign(group=r.group.replace({'L2R-LungCT': 'L2R + Ventilation', 'TCIA-Ventilation': 'L2R + Ventilation'}))   # 3 + 2 cases
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(order) + 1.6))
    colours, markers = ['#257de0', '#f47230', '#00b894'], ['o', 's', '^']
    groups = list(dict.fromkeys(r.group))
    for g, c, mk in zip(groups, colours, markers):
        d = r[r.group == g]
        y = [order.index(m) for m in d.method] + np.linspace(-0.22, 0.22, len(groups))[groups.index(g)]
        ax.scatter(d['mean'], y, s=34, color=c, marker=mk, edgecolor='white', linewidth=0.8, label=g, zorder=3)
    for i, m in enumerate(order):
        v = r[r.method == m]['mean'].median()
        ax.plot([v, v], [i - 0.36, i + 0.36], color='#0b0b0b', lw=2, zorder=4)
        ax.text(1.01, i, f'{v:.2f}', transform=ax.get_yaxis_transform(), va='center', fontsize=9, color='#0b0b0b')
    ax.text(1.01, -0.75, 'median', transform=ax.get_yaxis_transform(), va='center', fontsize=9, color='#52514e')
    ax.set_xscale('log'); t = [1, 2, 3, 5, 10, 20, 50]
    ax.set_xticks(t, [str(v) for v in t]); ax.minorticks_off()
    ax.set_yticks(range(len(order)), order); ax.set_ylim(len(order) - 0.5, -0.95)
    ax.set_xlabel('mean TRE of a case (mm, log scale)'); ax.grid(axis='x', color='#e1e0d9', lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=len(groups), frameon=False, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches='tight'); return fig
