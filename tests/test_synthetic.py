import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import ctbd_core as C
from scipy import ndimage as ndi
C.set_elastix_dir(os.environ['ELASTIX_DIR'])   # extracted elastix-5.0.1-linux
OUT = os.environ.get('TEST_OUT', '/tmp/ctbd_test')
rng = np.random.default_rng(0)
nx, ny, nz = 140, 120, 90; sp = (1.4, 1.4, 2.5)
Z, Y, X = np.meshgrid(np.arange(nz)*sp[2], np.arange(ny)*sp[1], np.arange(nx)*sp[0], indexing='ij')
cx, cy, cz = nx*sp[0]/2, ny*sp[1]/2, nz*sp[2]/2
body = ((X-cx)/90)**2 + ((Y-cy)/75)**2 + ((Z-cz)/105)**2 < 1
# airway: segments (p0,p1,radius) in mm
def seg(a, b, r):
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = (d**2).sum()
    P = np.stack([X, Y, Z], -1); t = np.clip(((P - a) @ d) / L, 0, 1)
    return np.linalg.norm(P - (a + t[..., None]*d), axis=-1) < r
car = (cx, cy, cz+20); top = (cx, cy, nz*sp[2]-3)
L = (cx+35, cy, cz-5); R = (cx-25, cy, cz+2)
aw = seg(top, car, 8) | seg(car, L, 5.5) | seg(car, R, 6)
for e, dd in ((L, [(20,10,-25),(15,-10,-30)]), (R, [(-20,10,-25),(-15,-10,-30)])):
    for d in dd: aw |= seg(e, np.add(e, d), 3.5)
tex = ndi.gaussian_filter(rng.normal(size=body.shape), 1.5)
ves = ndi.gaussian_filter(rng.normal(size=body.shape), 3) > 0.12
ct = np.where(body, -850 + 300*tex + 900*ves, -1000).astype(np.float32)
ct[aw] = -1000
mask = ndi.binary_erosion(body, iterations=2)
# FRC(y) = TLC(psi(y)); psi = rigid shift + z stretch + smooth bump
def psi(Xp, Yp, Zp):
    return (Xp - 4 + 3*np.sin(Zp/40), Yp + 3 + 2*np.cos(Xp/50), cz + (Zp - cz)*1.12 + 5 + 3*np.sin(Xp/35))
xs, ys, zs = psi(X, Y, Z)
coords = [zs/sp[2], ys/sp[1], xs/sp[0]]
frc = ndi.map_coordinates(ct, coords, order=1, cval=-1000)
aw_f = ndi.map_coordinates(aw.astype(np.float32), coords, order=1) > 0.5
mask_f = ndi.map_coordinates(mask.astype(np.float32), coords, order=0) > 0.5
# landmarks in TLC inside mask; FRC position y with psi(y)=x (fixed-point)
idx = np.argwhere(mask & ~aw); idx = idx[rng.choice(len(idx), 300, replace=False)]
p_t = idx[:, ::-1] * np.array(sp)
y = p_t.copy()
for _ in range(50):
    q = np.stack(psi(y[:,0], y[:,1], y[:,2]), 1); y = y - (q - p_t)
p_f = y
t0 = time.time()
r = C.register_pair(ct, frc, sp, aw, aw_f, mask, mask_f, OUT)
print('main pts', len(r['c1'].main_points), len(r['c2'].main_points), 'mbp1', r['c1'].mbp.round(1), 'mbp2', r['c2'].mbp.round(1))
print('initial', C.tre(p_t, p_f)['mean'])
print('rigid', C.tre(C.transform_points(p_t, r['rigid'], os.path.join(OUT, 'pr')), p_f)['mean'])
print('final', C.tre(C.transform_points(p_t, r['final'], os.path.join(OUT, 'pf')), p_f))
print('sec', time.time()-t0)
