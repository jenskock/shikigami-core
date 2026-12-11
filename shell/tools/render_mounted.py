import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = 0.5
gx = np.arange(-125, 125, R); gy = np.arange(-110, 110, R); gz = np.arange(-30, 125, R)
L = np.zeros((len(gx), len(gy), len(gz)), np.uint8)
FLOOR = -28.0

def idx(a, g): return int(round((a - g[0]) / R))
def region(lo, hi):
    sl = tuple(slice(max(idx(l, g)-2, 0), min(idx(h, g)+3, len(g))) for l, h, g in zip(lo, hi, (gx, gy, gz)))
    X, Y, Z = np.meshgrid(gx[sl[0]], gy[sl[1]], gz[sl[2]], indexing="ij")
    return sl, X, Y, Z
def put_box(x0, x1, y0, y1, z0, z1, lab):
    L[idx(x0,gx):idx(x1,gx)+1, idx(y0,gy):idx(y1,gy)+1, idx(z0,gz):idx(z1,gz)+1] = lab
def put_cyl_y(cx, cz, r, y0, y1, lab):
    sl, X, Y, Z = region((cx-r, y0, cz-r), (cx+r, y1, cz+r))
    m = ((X-cx)**2 + (Z-cz)**2 <= r*r) & (Y >= y0) & (Y <= y1)
    L[sl][m] = lab
def put_seg(p0, p1, w, th, lab, taper=1.0):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    a = p1 - p0; Ln = np.linalg.norm(a); a /= Ln
    s = np.cross(a, [0, 0, 1]); s /= np.linalg.norm(s); b = np.cross(s, a)
    lo = np.minimum(p0, p1) - w; hi = np.maximum(p0, p1) + w
    sl, X, Y, Z = region(lo, hi)
    P = np.stack([X-p0[0], Y-p0[1], Z-p0[2]], -1)
    u, v, q = P @ a, P @ s, P @ b
    ww = w/2 * (1 - (1-taper) * np.clip(u/Ln, 0, 1))
    m = (u >= 0) & (u <= Ln) & (np.abs(v) <= ww) & (np.abs(q) <= th/2)
    L[sl][m] = lab

# ---------- robot (estimated from photos) ----------
ALU, SERVO, ORANGE, PCB, HATC, SENS, TRANS, SHELL, SCREEN, EYE, CAMC = range(1, 12)
put_box(-50, 50, -42, 42, 0, 2.5, ALU)                  # bottom plate
put_box(-42.5, 42.5, -28, 28, 50, 52, PCB)              # Raspberry Pi (H 85)
put_box(-22.5, 42.5, -29, 29, 65, 67, HATC)             # Robot HAT (M 58, F 69), centred on the holes = 10 mm right of the Pi
for sx in (-1, 1):
    for sy in (-1, 1):
        x0, x1 = sorted((sx*21.5, sx*43)); y0, y1 = sorted((sy*24, sy*44))
        put_box(x0, x1, y0, y1, 5, 43, SERVO)           # hip servos
        put_box(x0+3, x1-3, y0 if sy < 0 else y1-0.6, y0+0.6 if sy < 0 else y1, 22, 34, ORANGE)
        d = np.array([sx, sy]) / np.sqrt(2)
        hip = np.array([sx*46, sy*46, 30.0])
        knee = hip + np.r_[d*28, 42]
        foot = knee + np.r_[d*62, 0] + [0, 0, FLOOR - knee[2] + 1]
        put_seg(hip, knee, 20, 4, ALU)                  # femur bracket
        put_seg(knee + [0, 0, -8], knee + np.r_[d*16, -8], 22, 14, SERVO)   # knee servo
        put_seg(knee, foot, 24, 4, ALU, taper=0.25)     # tibia blade
put_box(-23, 23, -23.5, -21.9, 1.8, 22.3, SENS)         # ultrasonic board
for sx in (-1, 1):
    put_cyl_y(sx*12.5, 12, 8, -35.5, -23.5, TRANS)      # L: tips 11 mm ahead of HAT screws
put_box(-15, 15, -28, -26.5, 32, 56, ALU)               # camera bracket (G 30)
put_box(-4, 4, -33, -28, 40, 48, CAMC)                  # camera lens (E 46 from table)

# ---------- shell ----------
occ = np.load("occ.npy")   # run: python picrawler_shell.py 0.5  first (grid must be 0.5 mm)
_o = np.load("grid_origin.npy"); sx0 = idx(_o[0], gx); sy0 = idx(_o[1], gy); sz0 = idx(_o[2], gz)
nx, ny, nz = occ.shape
sub = L[sx0:sx0+nx, sy0:sy0+ny, sz0:sz0+nz]
sub[occ[:sub.shape[0], :sub.shape[1], :sub.shape[2]]] = SHELL

# ---------- OLED screen + eyes behind the tilted visor ----------
t = np.radians(12); FACE_Y, Z_TILT = -38.5, 54.0
def vis2world(x, w, n): return x, FACE_Y + w*np.sin(t) - n*np.cos(t), Z_TILT + w*np.cos(t) + n*np.sin(t)
for x in np.arange(-15, 15.01, R*0.7):
    for w in np.arange(10.5, 25.6, R*0.7):
        for n in (-2.7, -3.0, -3.3):
            X, Y, Z = vis2world(x, w, n)
            ax_ = abs(x)
            eye = (3 <= ax_ <= 12.5) and (14 + (ax_-3)*0.18 <= w <= 21.5 - (ax_-3)*0.12)
            L[idx(X,gx), idx(Y,gy), idx(Z,gz)] = EYE if eye else SCREEN

# USB mic: half-disc dongle plugged into the Pi's upper USB-A port, poking out of the right side window
MIC = 12
sl, X, Y, Z = region((44, -10, 61), (58, 10, 68))
m = ((Y**2 + (X-44)**2) <= 9.5**2) & (X >= 44) & (np.abs(Z-64.5) <= 2.8)
L[sl][m] = MIC
COL = {MIC:(.06,.06,.07), ALU:(.80,.81,.83), SERVO:(.13,.13,.14), ORANGE:(.86,.45,.22), PCB:(.15,.45,.2), HATC:(.88,.88,.86),
       SENS:(.22,.28,.62), TRANS:(.72,.73,.75), SHELL:(.30,.32,.35), SCREEN:(.02,.02,.03), EYE:(.35,.75,1.0), CAMC:(.08,.08,.08)}

def render(az, el, W=700, H=560, scale=0.42, title=""):
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.sin(a)*np.cos(e), np.cos(a)*np.cos(e), -np.sin(e)])
    right = np.cross(d, [0, 0, 1]); right /= np.linalg.norm(right); up = np.cross(right, d)
    center = np.array([0, 0, 30.0])
    us = (np.arange(W) - W/2) * scale; vs = (H/2 - np.arange(H)) * scale
    img = np.ones((H, W, 3)); depth = np.full((H, W), np.inf); lab = np.zeros((H, W), np.uint8)
    ts = np.arange(-260, 260, R*0.8)
    for r in range(H):
        O = center + np.outer(us, right) + vs[r]*up - 260*d*0
        P = O[:, None, :] + (ts[None, :, None]) * d[None, None, :]
        ix = np.round((P[..., 0]-gx[0])/R).astype(int); iy = np.round((P[..., 1]-gy[0])/R).astype(int); iz = np.round((P[..., 2]-gz[0])/R).astype(int)
        ok = (ix >= 0) & (ix < len(gx)) & (iy >= 0) & (iy < len(gy)) & (iz >= 0) & (iz < len(gz))
        v = np.zeros(ix.shape, np.uint8); v[ok] = L[ix[ok], iy[ok], iz[ok]]
        hit = v > 0; first = np.where(hit.any(1), hit.argmax(1), -1)
        cs = np.nonzero(first >= 0)[0]
        depth[r, cs] = ts[first[cs]]; lab[r, cs] = v[cs, first[cs]]
        # floor
        nf = first < 0
        if d[2] < 0:
            tf = (FLOOR - O[:, 2]) / d[2]
            depth_f = tf
            fl = nf & (np.abs(O[:, 0] + tf*d[0]) < 400)
            depth[r, fl] = 1e5; lab[r, fl] = 255
    # normals from depth
    dz = np.where(np.isfinite(depth) & (depth < 1e4), depth, np.nan)
    gyy, gxx = np.gradient(dz)
    n3 = np.stack([-gxx/scale, gyy/scale, -np.ones_like(dz)], -1)
    n3 /= np.linalg.norm(n3, axis=-1, keepdims=True)
    Ldir = np.array([-0.45, 0.55, -0.7]); Ldir /= np.linalg.norm(Ldir)
    shade = np.clip(n3 @ Ldir, 0, 1); shade = np.nan_to_num(shade, nan=0.6)
    for k, c in COL.items():
        m = lab == k
        f = 1.0 if k == EYE else (0.35 + 0.75*shade[m])[:, None]
        img[m] = np.clip(np.array(c) * f, 0, 1)
    img[lab == 255] = (0.93, 0.92, 0.9)
    # soft contour lines for readability
    edge = np.zeros_like(dz, bool)
    dd = np.nan_to_num(dz, nan=1e5)
    edge[1:, :] |= np.abs(np.diff(dd, axis=0)) > 3; edge[:, 1:] |= np.abs(np.diff(dd, axis=1)) > 3
    img[edge & (lab != 255)] *= 0.55
    return img

fig, axs = plt.subplots(1, 2, figsize=(14, 6.2))
for ax, (az, el, ttl) in zip(axs, [(-35, 22, "front-right"), (0, 6, "front")]):
    ax.imshow(render(az, el)); ax.axis("off"); ax.set_title(ttl, fontsize=12)
fig.suptitle("PiCrawler with mech shell v6 - robot simplified", fontsize=13)
plt.tight_layout(); plt.savefig("picrawler_mounted_v6.png", dpi=110, facecolor="white")
print("ok")
