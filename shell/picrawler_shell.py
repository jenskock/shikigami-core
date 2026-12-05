"""PiCrawler mech shell v1 - generated with signed distance fields + marching cubes.
All dimensions in mm. Coordinates: X = width (right +), Y = depth (front = -Y), Z = up.
Z = 0 is the underside of the robot's bottom metal plate. Values marked EST are photo estimates.
Run:  python picrawler_shell.py [resolution_mm]   -> picrawler_shell.stl (print orientation: upside down)
      0.35 = final print quality (~40 MB STL), 0.8 = quick preview
"""
import numpy as np, struct, sys
from skimage.measure import marching_cubes

RES = float(sys.argv[1]) if len(sys.argv) > 1 else 0.4

# ---------------- parameters ----------------
WALL      = 2.2
# carapace (over Pi + Robot HAT)
CAR_X     = 47      # half width   (Pi is 85 wide -> inner 44.8; legs have 160 free)
CAR_Y     = 34      # half depth            EST (HAT is 56 deep)
CAR_ZBOT  = 46      # lower edge of shell   EST (Pi board ~44)
TOP_Z     = 96      # outer top   (HAT top 67 above plate underside + ~27 for tidied cables)
CHAMF_TOP = 6       # top edge chamfer (small, so the screw posts stay under a flat top)
CHAMF_V   = 12      # vertical corner chamfer (leg servo clearance)
# standoff posts (Pi hole pattern 58 x 49, M2.5)
HOLE_DX, HOLE_DY = 29, 24.5
SCREW_L = 12                 # M2.5 x 12 cylinder head (BerryBase M25X12D7985)
STANDOFF_TOP = 82   # top of the new standoffs (HAT top 67 + 15 mm standoff)
SCREW_SEAT = STANDOFF_TOP - 4.5 + 12      # head seat so ~4.5 mm of thread reaches into the standoff
# head / face
FACE_Y    = -38.5   # outer face plane (L: eye tips 11 mm in front of HAT screws -> y -35.5)
HEAD_BACK = -18
FACE_T    = 2.5
JAW_X = 20.5       # A = 43 mm gap between the front servos -> 1 mm clearance each side
FACE_PROFILE = [(-JAW_X,22),(-JAW_X,50),(-32,54),(-34,82),(-28,TOP_Z),(28,TOP_Z),(34,82),(32,54),(JAW_X,50),(JAW_X,22)]
EYE_Z, EYE_DX, EYE_R = 12, 12.5, 8.6            # D = 14 from table, C = 2; B = 25
CAM_Z, CAM_W, CAM_H  = 44, 20, 14               # E = 46 from table               # lens EST at z50, ~13 mm behind the face               # camera window
TILT, Z_TILT = 12, 54                           # visor leans back 15 deg above z=58
OLED_W_C, OLED_WIN_W, OLED_WIN_H = 17.5, 32, 18 # screen window centre ALONG the tilted visor (active area 29.4 x 14.7, extra margin)
MOD_W_C = 19.5                                  # board centre (screen sits a bit below centre, pins on top edge)
OLED_PCB_W, OLED_PCB_H, OLED_PCB_T = 36.0, 34.0, 3.2   # BerryBase OLED-12864-B, ~36 x 34, glass + PCB
# USB mic plugged straight into a Pi USB-A port, sticking out of a window in the side wall.
# Pi 4 and Pi 5 both have a USB-A stack ~1 mm from the board's centre line, so y = 0 fits either way round.
# z: Pi board top ~52, upper USB-A port centre ~12.5 above it. Window passes the mic body (~19 wide).
MIC = dict(side=1, y=0.0, z=64.5, w=22, h=12)   # side: +1 = right, -1 = left  (CHECK on the robot)
# openings in the carapace
USB = dict(x=(-16,-1), z=(61,77))               # rear, USB-C 24 mm from HAT left edge (N)
SWITCH = dict(y=(-6,14), z=(61,77))             # left side, switch 25 mm from HAT rear edge (O)

# ---------------- grid ----------------
xs = np.arange(-52, 52+RES, RES, dtype=np.float32)
ys = np.arange(-44, 38+RES, RES, dtype=np.float32)
zs = np.arange(-2, 100+RES, RES, dtype=np.float32)
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

U = np.minimum; I = np.maximum
def sub(a, b): return np.maximum(a, -b)
def box(x0,x1,y0,y1,z0,z1):
    return I(I(I(x0-X, X-x1), I(y0-Y, Y-y1)), I(z0-Z, Z-z1))
def cyl_y(cx, cz, r, y0, y1):
    return I(np.sqrt((X-cx)**2+(Z-cz)**2)-r, I(y0-Y, Y-y1))
def cyl_z(cx, cy, r, z0, z1):
    return I(np.sqrt((X-cx)**2+(Y-cy)**2)-r, I(z0-Z, Z-z1))

def poly2d_sdf(px, pz, poly):
    """signed distance to a closed polygon in the XZ plane (negative inside)"""
    P = np.array(poly, dtype=np.float32)
    d = np.full(px.shape, np.inf, dtype=np.float32); s = np.ones(px.shape, dtype=np.float32)
    for i in range(len(P)):
        a, b = P[i], P[i-1]
        ex, ez = b[0]-a[0], b[1]-a[1]; wx, wz = px-a[0], pz-a[1]
        t = np.clip((wx*ex+wz*ez)/(ex*ex+ez*ez), 0, 1)
        d = np.minimum(d, (wx-ex*t)**2+(wz-ez*t)**2)
        c1 = pz >= a[1]; c2 = pz < b[1]; c3 = ex*wz > ez*wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s*np.sqrt(d)

def planes_sdf(planes, off=0.0):
    out = None
    for (nx,ny,nz,d) in planes:
        n = np.sqrt(nx*nx+ny*ny+nz*nz)
        v = (nx*X+ny*Y+nz*Z)/n - (d/n - off)
        out = v if out is None else I(out, v)
    return out

def carapace_planes():
    pl = []
    for sx in (-1,1):
        pl.append((sx,0,0,CAR_X))
        pl.append((sx,0,1, CAR_X+TOP_Z-CHAMF_TOP))                 # top side chamfer
        for sy in (-1,1):
            pl.append((sx,sy,0, CAR_X+CAR_Y-CHAMF_V))               # vertical corner chamfer
    for sy in (-1,1):
        pl.append((0,sy,0,CAR_Y))
    pl.append((0,1,1, CAR_Y+TOP_Z-CHAMF_TOP))
    pl.append((0,-1,1, CAR_Y+TOP_Z-CHAMF_TOP))
    pl.append((0,0,1,TOP_Z))
    return pl

print("grid", X.shape, "res", RES)
pl = carapace_planes()
car_out = I(planes_sdf(pl), CAR_ZBOT - Z)
car_in  = planes_sdf(pl, off=WALL)                                   # open at the bottom

Pxz = poly2d_sdf(X[:,0,:], Z[:,0,:], FACE_PROFILE)[:,None,:]
t = np.radians(TILT); st, ct = np.float32(np.sin(t)), np.float32(np.cos(t))
ry, rz = Y - FACE_Y, Z - Z_TILT
W = ry*st + rz*ct                 # coordinate up along the tilted visor
N = -ry*ct + rz*st                # distance in front of the tilted visor plane
A = FACE_Y - Y                    # distance in front of the vertical lower face
del ry, rz
def box_t(x0,x1,w0,w1,n0,n1):     # box in visor coordinates
    return I(I(I(x0-X, X-x1), I(w0-W, W-w1)), I(n0-N, N-n1))
def box_f(x0,x1,z0,z1,n0,n1):     # box in lower-face coordinates (n = in front of face)
    return I(I(I(x0-X, X-x1), I(z0-Z, Z-z1)), I(n0-A, A-n1))
car_out = I(car_out, -I(Pxz, -I(A, N)))      # nothing of the top section may stick out in front of the face/visor
car_in  = I(car_in, -I(Pxz, -I(A + FACE_T, N + FACE_T)))   # ...and its hollow must not eat into the face/visor plate
head_out = I(I(Pxz, I(A, N)), Y - HEAD_BACK)
head_in  = I(I(Pxz + FACE_T, I(A + FACE_T, N + FACE_T)), Y - (HEAD_BACK + 4))
open_bottom = I(FACE_Y + FACE_T - Y, Z - CAR_ZBOT)

solid = U(car_out, head_out)
cavity = U(U(car_in, head_in), open_bottom)
body = sub(solid, cavity)
del car_out, car_in, head_out, head_in, open_bottom, solid, cavity

# ---- additive details ----
for sx in (-1,1):
    for sy in (-1,1):
        body = U(body, cyl_z(sx*HOLE_DX, sy*HOLE_DY, 4.2, STANDOFF_TOP, TOP_Z-1))
# visor: raised angular frame around the screen
VIS = [(-25,5),(-27.5,20),(-23,32),(23,32),(27.5,20),(25,5),(17,1.5),(-17,1.5)]
vis2d = poly2d_sdf(X, W, VIS)
body = U(body, I(vis2d, I(-0.5-N, N-1.8)))
# brow ridge over the visor (45 deg top so it prints without support)
brow = I(I(I(-28-X, X-28), I(31-W, (N + W) - (31+4.5))), I(-0.5-N, N-4.5))
body = U(body, brow)
# side cheek plates beside the visor
for sx in (-1,1):
    body = U(body, I(I(box_t(min(sx*28.5,sx*31.5), max(sx*28.5,sx*31.5), 4, 32, -1.5, 1.0), Pxz), (N + W) - 31.0))
# OLED pocket rails + lower tabs (behind the visor)
rn0, rn1 = -(FACE_T+OLED_PCB_T+1.2), -FACE_T+0.9
hw, hh = OLED_PCB_W/2+0.4, OLED_PCB_H/2+0.4
for sx in (-1,1):
    x0, x1 = (hw, hw+1.4) if sx > 0 else (-hw-1.4, -hw)
    body = U(body, I(box_t(x0, x1, MOD_W_C-hh, MOD_W_C+hh, rn0, rn1), Pxz + FACE_T - 0.3))
    body = U(body, box_t(sx*15-3, sx*15+3, MOD_W_C-hh-1.4, MOD_W_C-hh, rn0, rn1))
# grille slats inside the recessed mouth band (re-added after the recess is cut)
slats = None
for k in np.arange(25, 52, 4.0):
    sl = box_f(-18.5, 18.5, k, k+1.4, -1.9, 0.05)
    slats = sl if slats is None else U(slats, sl)

# ---- cut-outs ----
cut = box_t(-OLED_WIN_W/2, OLED_WIN_W/2, OLED_W_C-OLED_WIN_H/2, OLED_W_C+OLED_WIN_H/2, -FACE_T-0.6, 6)
cut = U(cut, box_t(-OLED_WIN_W/2-1.5, OLED_WIN_W/2+1.5, OLED_W_C-OLED_WIN_H/2-1.5, OLED_W_C+OLED_WIN_H/2+1.5, 1.0, 6))  # stepped bezel
band = box_f(-18.5, 18.5, 24, 52, -1.2, 4)                    # recessed mouth / grille band
body = sub(body, band); body = U(body, I(slats, box_f(-18.5,18.5,24,52,-1.9,0.05)))
cut = U(cut, box_f(-CAM_W/2, CAM_W/2, CAM_Z-CAM_H/2, CAM_Z+CAM_H/2, -FACE_T-0.6, 6))
for sx in (-1,1):
    cut = U(cut, cyl_y(sx*EYE_DX, EYE_Z, EYE_R, FACE_Y-6, FACE_Y+FACE_T+1))
    cut = U(cut, box(min(sx*EYE_DX, sx*30), max(sx*EYE_DX, sx*30), FACE_Y-6, FACE_Y+FACE_T+1, EYE_Z-EYE_R, EYE_Z+EYE_R))
for sx in (-1,1):
    for sy in (-1,1):
        cut = U(cut, cyl_z(sx*HOLE_DX, sy*HOLE_DY, 1.45, STANDOFF_TOP-1, TOP_Z+2))
        cut = U(cut, cyl_z(sx*HOLE_DX, sy*HOLE_DY, 2.7, SCREW_SEAT, TOP_Z+2))   # head counterbore
for vy in np.arange(-8, 10, 5):
    for sx in (-1,1):
        cut = U(cut, box(min(sx*9, sx*24), max(sx*9, sx*24), vy-1, vy+1, TOP_Z-WALL-1, TOP_Z+2))
cut = U(cut, box(USB['x'][0], USB['x'][1], CAR_Y-WALL-2, CAR_Y+2, *USB['z']))
cut = U(cut, box(-CAR_X-2, -CAR_X+WALL+2, *SWITCH['y'], *SWITCH['z']))
for sx in (-1,1):
    cut = U(cut, box(sx*CAR_X-0.7, sx*CAR_X+0.7, -18, -17, CAR_ZBOT+4, 84))
cut = U(cut, box(-0.5, 0.5, -26, 12, TOP_Z-0.7, TOP_Z+1))
mx0, mx1 = sorted((MIC['side']*(CAR_X-WALL-2), MIC['side']*(CAR_X+2)))
cut = U(cut, box(mx0, mx1, MIC['y']-MIC['w']/2, MIC['y']+MIC['w']/2, MIC['z']-MIC['h']/2, MIC['z']+MIC['h']/2))

body = sub(body, cut); del cut, W, N, A

np.save("occ.npy", body < 0)          # occupancy grid, used by tools/check_print.py and tools/render_mounted.py
print("marching cubes ...")
verts, faces, _, _ = marching_cubes(body, level=0.0, spacing=(RES,RES,RES))
verts += np.array([xs[0], ys[0], zs[0]], dtype=np.float32)
np.save("shell_verts.npy", verts); np.save("shell_faces.npy", faces)

def write_stl(path, v, f):
    tri = v[f]
    n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True)+1e-12)
    with open(path, "wb") as fh:
        fh.write(b"PiCrawler mech shell v1".ljust(80, b" "))
        fh.write(struct.pack("<I", len(f)))
        rec = np.zeros(len(f), dtype=[("n","<f4",3),("v","<f4",(3,3)),("a","<u2")])
        rec["n"] = n; rec["v"] = tri
        fh.write(rec.tobytes())

# print orientation: flat top on the bed (flip Z, mirror Y to keep handedness)
pv = verts.copy(); pv[:,2] = TOP_Z - pv[:,2]; pv[:,1] = -pv[:,1]
write_stl("picrawler_shell.stl", pv, faces)
print("tris", len(faces), "bbox", verts.min(0), verts.max(0))
