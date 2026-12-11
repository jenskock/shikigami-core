"""PiCrawler mech shell v1 - generated with signed distance fields + marching cubes.
All dimensions in mm. Coordinates: X = width (right +), Y = depth (front = -Y), Z = up.
Z = 0 is the underside of the robot's bottom metal plate. Values marked EST are photo estimates.
Run:  python picrawler_shell.py [resolution_mm]   -> picrawler_shell.stl (print orientation: upside down)
      0.35 = final print quality (~40 MB STL), 0.8 = quick preview
"""
import numpy as np, struct, sys, os
from skimage.measure import marching_cubes

RES = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 0.4
TEST = "--test" in sys.argv     # rapid-prototype fit test: one colour, big windows, minimum material -> picrawler_shell_test.stl

# ---------------- parameters ----------------
WALL      = 2.2
# carapace (over Pi + Robot HAT)
# v9 (test fit): the cables need room round the HAT on all sides -> asymmetric box (the HAT sits 10 mm right of centre).
# HAT x -22.5..42.5, y -29..29. Pi (centred) x -42.5..42.5, USB/LAN ports on the left end.
CABLE_GAP = 5       # cable room beyond whatever sticks out furthest (owner's minimum)
PORTS_X   = -45.5   # USB/LAN ends (Pi centred -42.5..42.5, ports on the viewer's left, ~3 mm overhang)
PI_XR     = 42.5    # right end of Pi + HAT
CAR_XL    = -PORTS_X + CABLE_GAP + WALL   # 52.7 outer, left  (+1 cm version 60 touched the legs)
CAR_XR    = PI_XR + CABLE_GAP + WALL      # 49.7 outer, right
CAR_YF    = 38.5    # outer, front: flush with the face plane (inner -36.3 -> ~7 mm in front of the HAT)
CAR_YB    = 39.2    # outer, rear  (HAT edge 29 + 8 mm room + wall)
CAR_ZBOT  = 46      # lower edge of shell   EST (Pi board ~44)
HAT_TOP   = 67      # top of the Robot HAT (F 69 from table - C 2)
CABLE_H   = 35      # plugs/cables above the HAT (measured 45, test fit: 1 cm less is fine)
TOP_Z     = round(HAT_TOP + CABLE_H + 3 + WALL)   # outer top: 3 mm air over the cables
CHAMF_TOP = 3.5     # top edge chamfer (small, so the offset screw posts stay under the flat top)
CHAMF_V   = 6       # vertical corner chamfer
# standoff posts (Pi hole pattern 58 x 49, M2.5)
HOLE_DX, HOLE_DY = 29, 24.5
HOLE_X0 = 10.0      # centre of the hole pattern, +X = right when standing in FRONT of the robot.
                    # Measured: bracket edge -> front screw L 4 / R 24 -> (24-4)/2. The Pi board is centred on the robot,
                    # its holes are not (3.5 mm from one end, 23.5 mm from the port end).
STANDOFF_L = 15     # the M2.5 x 15 standoffs you have; the printed posts reach down to them (deep counterbores)
SCREW_L = 12                 # M2.5 x 12 cylinder head (BerryBase M25X12D7985)
STANDOFF_TOP = HAT_TOP + STANDOFF_L
SCREW_SEAT = STANDOFF_TOP - 4.5 + 12      # head seat so ~4.5 mm of thread reaches into the standoff
# head / face
FACE_Y    = -38.5   # outer face plane (L: eye tips 11 mm in front of HAT screws -> y -35.5)
HEAD_BACK = -18
FACE_T    = 2.5
JAW_X = 15.5       # lower face half width (test fit: 20.5 was ~5 mm too wide each side)
FACE_ZL = 37                       # lower edge of the tilted face plate; the vertical jaw (A) is below it
FACE_PROFILE = [(-JAW_X,22),(-JAW_X,FACE_ZL-4.5),(-20,FACE_ZL),(-20,46),(-32,58),(-34,82),(-28,TOP_Z),
                (28,TOP_Z),(34,82),(32,58),(20,46),(20,FACE_ZL),(JAW_X,FACE_ZL-4.5),(JAW_X,22)]   # +-20 below z 46: front servos;
                                                                                                   # widenings at 45 deg (print overhangs)
EYE_Z, EYE_DX, EYE_R = 12, 12.5, 8.6            # D = 14 from table, C = 2; B = 25
# Camera: SunFounder Camera v1.3 (OV5647, 54 x 41 deg) behind the mouth of the shield mask, tilted up CAM_TILT.
# The board is mounted UPSIDE DOWN (cable edge at the top -> short way to the Pi; flip the picture in software).
# It slides from above (inside the shell) down two grooves and rests on their ends. Glue optional, no screws.
# Board coordinates: u = up along the board from the lens centre, n = forward out of the board's front (lens side).
CAM_TILT  = 25                      # deg up (was 0: the robot only saw people's feet)
CAMB_W, CAMB_H, CAMB_T = 25.0, 25.0, 1.0           # board (owner: 25 x 25)
CAM_LENS_FROM_EDGE = 9.5            # lens centre from the board edge OPPOSITE the cable (now the lower edge)   EST, check
CAM_LENS_H = 5.0                    # lens block sticks out this far in front of the board
CAM_FOV_H, CAM_FOV_V, CAM_FOV_MARGIN = 54, 41, 3    # full angles + margin per side
CAM_ZL = 51.5                       # height of the lens face centre
CAM_GAP = 2.0                       # lens face -> inside of the face plate
CAM_U_BOT, CAM_U_TOP = -CAM_LENS_FROM_EDGE, CAMB_H - CAM_LENS_FROM_EDGE
_tc = np.radians(CAM_TILT); _sc, _cc = np.sin(_tc), np.cos(_tc)
TILT, Z_TILT = 12, 64                           # visor leans back 12 deg ("looks up"); Z_TILT = height of its lower edge (chin)
VIS_FWD = 8.3                                   # chin sticks out this far in front of the jaw, so the visor TOP stays at the jaw plane
                                                # (keeps the OLED snap fingers clear of the front-left screw post)
OLED_W_C, OLED_WIN_W, OLED_WIN_H = 21, 32, 16   # screen window centre ALONG the visor (test fit: screen sat ~3.5 mm higher; active area 29.4 x 14.7)
MOD_W_C = 19.5                                  # board centre (screen sits a bit below centre, pins on top edge)
OLED_PCB_W, OLED_PCB_H, OLED_PCB_T = 36.0, 34.0, 3.2   # pocket size that fits the real board (33 x 33 x 3) perfectly in the test print - keep
# USB mic plugged straight into a Pi USB-A port, sticking out of a window in the side wall.
# Pi 4 and Pi 5 both have a USB-A stack ~1 mm from the board's centre line, so y = 0 fits either way round.
# z: Pi board top ~52, upper USB-A port centre ~12.5 above it. Window passes the mic body (~19 wide).
MIC = dict(side=-1, y=0.0, z=64.5, w=22, h=12)  # side: +1 = viewer's right, -1 = viewer's left (= robot's right, USB/LAN side)
                                                # on the left wall it merges with the SWITCH slot into one opening
# openings in the carapace
USB = dict(x=(-16+HOLE_X0,-1+HOLE_X0), z=(61,77))   # rear, USB-C 24 mm from HAT left edge (N); moves with the HAT
SWITCH = dict(y=(-6,14), z=(61,77))             # left side, switch 25 mm from HAT rear edge (O)

# ---------------- grid ----------------
xs = np.arange(-CAR_XL-3, CAR_XR+3+RES, RES, dtype=np.float32)
ys = np.arange(-58, CAR_YB+3+RES, RES, dtype=np.float32)
zs = np.arange(-2, TOP_Z+4+RES, RES, dtype=np.float32)
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

U = np.minimum; I = np.maximum
def sub(a, b): return np.maximum(a, -b)
def box(x0,x1,y0,y1,z0,z1):
    return I(I(I(x0-X, X-x1), I(y0-Y, Y-y1)), I(z0-Z, Z-z1))
def cyl_y(cx, cz, r, y0, y1):
    return I(np.sqrt((X-cx)**2+(Z-cz)**2)-r, I(y0-Y, Y-y1))
def cyl_z(cx, cy, r, z0, z1):
    return I(np.sqrt((X-cx)**2+(Y-cy)**2)-r, I(z0-Z, Z-z1))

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
def to_print(v):
    pv = v.copy(); pv[:,2] = TOP_Z - pv[:,2]; pv[:,1] = -pv[:,1]
    return pv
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
    for sx, cx in ((-1, CAR_XL), (1, CAR_XR)):
        pl.append((sx,0,0,cx))
        pl.append((sx,0,1, cx+TOP_Z-CHAMF_TOP))                    # top side chamfer
        for sy, cy in ((-1, CAR_YF), (1, CAR_YB)):
            pl.append((sx,sy,0, cx+cy-CHAMF_V))                     # vertical corner chamfer
    for sy, cy in ((-1, CAR_YF), (1, CAR_YB)):
        pl.append((0,sy,0,cy))
        pl.append((0,sy,1, cy+TOP_Z-CHAMF_TOP))
    pl.append((0,0,1,TOP_Z))
    return pl

print("grid", X.shape, "res", RES)
pl = carapace_planes()
car_out = I(planes_sdf(pl), CAR_ZBOT - Z)
TEST_WALL = 1.2    # 0.85 (2 lines) saved only 2 min but is flimsy
if TEST:   # thin vertical walls, thinned from the OUTSIDE (inner fit unchanged; top stays flat on the bed)
    car_out = I(car_out, planes_sdf([p for p in pl if p[2] == 0], off=WALL - TEST_WALL))
car_in  = planes_sdf(pl, off=WALL)                                   # open at the bottom

Pxz = poly2d_sdf(X[:,0,:], Z[:,0,:], FACE_PROFILE)[:,None,:]
t = np.radians(TILT); st, ct = np.float32(np.sin(t)), np.float32(np.cos(t))
VIS_Y = FACE_Y - VIS_FWD          # visor origin (chin edge)
ry, rz = Y - VIS_Y, Z - Z_TILT
W = ry*st + rz*ct                 # coordinate up along the tilted visor
N = -ry*ct + rz*st                # distance in front of the tilted visor plane
A = FACE_Y - Y                    # distance in front of the vertical lower face
del ry, rz
# face seen from the side: the tilted face plate (N) from the top down to FACE_ZL, then a 45 deg chin back down to the jaw
# plane (its inside faces up on the robot = down in the upside-down print, so it must not be flatter than 45 deg),
# then the short vertical jaw (A) over the ultrasonic sensor.
CHIN_Y = VIS_Y - (Z_TILT - FACE_ZL) * float(st) / float(ct)      # front lower edge of the face plate
CHIN_K = CHIN_Y + FACE_ZL                                         # chin plane: y + z = CHIN_K
JAW_TOP = CHIN_K - FACE_Y                                         # where the chin meets the jaw plane
CHIN = (CHIN_K - (Y + Z)) / np.sqrt(2)                            # positive in front of the chin
def face_sdf(o):                                  # <= 0 behind the face surface offset by o (o = FACE_T: inner surface)
    return U(I(A + o, Z - (JAW_TOP + 0.5)), I(N + o, CHIN + o))
# camera: lens face CAM_GAP behind the inside of the face plate, at height CAM_ZL
_ry = (FACE_T + CAM_GAP + (CAM_ZL - Z_TILT)*float(st)) / float(ct)     # N = -(FACE_T + CAM_GAP) at the lens face
CAM_LY = VIS_Y + _ry
CAM_CY, CAM_CZ = CAM_LY + CAM_LENS_H*_cc, CAM_ZL - CAM_LENS_H*_sc         # lens centre on the board front
def cam_frame(Xg, Yg, Zg):          # -> (x, u, n) relative to the lens centre on the board front
    ry, rz = Yg - CAM_CY, Zg - CAM_CZ
    return Xg, ry*_sc + rz*_cc, -ry*_cc + rz*_sc
def cam_view(Xg, Yg, Zg):           # <= 0 inside the camera's view cone (from the lens face), with margin
    x, u, n = cam_frame(Xg, Yg, Zg); n = n - CAM_LENS_H
    th, tv = np.tan(np.radians(CAM_FOV_H/2 + CAM_FOV_MARGIN)), np.tan(np.radians(CAM_FOV_V/2 + CAM_FOV_MARGIN))
    return I(I(np.abs(x) - (1.8 + n*th), np.abs(u) - (1.8 + n*tv)), -n - 0.5)
def box_t(x0,x1,w0,w1,n0,n1):     # box in visor coordinates
    return I(I(I(x0-X, X-x1), I(w0-W, W-w1)), I(n0-N, N-n1))
def box_f(x0,x1,z0,z1,n0,n1):     # box in lower-face coordinates (n = in front of face)
    return I(I(I(x0-X, X-x1), I(z0-Z, Z-z1)), I(n0-A, A-n1))
F0, F1 = face_sdf(0), face_sdf(FACE_T)
car_out = I(car_out, -I(Pxz, -F0))           # nothing of the top section may stick out in front of the face/visor
car_in  = I(car_in, -I(Pxz, -F1))            # ...and its hollow must not eat into the face/visor plate
head_out = I(I(Pxz, F0), Y - HEAD_BACK)
head_in  = I(I(Pxz + FACE_T, F1), Y - (HEAD_BACK + 4))
del F0, F1, CHIN
open_bottom = I(FACE_Y + FACE_T - Y, Z - CAR_ZBOT)

solid = U(car_out, head_out)
cavity = U(U(car_in, head_in), open_bottom)
body = sub(solid, cavity)
del car_out, car_in, head_out, head_in, open_bottom, solid, cavity

# ---- additive details ----
for sx in (-1,1):
    for sy in (-1,1):
        body = U(body, I(cyl_z(HOLE_X0+sx*HOLE_DX, sy*HOLE_DY, 4.2, STANDOFF_TOP, TOP_Z-1), planes_sdf(pl)))   # clipped to the outer skin
# SHIELD MASK: one raised plate holding the eyes (screen) and the grille mouth, wide at the eyes, tapering to the chin.
# Outline in (x, z) front view, converted to visor coordinates (x, W).
def zw(z): return (z - Z_TILT) / float(ct)
MASK = [(-28, zw(94.3)), (28, zw(94.3)), (30, zw(84)), (27, zw(66)), (20, zw(47)), (12, zw(41)),
        (-12, zw(41)), (-20, zw(47)), (-27, zw(66)), (-30, zw(84))]
MASK_T = 1.8
mask2d = poly2d_sdf(X, W, MASK)
if not TEST: body = U(body, I(mask2d, I(-0.5-N, N-MASK_T)))   # test print: no decoration
# brow ridge over the visor (45 deg top so it prints without support)
_bk = (Z_TILT + 35.5*float(ct)) - (VIS_Y + 35.5*float(st))       # top falls 45 deg (world) towards the front
brow = I(I(I(-28-X, X-28), I(31-W, (Z - Y) - _bk)), I(-0.5-N, N-4.5))
if not TEST: body = U(body, brow)
# OLED mount (behind the visor). Insert: bottom edge first, down behind the two bottom lips onto the stops,
# then push the top edge forward until the two corner snap fingers click in behind the board.
# The pins (top edge, centre, pointing back) stay clear of the fingers (corners only).
rn0, rn1 = -(FACE_T+OLED_PCB_T+1.2), -FACE_T+0.9
hw, hh = OLED_PCB_W/2+0.4, OLED_PCB_H/2+0.4          # pocket half size (0.4 play)
lo, hi = MOD_W_C-hh, MOD_W_C+hh                       # pocket bottom / top along the visor
nb = -(FACE_T+OLED_PCB_T+0.2)                         # retaining faces: 0.2 behind the board's back
SNAP = 1.2                                            # how far the lips reach over the board edge (pocket edge -> inwards)
def sxr(sx, a, b): return (min(sx*a, sx*b), max(sx*a, sx*b))
for sx in (-1,1):
    clip = Pxz + FACE_T - 0.3
    body = U(body, I(box_t(*sxr(sx, hw, hw+1.4), lo, hi-11.5, rn0, rn1), clip))                 # side rail, lower part
    body = U(body, box_t(sx*15-3, sx*15+3, lo-1.4, lo, rn0, rn1))                              # bottom stop
    lip = I(box_t(*sxr(sx, 14, hw+1.4), lo-1.4, lo+3.5, nb-1.2, nb), (14 + I(W-lo, 0)) - np.abs(X))
    body = U(body, I(lip, clip))                                                               # lip behind the bottom edge (45 deg top)
    base = I(I(box_t(*sxr(sx, 15, hw+1.2), hi+0.3, hi+8.5, nb-1.2, rn1), (-N) + W - (hi + 8.5 + 1.6)), Z - (TOP_Z - 1))
    body = U(body, I(base, clip))                                                              # top stop + finger root (45 deg gusset)
    finger = box_t(*sxr(sx, hw, hw+1.2), hi-10, hi+3, nb-1.2, -(FACE_T+0.6))                   # free finger, 0.6 slot to the visor
    ext = U(U(N - (nb-1.2), (hi-6) - W), SNAP)                                                 # lip: ramp from the back + 45 deg top
    hook = I(box_t(*sxr(sx, hw-SNAP, hw), hi-10, hi-6, nb-1.2, nb), (hw - ext) - np.abs(X))
    body = U(body, I(U(finger, hook), clip))
del lip, base, finger, hook, ext, clip
# camera grooves: two ribs on the inside of the face plate; the board slides down along u (from inside the head) and
# rests on the groove ends. Ribs are capped at 45 deg (z + y) so they print without support upside down.
cx_, cu_, cn_ = cam_frame(X, Y, Z)
cap = (CAM_CY + 6*_sc) + (CAM_CZ + 6*_cc)                          # 45 deg cap through the board front at u = 6
for sx in (-1,1):
    rib = I(I(np.abs(X) - 15.0, 11.6 - np.abs(X)), I(I(CAM_U_BOT - 1.5 - cu_, -cn_ - 2.3), N + FACE_T - 0.3))
    rib = I(rib, (Z + Y) - cap)
    rib = I(rib, sx*X)                                                 # this side only
    groove = I(I(12.8 - np.abs(X), I(-cn_ - (CAMB_T + 0.15), cn_ - 0.15)), (CAM_U_BOT - 0.3) - cu_)
    body = U(body, sub(rib, groove))
del rib, groove
# grille slats inside the recessed mouth band (re-added after the recess is cut)
slats = None
for k in np.arange(25, FACE_ZL - 2, 4.0):
    sl = box_f(-(JAW_X-2), JAW_X-2, k, k+1.4, -1.9, 0.05)
    slats = sl if slats is None else U(slats, sl)

# ---- cut-outs ----
cut = box_t(-OLED_WIN_W/2, OLED_WIN_W/2, OLED_W_C-OLED_WIN_H/2, OLED_W_C+OLED_WIN_H/2, -FACE_T-0.6, 6)
cut = U(cut, box_t(-OLED_WIN_W/2-1.5, OLED_WIN_W/2+1.5, OLED_W_C-OLED_WIN_H/2-1.5, OLED_W_C+OLED_WIN_H/2+1.5, 1.0, 6))  # stepped bezel
_wl = OLED_W_C - OLED_WIN_H/2                                   # window sill: bevel 45 deg (world) down to the front
_y0, _z0 = VIS_Y + _wl*float(st) + FACE_T*float(ct), Z_TILT + _wl*float(ct) - FACE_T*float(st)   # sill, back edge
cut = U(cut, I(box_t(-OLED_WIN_W/2, OLED_WIN_W/2, _wl - 8, _wl + 1, -FACE_T - 0.6, 6), (_z0 - _y0) - (Z - Y)))
band = box_f(-(JAW_X-2), JAW_X-2, 24, FACE_ZL-1.5, -1.2, 4)          # recessed grille band on the jaw ("neck")
# (v12: no grille on the jaw any more - the chin covers it; the mouth grille is on the mask)
cut = U(cut, cam_view(X, Y, Z))                                   # camera window: exactly the (tilted) view cone
del cx_, cu_, cn_
if not TEST:
    lens_w = zw(CAM_ZL) + 0.0
    mouth = None
    for zk in np.arange(44.0, 63.0, 3.0):                             # grille mouth: horizontal slots in the mask
        sl_ = box_t(-15, 15, zw(zk), zw(zk) + 1.6, MASK_T - 1.0, 6)
        mouth = sl_ if mouth is None else U(mouth, sl_)
    mouth = I(mouth, mask2d + 1.5)
    cut = U(cut, mouth)
    cut = U(cut, box_t(-6.5, 6.5, lens_w - 6.5, lens_w + 6.5, MASK_T - 1.2, 6))   # dark lens box
    for sx in (-1, 1):                                                # cheek lines: eyes -> mouth
        p0, p1 = np.array([sx*26.0, zw(70)]), np.array([sx*19.5, zw(50)])
        d_ = p1 - p0; L_ = np.linalg.norm(d_); d_ /= L_
        along = (X - p0[0])*d_[0] + (W - p0[1])*d_[1]
        perp = np.abs(-(X - p0[0])*d_[1] + (W - p0[1])*d_[0])
        cut = U(cut, I(I(perp - 0.6, I(-along, along - L_)), MASK_T - 0.8 - N))
    del mouth, sl_, along, perp
for sx in (-1,1):
    cut = U(cut, cyl_y(sx*EYE_DX, EYE_Z, EYE_R, FACE_Y-6, FACE_Y+FACE_T+1))
    cut = U(cut, box(min(sx*EYE_DX, sx*30), max(sx*EYE_DX, sx*30), FACE_Y-6, FACE_Y+FACE_T+1, EYE_Z-EYE_R, EYE_Z+EYE_R))
for sx in (-1,1):
    for sy in (-1,1):
        cut = U(cut, cyl_z(HOLE_X0+sx*HOLE_DX, sy*HOLE_DY, 1.45, STANDOFF_TOP-1, TOP_Z+2))
        cut = U(cut, cyl_z(HOLE_X0+sx*HOLE_DX, sy*HOLE_DY, 2.7, SCREW_SEAT, TOP_Z+2))   # head counterbore
for vy in np.arange(-8, 10, 5):
    for sx in (-1,1):
        cut = U(cut, box(min(sx*9, sx*24), max(sx*9, sx*24), vy-1, vy+1, TOP_Z-WALL-1, TOP_Z+2))
cut = U(cut, box(USB['x'][0], USB['x'][1], CAR_YB-WALL-2, CAR_YB+2, *USB['z']))
cut = U(cut, box(-CAR_XL-2, -CAR_XL+WALL+2, *SWITCH['y'], *SWITCH['z']))
for sx, cx in ((-1, CAR_XL), (1, CAR_XR)):
    cut = U(cut, box(sx*cx-0.7, sx*cx+0.7, -18, -17, CAR_ZBOT+4, 84))
cut = U(cut, box(-0.5, 0.5, -26, 12, TOP_Z-0.7, TOP_Z+1))
MIC_X = CAR_XR if MIC['side'] > 0 else CAR_XL
mx0, mx1 = sorted((MIC['side']*(MIC_X-WALL-2), MIC['side']*(MIC_X+2)))
cut = U(cut, box(mx0, mx1, MIC['y']-MIC['w']/2, MIC['y']+MIC['w']/2, MIC['z']-MIC['h']/2, MIC['z']+MIC['h']/2))

for sx in (-1,1):
    for sy in (-1,1):
        cut = U(cut, cyl_z(HOLE_X0+sx*HOLE_DX, sy*HOLE_DY, 3.3, HAT_TOP-1, STANDOFF_TOP))   # standoff clearance
body = sub(body, cut); del cut

if TEST:
    # keep every fit-relevant edge (outline, face, posts, OLED rails), open the big flat areas.
    # Window tops/bottoms are 45 deg, so it still prints upside down without supports.
    # octagons: 45 deg corners, short flat edges that the printer bridges (<= ~36 mm)
    def octa(du, dv, a, h, c): return I(I(np.abs(du) - a, np.abs(dv) - h), np.abs(du) + np.abs(dv) - (a + h - c))
    zc = (CAR_ZBOT + TOP_Z - CHAMF_TOP) / 2; hb = (TOP_Z - CHAMF_TOP - CAR_ZBOT) / 2 - 4   # 4 mm frame top + bottom
    yc = (CAR_YB - CAR_YF) / 2; fy = (CAR_YF + CAR_YB) / 2 - CHAMF_V      # flat part of the side walls
    xc = (CAR_XR - CAR_XL) / 2; fx = (CAR_XL + CAR_XR) / 2 - CHAMF_V      # flat part of the rear wall
    win = None
    for sx, cx in ((-1, CAR_XL), (1, CAR_XR)):            # side walls
        w = I(octa(Y - yc, Z - zc, fy - 3, hb, 22), I(cx - WALL - 1.5 - sx*X, sx*X - (cx + 1)))
        win = w if win is None else U(win, w)
    win = U(win, I(octa(X - xc, Z - zc, fx - 3, hb, 30), I(CAR_YB - WALL - 1.5 - Y, Y - (CAR_YB + 1))))   # rear wall
    win = U(win, box(-(CAR_XL - CHAMF_TOP - 6), CAR_XR - CHAMF_TOP - 6, -HOLE_DY + 5, HOLE_DY - 5,
                     TOP_Z - WALL - 1, TOP_Z + 1))                                          # top, between the post rows
    for sx, cx in ((-1, CAR_XL), (1, CAR_XR)):            # front panels beside the face
        x0, x1 = 38, cx - CHAMF_V - 4
        if x1 - x0 > 6:
            fw = I(octa(X - sx*(x0+x1)/2, Z - zc, (x1-x0)/2, hb, (x1-x0)/2 - 1),
                   I(-(CAR_YF + 1) - Y, Y + CAR_YF - WALL - 1.5))
            win = U(win, fw)
    body = sub(body, win); del win
    np.save("occ.npy", body < 0)
    np.save("grid_origin.npy", np.array([xs[0], ys[0], zs[0], RES]))
    for f_ in ("shell_parts.npz", "occ_colour.npy"):
        if os.path.exists(f_): os.remove(f_)
    verts, faces, _, _ = marching_cubes(body, level=0.0, spacing=(RES,RES,RES))
    verts += np.array([xs[0], ys[0], zs[0]], dtype=np.float32)
    np.save("shell_verts.npy", verts); np.save("shell_faces.npy", faces)
    write_stl("picrawler_shell_test.stl", to_print(verts), faces)
    print("TEST tris", len(faces), "bbox", verts.min(0), verts.max(0))
    sys.exit()

# ---------------- colour accents (multi-material: Bambu P2S + AMS) ----------------
# Black body, yellow + white accents. Every filament swap costs purge + time on EVERY layer that holds
# more than one colour, so the accents sit in a few narrow height bands only:
#   top inlays (first ~1 mm of the print), brow ridge (z ~84-90), hazard belt + pinstripe on the lower rim (z 45-53).
INLAY_D = 1.0                                   # depth of the top-face inlays (5 layers at 0.2: opaque over black)
BELT_Z  = (CAR_ZBOT - 1, CAR_ZBOT + 5)          # hazard belt along the lower rim of the carapace
PIN_Z   = (CAR_ZBOT + 6, CAR_ZBOT + 7.2)      # white pinstripe above the belt
STRIPE  = 6.0                                   # hazard stripe period (half yellow, half black)
VISOR_ACCENT = None                             # "white"/"yellow" colours the shield mask too (+~250 multi-colour layers)

def stripes(u, period):                         # negative on half of each period, |grad| = 1
    return np.abs(np.mod(u, period) - period/2) - period/4
top_layer = (TOP_Z - INLAY_D) - Z               # negative in the top INLAY_D mm
def rect2(x0, x1, y0, y1):
    return I(I(x0-X, X-x1), I(y0-Y, Y-y1))

# top, rear: framed yellow/black hazard panel
HZ = (-21, 21, 11, 20)                          # stays clear of the screw counterbores
frame = sub(rect2(*HZ), rect2(HZ[0]+1.2, HZ[1]-1.2, HZ[2]+1.2, HZ[3]-1.2))
yellow = I(U(frame, I(rect2(*HZ), stripes((X+Y)/np.sqrt(2), STRIPE))), top_layer)
# top, front: two white chevrons pointing forward
white = None
for apex in (-26.0, -20.0):
    chev = I(np.abs((Y - apex) - np.abs(X))/np.sqrt(2) - 1.25, np.abs(X) - 9)
    white = chev if white is None else U(white, chev)
white = I(white, top_layer)
# brow ridge
yellow = U(yellow, brow)
# hazard belt: diagonal stripes running round the octagonal carapace (s = distance along the perimeter)
nrm = [(np.cos(a), np.sin(a)) for a in np.radians(np.arange(0, 360, 45))]
q2 = np.sqrt(2)                                 # +y = rear
off = [CAR_XR, (CAR_XR+CAR_YB-CHAMF_V)/q2, CAR_YB, (CAR_XL+CAR_YB-CHAMF_V)/q2,
       CAR_XL, (CAR_XL+CAR_YF-CHAMF_V)/q2, CAR_YF, (CAR_XR+CAR_YF-CHAMF_V)/q2]
def meet(i, j):
    return np.linalg.solve(np.array([nrm[i], nrm[j]]), np.array([off[i], off[j]]))
vtx = [meet(k-1, k) for k in range(8)]          # start vertex of edge k (CCW)
elen = [np.linalg.norm(vtx[(k+1) % 8] - vtx[k]) for k in range(8)]
s0 = np.concatenate([[0], np.cumsum(elen)[:-1]])
px, py = X[:, :, 0], Y[:, :, 0]
edge = np.argmax([nx*px + ny*py - d for (nx, ny), d in zip(nrm, off)], axis=0)
s = np.zeros_like(px)
for k in range(8):
    m = edge == k
    s[m] = s0[k] + (px[m]-vtx[k][0])*(-nrm[k][1]) + (py[m]-vtx[k][1])*nrm[k][0]
period = sum(elen) / round(sum(elen) / STRIPE)  # whole number of stripes -> no seam
belt = I(I(BELT_Z[0]-Z, Z-BELT_Z[1]), (FACE_Y + FACE_T + 1) - Y)   # not on the face plate
belt = I(belt, -(planes_sdf(pl) + 3.0))                              # outer 3 mm of the wall only
yellow = U(yellow, I(belt, stripes((s[:, :, None] + Z)/np.sqrt(2), period)))
rim = I(-(planes_sdf(pl) + 3.0), (FACE_Y + FACE_T + 1) - Y)
white = U(white, I(rim, I(PIN_Z[0]-Z, Z-PIN_Z[1])))                  # white pinstripe above the belt
del px, py, edge, s, belt, rim, top_layer
if VISOR_ACCENT:
    vis = I(mask2d, I(-0.5-N, N-MASK_T))
    if VISOR_ACCENT == "white": white = U(white, vis)
    else: yellow = U(yellow, vis)
del W, N, A, mask2d, brow
yellow = sub(yellow, white)                     # colours must not overlap
parts = {"black": sub(body, U(yellow, white)), "yellow": I(body, yellow), "white": I(body, white)}
del yellow, white
COLOURS = {"black": "#161616", "yellow": "#F4C300", "white": "#F2F2F2"}
AMS_SLOT = {"white": 1, "black": 2, "yellow": 3}   # owner's AMS (Bambu Studio screenshot 11 Dec)

np.save("occ.npy", body < 0)          # occupancy grid, used by tools/check_print.py and tools/render_mounted.py
np.save("grid_origin.npy", np.array([xs[0], ys[0], zs[0], RES]))
np.save("occ_colour.npy", np.select([parts["yellow"] < 0, parts["white"] < 0], [2, 3], 1).astype(np.uint8) * (body < 0))
origin = np.array([xs[0], ys[0], zs[0]], dtype=np.float32)
def mesh(field):
    v, f, _, _ = marching_cubes(field, level=0.0, spacing=(RES,RES,RES))
    return v + origin, f
print("marching cubes ...")
verts, faces = mesh(body)
np.save("shell_verts.npy", verts); np.save("shell_faces.npy", faces)
meshes = {}
for name, field in parts.items():
    meshes[name] = mesh(field)
    print("  %-6s tris %d" % (name, len(meshes[name][1])))
np.savez("shell_parts.npz", **{f"{n}_{k}": a for n, (v, f) in meshes.items() for k, a in (("v", v), ("f", f))})

def write_3mf(path, parts):
    """Bambu Studio / OrcaSlicer 3MF (same layout Bambu Studio writes): one object, one part per colour,
    each part -> its AMS slot (AMS_SLOT). No printer/filament settings inside: the slicer keeps its current presets."""
    import zipfile
    ns = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
          'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
          'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p"')
    head = '<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" ' + ns + '>\n'
    objs, comps, cfg = [], [], []
    for i, (name, (v, f)) in enumerate(parts.items(), 1):
        vx = "\n".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(p) for p in v)
        tr = "\n".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t) for t in f)
        objs.append(f'<object id="{i}" type="model"><mesh><vertices>\n{vx}\n</vertices><triangles>\n{tr}\n</triangles></mesh></object>')
        comps.append(f'<component p:path="/3D/Objects/shell.model" objectid="{i}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>')
        cfg.append(f'<part id="{i}" subtype="normal_part"><metadata key="name" value="{name}"/>'
                   f'<metadata key="extruder" value="{AMS_SLOT[name]}"/></part>')
    oid = len(parts) + 1
    objects = (head + '<metadata name="BambuStudio:3mfVersion">1</metadata>\n<resources>\n'
               + "\n".join(objs) + '\n</resources>\n</model>\n')
    model = (head + '<metadata name="Application">BambuStudio-02.09.02.62</metadata>\n'
             '<metadata name="BambuStudio:3mfVersion">1</metadata>\n<metadata name="Title">PiCrawler shell</metadata>\n'
             f'<resources>\n<object id="{oid}" type="model"><components>' + "".join(comps) + '</components></object>\n'
             f'</resources>\n<build><item objectid="{oid}" transform="1 0 0 0 1 0 0 0 1 128 128 0" printable="1"/></build>\n</model>\n')
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                f'<object id="{oid}"><metadata key="name" value="picrawler_shell"/><metadata key="extruder" value="{AMS_SLOT["black"]}"/>'
                + "".join(cfg) + '</object>\n'
                '<plate><metadata key="plater_id" value="1"/><metadata key="plater_name" value=""/><metadata key="locked" value="false"/>'
                f'<model_instance><metadata key="object_id" value="{oid}"/><metadata key="instance_id" value="0"/>'
                '<metadata key="identify_id" value="1"/></model_instance></plate>\n</config>\n')
    rel = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
           '<Relationship Target="{}" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>\n')
    ct = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>\n')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rel.format("/3D/3dmodel.model"))
        z.writestr("3D/_rels/3dmodel.model.rels", rel.format("/3D/Objects/shell.model"))
        z.writestr("3D/3dmodel.model", model); z.writestr("3D/Objects/shell.model", objects)
        z.writestr("Metadata/model_settings.config", settings)

write_stl("picrawler_shell.stl", to_print(verts), faces)                 # single colour
for name, (v, f) in meshes.items():
    write_stl(f"picrawler_shell_{name}.stl", to_print(v), f)
write_3mf("picrawler_shell.3mf", {n: (to_print(v), f) for n, (v, f) in meshes.items()})
print("tris", len(faces), "bbox", verts.min(0), verts.max(0))
