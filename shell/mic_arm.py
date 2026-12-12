"""Mic arm for the PiCrawler shell: a flat arm stuck onto the roof that reaches out over the left edge (the mic window side)
and ends in an upright C-clip. The USB extension's cable (5 mm, stiff) is bent up from the side window and snapped into
the clip right below the socket, so the socket + mic stand upright like an antenna, away from the servos.
Shell coordinates (see picrawler_shell.py): X = right, Y = back (front = -Y), Z = up, roof top at z = ROOF_Z.
Run:  python mic_arm.py [resolution_mm]   -> mic_arm.stl (print orientation: flat side on the bed, no supports)
"""
import numpy as np, struct, sys
from skimage.measure import marching_cubes

RES = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15

# shell (from picrawler_shell.py)
ROOF_Z  = 107        # flat roof top
ROOF_XL = -49.2      # left end of the flat roof (the 3.5 mm top chamfer starts here)
WALL_XL = -52.7      # left outer wall (mic window side)

# arm
PLATE = (-48, -26, -12, 12)   # x0, x1, y0, y1: glue pad on the roof (clear of the top vents x -24..-9 and the hazard inlay)
ARM_T = 3.0                   # plate + arm thickness
ARM_W = 10.0                  # arm width (y)
RIB_H, RIB_W = 4.0, 3.0       # stiffening rib on top of the arm
OUT   = 35.0                  # clip centre: this far outside the left wall  <- adjust to where the cable stands
CLIP_Y = 0.0                  # clip centre y (window is at y = 0)
CABLE_D = 5.0                 # cable diameter
GRIP  = 0.2                   # clip bore = CABLE_D - GRIP (light squeeze)
CLIP_WALL = 2.0
CLIP_H = 14.0                 # clip height above the roof plane (holds the cable upright)
OPEN  = 3.8                   # clip mouth width (cable snaps in from outside, -X)

CX = WALL_XL - OUT
R_IN = (CABLE_D - GRIP) / 2
R_OUT = R_IN + CLIP_WALL

xs = np.arange(CX - R_OUT - 2, PLATE[1] + 2, RES, dtype=np.float32)
ys = np.arange(PLATE[2] - 2, PLATE[3] + 2, RES, dtype=np.float32)
zs = np.arange(ROOF_Z - 1, ROOF_Z + CLIP_H + 1.5, RES, dtype=np.float32)
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
U = np.minimum; I = np.maximum
def box(x0, x1, y0, y1, z0, z1): return I(I(I(x0-X, X-x1), I(y0-Y, Y-y1)), I(z0-Z, Z-z1))

r = np.sqrt((X - CX)**2 + (Y - CLIP_Y)**2)
slab = I(ROOF_Z - Z, Z - (ROOF_Z + ARM_T))
plate = I(slab, I(I(PLATE[0]-X, X-PLATE[1]), I(PLATE[2]-Y, Y-PLATE[3])))
plate = I(plate, np.abs(X - (PLATE[0]+PLATE[1])/2) + np.abs(Y) - (PLATE[1]-PLATE[0])/2 - 8)   # cut the corners
arm = box(CX, PLATE[0] + 1, CLIP_Y - ARM_W/2, CLIP_Y + ARM_W/2, ROOF_Z, ROOF_Z + ARM_T)
rib = box(CX, PLATE[1] - 4, CLIP_Y - RIB_W/2, CLIP_Y + RIB_W/2, ROOF_Z, ROOF_Z + ARM_T + RIB_H)
rib = I(rib, (Z - ROOF_Z - ARM_T - RIB_H) + (X - (PLATE[1] - 4)))                # 45 deg slope at the inner end
clip = I(I(r - R_OUT, ROOF_Z - Z), Z - (ROOF_Z + CLIP_H))
body = U(U(U(plate, arm), rib), clip)
bore = r - R_IN
mouth = I(I(np.abs(Y - CLIP_Y) - OPEN/2, X - CX), I(ROOF_Z - 1 - Z, Z - (ROOF_Z + CLIP_H + 1)))
flare = I(I(np.abs(Y - CLIP_Y) - OPEN/2 - (CX - R_IN - X) * 0.8, X - (CX - R_IN + 0.3)), ROOF_Z - 1 - Z)   # lead-in
body = I(body, -U(U(bore, mouth), flare))

np.save("mic_arm_occ.npy", body < 0)
v, f, _, _ = marching_cubes(body, level=0.0, spacing=(RES, RES, RES))
v += np.array([xs[0], ys[0], zs[0]], dtype=np.float32)
np.save("mic_arm_verts.npy", v); np.save("mic_arm_faces.npy", f)

def write_stl(path, v, f):
    tri = v[f]
    n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(path, "wb") as fh:
        fh.write(b"PiCrawler mic arm".ljust(80, b" ")); fh.write(struct.pack("<I", len(f)))
        rec = np.zeros(len(f), dtype=[("n","<f4",3),("v","<f4",(3,3)),("a","<u2")]); rec["n"] = n; rec["v"] = tri
        fh.write(rec.tobytes())

pv = v.copy(); pv[:, 2] -= ROOF_Z        # print orientation = mounted orientation, underside on the bed
write_stl("mic_arm.stl", pv, f)
print("tris", len(f), "bbox", v.min(0).round(1), v.max(0).round(1))
