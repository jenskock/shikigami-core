"""Printability check for the last build of picrawler_shell.py.
Run from the project folder after `python picrawler_shell.py <res>`:
    python tools/check_print.py <res>
Reports
  - floating islands: regions that start in mid-air when printed upside down (top on the bed).
    Slicers warn about these ("floating regions"). Must be 0.
  - non-manifold edges in the mesh. Must be 0.
"""
import sys
import numpy as np
from scipy import ndimage

RES = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
X0, Y0, Z0 = -55.7, -44, -2            # must match the grid origin in picrawler_shell.py (-CAR_XL-3)

occ = np.load("occ.npy")[:, :, ::-1]  # flip Z: layer 0 = original top = on the bed
zs = (Z0 + np.arange(occ.shape[2]) * RES)[::-1]
first = np.argmax(occ.any((0, 1)))
bad = []
for k in range(first + 1, occ.shape[2]):
    lab, n = ndimage.label(occ[:, :, k])
    below = ndimage.binary_dilation(occ[:, :, k - 1])
    for i in range(1, n + 1):
        m = lab == i
        if not (m & below).any():
            xi, yi = np.nonzero(m)
            bad.append((round(float(zs[k]), 1), int(m.sum()),
                        round(X0 + xi.mean() * RES, 1), round(Y0 + yi.mean() * RES, 1)))
print("floating islands:", len(bad))
for b in bad[:20]:
    print("  original z %.1f  voxels %d  at x %.1f  y %.1f" % b)

def mesh_stats(v, f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    t = v[f].astype(float)
    return int((c != 2).sum()), np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6

nm, vol = mesh_stats(np.load("shell_verts.npy"), np.load("shell_faces.npy"))
print("non-manifold edges:", nm)
print("volume: %.1f cm3 (~%.0f g PLA)" % (vol / 1000, vol / 1000 * 1.24))

# colour parts (each must be closed too) and how many layers need filament swaps
import os
if not os.path.exists("shell_parts.npz"):
    sys.exit()                        # --test build: one colour only
P = np.load("shell_parts.npz")
for n in ("black", "yellow", "white"):
    nm, vol = mesh_stats(P[n + "_v"], P[n + "_f"])
    print("  %-6s non-manifold edges %d   %.1f cm3" % (n, nm, vol / 1000))
col = np.load("occ_colour.npy")
per_layer = np.array([len(np.unique(col[:, :, k])) - 1 for k in range(col.shape[2])])   # minus empty (0)
LAYER = 0.2
for k in (2, 3):
    mm = (per_layer >= k).sum() * RES
    print("layers with >= %d colours: %.1f mm of height (~%d layers at %.1f mm)" % (k, mm, mm / LAYER, LAYER))
