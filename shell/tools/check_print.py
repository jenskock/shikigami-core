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
X0, Y0, Z0 = -52, -44, -2            # must match the grid origin in picrawler_shell.py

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

v = np.load("shell_verts.npy"); f = np.load("shell_faces.npy")
e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
_, c = np.unique(e, axis=0, return_counts=True)
t = v[f].astype(float)
vol = np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
print("non-manifold edges:", int((c != 2).sum()))
print("volume: %.1f cm3 (~%.0f g PLA)" % (vol / 1000, vol / 1000 * 1.24))
