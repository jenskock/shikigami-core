"""Shaded 4-view render of the last build, coloured per filament (shell_parts.npz) -> shell_preview.png"""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb

COL = {"black": "#2a2a2c", "yellow": "#F4C300", "white": "#F2F2F2"}
P = np.load("shell_parts.npz")
parts = [(P[n + "_v"], P[n + "_f"], np.array(to_rgb(c))) for n, c in COL.items() if n + "_v" in P]

def view(ax, az, el, title):
    a, e = np.radians(az), np.radians(el)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    tris, cols = [], []
    for v, f, c in parts:
        t = (v @ Rz.T @ Rx.T)[f]          # screen x = p0, depth = p1 (into screen), screen y = p2
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        vis = n[:, 1] < 0                 # facing the camera (camera looks +y)
        sh = np.clip(-(n[vis] @ np.array([0.35, 0.75, -0.55])), 0, 1)
        tris.append(t[vis]); cols.append(c * (0.45 + 0.55 * sh[:, None]))
    t, c = np.concatenate(tris), np.concatenate(cols)
    o = np.argsort(-t[:, :, 1].mean(1))
    pc = PolyCollection(t[o][:, :, [0, 2]], facecolors=c[o], edgecolors=c[o], linewidths=0.2)
    ax.add_collection(pc); ax.autoscale(); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)

fig, axs = plt.subplots(2, 2, figsize=(11, 11))
view(axs[0, 0], 0, 0, "front"); view(axs[0, 1], 35, 20, "front-left, above")
view(axs[1, 0], 180, 15, "rear"); view(axs[1, 1], 0, 70, "top")
plt.tight_layout(); plt.savefig("shell_preview.png", dpi=110)
