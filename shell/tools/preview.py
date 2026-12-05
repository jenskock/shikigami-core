import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
v=np.load("shell_verts.npy"); f=np.load("shell_faces.npy")
def view(ax,az,el,title):
    a,e=np.radians(az),np.radians(el)
    # camera: rotate around Z by az, then tilt by el
    Rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    p=v@Rz.T@Rx.T          # screen x = p0, depth = p1 (into screen), screen y = p2
    t=p[f]; n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
    vis=n[:,1]<0           # facing camera (camera looks +y)
    L=np.array([-0.4,-0.8,0.6]); L/=np.linalg.norm(L)
    sh=np.clip(-(n@L)*-1,0,1) if False else np.clip(n@(-L*np.array([1,1,1]))*-1+0,0,1)
    sh=np.clip(-(n@np.array([0.35,0.75,-0.55])),0,1)
    t=t[vis]; sh=sh[vis]; depth=t[:,:,1].mean(1); o=np.argsort(-depth)
    cols=plt.cm.Greys(0.25+0.6*sh[o])
    pc=PolyCollection(t[o][:,:,[0,2]],facecolors=cols,edgecolors=cols,linewidths=0.2)
    ax.add_collection(pc); ax.autoscale(); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)
fig,axs=plt.subplots(2,2,figsize=(11,11))
view(axs[0,0],0,0,"front"); view(axs[0,1],35,20,"front-left, above")
view(axs[1,0],180,15,"rear"); view(axs[1,1],0,-60,"from below (inside)")
plt.tight_layout(); plt.savefig("shell_preview.png",dpi=110)
