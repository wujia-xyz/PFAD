"""Render helpers for the failure-case figure, matching the colour scale of the qualitative figure."""
import numpy as np, struct
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.spatial import cKDTree
_PLY = {'double':'f8','float':'f4','float32':'f4','float64':'f8','uchar':'u1','uint8':'u1','int':'i4','int32':'i4','uint':'u4','uint32':'u4','short':'i2','ushort':'u2','char':'i1'}

def read_ply(path):
    data = Path(path).read_bytes()
    end = data.index(b'end_header') + len(b'end_header')
    end = data.index(b'\n', end-1) + 1
    header = data[:end].decode('ascii', 'ignore').splitlines()
    assert any('binary_little_endian' in h for h in header)
    elements = []
    for line in header:
        t = line.split()
        if not t: continue
        if t[0] == 'element': elements.append([t[1], int(t[2]), []])
        elif t[0] == 'property': elements[-1][2].append(t[1:])
    off = end; out = {}
    for name, n, props in elements:
        if all(p[0] != 'list' for p in props):
            dt = np.dtype([(p[1], '<'+_PLY[p[0]]) for p in props])
            arr = np.frombuffer(data, dtype=dt, count=n, offset=off); off += dt.itemsize*n
            out[name] = arr
        else:
            p = props[0]; ct = np.dtype('<'+_PLY[p[1]]); it = np.dtype('<'+_PLY[p[2]])
            # assume triangles: count byte then 3 indices
            rec = np.dtype([('c', ct), ('i', it, (3,))])
            arr = np.frombuffer(data, dtype=rec, count=n, offset=off)
            assert (arr['c'] == 3).all()
            off += rec.itemsize*n
            out[name] = arr['i'].astype(np.int64)
    v = out['vertex']; V = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)
    return V, out.get('face', np.zeros((0,3), np.int64))

def read_stl(path):
    b = Path(path).read_bytes()
    n = struct.unpack('<I', b[80:84])[0]
    rec = np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')])
    arr = np.frombuffer(b, dtype=rec, count=n, offset=84)
    tri = arr['v'].astype(np.float64)
    V, inv = np.unique(tri.reshape(-1,3), axis=0, return_inverse=True)
    return V, inv.reshape(-1,3)

def sample_surface(V, F, n, seed=0):
    rng = np.random.default_rng(seed)
    T = V[F]; area = 0.5*np.linalg.norm(np.cross(T[:,1]-T[:,0], T[:,2]-T[:,0]), axis=1)
    idx = rng.choice(len(F), size=n, p=area/area.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    return (1-r1)[:,None]*T[idx,0] + (r1*(1-r2))[:,None]*T[idx,1] + (r1*r2)[:,None]*T[idx,2]

def view_matrix(azim, elev):
    a, e = np.deg2rad(azim), np.deg2rad(elev)
    h = np.array([np.cos(a), np.sin(a), 0.0])
    v = np.array([-np.sin(a)*np.sin(e), np.cos(a)*np.sin(e), np.cos(e)])
    d = np.cross(h, v)
    return np.column_stack((h, v, d))

def frame_from_rays(P, dirs, flip_x=False, flip_y=False):
    """Camera looking along the mean acquisition ray; major in-plane axis horizontal."""
    d = dirs.mean(0); d /= np.linalg.norm(d)
    Q = P - P.mean(0)
    Qp = Q - np.outer(Q @ d, d)
    w, U = np.linalg.eigh(np.cov(Qp.T))
    x = U[:, -1]; x -= (x@d)*d; x /= np.linalg.norm(x)
    y = np.cross(d, x)
    if flip_x: x = -x
    if flip_y: y = -y
    # columns: screen x, screen y, depth (into the screen = along rays)
    return np.column_stack((x, y, d)), P.mean(0)

def project(X, R, c):
    return (X - c) @ R

def shade_faces(V2, F, normals_world, R, base_rgb, amb=0.42):
    d = R[:, 2]
    lam = np.abs(normals_world @ d)
    s = amb + (1-amb)*lam
    return np.clip(base_rgb * s[:, None], 0, 1)

def face_normals(V, F):
    T = V[F]; n = np.cross(T[:,1]-T[:,0], T[:,2]-T[:,0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
def rot_x(deg):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])

def nearest(src, dst_pts):
    return cKDTree(dst_pts).query(src)[0]

def canvas(lim, width_px):
    (x0, x1), (y0, y1) = lim
    aspect = (y1-y0)/(x1-x0)
    fig = plt.figure(figsize=(width_px/300, width_px/300*aspect), dpi=300)
    ax = fig.add_axes([0,0,1,1]); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.axis('off'); ax.set_aspect('equal')
    fig.patch.set_alpha(0); ax.patch.set_alpha(0)
    return fig, ax

def draw_mesh(ax, V, F, R, c, base_rgb, amb=0.45, alpha=1.0, z=1, edge=None, lw=0.0):
    v2 = project(V, R, c); n = face_normals(V, F)
    cols = shade_faces(v2, F, n, R, base_rgb if np.ndim(base_rgb) == 2 else np.tile(base_rgb, (len(F),1)), amb)
    order = np.argsort(-v2[F, 2].mean(1))
    pc = PolyCollection(v2[F[order], :2], facecolors=np.column_stack([cols[order], np.full(len(F), alpha)]),
                        edgecolors=edge if edge else 'none', linewidths=lw, zorder=z, antialiased=True)
    ax.add_collection(pc)

def draw_points(ax, P, R, c, color, s=0.4, z=2, alpha=1.0, cmap=None, vmin=0, vmax=1, order_by_depth=True):
    p2 = project(P, R, c)
    idx = np.argsort(-p2[:, 2]) if order_by_depth else np.arange(len(P))
    if cmap is not None:
        ax.scatter(p2[idx,0], p2[idx,1], c=np.asarray(color)[idx], cmap=cmap, vmin=vmin, vmax=vmax, s=s, linewidths=0, zorder=z, alpha=alpha, rasterized=True)
    else:
        if isinstance(color, str) or (np.ndim(color) == 1 and len(color) in (3, 4) and not isinstance(color[0], str)):
            col = color
        else:
            col = np.asarray(color)[idx]
        ax.scatter(p2[idx,0], p2[idx,1], c=col, s=s, linewidths=0, zorder=z, alpha=alpha, rasterized=True)

def limits(P, R, c, margin=0.04):
    p2 = project(P, R, c)
    lo = np.percentile(p2[:, :2], 0.5, axis=0); hi = np.percentile(p2[:, :2], 99.5, axis=0)
    m = margin*(hi-lo)
    return ((lo[0]-m[0], hi[0]+m[0]), (lo[1]-m[1], hi[1]+m[1]))

def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=300, transparent=True); plt.close(fig); return path
