"""Tail skeleton: find the tail in a pose and swing it between two poses.

Plain morphing shrivels a tail that goes from low to high. Here the tail is
lifted off as its own layer with a spine, the spine's angles are interpolated,
and the drawn tail is bent along it."""
import cv2
import numpy as np
from scipy import ndimage as nd

POINTS = 9


def _disk(r):
    k = int(np.ceil(r))
    y, x = np.mgrid[-k:k + 1, -k:k + 1]
    return x * x + y * y <= r * r


def find(p):
    """(mask, spine) of a free-hanging tail, or None when it lies against the body."""
    a = p[..., 3] > 0.5
    body = nd.binary_opening(a, _disk(8))
    lab, n = nd.label(body)
    if not n:
        return None
    body = lab == 1 + int(np.argmax(nd.sum(body, lab, range(1, n + 1))))
    near = nd.binary_dilation(body, iterations=2)
    thin = a & ~near
    lab, n = nd.label(thin)
    left = np.nonzero(body)[1].min()
    lum = p[..., :3].mean(-1) / np.maximum(p[..., 3], 0.05)
    best = None
    for i in range(1, n + 1):
        m = lab == i
        ys, xs = np.nonzero(m)
        # dark (legs are white/grey), sticking out behind her
        if m.sum() < 90 or xs.min() > left - 6 or xs.mean() > left + 12 or np.median(lum[m]) > 0.42:
            continue
        if best is None or m.sum() > best.sum():
            best = m
    if best is None:
        return None
    seed = best & nd.binary_dilation(near, iterations=2)
    if not seed.any():
        return None
    dist = np.where(seed, 0.0, np.inf)
    cur, d = seed, 0
    while True:                                  # walk away from the body, inside the tail
        nxt = nd.binary_dilation(cur, structure=None if d % 3 else np.ones((3, 3))) & best
        if (nxt == cur).all():
            break
        d += 1
        dist[nxt & ~cur] = d
        cur = nxt
    if d < 16:
        return None
    pts = []
    for q in np.linspace(0, 1, POINTS + 1):
        sel = np.isfinite(dist) & (np.abs(dist - q * d) <= d / POINTS * 0.6)
        ys, xs = np.nonzero(sel)
        pts.append((xs.mean(), ys.mean()))
    pts = np.array(pts)
    for _ in range(2):                           # smooth
        pts[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    u = np.linspace(0, seg[-1], POINTS)
    return best, np.c_[np.interp(u, seg, pts[:, 0]), np.interp(u, seg, pts[:, 1])]


def split(p, tail):
    """(cat without tail, tail layer)"""
    mask = nd.binary_dilation(tail[0], iterations=1)
    layer = nd.binary_dilation(tail[0], iterations=4) & (p[..., 3] > 0)
    return p * ~mask[..., None], p * layer[..., None]


def _between(sa, sb, t):
    da, db = np.diff(sa, axis=0), np.diff(sb, axis=0)
    ta, tb = np.unwrap(np.arctan2(da[:, 1], da[:, 0])), np.unwrap(np.arctan2(db[:, 1], db[:, 0]))
    tb = tb + 2 * np.pi * np.round((ta.mean() - tb.mean()) / (2 * np.pi))
    ang = (1 - t) * ta + t * tb
    ln = (1 - t) * np.hypot(*da.T) + t * np.hypot(*db.T)
    start = (1 - t) * sa[0] + t * sb[0]
    return np.vstack([start, start + np.cumsum(np.c_[np.cos(ang), np.sin(ang)] * ln[:, None], axis=0)])


def _dense(s, n=160):
    u, v = np.linspace(0, POINTS - 1, n), np.arange(POINTS)
    d = np.c_[np.interp(u, v, s[:, 0]), np.interp(u, v, s[:, 1])]
    for c in (0, 1):
        d[:, c] = nd.gaussian_filter1d(d[:, c], 6, mode="nearest") if n > 20 else d[:, c]
    d += s[0] - d[0]
    g = np.gradient(d, axis=0)
    return d, g / np.maximum(np.hypot(*g.T), 1e-6)[:, None]


def swing(la, sa, lb, sb, t):
    h, w = la.shape[:2]
    pm, tm = _dense(_between(sa, sb, t))
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = (gx[..., None] - pm[:, 0]) ** 2 + (gy[..., None] - pm[:, 1]) ** 2
    k = d2.argmin(-1)
    ox, oy = gx - pm[k, 0], gy - pm[k, 1]
    along = ox * tm[k, 0] + oy * tm[k, 1]
    side = -ox * tm[k, 1] + oy * tm[k, 0]
    ok = (np.abs(side) < 10) & (np.abs(along) < 10)
    out = 0
    for layer, s, weight in ((la, sa, 1 - t), (lb, sb, t)):
        ps, ts = _dense(s)
        x = ps[k, 0] + along * ts[k, 0] - side * ts[k, 1]
        y = ps[k, 1] + along * ts[k, 1] + side * ts[k, 0]
        out = out + weight * cv2.remap(layer, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
    al = out[..., 3:4]
    crisp = np.clip((al - 0.5) * 1.6 + 0.5, 0, 1)
    return out * np.where(al > 1e-3, crisp / np.maximum(al, 1e-3), 0) * ok[..., None]
