"""In-between generator: deform pose A into pose B.

For a moment t we look for one motion field v such that A pushed forward by t*v
and B pulled back by (1-t)*v become the same picture (coarse to fine). Both
drawings are bent into that shape, so limbs travel instead of cross-fading."""
import cv2
import numpy as np
from scipy import ndimage as nd

import tail


def _features(p):
    return np.dstack([p[..., :3], p[..., 3] * 1.5]).astype(np.float32)


def _warp(img, gx, gy, v, s):
    return cv2.remap(img, gx + s * v[..., 0], gy + s * v[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _grid(h, w):
    return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


def field(a, b, t, v=None, levels=(8, 4, 2, 1), iters=50):
    fa, fb = _features(a), _features(b)
    h, w = a.shape[:2]
    for lv in levels:
        lh, lw = h // lv, w // lv
        if lv > 1:
            la = cv2.resize(cv2.GaussianBlur(fa, (0, 0), lv * 0.6), (lw, lh), interpolation=cv2.INTER_AREA)
            lb = cv2.resize(cv2.GaussianBlur(fb, (0, 0), lv * 0.6), (lw, lh), interpolation=cv2.INTER_AREA)
        else:
            la, lb = cv2.GaussianBlur(fa, (0, 0), 0.7), cv2.GaussianBlur(fb, (0, 0), 0.7)
        if v is None:
            v = np.zeros((lh, lw, 2), np.float32)
        elif v.shape[:2] != (lh, lw):
            k = lw / v.shape[1]
            v = cv2.resize(v, (lw, lh)) * k
        gx, gy = _grid(lh, lw)
        for _ in range(iters):
            wa, wb = _warp(la, gx, gy, v, -t), _warp(lb, gx, gy, v, 1 - t)
            d = wb - wa
            mix = (1 - t) * wb + t * wa
            dx = cv2.Sobel(mix, cv2.CV_32F, 1, 0, scale=0.125)
            dy = cv2.Sobel(mix, cv2.CV_32F, 0, 1, scale=0.125)
            den = (dx * dx + dy * dy + 0.25 * d * d).sum(-1) + 1e-3
            step = np.dstack([-(d * dx).sum(-1) / den, -(d * dy).sum(-1) / den])
            step = np.clip(step, -1, 1)
            v = cv2.GaussianBlur(v + cv2.GaussianBlur(step, (0, 0), 1.8), (0, 0), 0.8)
    return v


def _parts(a, b, t, v):
    gx, gy = _grid(*a.shape[:2])
    return _warp(a, gx, gy, v, -t), _warp(b, gx, gy, v, 1 - t)


def _sharp_parts(a, b, t, v):
    gx, gy = _grid(*a.shape[:2])
    return [np.clip(cv2.remap(p, gx + s * v[..., 0], gy + s * v[..., 1], cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0, 1) for p, s in ((a, -t), (b, 1 - t))]


def _plain_difference(a, b):
    """How badly A and B can be morphed into each other (0 = perfectly)."""
    v = field(a, b, 0.5, levels=(8, 4, 2), iters=30)
    v = cv2.resize(v, a.shape[1::-1]) * (a.shape[1] / v.shape[1])
    wa, wb = _parts(a, b, 0.5, v)
    area = (a[..., 3].sum() + b[..., 3].sum()) / 2
    err = np.abs(wa - wb).sum() / area
    motion = (np.hypot(v[..., 0], v[..., 1]) * np.maximum(wa[..., 3], wb[..., 3])).sum() / area
    return float(err + 0.03 * motion)


def _plain_tweens(a, b, n):
    mid = field(a, b, 0.5)
    out = []
    for k in range(1, n + 1):
        t = k / (n + 1)
        v = field(a, b, t, mid.copy(), levels=(2, 1), iters=25)
        wa, wb = _sharp_parts(a, b, t, v)
        aa, ab = wa[..., 3:4], wb[..., 3:4]
        # Where both agree: blend. Where they don't: switch quickly, no ghosts.
        clash = np.clip(np.abs(wa - wb).max(-1, keepdims=True) * 2, 0, 1)
        clash = nd.uniform_filter(clash, (3, 3, 1))
        w = np.clip((t - 0.5) * (1.6 + 3 * clash) + 0.5, 0, 1)
        mix = (1 - w) * wa + w * wb
        al = mix[..., 3:4]
        dis = np.abs(aa - ab)
        crisp = np.clip((al - 0.5) * 3 + 0.5, 0, 1)
        target = (1 - dis) * al + dis * crisp
        out.append(mix * np.where(al > 1e-3, target / np.maximum(al, 1e-3), 0))
    return out


def _tails(a, b):
    ta, tb = tail.find(a), tail.find(b)
    return (ta, tb) if ta and tb else None


def difference(a, b):
    t = _tails(a, b)
    if not t:
        return _plain_difference(a, b)
    return _plain_difference(tail.split(a, t[0])[0], tail.split(b, t[1])[0]) + 0.05


def tweens(a, b, n):
    t = _tails(a, b)
    if not t:
        return _plain_tweens(a, b, n)
    (ba, la), (bb, lb) = tail.split(a, t[0]), tail.split(b, t[1])
    out = []
    for k, body in enumerate(_plain_tweens(ba, bb, n), 1):
        ta = tail.swing(la, t[0][1], lb, t[1][1], k / (n + 1))
        out.append(body + ta * (1 - body[..., 3:4]))
    return out
