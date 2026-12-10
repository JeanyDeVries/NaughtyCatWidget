"""Keep generated frames as sharp as the drawings.

Bending and blending pictures softens them; next to the original drawings that
shows up as flicker between sharp and blurry."""
import cv2
import numpy as np


def _rgb(p):
    return p[..., :3] / np.maximum(p[..., 3:4], 0.02)


def sharpness(p):
    inside = cv2.erode((p[..., 3] > 0.8).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    g = (_rgb(p) @ np.float32([0.3, 0.59, 0.11])).astype(np.float32)
    dx, dy = np.diff(g, axis=1, append=g[:, -1:]), np.diff(g, axis=0, append=g[-1:])
    return float(np.sqrt((dx * dx + dy * dy)[inside].mean())) if inside.any() else 0.0


def crisp(p, target):
    """Sharpen p until it is as sharp as `target` (never soften)."""
    p = np.clip(p, 0, 1).astype(np.float32)
    if sharpness(p) >= target:
        return p
    a = p[..., 3:4]
    soft = cv2.GaussianBlur(p, (0, 0), 1.0)
    detail = np.where(a > 0.5, _rgb(p) - _rgb(soft), 0)

    def apply(k):
        return np.concatenate([np.clip(_rgb(p) + k * detail, 0, 1) * a, a], -1)
    lo, hi = 0.0, 1.6
    for _ in range(9):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if sharpness(apply(k)) < target else (lo, k)
    return apply(hi).astype(np.float32)
