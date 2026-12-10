"""Cut the green-screen sheet (8 columns x 9 rows) into RGBA key frames.

Every key shares one canvas: same x origin per cell and the same floor line,
so all poses line up and any pose can be morphed into any other."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "assets" / "spritesheet_v3.jpg"
NAMES = ["walk", "run", "sit", "lie", "play", "lick", "bite", "pet", "jump"]
CELL = 128
W, H = 140, 124          # canvas
PAD_X, FLOOR = 9, 122    # cell offset on the canvas; y of the floor line


def cut() -> dict[str, list[np.ndarray]]:
    """{animation: [premultiplied float RGBA 0..1, ...]}"""
    rgb = np.array(Image.open(SHEET).convert("RGB")).astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bg = np.array([4.0, 253.0, 2.0], np.float32)
    green = g - np.maximum(r, b)
    alpha = 1 - np.clip((green - 25) / 150, 0, 1)

    # Un-mix the green from edge pixels. Eyes are green too, but lie deep
    # inside the cat, so only pixels close to the background are corrected.
    near_bg = nd.binary_dilation(green > 120, iterations=3)
    a = np.maximum(alpha, 0.05)[..., None]
    clean = np.clip((rgb - (1 - a) * bg) / a, 0, 255)
    clean[..., 1] = np.minimum(clean[..., 1], np.maximum(clean[..., 0], clean[..., 2]))
    # ...and no magenta left over from over-correcting.
    clean[..., 0] = np.minimum(clean[..., 0], clean[..., 1] + 30)
    clean[..., 2] = np.minimum(clean[..., 2], clean[..., 1] + 8)
    rgb = np.where(near_bg[..., None], clean, rgb)

    # JPEG grain: smooth it away, but leave the lines sharp
    rgb = cv2.bilateralFilter(rgb.astype(np.float32), 5, 22, 1.3)

    lab, n = nd.label(nd.binary_dilation(green < 60, iterations=2))
    objs = nd.find_objects(lab)
    cats = []
    for i, o in enumerate(objs):
        if (lab[o] == i + 1).sum() > 1500:
            cats.append(((o[0].start + o[0].stop) / 2, o, i + 1))
    assert len(cats) == 72, f"expected 72 cats, found {len(cats)}"
    cats.sort(key=lambda c: c[0])

    out = {}
    for ri, name in enumerate(NAMES):
        row = sorted(cats[ri * 8: ri * 8 + 8], key=lambda c: c[1][1].start)
        floor = max(c[1][0].stop for c in row) - 2
        frames = []
        for col, (_, o, idx) in enumerate(row):
            assert (o[1].start + o[1].stop) // 2 // CELL == col
            canvas = np.zeros((H, W, 4), np.float32)
            y1, y2 = floor - FLOOR, floor + (H - FLOOR)
            x1 = col * CELL - PAD_X
            sy1, sx1 = max(y1, 0), max(x1, 0)
            sy2, sx2 = min(y2, rgb.shape[0]), min(x1 + W, rgb.shape[1])
            mask = (lab[sy1:sy2, sx1:sx2] == idx) * alpha[sy1:sy2, sx1:sx2]
            tgt = canvas[sy1 - y1: sy2 - y1, sx1 - x1: sx2 - x1]
            tgt[..., :3] = rgb[sy1:sy2, sx1:sx2] / 255 * mask[..., None]
            tgt[..., 3] = mask
            # green left between the paws
            low = canvas[FLOOR - 16:]
            g = low[..., 1] - np.maximum(low[..., 0], low[..., 2])
            low *= (1 - np.clip((g - 0.05) / 0.12, 0, 1))[..., None]
            frames.append(cv2.GaussianBlur(canvas, (0, 0), 0.35))
        out[name] = frames
    for i in (1, 5):                          # green shine on the paws
        p = out["jump"][i][72 if i == 5 else 98:]
        p[..., 1] = np.minimum(p[..., 1], np.maximum(p[..., 0], p[..., 2]))
    out["jump"][5] = _clean_mouth(out["jump"][5], out["jump"][6])
    return out


def _clean_mouth(dirty, clean):
    """The hanging pose has red smears round the mouth: borrow a clean muzzle."""
    x, y, w, h = 80, 34, 30, 16                       # eyes and forehead
    ref = dirty[y:y + h, x:x + w, :3]
    best = min(((np.abs(clean[y + dy:y + dy + h, x + dx:x + dx + w, :3] - ref).mean(), dx, dy)
                for dx in range(0, 18) for dy in range(0, 16)))
    _, dx, dy = best
    m = np.zeros(dirty.shape[:2], np.float32)
    cv2.ellipse(m, (95, 56), (9, 8), 0, 0, 360, 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)[..., None]
    moved = np.roll(clean, (-dy, -dx), (0, 1))
    return dirty * (1 - m) + moved * m


def to_image(p: np.ndarray) -> Image.Image:
    a = p[..., 3:4]
    rgb = np.where(a > 0.004, p[..., :3] / np.maximum(a, 0.004), 0)
    return Image.fromarray((np.clip(np.concatenate([rgb, a], -1), 0, 1) * 255).round().astype(np.uint8), "RGBA")
