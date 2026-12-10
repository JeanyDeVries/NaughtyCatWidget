"""Poses that are not on the sheet, made by bending the drawings that are.

  extra_run()   two in-between running poses
  roll_tweens() rolling over, with the head turning as one piece
  look_grid()   head and eyes looking in every direction (sitting / lying)

All coordinates are canvas pixels."""
import cv2
import numpy as np

from gait import _mask, _over, _swing
from morph import tweens

def _seal(p, r, where):
    """Fill the hairline gaps between the parts."""
    a = (p[..., 3] > 0.5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    closed = cv2.morphologyEx(a, cv2.MORPH_CLOSE, k)
    gap = (p[..., 3] < 0.95) & (cv2.erode(closed, np.ones((3, 3), np.uint8)) > 0)
    gap &= where
    solid = p * (p[..., 3:4] > 0.95)
    blur = cv2.GaussianBlur(solid, (0, 0), 2.2)
    fill = blur / np.maximum(blur[..., 3:4], 1e-3)
    out = p.copy()
    out[gap] = fill[gap]
    return out


# ----------------------------------------------------------------- running
# polygon, hip y, how far the foot moves (px), how far it lifts, near side?, body kept above y
RUN_A = (3, 3.0, [                         # stretched -> gathered
    ([(43, 105), (52, 101), (66, 102), (64, 108), (53, 112), (52, 122), (42, 122)], 100, 15, 2, False, 0),
    ([(101, 100), (107, 96), (126, 107), (124, 113), (116, 112), (106, 104)], 95, -15, -3, False, 0),
    ([(34, 97), (42, 100), (40, 106), (34, 114), (28, 118), (22, 114)], 90, 18, 2, True, 101),
    ([(90, 107), (98, 102), (106, 102), (117, 113), (113, 119), (105, 118)], 97, -13, 0, True, 103)])
RUN_B = (1, 1.5, [                         # gathered -> stretched
    ([(40, 104), (50, 101), (60, 101), (58, 106), (48, 112), (46, 121), (35, 121), (37, 110)], 99, 13, 0, False, 0),
    ([(97, 104), (105, 98), (122, 108), (121, 115), (108, 111)], 96, -9, 2, False, 0),
    ([(28, 94), (36, 94), (39, 104), (32, 107), (26, 114), (17, 113), (18, 106)], 88, 17, -2, True, 101),
    ([(84, 108), (90, 104), (98, 102), (112, 116), (110, 123), (101, 122)], 98, -7, 3, True, 103)])


def _run_pose(keys, spec):
    idx, arch, legs = spec
    key = keys[idx]
    hw = key.shape[:2]
    body, layers = key.copy(), []
    for poly, hip, dx, lift, near, keep in legs:
        m = _mask(poly, hw)
        layers.append((_swing(key * m[..., None], hip, dx, lift), near))
        cut = cv2.dilate(m, np.ones((5, 5), np.uint8))       # take the outline along
        if keep:
            cut[:keep, 42:100] = 0                           # thigh and shoulder stay
        body *= (1 - cut)[..., None]
    out = np.zeros_like(key)
    for layer, near in layers:
        if not near:
            out = _over(out, layer)
    out = _over(out, body)
    for layer, near in layers:
        if near:
            out = _over(out, layer)
    out = _seal(out, 2, np.arange(hw[0])[:, None] < 106)
    gx, gy = np.meshgrid(np.arange(hw[1], dtype=np.float32), np.arange(hw[0], dtype=np.float32))
    up = arch * np.exp(-((gx - 62) / 22) ** 2)      # a rounder back
    return cv2.remap(out, gx, (gy + up).astype(np.float32), cv2.INTER_LINEAR)


def extra_run(keys):
    return [_run_pose(keys, RUN_A), _run_pose(keys, RUN_B)]


# ----------------------------------------------------------------- rolling
# outline of the head, and its landmarks: left ear tip, right ear tip, nose
HEADS = {
    4: ([(86, 62), (87, 53), (95, 53), (104, 64), (111, 56), (123, 54), (123, 86), (116, 93), (104, 98), (93, 92), (86, 82)],
        [(92, 57), (118, 57), (110, 86)]),
    5: ([(91, 87), (102, 82), (112, 70), (118, 70), (119, 86), (124, 96), (132, 98), (128, 105), (119, 109), (112, 114), (98, 114), (91, 103)],
        [(110, 73), (127, 100), (97, 104)]),
    6: ([(93, 86), (92, 78), (99, 71), (107, 57), (114, 59), (113, 75), (119, 78), (135, 75), (135, 86), (122, 97), (112, 102), (103, 101), (96, 94)],
        [(108, 61), (130, 80), (97, 86)]),
}


def _similarity(src, dst):
    m, _ = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst), method=cv2.LMEDS)
    return m


def roll_tweens(a, b, ia, ib, n):
    (pa, la), (pb, lb) = HEADS[ia], HEADS[ib]
    hw = a.shape[:2]
    ma, mb = (cv2.GaussianBlur(_mask(p, hw), (0, 0), 0.8)[..., None] for p in (pa, pb))
    k5 = np.ones((5, 5), np.uint8)
    bodies = tweens(*(p * (1 - cv2.dilate(m[..., 0], k5))[..., None] for p, m in ((a, ma), (b, mb))), n)
    la, lb = np.float32(la), np.float32(lb)
    ca, cb = la.mean(0), lb.mean(0)

    def pose(l):
        e = l[1] - l[0]
        return np.arctan2(e[1], e[0]), np.hypot(*e)
    (ra, sa), (rb, sb) = pose(la), pose(lb)
    out = []
    for k in range(1, n + 1):
        t = k / (n + 1)
        c, r, s = (1 - t) * ca + t * cb, (1 - t) * ra + t * rb, (1 - t) * sa + t * sb

        def place(img, c0, r0, s0):
            z, w = s / s0, r - r0
            m = z * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
            m = np.c_[m, c - m @ c0]
            return cv2.warpAffine(img, np.float32(m), hw[::-1], flags=cv2.INTER_LINEAR)
        # turn both heads to the same angle first, then morph one into the other
        head = tweens(place(a * ma, ca, ra, sa), place(b * mb, cb, rb, sb), n)[k - 1]
        body = bodies[k - 1]
        size = np.ones((9, 9), np.uint8)
        neck = (cv2.dilate((head[..., 3] > 0.5).astype(np.uint8), size) > 0) \
            & (cv2.dilate((body[..., 3] > 0.5).astype(np.uint8), size) > 0)
        # between head and body only, not below the chin where the paws are
        neck &= np.arange(hw[1])[None, :] < c[0] + 4
        out.append(_seal(_over(body, head), 4, neck))
    return out


# ----------------------------------------------------------------- looking
LOOK_U, LOOK_V = 11, 9            # steps left..right and up..down
EYE = 0.8                         # size of the moving eyes compared with the drawn ones
SS = 4                            # supersampling
# pose: (centre of the head, height where the neck stops moving, eyes [(x, y, rx, ry)])
LOOKS = {"sit": ((89, 57), [(86.2, 57.8, 4.5, 3.9), (101.0, 57.8, 2.9, 3.9)]),
         "lie": ((98.5, 80.5), [(95.6, 81.4, 4.6, 3.9), (110.9, 81.4, 2.9, 3.9)])}


def _eyes(img, eyes, u, v, closed):
    """Paint the eyes on the supersampled picture."""
    h, w = img.shape[:2]
    gx, gy = np.meshgrid((np.arange(w) + 0.5) / SS - 0.5, (np.arange(h) + 0.5) / SS - 0.5)
    # wipe out the drawn eyes first: ours move
    hole = np.zeros(img.shape[:2], np.uint8)
    for x, y, rx, ry in eyes:
        cv2.ellipse(hole, (round((x + .5) * SS), round((y + .5) * SS)),
                    (round((rx + 0.3) * SS), round((ry + 0.3) * SS)), 0, 0, 360, 255, -1)
    rgb = cv2.inpaint((img[..., :3] * 255).astype(np.uint8), hole, 6, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur((hole > 0).astype(np.float32), (0, 0), 1.5)[..., None]
    img = np.concatenate([img[..., :3] * (1 - soft) + rgb / 255 * soft, img[..., 3:]], axis=-1)
    eyes = [(x, y + 0.3, rx * EYE, ry * EYE) for x, y, rx, ry in eyes]
    out = img.astype(np.float32).copy()

    def paint(d, colour):                      # d: signed distance-ish, <0 is inside
        m = np.clip(0.5 - d * SS / 2, 0, 1)[..., None].astype(np.float32)
        out[..., :3] = out[..., :3] * (1 - m) + np.float32(colour) * m * out[..., 3:4]

    def ell(x, y, rx, ry):
        return (np.hypot((gx - x) / rx, (gy - y) / ry) - 1) * min(rx, ry)

    for i, (x, y, rx, ry) in enumerate(eyes):
        if closed:
            arc = np.abs(np.hypot((gx - x) / rx, (gy - (y - 0.6)) / (ry * 0.65)) - 1) * ry * 0.65 - 0.65
            paint(np.where(gy > y - 0.3, arc, 9), (0.16, 0.13, 0.10))
            continue
        paint(ell(x, y, rx, ry), (0.14, 0.15, 0.10))
        iris = np.maximum(ell(x, y + 0.3, rx - 0.7, ry - 0.6), (y - ry * 0.55) - gy)
        paint(iris, (0.36, 0.50, 0.37))
        px = x + (rx - 1.8) * u + 0.1
        py = y + 0.3 + (ry - 1.8) * 0.9 * v
        paint(np.maximum(ell(px, py, 1.6 if i == 0 else 1.2, 2.0), ell(x, y + 0.3, rx - 0.5, ry - 0.7)), (0.05, 0.07, 0.05))
        paint(ell(px - 0.55, py - 0.8, 0.55, 0.55), (0.80, 0.88, 0.80))
    return out


def look(key, pose, u, v, closed=False):
    """u: -1 (over her shoulder) .. 1 (ahead); v: -1 (up) .. 1 (down)."""
    (cx, cy), eyes = LOOKS[pose]
    h, w = key.shape[:2]
    big = cv2.resize(key, (w * SS, h * SS), interpolation=cv2.INTER_CUBIC)
    big = _eyes(np.clip(big, 0, 1), eyes, u, v, closed)
    gx, gy = np.meshgrid((np.arange(w * SS) + 0.5) / SS - 0.5, (np.arange(h * SS) + 0.5) / SS - 0.5)

    # 1. the face slides over the head, as if the head is a ball
    fr = np.hypot((gx - cx - 2) / 17, (gy - cy - 3) / 14)
    face = np.clip(1 - fr * fr, 0, 1) ** 1.3
    fx = (3.0 if u > 0 else 5.0) * u
    fy = (4.2 if v < 0 else 2.8) * v
    # 2. the whole head tips and moves; this fades out down the neck
    hd = np.clip((cy + 27 - gy) / 15, 0, 1)
    side = np.clip((gx - (cx - 34)) / 14, 0, 1)      # leave her back alone
    hd = hd * hd * (3 - 2 * hd) * side
    ang = np.deg2rad(13 if v < 0 else 8) * v
    piv = (cx - 2, cy + 18)
    mx, my = (1.6 if u > 0 else 2.6) * u, 0.8 * v

    # inverse mapping: undo the head movement, then the face movement
    qx, qy = gx - mx - piv[0], gy - my - piv[1]
    rx = piv[0] + np.cos(ang) * qx + np.sin(ang) * qy
    ry = piv[1] - np.sin(ang) * qx + np.cos(ang) * qy
    sx, sy = gx + (rx - gx) * hd, gy + (ry - gy) * hd
    fr = np.hypot((sx - cx - 2) / 17, (sy - cy - 3) / 14)
    face = np.clip(1 - fr * fr, 0, 1) ** 1.3
    sx, sy = sx - fx * face, sy - fy * face
    res = cv2.remap(big, ((sx + 0.5) * SS - 0.5).astype(np.float32), ((sy + 0.5) * SS - 0.5).astype(np.float32),
                    cv2.INTER_LINEAR)
    return cv2.resize(res, (w, h), interpolation=cv2.INTER_AREA)


def look_grid(key, pose, closed):
    return [look(key, pose, u, v, closed) for v in np.linspace(-1, 1, LOOK_V) for u in np.linspace(-1, 1, LOOK_U)]


# ------------------------------------------------- shaking something in her mouth
SHAKE_N = 17                      # steps from one side to the other
SHAKE_POSE = ("play", 3)
SHAKE_HEAD, SHAKE_MOUTH = (105, 80), (110, 94)


def shake(key, v):
    """Head thrown to one side: v = -1 (back, over her shoulder) .. 1 (forward).
    Returns (picture, where her mouth ends up)."""
    (cx, cy), (h, w) = SHAKE_HEAD, key.shape[:2]
    big = np.clip(cv2.resize(key, (w * SS, h * SS), interpolation=cv2.INTER_CUBIC), 0, 1)
    gx, gy = np.meshgrid((np.arange(w * SS) + 0.5) / SS - 0.5, (np.arange(h * SS) + 0.5) / SS - 0.5)
    # all of the head moves; that fades out over neck and shoulders
    k = np.clip((37 - np.hypot(gx - cx, (gy - cy) * 1.05)) / 15, 0, 1)
    k = k * k * (3 - 2 * k)
    ang, mx, my = np.deg2rad(-17) * v, 5.5 * v, 1.5 * abs(v)
    px, py = cx - 6, cy + 4
    qx, qy = gx - mx - px, gy - my - py
    sx = gx + (px + np.cos(ang) * qx + np.sin(ang) * qy - gx) * k
    sy = gy + (py - np.sin(ang) * qx + np.cos(ang) * qy - gy) * k
    # and the face swings round a bit further than the head
    face = np.clip(1 - np.hypot((sx - cx - 2) / 18, (sy - cy - 3) / 16) ** 2, 0, 1) ** 1.2
    sx = sx - 3.5 * v * face
    d = np.hypot(sx - SHAKE_MOUTH[0], sy - SHAKE_MOUTH[1])
    i, j = np.unravel_index(d.argmin(), d.shape)
    res = cv2.remap(big, ((sx + 0.5) * SS - 0.5).astype(np.float32), ((sy + 0.5) * SS - 0.5).astype(np.float32),
                    cv2.INTER_LINEAR)
    return cv2.resize(res, (w, h), interpolation=cv2.INTER_AREA), (float(gx[i, j]), float(gy[i, j]))


def shake_strip(key):
    made = [shake(key, v) for v in np.linspace(-1, 1, SHAKE_N)]
    return [m[0] for m in made], [[round(c, 2) for c in m[1]] for m in made]
