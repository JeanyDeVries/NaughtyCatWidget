"""Walk cycle made from one drawing by swinging the four legs.

In the sheet the hind legs stand still in all 8 walk frames, so no amount of
in-betweening gives a real walk. Here each leg is a layer that swings from the
hip (canvas coordinates of walk key 3)."""
import cv2
import numpy as np

FRAMES = 24
SWING = 9.0      # px a foot moves either side of neutral
STANCE = 0.6     # part of the cycle the foot is on the ground
FOOT = 121.0

# polygon, hip y, neutral shift x, phase
NEAR = [([(33, 98), (48, 98), (51, 124), (33, 124)], 98, 0, 0.0),
        ([(80, 103), (92, 103), (97, 124), (79, 124)], 101, 0, 0.25)]
FAR = [([(57, 102), (70, 102), (75, 124), (59, 124)], 100, -11, 0.5),
       ([(94, 103), (105, 98), (118, 98), (118, 124), (101, 124), (101, 109)], 99, -13, 0.75)]


def _mask(poly, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(poly, np.int32)], 255)
    return m.astype(np.float32) / 255


def _foot(ph):
    """Foot offset (dx, lift) at cycle phase 0..1; facing right."""
    ph %= 1
    if ph < STANCE:                       # planted: slides back at constant speed
        return SWING * (1 - 2 * ph / STANCE), 0.0
    k = (ph - STANCE) / (1 - STANCE)      # swing forward through the air
    e = k * k * (3 - 2 * k)
    return SWING * (2 * e - 1), 4.5 * np.sin(np.pi * k)


def _swing(layer, hip, dx, lift):
    h, w = layer.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    span = FOOT - hip
    sy = np.where(gy > hip, hip + (gy - hip) / (1 - lift / span), gy).astype(np.float32)
    t = np.clip((sy - hip) / span, 0, 1.1)
    return cv2.remap(layer, (gx - dx * t).astype(np.float32), sy, cv2.INTER_LINEAR)


def _over(dst, src):
    return src + dst * (1 - src[..., 3:4])


def walk_cycle(key: np.ndarray) -> list[np.ndarray]:
    hw = key.shape[:2]
    body = key.copy()
    near, far = [], []
    for legs, store in ((NEAR, near), (FAR, far)):
        for poly, *rest in legs:
            m = _mask(poly, hw)
            store.append((key * m[..., None], *rest))
            cut = m.copy()
            if legs is NEAR:
                cut[:107] = 0             # the thigh stays on the body
            body *= (1 - cut)[..., None]
    out = []
    for f in range(FRAMES):
        c = f / FRAMES
        frame = np.zeros_like(key)
        for layers, shade in ((far, True), (None, None), (near, False)):
            if layers is None:
                bob = 0.8 * np.sin(4 * np.pi * c)
                m = np.float32([[1, 0, 0], [0, 1, bob]])
                frame = _over(frame, cv2.warpAffine(body, m, hw[::-1]))
                continue
            for layer, hip, shift, ph in layers:
                dx, lift = _foot(c + ph)
                frame = _over(frame, _swing(layer, hip, dx + shift, lift))
        out.append(frame)
    return out
