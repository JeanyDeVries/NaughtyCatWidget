"""Build every sprite Mochi needs from assets/spritesheet_v3.jpg.

  keys.png / manifest.json   all poses, plus the "pose map"
  edges/A_B.webp             in-betweens from pose A to pose B, side by side

The pose map holds the smoothest route between any two poses: to go from asleep
to running she passes through the poses that look most alike, instead of
morphing between two drawings that have nothing in common."""
import heapq
import json
import shutil
from itertools import combinations
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from cutout import FLOOR, H, NAMES, ROOT, W, cut, to_image
from gait import walk_cycle
import rig
from crisp import crisp, sharpness
from morph import difference, tweens

OUT = ROOT / "assets" / "frames"
TWEENS = 9
_keys: list = []


_runs: set = set()       # edges inside the run
_rolls: dict = {}        # edges that are rolling over: pair of pose ids -> pair of play poses


def _init(keys, rolls, runs):
    global _keys, _rolls, _runs
    _keys, _rolls, _runs = keys, rolls, runs


def _diff(pair):
    return difference(_keys[pair[0]], _keys[pair[1]])


def tidy(p):
    """Drop stray shreds that are not attached to the cat."""
    lab, n = nd.label(nd.binary_dilation(p[..., 3] > 0.25, iterations=1))
    if n < 1:
        return p
    sizes = nd.sum(p[..., 3], lab, range(1, n + 1))
    keep = nd.binary_dilation(lab == 1 + int(np.argmax(sizes)), iterations=1)
    return p * keep[..., None]


def no_threads(p):
    a = p[..., 3] > 0.25
    thick = nd.binary_dilation(nd.binary_opening(a, np.ones((6, 6))), iterations=2)
    keep = nd.gaussian_filter((thick | ~a).astype(np.float32), 0.5)
    keep[:100] = 1
    return p * keep[..., None]


def _edge(pair):
    a, b = pair
    if pair in _rolls:
        made = rig.flop_tweens(_keys[a], _keys[b], TWEENS) if _rolls[pair] == (5, 6) else rig.roll_tweens(_keys[a], _keys[b], *_rolls[pair], TWEENS)
    else:
        made = tweens(_keys[a], _keys[b], TWEENS)
    if pair in _runs:                  # no threads left hanging between paws that let go
        made = [no_threads(f) for f in made]
    sa, sb = sharpness(_keys[a]), sharpness(_keys[b])
    strip = np.concatenate([crisp(tidy(f), sa + (sb - sa) * i / (TWEENS + 1)) for i, f in enumerate(made, 1)], axis=1)
    to_image(strip).save(OUT / "edges" / f"{a}_{b}.webp", quality=92, method=4)


def main():
    anims = cut()
    anims["walk"] = [crisp(tidy(f), sharpness(anims["walk"][3])) for f in walk_cycle(anims["walk"][3])]
    anims["run"] += [crisp(f, sharpness(anims["run"][3])) for f in rig.extra_run(anims["run"])]   # poses 8 and 9
    up = sharpness(anims["lick"][2])
    wash = [crisp(f, up) for f in rig.wash_frames(anims["lick"][2])]
    anims["lick"].append(wash[0])                    # pose 8: where washing starts and ends
    start, keys = {}, []
    for n in NAMES:
        start[n] = len(keys)
        keys += anims[n]
    N = len(keys)
    walk = range(start["walk"], start["walk"] + len(anims["walk"]))
    # enter/leave the walk only at a few moments of the cycle
    hubs = [i for i in range(N) if i not in walk or (i - walk.start) % 6 == 0]
    # In pet 2 and 3 her head tilts the other way than in every other pose;
    # passing through them makes her face swing from side to side.
    unused = {("pet", 2), ("pet", 3),
              ("lick", 1), ("lick", 3), ("lick", 5), ("lick", 6),   # odd tongue, other paw, head turned away
              ("run", 6)}                                          # smudge between the legs
    unused = {start[a] + i for a, i in unused}
    hubs = [i for i in hubs if i not in unused and i not in (start["run"] + 8, start["run"] + 9)]
    rolls = {(start["lie"], start["lie"] + 1): ("lie0", "lie1"),
             **{(start["play"] + i, start["play"] + i + 1): (i, i + 1) for i in (4, 5)}}
    # Fine to go to, strange to pass through (open mouth, mid-air, on her back, asleep).
    ends = {start[a] + i for a, ii in {"lick": range(1, 9), "bite": (2, 3, 4), "jump": range(2, 7),
                                       "play": (5, 6, 7), "sit": (4, 6), "lie": range(3, 8)}.items() for i in ii}

    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "edges").mkdir(parents=True)

    with Pool(initializer=_init, initargs=(keys, rolls, set(combinations(range(start["run"], start["run"] + 10), 2)))) as pool:
        pairs = [p for p in combinations(hubs, 2) if not (p[0] in walk and p[1] in walk)]
        cost = [dict() for _ in range(N)]
        for (a, b), d in zip(pairs, pool.map(_diff, pairs, chunksize=20)):
            cost[a][b] = cost[b][a] = d ** 3 + 0.03
        for i in walk:
            cost[i][walk.start + (i - walk.start + 1) % len(walk)] = 0.01

        # shortest routes; nxt[a][b] = the pose to go to first
        nxt = [[-1] * N for _ in range(N)]
        dist = [[0.0] * N for _ in range(N)]
        used = set()
        for s in range(N):
            best, prev, heap = {s: 0.0}, {}, [(0.0, s)]
            while heap:
                d, u = heapq.heappop(heap)
                if d > best[u] or (u in ends and u != s):
                    continue
                for v, c in cost[u].items():
                    if d + c < best.get(v, 1e9):
                        best[v], prev[v] = d + c, u
                        heapq.heappush(heap, (d + c, v))
            for t in range(N):
                if t not in best:          # an unused pose: no route
                    nxt[s][t] = t
                    dist[s][t] = 99
                    continue
                dist[s][t] = round(best[t], 3)
                u = t
                while u != s and prev[u] != s:
                    u = prev[u]
                nxt[s][t] = u
        for a in range(N):
            for b in range(N):
                u = nxt[a][b]
                if dist[a][b] < 99 and u != a and not (a in walk and u in walk):
                    used.add((min(a, u), max(a, u)))
        for n in NAMES:            # inside one animation: always directly
            if n != "walk":
                used |= {p for p in combinations(range(start[n], start[n] + len(anims[n])), 2)
                         if not unused & set(p)}
        pool.map(_edge, sorted(used), chunksize=4)

    for pose in rig.LOOKS:                 # open eyes on top, closed eyes below
        cells = [c for closed in (False, True) for c in rig.look_grid(anims[pose][0], pose, closed)]
        U = rig.LOOK_U
        rows = [np.concatenate([crisp(c, sharpness(anims[pose][0])) for c in cells[i:i + U]], axis=1)
                for i in range(0, len(cells), U)]
        to_image(np.concatenate(rows)).save(OUT / f"look_{pose}.webp", quality=92, method=4)

    cells, shake_mouth = rig.shake_strip(anims[rig.SHAKE_POSE[0]][rig.SHAKE_POSE[1]])
    pose = anims[rig.SHAKE_POSE[0]][rig.SHAKE_POSE[1]]
    cells = [crisp(c, sharpness(pose)) for c in cells]
    to_image(np.concatenate(wash, axis=1)).save(OUT / "wash.webp", quality=95, method=4)
    to_image(np.concatenate(cells, axis=1)).save(OUT / "shake.webp", quality=92, method=4)

    to_image(np.concatenate(keys, axis=1)).save(OUT / "keys.png")
    boxes = []
    for k in keys:
        ys, xs = np.nonzero(k[..., 3] > 0.3)
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
    (OUT / "manifest.json").write_text(json.dumps({
        "w": W, "h": H, "floor": FLOOR, "tweens": TWEENS, "start": start,
        "count": {n: len(anims[n]) for n in NAMES}, "boxes": boxes,
        "wash": {"pose": ["lick", 8], "lick": rig.WASH_LICK, "wipe": rig.WASH_WIPE},
        "shake": {"pose": rig.SHAKE_POSE, "mouth": shake_mouth},
        "look": [rig.LOOK_U, rig.LOOK_V], "heads": {p: v[0] for p, v in rig.LOOKS.items()}, "next": nxt, "dist": dist}))
    hops = [0] * 12
    for a in hubs:
        for b in hubs:
            n, u = 0, a
            while u != b:
                u, n = nxt[u][b], n + 1
            hops[min(n, 11)] += 1
    print(f"{N} poses, {len(used)} morphs, {len(used) * TWEENS} in-betweens; route lengths {hops}")


if __name__ == "__main__":
    main()
