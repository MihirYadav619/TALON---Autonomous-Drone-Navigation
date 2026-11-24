"""Paint a house number on every roof in AirSimNH (environment set-up, like real house numbers).

This is scene dressing, not information for the drone: the stack never reads the files
written here. The drone has to read the numbers from its own camera (roof_numbers.py).

Each roof gets a tiled texture: the number in red digits (for people) and an ArUco tag that
encodes it (for the drone's camera), see realtime_citynav/roof_numbers.py.

    python demo/paint_house_numbers.py            # paint (writes ../demo_output/house_numbers_gt.json)
"""

import json
import os
import re
import sys

import airsim
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "demo_output")
TEX_DIR = os.path.join(OUT, "house_number_textures")


def texture(num: int) -> np.ndarray:
    """Red number for people + ArUco tag for the drone (see realtime_citynav/roof_numbers.py)."""
    sys.path.insert(0, os.path.dirname(HERE))
    from realtime_citynav.roof_numbers import texture as tex
    return tex(num)


ID1_RGB = (153, 108, 6)          # AirSim segmentation colour of object id 1
GRID_ALT = 140.0                 # top-down survey height for grouping (m)


def _topdown_bits(c, names, centres):
    """Top-down segmentation shots where each roof piece's index is spelled in binary over
    8 renders (bit set -> id 1, else 0). Returns [(piece-index image, (x, y))]."""
    import math
    import time
    nb = max(1, int(len(names)).bit_length())
    cam = "front_center"
    c.simSetCameraPose(cam, airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(math.radians(-90), 0, 0)))
    shots = {k: [] for k in range(len(centres))}
    req = [airsim.ImageRequest(cam, airsim.ImageType.Segmentation, False, False)]
    for k, (x, y) in enumerate(centres):               # one pose, all bit renders: pixels line up
        c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, -GRID_ALT), airsim.to_quaternion(0, 0, 0)), True)
        time.sleep(1.5)
        for b in range(nb + 1):                         # last render: every piece on (validity mask)
            c.simSetSegmentationObjectID(".*", 0, True)
            for i, n in enumerate(names):
                if b == nb or ((i + 1) >> b) & 1:
                    c.simSetSegmentationObjectID("^" + re.escape(n) + "$", 1, True)
            # the vehicle falls between renders: put it back at the same pose before each one
            c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, -GRID_ALT), airsim.to_quaternion(0, 0, 0)), True)
            time.sleep(0.15)
            c.simGetImages(req)                         # flush a frame rendered before the change
            c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, -GRID_ALT), airsim.to_quaternion(0, 0, 0)), True)
            r = c.simGetImages(req)[0]
            img = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, -1)[:, :, :3]
            rgb = img[:, :, ::-1].astype(int)
            shots[k].append(np.abs(rgb - np.array(ID1_RGB)).sum(-1) < 12)
    out = []
    for k, bits in shots.items():
        mask = bits[-1]
        idx = np.zeros(mask.shape, np.int32)
        for b, on in enumerate(bits[:-1]):
            idx |= on.astype(np.int32) << b
        idx -= 1
        idx[~mask | (idx < 0) | (idx >= len(names))] = -1   # -1 = no roof piece / unreadable pixel
        out.append((idx, mask, centres[k]))
    return out


def roof_houses(c):
    """Group roof pieces into houses by what touches what in top-down segmentation images
    (pieces of one roof are physically joined; neighbouring houses are not)."""
    names = [n for n in c.simListSceneObjects(".*Roof.*")
             if not re.match(r"(Chimney|Inner_Wall|Outer_Wall|Banister)", n)]
    P = []
    for n in names:
        p = c.simGetObjectPose(n).position
        P.append([p.x_val, p.y_val, p.z_val])
    P = np.array(P)
    lo, hi = P[:, :2].min(0) - 20, P[:, :2].max(0) + 20
    # 640x360 at 140 m, 90 deg FOV: ~280 m across (body y), ~157 m along (body x)
    xs = np.arange(lo[0] + 70, hi[0] + 70, 140.0)
    ys = np.arange(lo[1] + 125, hi[1] + 125, 250.0)
    centres = [(float(x), float(y)) for x in xs for y in ys]
    parent = list(range(len(names)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Every roof piece on: connected roof regions are houses (separate houses do not touch).
    # Each piece joins the region holding most of its decoded pixels; a mis-decoded pixel
    # (a dropped bit) is a minority and cannot pull two houses together.
    area = np.zeros(len(names))
    node = len(names)                                   # union-find ids for (shot, region)
    shots = _topdown_bits(c, names, centres)
    for idx, mask, (cx, cy) in shots:
        n_reg, reg = cv2.connectedComponents(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)))
        f = idx.shape[1] / 2.0
        for i in np.unique(idx[idx >= 0]):
            sel = idx == i
            r = reg[sel]
            r = r[r > 0]
            if len(r) < 40:
                continue
            # a piece that is not in this shot only "appears" through mis-decoded pixels,
            # somewhere else: accept the pixels only near the piece's own position
            vv, uu = np.nonzero(sel)
            wx = cx - (np.median(vv) - idx.shape[0] / 2.0) * GRID_ALT / f
            wy = cy + (np.median(uu) - idx.shape[1] / 2.0) * GRID_ALT / f
            if np.hypot(wx - P[i, 0], wy - P[i, 1]) > 30.0:
                continue
            area[i] += len(r)
            k = int(np.bincount(r).argmax())
            while len(parent) <= node + k:
                parent.append(len(parent))
            ru, rv = find(i), find(node + k)
            if ru != rv:
                parent[ru] = rv
        node += n_reg
    # pieces never seen from above (under trees): join the nearest seen piece within 8 m
    seen = area > 0
    for i in np.nonzero(~seen)[0]:
        d = np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1])
        d[~seen] = np.inf
        j = int(np.argmin(d))
        if d[j] < 8.0:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(len(names)):                         # (region nodes only link pieces)
        groups.setdefault(find(i), []).append(i)
    houses = []
    for g in groups.values():
        px = float(area[g].sum())
        houses.append({"center": P[g, :2].mean(0).round(1).tolist(), "roof_z": float(P[g, 2].min()),
                       "pieces": [names[i] for i in g], "topdown_px": px})
    # a lone porch / garage roof is not a house
    houses = [h for h in houses if h["topdown_px"] >= 150 or len(h["pieces"]) >= 4]
    # centre of a house = centre of its roof pixels seen from above (pivots can be metres off)
    for h in houses:
        ids = {names.index(n) for n in h["pieces"]}
        xs, ys = [], []
        for idx, mask, (cx, cy) in shots:
            vv, uu = np.nonzero(np.isin(idx, list(ids)))
            f = idx.shape[1] / 2.0
            xs += (cx - (vv - idx.shape[0] / 2.0) * GRID_ALT / f).tolist()
            ys += (cy + (uu - idx.shape[1] / 2.0) * GRID_ALT / f).tolist()
        if xs:
            h["center"] = [round(float(np.median(xs)), 1), round(float(np.median(ys)), 1)]
    houses.sort(key=lambda h: np.hypot(*h["center"]))     # house 1 nearest the take-off point
    _group_map(shots, names, houses)
    return houses


def _group_map(shots, names, houses):
    """Debug picture: every shot, roof pixels coloured by house, number at the house's centre."""
    col = np.random.default_rng(3).integers(60, 255, (len(houses) + 1, 3))
    lut = -np.ones(len(names) + 1, int)
    for k, h in enumerate(houses):
        for n in h["pieces"]:
            lut[names.index(n)] = k
    tiles = []
    for idx, mask, (cx, cy) in shots:
        g = np.where(idx >= 0, lut[np.clip(idx, 0, None)], -1)
        img = np.zeros(idx.shape + (3,), np.uint8)
        img[mask] = (70, 70, 70)
        img[g >= 0] = col[g[g >= 0]]
        f = idx.shape[1] / 2.0
        for k, h in enumerate(houses):
            u = int(idx.shape[1] / 2 + (h["center"][1] - cy) * f / GRID_ALT)
            v = int(idx.shape[0] / 2 - (h["center"][0] - cx) * f / GRID_ALT)
            if 0 <= u < idx.shape[1] and 0 <= v < idx.shape[0]:
                cv2.putText(img, str(k + 1), (u - 6, v + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(img)
    cv2.imwrite(os.path.join(OUT, "house_groups_topdown.png"), np.vstack(tiles))


def main():
    c = airsim.MultirotorClient()
    c.confirmConnection()
    os.makedirs(TEX_DIR, exist_ok=True)
    home = c.simGetVehiclePose()
    try:
        houses = roof_houses(c)
    finally:
        import math
        c.simSetCameraPose("front_center", airsim.Pose(airsim.Vector3r(0, 0, 0),
                                                       airsim.to_quaternion(math.radians(-30), 0, 0)))
        c.simSetVehiclePose(home, True)
        sys.path.insert(0, os.path.dirname(HERE))
        from realtime_citynav.semantic_nh import setup_segmentation
        setup_segmentation(c)
    ok = 0
    for n, h in enumerate(houses, 1):
        path = os.path.join(TEX_DIR, f"house_{n}.png")
        cv2.imwrite(path, texture(n))
        h["number"] = n
        h["painted"] = [p for p in h["pieces"] if c.simSetObjectMaterialFromTexture(p, path)]
        ok += len(h["painted"])
    with open(os.path.join(OUT, "house_numbers_gt.json"), "w") as f:
        json.dump({"note": "scene set-up / evaluation only; never read by the drone stack",
                   "houses": houses}, f, indent=1)
    print(f"[paint] {len(houses)} houses numbered, {ok} roof pieces painted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
