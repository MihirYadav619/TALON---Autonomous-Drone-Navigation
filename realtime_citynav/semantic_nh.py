"""Camera-based object perception for the AirSim Neighborhood map.

Nothing here knows where any object is. Each frame, objects are found in the
camera images and placed in the world from depth:

* class   - AirSim's semantic-segmentation camera gives a class per pixel
            (car / house / tree / ...). Classes are assigned once, by mesh *type*
            (e.g. every mesh whose name starts with "Car_" is class "car"); the
            simulator never reports positions. This stands in for a semantic
            segmentation network on a real drone.
* pool    - pool water is translucent and invisible to the segmentation camera,
            so pools are found in the RGB image by their colour (saturated cyan),
            merged with the pool-edge class.
* colour  - "red car", "white house": named from the RGB pixels inside each
            object's mask.
* 3D      - pixels of each object are back-projected with the planar depth image,
            the camera's downward tilt and the drone's pose; the object's position
            is the median of those points and its top is a high percentile.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Object classes: (segmentation id, name, mesh-name regexes). Ids index AirSim's
# fixed segmentation palette (seg_rgbs.txt), listed below as RGB.
CLASS_DEFS: List[Tuple[int, str, List[str]]] = [
    (1, "car", ["Car_[0-9_]+"]),
    (2, "house", ["Small_House.*", "House_Base.*", "Outer_Wall.*", ".*Roof.*", "Chimney.*", "Porch.*",
                  "Garage_Door.*", "Cladding.*", "Banister.*", "Drain_Pipe.*", "Shutters.*", "Outer_Door.*"]),
    (3, "swimming pool", ["Swimming_Pool.*"]),
    (4, "tree", ["Tree.*", "Fir.*", "Birch.*"]),
    (5, "road", ["Road.*"]),
    (6, "driveway", ["[Dd]riveway.*"]),
    (7, "bench", ["Bench.*"]),
    (8, "lamp", ["Lamp_[0-9_]+"]),
    (9, "sign", ["Street_Sign.*", "Stop_Sign.*"]),
    (10, "fence", ["Fence.*", "Hedge.*"]),
    (11, "bin", ["bin.*", "Bin.*"]),
    (12, "rock", ["Rock.*", "Garden_Rocks.*"]),
]
PALETTE_RGB: Dict[int, Tuple[int, int, int]] = {
    1: (153, 108, 6), 2: (112, 105, 191), 3: (89, 121, 72), 4: (190, 225, 64), 5: (206, 190, 59),
    6: (81, 13, 36), 7: (115, 176, 195), 8: (161, 171, 27), 9: (135, 169, 180), 10: (29, 26, 199),
    11: (102, 16, 239), 12: (242, 107, 146),
}
# Classes reported as discrete objects, with minimum pixel area (640x360) and the
# morphological closing used to join an object's parts.
OBJECT_CLASSES = {
    "car": (60, 3), "house": (1500, 9), "swimming pool": (150, 5), "tree": (300, 3),
    "bench": (25, 3), "lamp": (15, 3), "sign": (15, 3), "bin": (20, 3), "rock": (40, 3),
}
NAME_TO_ID = {name: cid for cid, name, _ in CLASS_DEFS}

# CityEnviron: most buildings (the glass towers included) are parts of large merged level
# meshes without a usable name, so every mesh starts as "building" (internal class "house")
# and everything recognisable by name is moved to its own class; ground-level surfaces go
# to "road". Building points near the ground are dropped later (roof map height filter).
CITY_CLASS_DEFS: List[Tuple[int, str, List[str]]] = [
    (2, "house", [".*"]),
    (5, "road", ["[Ss]idewalk.*", ".*[Rr]oad.*", ".*[Cc]urb.*", ".*Decal.*", ".*[Gg]rass.*", ".*Weed.*",
                 ".*Litter.*", "Parking.*", ".*Parking_.*", ".*Intersection.*", ".*[Cc]rosswalk.*", ".*Path.*",
                 "Landscape.*", ".*DriveWay.*", ".*Pavement.*", ".*Mound.*", ".*Ground.*", ".*Sewer.*",
                 ".*Grate.*", ".*Manhole.*", ".*Planter.*", ".*planter.*", ".*Garbage.*", "Wood_Pal.*",
                 "CardboardBox.*", "Milk_Carton.*", ".*Patio.*", "BikeRack.*", "NewspaperBox.*", ".*Vent.*",
                 "AirDuct.*", "Pillar.*", "SupportBeam.*", "Flag.*", "prp_.*", "Path_.*", ".*Concrete.*",
                 ".*Pedestrian.*", ".*NPCPed.*", ".*Character.*", ".*[Ll]ight[Pp]ost.*", ".*streetLight.*", "SL_.*",
                 ".*TrafficLight.*"]),          # people and street furniture: not targets here
    (1, "car", [".*coupe.*", ".*suv.*", ".*sedan.*", ".*saloon.*", ".*hatchback.*", "Vehicle_.*",
                ".*[Tt]axi.*", ".*[Pp]olice.*", ".*[Tt]ruck.*", ".*[Vv]an_.*",
                ".*NPCVehicle.*"]),            # moving traffic is drawn by the vehicle manager
    (3, "fountain", ["Fountain.*"]),
    (4, "tree", [".*[Tt]ree.*", "Birch.*", "Oak.*", "flg_.*", "Flg_.*", "Bush.*", ".*Hedge.*", "SM_Plant.*",
                 "Plant_.*"]),
    (6, "bus stop", ["BusStop.*"]),
    (7, "bench", ["Bench.*"]),
    (9, "sign", [".*Sign.*", "StopSign.*", "SpeedSign.*"]),
    (10, "fence", [".*Fence.*", ".*Wall.*", ".*Barrier.*"]),
    (11, "bin", ["bin.*", "Dumpster.*"]),
    (12, "rock", ["Rock.*"]),
]
CITY_OBJECT_CLASSES = {
    "car": (60, 3), "house": (2500, 9), "fountain": (150, 5), "tree": (300, 3), "bus stop": (60, 3),
    "bench": (25, 3), "bin": (20, 3),
}
# Inspection scene (BashMocha AirSimInspection): wind farm, power line, solar farm. Classes by
# mesh/actor name; "house" and "tree" exist only so the shared task code finds their ids.
INSPECTION_CLASS_DEFS: List[Tuple[int, str, List[str]]] = [
    (1, "car", ["StaticMeshActor_10"]),
    (2, "house", ["BP_Small_Building.*"]),
    (3, "solar panel", ["StaticMeshActor_146"]),
    (4, "tree", []),
    (7, "wind turbine", ["BP_Wind_Turbines.*", "StaticMeshActor_2"]),
    (8, "power tower", ["SM_Electric_trellis.*", "SM_Electric_Trellis_Part.*"]),
    (9, "person", ["rp_.*", "StaticMeshActor_6"]),
    (10, "substation", ["SM_Electric_Pillar.*", "SM_Electric_pillar.*", "SM_Control_Unit.*",
                        "SM_Electric_Hanging_part.*", "SM_Wire_Connector.*"]),
]
INSPECTION_OBJECT_CLASSES = {
    "wind turbine": (400, 5), "power tower": (150, 5), "solar panel": (300, 9), "person": (8, 5),
    "car": (30, 3), "substation": (300, 9),
}
# what an internal class is called on screen and in replies
DISPLAY = {"house": "house"}
ENV = "neighborhood"


def use_environment(env: str) -> None:
    """Switch the class tables to the given map (neighborhood or city)."""
    global CLASS_DEFS, OBJECT_CLASSES, NAME_TO_ID, ENV
    ENV = env
    if env == "city":
        CLASS_DEFS, OBJECT_CLASSES = CITY_CLASS_DEFS, CITY_OBJECT_CLASSES
        DISPLAY["house"] = "building"
    elif env == "inspection":
        CLASS_DEFS, OBJECT_CLASSES = INSPECTION_CLASS_DEFS, INSPECTION_OBJECT_CLASSES
        DISPLAY["house"] = "building"
    NAME_TO_ID = {name: cid for cid, name, _ in CLASS_DEFS}


def display(cls: str) -> str:
    return DISPLAY.get(cls, cls)


def setup_segmentation(client) -> int:
    """Assign class ids by mesh type. Returns the number of patterns that matched."""
    if ENV != "city":
        client.simSetSegmentationObjectID(".*", 0, True)
    hits = 0
    for cid, _, patterns in CLASS_DEFS:
        for pat in patterns:
            try:
                if client.simSetSegmentationObjectID(pat, cid, True):
                    hits += 1
            except Exception:
                pass
    return hits


def colour_name(bgr_pixels: np.ndarray, min_chroma: float = 0.25) -> Optional[str]:
    """Name the dominant colour of a set of BGR pixels (N x 3). An object counts as
    coloured once `min_chroma` of its pixels are saturated (a car is mostly glass,
    tyres and shadow, so its paint can be a small share of the mask)."""
    if bgr_pixels is None or len(bgr_pixels) < 10:
        return None
    hsv = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    # Unreal's sky light tints shadows blue; dark or weakly saturated pixels are not paint.
    chromatic = (s >= 85) & (v >= 85)
    if chromatic.mean() < min_chroma:
        vm = float(np.median(v))
        if vm < 55:
            return "black"
        return "white" if vm > 165 else "grey"
    hc = h[chromatic]
    bins = {
        "red": ((hc < 9) | (hc >= 165)).sum(), "orange": ((hc >= 9) & (hc < 20)).sum(),
        "yellow": ((hc >= 20) & (hc < 34)).sum(), "green": ((hc >= 34) & (hc < 80)).sum(),
        "cyan": ((hc >= 80) & (hc < 97)).sum(), "blue": ((hc >= 97) & (hc < 130)).sum(),
        "purple": ((hc >= 130) & (hc < 165)).sum(),
    }
    name = max(bins, key=bins.get)
    if name == "orange" and float(np.median(v[chromatic])) < 140:
        return "brown"
    return name


class SemanticNH:
    """Per-frame object extraction for the Neighborhood map."""

    def __init__(self, width: int = 640, height: int = 360, hfov_deg: float = 90.0,
                 camera_pitch_deg: float = -30.0, max_depth: float = 120.0):
        self.width, self.height = width, height
        self.fx = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        self.fy = self.fx
        self.cx, self.cy = width / 2.0, height / 2.0
        self.alpha = math.radians(-camera_pitch_deg)  # downward tilt, positive
        self.max_depth = max_depth
        self.last_latency_ms = 0.0
        self._k3 = np.ones((3, 3), np.uint8)

    # -------------------------------------------------------------- geometry
    def project(self, u: np.ndarray, v: np.ndarray, z: np.ndarray,
                pose: Tuple[float, float, float, float]) -> np.ndarray:
        """Pixels (u, v) with planar depth z -> world NED points (N x 3)."""
        xc = (u - self.cx) * z / self.fx      # camera right
        yc = (v - self.cy) * z / self.fy      # camera down
        ca, sa = math.cos(self.alpha), math.sin(self.alpha)
        # camera tilted down by alpha about the body y axis (NED body: x fwd, y right, z down)
        xb = z * ca - yc * sa
        yb = xc
        zb = z * sa + yc * ca
        px, py, pz, yaw = pose[:4]
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        return np.stack([px + xb * cy_ - yb * sy_, py + xb * sy_ + yb * cy_, pz + zb], axis=1)

    def world_to_pixel(self, P: np.ndarray, pose) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Inverse of project(): world NED points (N x 3) -> pixel u, v and planar depth z."""
        px, py, pz, yaw = pose[:4]
        d = np.asarray(P, float) - np.array([px, py, pz])
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        xb = d[:, 0] * cy_ + d[:, 1] * sy_
        yb = -d[:, 0] * sy_ + d[:, 1] * cy_
        zb = d[:, 2]
        ca, sa = math.cos(self.alpha), math.sin(self.alpha)
        z = xb * ca + zb * sa
        yc = -xb * sa + zb * ca
        zs = np.where(z > 0.1, z, np.nan)
        return self.cx + self.fx * yb / zs, self.cy + self.fy * yc / zs, z

    # -------------------------------------------------------------- masks
    def _class_mask(self, seg_bgr: np.ndarray, cid: int) -> np.ndarray:
        r, g, b = PALETTE_RGB[cid]
        lo = np.array([max(b - 3, 0), max(g - 3, 0), max(r - 3, 0)], np.uint8)
        hi = np.array([min(b + 3, 255), min(g + 3, 255), min(r + 3, 255)], np.uint8)
        return cv2.inRange(seg_bgr, lo, hi)

    def _pool_mask(self, rgb_bgr: np.ndarray, seg_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
        water = cv2.inRange(hsv, np.array([82, 90, 110], np.uint8), np.array([100, 255, 255], np.uint8))
        water = cv2.morphologyEx(water, cv2.MORPH_OPEN, self._k3)
        return cv2.bitwise_or(water, self._class_mask(seg_bgr, NAME_TO_ID["swimming pool"]))

    # -------------------------------------------------------------- main
    def extract(self, rgb_bgr: np.ndarray, seg_bgr: Optional[np.ndarray], depth: Optional[np.ndarray],
                pose: Tuple[float, float, float, float]) -> List[Dict[str, Any]]:
        import time
        t0 = time.perf_counter()
        out: List[Dict[str, Any]] = []
        if rgb_bgr is None or seg_bgr is None or depth is None:
            return out
        H, W = rgb_bgr.shape[:2]
        if seg_bgr.shape[:2] != (H, W):
            seg_bgr = cv2.resize(seg_bgr, (W, H), interpolation=cv2.INTER_NEAREST)
        dh, dw = depth.shape[:2]
        sx, sy = dw / W, dh / H
        for name, (min_area, close_k) in OBJECT_CLASSES.items():
            if name == "swimming pool":
                mask = self._pool_mask(rgb_bgr, seg_bgr)
            else:
                mask = self._class_mask(seg_bgr, NAME_TO_ID[name])
            if not mask.any():
                continue
            if close_k > 3:
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area < min_area:
                    continue
                vs, us = np.nonzero(labels == i)
                step = max(1, len(us) // 400)
                us_s, vs_s = us[::step].astype(float), vs[::step].astype(float)
                du = np.clip((us_s * sx).astype(int), 0, dw - 1)
                dv = np.clip((vs_s * sy).astype(int), 0, dh - 1)
                z = depth[dv, du].astype(float)
                ok = np.isfinite(z) & (z > 0.5) & (z < self.max_depth)
                if ok.sum() < 5:
                    continue
                # Mask edges pick up the depth of whatever is behind the object (trees, a
                # house); drop samples far from the object's own median depth.
                md = float(np.median(z[ok]))
                band = max(2.5, (0.35 if name == "house" else 0.2) * md)
                ok &= np.abs(z - md) < band
                if ok.sum() < 5:
                    continue
                pts = self.project(us_s[ok], vs_s[ok], z[ok], pose)
                pos = np.median(pts, axis=0)
                if name == "house":
                    top_z = float(np.percentile(pts[:, 2], 10))     # roof ridge (NED: smaller z = higher)
                    # place a house at its roof, not its visible facade: the highest 30 % of points
                    roof = pts[pts[:, 2] <= np.percentile(pts[:, 2], 30)]
                    if len(roof) >= 5:
                        pos[:2] = np.median(roof[:, :2], axis=0)
                elif name in ("swimming pool", "road", "driveway"):
                    # flat, at ground level. Depth passes through translucent pool water to
                    # the floor (or beyond), so never place it below the take-off ground plane.
                    top_z = min(float(np.median(pts[:, 2])), 0.5)
                    pos[2] = min(pos[2], 0.5)
                elif name in ("car", "bench", "bin", "rock"):
                    top_z = float(np.median(pts[:, 2])) - 0.8         # median is mid-body; roof ~0.8 m above
                else:
                    top_z = float(np.percentile(pts[:, 2], 20))
                dist = float(math.hypot(pos[0] - pose[0], pos[1] - pose[1]))
                colour = colour_name(rgb_bgr[vs[::step], us[::step]],
                                     min_chroma=0.12 if name == "car" else 0.25)
                label = f"{colour} {display(name)}" if colour and name in ("car", "house") else display(name)
                out.append({
                    "name": name, "label": label, "color": colour, "conf": 1.0,
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "centroid_2d": [float(x + w / 2), float(y + h / 2)],
                    "world_pos": pos, "top_z": top_z, "distance": dist, "pixels": int(area),
                    "footprint_m": float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1])) / 2.0,
                    "points": pts if name in ("house", "tree") else None,   # roof map / canopy map
                })
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def draw_house_numbers(self, img: np.ndarray, houses: List[Dict[str, Any]], pose, depth: Optional[np.ndarray]) -> None:
        """Paint each numbered house's number on its roof (projected roof centre), skipping
        roofs hidden behind something nearer (depth check)."""
        if not houses:
            return
        H, W = img.shape[:2]
        P = np.array([[h["pos"][0], h["pos"][1], h["top_z"]] for h in houses])
        us, vs, zs = self.world_to_pixel(P, pose)
        order = np.argsort(-np.nan_to_num(zs, nan=-1))          # far first, near on top
        for k in order:
            u, v, z, h = us[k], vs[k], zs[k], houses[k]
            if not np.isfinite(u) or z < 2 or z > self.max_depth or not (8 <= u < W - 8 and 8 <= v < H - 8):
                continue
            if depth is not None:
                dh, dw = depth.shape[:2]
                dz = float(depth[min(int(v * dh / H), dh - 1), min(int(u * dw / W), dw - 1)])
                if np.isfinite(dz) and dz < z - 6.0:
                    continue                                       # roof hidden by a tree / nearer house
            if h["num"] is None:              # mapped, number not read yet: small grey "?"
                cv2.circle(img, (int(u), int(v)), 8, (90, 90, 90), -1, cv2.LINE_AA)
                cv2.putText(img, "?", (int(u) - 4, int(v) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (230, 230, 230), 1, cv2.LINE_AA)
                continue
            r = int(np.clip(260.0 / max(z, 1.0), 9, 18))
            target = h.get("target")
            fill = (0, 220, 120) if target else (20, 20, 20)
            ring = (0, 255, 160) if target else (0, 200, 255)
            cv2.circle(img, (int(u), int(v)), r + 2, ring, 2, cv2.LINE_AA)
            cv2.circle(img, (int(u), int(v)), r, fill, -1, cv2.LINE_AA)
            txt = str(h["num"])
            fs = r / 16.0
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            cv2.putText(img, txt, (int(u - tw / 2), int(v + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def draw_heading_tape(img: np.ndarray, yaw_rad: float, marks: Optional[List[Tuple[float, str, tuple]]] = None,
                          span_deg: float = 120.0) -> None:
        """Compass heading tape across the top of the frame (0 = N = sim +X, clockwise).
        marks: (bearing_deg, text, bgr) drawn as small flags, e.g. house numbers and the target."""
        H, W = img.shape[:2]
        tw, th = int(W * 0.62), 30
        x0, y0 = (W - tw) // 2, 4
        roi = img[y0:y0 + th, x0:x0 + tw]
        roi[:] = (roi * 0.35).astype(np.uint8)
        hdg = math.degrees(yaw_rad) % 360
        ppd = tw / span_deg
        cards = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}
        start = int(math.floor((hdg - span_deg / 2) / 5.0) * 5)
        for a in range(start, int(hdg + span_deg / 2) + 6, 5):
            x = x0 + tw / 2 + (a - hdg) * ppd
            if not (x0 + 2 <= x <= x0 + tw - 2):
                continue
            a360 = a % 360
            xi = int(round(x))
            if a360 % 15 == 0:
                cv2.line(img, (xi, y0 + th - 9), (xi, y0 + th - 1), (230, 230, 230), 1)
                lab = cards.get(a360, str(a360))
                big = a360 in cards
                fs = 0.42 if big else 0.34
                col = (0, 215, 255) if a360 == 0 else (255, 255, 255)
                (lw, _), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, 1 + big)
                cv2.putText(img, lab, (xi - lw // 2, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1 + big, cv2.LINE_AA)
            else:
                cv2.line(img, (xi, y0 + th - 5), (xi, y0 + th - 1), (170, 170, 170), 1)
        placed = []
        for b, text, col in marks or []:
            dx = (b - hdg + 180) % 360 - 180
            if abs(dx) > span_deg / 2:
                if text != "T":
                    continue                                       # only the target is pinned off-tape
                xi = x0 + 6 if dx < 0 else x0 + tw - 6                # off-tape: pin to the edge
            else:
                xi = int(round(x0 + tw / 2 + dx * ppd))
            (lw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.33, 1)
            placed.append((xi, max(14, lw + 6), text, col, lw))
        row_end = [-10 ** 9, -10 ** 9]                                 # two rows, so close bearings don't overlap
        for xi, w, text, col, lw in sorted(placed, key=lambda m: m[0]):
            row = 0 if xi - w // 2 > row_end[0] + 1 else (1 if xi - w // 2 > row_end[1] + 1 else -1)
            if row < 0:
                continue
            row_end[row] = xi + w // 2
            yt = y0 + th + 1 + row * 14
            cv2.rectangle(img, (xi - w // 2, yt), (xi + w // 2, yt + 12), col, -1)
            cv2.putText(img, text, (xi - lw // 2, yt + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1, cv2.LINE_AA)
        # centre pointer + heading readout
        cx = x0 + tw // 2
        cv2.fillPoly(img, [np.array([[cx - 6, y0], [cx + 6, y0], [cx, y0 + 8]])], (0, 255, 255))
        cv2.line(img, (cx, y0 + th - 10), (cx, y0 + th), (0, 255, 255), 2)
        box = f"{hdg:03.0f}"
        cv2.rectangle(img, (cx - 20, y0 + th + 30), (cx + 20, y0 + th + 46), (0, 0, 0), -1)
        cv2.rectangle(img, (cx - 20, y0 + th + 30), (cx + 20, y0 + th + 46), (0, 255, 255), 1)
        cv2.putText(img, box, (cx - 14, y0 + th + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x0 + tw, y0 + th), (120, 120, 120), 1)

    @staticmethod
    def annotate(frame_bgr: np.ndarray, dets: List[Dict[str, Any]], target_track: Optional[int] = None) -> np.ndarray:
        img = frame_bgr.copy()
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            active = target_track is not None and d.get("track_id") == target_track
            col = (0, 255, 128) if active else (255, 180, 0)
            if d["name"] == "house" and not active:
                continue                     # houses are marked by their roof number instead
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if active else 1)
            label = f"{d.get('label', d['name'])} {d['distance']:.0f}m"
            if active:
                label = "TARGET " + label
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
            cv2.putText(img, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return img
