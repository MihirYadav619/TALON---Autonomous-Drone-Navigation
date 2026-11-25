"""House numbers painted on roofs: the paint design and the camera reader.

Each roof carries a tiled sign: the house number in large red digits (for people) and an
ArUco fiducial that encodes the same number (for the drone), like the tags used on drone
landing pads. The drone reads the tag from its (zoom) camera:

  * OpenCV's ArUco detector handles rotation, perspective and lighting;
  * roof meshes mirror some tiles: only marker ids whose mirror image never decodes are
    used, so a mirrored tile is simply not read (verified for every id below);
  * readings are voted over all tiles of a house.

The code book (house number <-> marker id) is fixed and public, like a font. Nothing here
knows where houses are or how many there are.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

TILE = 512
# DICT_4X4_100 ids that are never detected when mirrored (checked in all 8 orientations).
SAFE_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26,
            27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 48, 49, 50,
            51, 52, 53, 54, 55, 56, 57, 60, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76,
            77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99]
MAX_NUMBER = len(SAFE_IDS)


@lru_cache(maxsize=1)
def _dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)


@lru_cache(maxsize=1)
def _detector():
    p = cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.01          # small, distant tiles
    p.adaptiveThreshWinSizeMax = 33
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(_dictionary(), p)


def marker_id(num: int) -> int:
    return SAFE_IDS[num - 1]


def number_of(mid: int) -> Optional[int]:
    return SAFE_IDS.index(mid) + 1 if mid in SAFE_IDS else None


def texture(num: int) -> np.ndarray:
    """512x512 BGR tile: red house number above, its ArUco tag below, white quiet zone."""
    img = np.full((TILE, TILE, 3), 255, np.uint8)
    cv2.rectangle(img, (3, 3), (TILE - 4, TILE - 4), (60, 60, 60), 6)
    txt = str(num)
    font, th = cv2.FONT_HERSHEY_DUPLEX, 22
    scale = 6.0 if len(txt) == 1 else 4.6
    (w, h), _ = cv2.getTextSize(txt, font, scale, th)
    cv2.putText(img, txt, ((TILE - w) // 2, 30 + h), font, scale, (0, 0, 220), th, cv2.LINE_AA)
    side = 220
    m = cv2.aruco.generateImageMarker(_dictionary(), marker_id(num), side)
    x0, y0 = (TILE - side) // 2, TILE - side - 34
    img[y0:y0 + side, x0:x0 + side] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return img


def read_tags(bgr: np.ndarray) -> List[Dict]:
    """All readable tags: [{'num', 'center', 'size'}] (size = mean side length in px)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _detector().detectMarkers(gray)
    out = []
    if ids is None:
        return out
    for c, i in zip(corners, ids.flatten()):
        num = number_of(int(i))
        if num is None:
            continue
        q = c.reshape(4, 2)
        side = float(np.mean(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)))
        out.append({"num": num, "center": (float(q[:, 0].mean()), float(q[:, 1].mean())), "size": side})
    return out


def read_number(bgr: np.ndarray, roi: Optional[Tuple[float, float, float, float]] = None
                ) -> Tuple[Optional[int], float, int]:
    """Vote over the tags inside roi (x0, y0, x1, y1): (number, vote share, tags used)."""
    tags = read_tags(bgr)
    if roi is not None:
        tags = [t for t in tags if roi[0] <= t["center"][0] <= roi[2] and roi[1] <= t["center"][1] <= roi[3]]
    if not tags:
        return None, 0.0, 0
    votes: Dict[int, int] = {}
    for t in tags:
        votes[t["num"]] = votes.get(t["num"], 0) + 1
    num = max(votes, key=votes.get)
    return num, votes[num] / len(tags), len(tags)


# ---------------------------------------------------------------------------- active reader
def _quat_to_R(q) -> np.ndarray:
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class RoofReader:
    """Points a narrow-FOV camera (a zoom gimbal) at one roof after another and reads its tag.

    Each tag read is placed in the world with the zoom camera's own depth image and given to
    the house blob it physically lies on, so a neighbour's roof in the same view cannot be
    mistaken for the aimed one. `houses` is the camera-built HouseMap.
    """

    def __init__(self, client, houses, vehicle_name: str = "", cam: str = "front_left",
                 period: float = 0.5, max_range: float = 140.0):
        import threading
        self.c, self.houses, self.vehicle, self.cam = client, houses, vehicle_name, cam
        self.period, self.max_range = period, max_range
        self.priority = None            # optional callable(track) -> bool: read this one first
        self.last_view = None           # annotated zoom image (for the picture-in-picture)
        self.last_target = None
        self.reads = 0
        self._tried: Dict[int, Tuple[float, int]] = {}
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()

    # -------------------------------------------------------------- choose a roof
    def _pick(self, x, y, alt):
        import time
        now = time.time()
        best, best_key = None, None
        for t in self.houses.tracks():
            d = math.hypot(t.pos[0] - x, t.pos[1] - y)
            if d > self.max_range or d < 4.0:
                continue
            votes = sum(getattr(t, "num_votes", {}).values())
            last, tries = self._tried.get(t.bid, (0.0, 0))
            if now - last < 3.0 + 2.0 * tries:
                continue
            urgent = self.priority is not None and self.priority(t)
            if votes >= 4 and not urgent:
                continue                                    # settled
            key = (0 if urgent else 1, votes >= 2, tries, d)
            if best_key is None or key < best_key:
                best, best_key = t, key
        return best

    # -------------------------------------------------------------- one look
    def look(self, t) -> List[Dict]:
        import time
        import airsim
        st = self.c.getMultirotorState(vehicle_name=self.vehicle)
        p, q = st.kinematics_estimated.position, st.kinematics_estimated.orientation
        yaw = airsim.to_eularian_angles(q)[2]
        dx, dy = t.pos[0] - p.x_val, t.pos[1] - p.y_val
        dist = math.hypot(dx, dy)
        dz = t.top_z - p.z_val                              # >0: roof below the drone (NED)
        rng = math.hypot(dist, dz)
        cam_yaw = math.atan2(dy, dx) - yaw
        cam_pitch = -math.atan2(dz, dist)
        span = max(t.footprint, 10.0) * 0.6 + 4.0
        fov = float(np.clip(math.degrees(2 * math.atan(span / max(rng, 1.0))), 6.0, 70.0))
        self.c.simSetCameraFov(self.cam, fov, vehicle_name=self.vehicle)
        self.c.simSetCameraPose(self.cam, airsim.Pose(airsim.Vector3r(0, 0, 0),
                                                      airsim.to_quaternion(cam_pitch, 0, cam_yaw)),
                                vehicle_name=self.vehicle)
        time.sleep(0.12)                                    # let the gimbal settle one frame
        reqs = [airsim.ImageRequest(self.cam, airsim.ImageType.Scene, False, False),
                airsim.ImageRequest(self.cam, airsim.ImageType.DepthPlanar, True, False)]
        r = self.c.simGetImages(reqs, vehicle_name=self.vehicle)
        if len(r) < 2 or not r[0].image_data_uint8:
            return []
        img = np.frombuffer(r[0].image_data_uint8, np.uint8).reshape(r[0].height, r[0].width, -1)[:, :, :3].copy()
        depth = np.array(r[1].image_data_float, np.float32).reshape(r[1].height, r[1].width)
        H, W = img.shape[:2]
        f = (W / 2.0) / math.tan(math.radians(fov) / 2.0)
        R = _quat_to_R(r[0].camera_orientation)
        cp = r[0].camera_position
        C = np.array([cp.x_val, cp.y_val, cp.z_val])
        out = []
        for tag in read_tags(img):
            u, v = tag["center"]
            du = int(np.clip(u * depth.shape[1] / W, 0, depth.shape[1] - 1))
            dv = int(np.clip(v * depth.shape[0] / H, 0, depth.shape[0] - 1))
            win = depth[max(dv - 1, 0):dv + 2, max(du - 1, 0):du + 2]
            d = float(np.median(win[np.isfinite(win)])) if np.isfinite(win).any() else float("nan")
            if not np.isfinite(d) or d <= 0 or d > 400:
                continue
            Pc = np.array([d, (u - W / 2.0) * d / f, (v - H / 2.0) * d / f])   # x fwd, y right, z down
            Pw = C + R @ Pc
            bid = self.houses.blob_at(Pw[:2], radius=2.5)
            tag["world"] = Pw
            tag["bid"] = bid
            self.houses.add_tag(tag["num"], Pw)
            self.reads += 1
            if bid is not None:
                self.houses.vote_number(bid, tag["num"])
            out.append(tag)
        # picture-in-picture: what the zoom camera saw, with the tags it read
        view = img.copy()
        for tag in out:
            u, v = map(int, tag["center"])
            col = (0, 255, 0) if tag.get("bid") == t.bid else (0, 200, 255)
            cv2.circle(view, (u, v), int(tag["size"] * 0.8) + 2, col, 2)
            cv2.putText(view, str(tag["num"]), (u + 6, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        cv2.putText(view, f"ZOOM {fov:.0f} deg  {rng:.0f} m", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        self.last_view, self.last_target = view, t.bid
        return out

    def _loop(self):
        import time
        while not self._stop.is_set():
            t0 = time.time()
            try:
                st = self.c.getMultirotorState(vehicle_name=self.vehicle)
                p = st.kinematics_estimated.position
                if -p.z_val > 4.0:                          # airborne
                    t = self._pick(p.x_val, p.y_val, -p.z_val)
                    if t is not None:
                        last, tries = self._tried.get(t.bid, (0.0, 0))
                        self._tried[t.bid] = (time.time(), tries + 1)
                        self.look(t)
            except Exception as e:                          # never let the reader kill the stack
                print(f"[RoofReader] {type(e).__name__}: {e}", flush=True)
                time.sleep(1.0)
            time.sleep(max(0.05, self.period - (time.time() - t0)))
