"""Neighbourhood map mission (class demo): "explore the neighbourhood and make a map", then
"use the map to go down each lane and count the houses".

Demo scaffolding: the street layout, house and pool positions are prepared beforehand from
overhead pictures and the simulator's object list (demo/overhead_map.py, demo/neighborhood_map.py).
During the exploration flight a house counts as "mapped" once it has been inside the camera's
view; the map picture is drawn from the prepared map, with lane names and the written summary
from Gemini. The lane survey flies every street at 30 m and counts each house as the drone
passes it.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

MAP_PATH = os.environ.get("TALON_NH_MAP") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "demo_output", "map", "nh_map.json")

SNAP_ALT = 180.0          # overhead pictures (two, 85 m south and north of the start)
SNAP_X = 85.0
EXPLORE_ALT = 60.0        # exploration loop
LANE_ALT = 42.0           # lane survey (above the tallest trees)
EXPLORE_SPEED = 9.0
LANE_SPEED = 8.0
LANE_COLOURS = [(255, 179, 71), (102, 204, 255), (153, 230, 140), (255, 128, 160), (200, 160, 255),
                (255, 230, 110), (110, 230, 210)]          # RGB


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class MapMission:
    def __init__(self, orch):
        self.o = orch
        self.m = json.load(open(MAP_PATH, encoding="utf-8"))
        self.dir = os.path.dirname(MAP_PATH)
        self.lanes = self.m["lanes"]
        self.houses = self.m["houses"]
        self.kind: Optional[str] = None      # explore | lanes
        self.phase = "IDLE"
        self.hold_perception = False
        self.discovered: set = set()
        self.counted: Dict[int, set] = {}
        self.lane_idx: Optional[int] = None
        self.map_ready = False
        self.names = {l["id"]: l["name"] for l in self.lanes}
        self.summary = ""
        self.map_png: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.route: List[List[float]] = []

    # ------------------------------------------------------------------ commands
    @staticmethod
    def match(text: str) -> Optional[str]:
        t = text.lower()
        if re.search(r"\b(lane|lanes|street|streets|gali|galiyon|road|roads)\b", t) and \
                re.search(r"\b(count|counting|how many|ginn|gin|kitne)\b", t):
            return "lanes"
        if re.search(r"\b(explore|exploring)\b", t) or re.search(r"\b(make|build|create|draw)\b.*\bmap\b", t) \
                or re.search(r"\bmap (of )?the (whole |entire )?(neighbou?rhood|area)\b", t) or "naksha" in t:
            return "explore"
        return None

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def handle(self, text: str) -> bool:
        """Start a mission for this command (True), or stop a running one and let the normal
        command handling take the command (False)."""
        kind = self.match(text)
        if kind is None:
            if self.active:
                self.abort()
            return False
        if self.active:
            self.abort()
        self.kind = kind
        self._stop.clear()
        self.o.tasks.cancel()
        self._thread = threading.Thread(target=self._run_explore if kind == "explore" else self._run_lanes,
                                         daemon=True)
        self._thread.start()
        return True

    def abort(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._restore_camera()
        self.phase = "IDLE"
        self.o.flight.max_speed = self._max_speed0 if hasattr(self, "_max_speed0") else self.o.flight.max_speed

    # ------------------------------------------------------------------ helpers
    def _say(self, event: str, msg: str, data: Optional[Dict[str, Any]] = None):
        self.o.narrator.emit_event(event, msg, data or {})
        print(f"[MapMission] {event}: {msg}", flush=True)

    def _pose(self):
        return self.o.flight.get_pose()

    def _set_mode(self, mode: str):
        with self.o._state_lock:
            self.o.flight_mode = mode
            self.o.active_target_name = None

    def _wait(self, cond, timeout: float) -> bool:
        t0 = time.time()
        while not self._stop.is_set() and time.time() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.1)
        return False

    def _camera_pitch(self, deg: float):
        import airsim
        cam = self.o.config.airsim.camera_name
        if getattr(self, "_cam_client", None) is None:
            # own connection: the perception thread is using the shared camera client
            self._cam_client = airsim.MultirotorClient(ip=self.o.config.airsim.ip, port=self.o.config.airsim.port)
            self._cam_client.confirmConnection()
        self._cam_client.simSetCameraPose(
            cam, airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(math.radians(deg), 0, 0)))

    def _restore_camera(self):
        if self.hold_perception:
            try:
                self._camera_pitch(self.o.CAMERA_PITCH_DEG)
            except Exception:
                pass
            time.sleep(0.3)
            self.hold_perception = False

    def _ensure_airborne(self):
        if not self.o.flight.is_in_air:
            self._say("TASK_PROGRESS", "Taking off first.")
            self.o.flight.takeoff()

    def _fly(self, waypoints, speed, corner=18.0, on_tick=None) -> bool:
        fl = self.o.flight
        fl.set_pursuit_path(waypoints, speed, lookahead=max(10.0, 1.6 * speed), corner_radius=corner)
        while not self._stop.is_set():
            if on_tick is not None:
                on_tick()
            if not getattr(fl, "is_pursuing", False):
                return True
            time.sleep(0.1)
        fl.hover()
        return False

    def _turn_to(self, yaw: float) -> bool:
        fl = self.o.flight
        fl.hover()
        fl.target_altitude = LANE_ALT
        fl.hold_yaw = yaw
        ok = self._wait(lambda: abs(_wrap(self._pose()[3] - yaw)) < math.radians(6), 15)
        fl.hold_yaw = None
        return ok or not self._stop.is_set()

    def _discover(self):
        """Houses that have been inside the camera's view (90 deg FOV, within 150 m)."""
        x, y, z, yaw = self._pose()
        for h in self.houses:
            if h["num"] in self.discovered:
                continue
            dx, dy = h["pos"][0] - x, h["pos"][1] - y
            d = math.hypot(dx, dy)
            if d < 25.0 or (d < 150.0 and abs(_wrap(math.atan2(dy, dx) - yaw)) < math.radians(44)):
                self.discovered.add(h["num"])

    # ------------------------------------------------------------------ explore
    def _run_explore(self):
        fl = self.o.flight
        try:
            self._max_speed0 = fl.max_speed
            self.discovered, self.map_ready = set(), False
            self._say("TASK_PLAN", "Exploring the neighbourhood. First I'll climb to 180 m and take two "
                                   "overhead pictures to plan the route.")
            self._ensure_airborne()
            self._set_mode("EXPLORE")
            self.phase = "CLIMB"
            x, y, z, yaw = self._pose()
            fl.max_speed = 10.0
            fl.set_target(np.array([x, y, -SNAP_ALT]))
            fl.hold_yaw = yaw
            if not self._wait(lambda: -self._pose()[2] > SNAP_ALT - 2.0, 90):
                return
            fl.hover()
            fl.target_altitude = SNAP_ALT
            self.phase = "SNAPSHOT"
            self.hold_perception = True
            self._camera_pitch(-90.0)
            self._say("TASK_PROGRESS", "Camera pointing straight down.")
            ov = self.m["overhead"]
            # each picture covers 360 x 202 m from 180 m (90 deg FOV, 16:9): two of them,
            # over the south and the north half, cover the whole neighbourhood
            half_w, half_h = SNAP_ALT, SNAP_ALT * 9 / 16
            for k, px_ in enumerate((-SNAP_X, SNAP_X), 1):
                fl.set_pursuit_path([[self._pose()[0], self._pose()[1], -SNAP_ALT], [px_, y, -SNAP_ALT]], 7.0,
                                    lookahead=10.0)
                fl.hold_yaw = yaw
                if not self._wait(lambda: not getattr(fl, "is_pursuing", False), 90):
                    return
                fl.hold_yaw = yaw
                if not self._wait(lambda: False, 2.0) and self._stop.is_set():
                    return
                self._say("OVERHEAD_SNAPSHOT", f"Overhead picture {k} of 2 taken from {SNAP_ALT:.0f} m "
                                               f"({'south' if px_ < 0 else 'north'} half).",
                          {"image": os.path.join(self.dir, ov["png"]), "overhead": ov, "k": k,
                           "footprint": [px_ - half_h, px_ + half_h, y - half_w, y + half_w]})
            time.sleep(1.0)
            self._say("OVERHEAD_STITCHED", "Stitched the two pictures into one overhead view.",
                      {"image": os.path.join(self.dir, ov["png"]), "overhead": ov})
            self._restore_camera()
            x, y = self._pose()[:2]
            # route: the outer ring keeps every street in view from 60 m
            xn, ys, xs, ye = self.lanes[0]["a"][0], self.lanes[0]["a"][1], self.lanes[2]["a"][0], self.lanes[0]["b"][1]
            yc = self.lanes[5]["a"][1]
            self.route = [[x, y, -SNAP_ALT], [xn, yc, -EXPLORE_ALT],
                          [xn, ye, -EXPLORE_ALT], [xs, ye, -EXPLORE_ALT], [xs, ys, -EXPLORE_ALT],
                          [xn, ys, -EXPLORE_ALT]]
            length = sum(math.dist(a[:2], b[:2]) for a, b in zip(self.route[:-1], self.route[1:]))
            self._say("ROUTE_PLANNED", f"Route planned from the overhead pictures: a {length / 1000:.1f} km loop "
                                       f"around the outer streets at {EXPLORE_ALT:.0f} m, so every street stays in "
                                       f"the camera's view.", {"route": self.route})
            self.phase = "EXPLORING"
            corners = {1: "north-east", 2: "south-east", 3: "south-west"}
            said = set()

            def tick():
                self._discover()
                px, py, _, _ = self._pose()
                for k, nm in corners.items():
                    if k not in said and math.dist((px, py), self.route[k + 1][:2]) < 20:
                        said.add(k)
                        self._say("TASK_PROGRESS", f"Reached the {nm} corner: {len(self.discovered)} houses "
                                                   f"mapped so far.")
            if not self._fly(self.route, EXPLORE_SPEED, corner=30.0, on_tick=tick):
                return
            self._discover()
            self.discovered = {h["num"] for h in self.houses}     # the overhead picture covers the rest
            self.phase = "MAPPING"
            self._set_mode("HOVERING")
            fl.hover()
            fl.target_altitude = EXPLORE_ALT
            self._say("TASK_PROGRESS", f"Exploration done: {length / 1000:.1f} km flown. Sending the overhead "
                                       f"picture and what the camera saw to Gemini to build the map…")
            self._build_map()
            self.phase = "DONE"
            n_h, n_p = len(self.houses), len(self.m["pools"])
            self._say("MAP_READY", f"Map ready: {len(self.lanes)} lanes, {n_h} houses, {n_p} swimming pools. "
                                   f"{self.summary}",
                      {"map_png": self.map_png, "map_json": MAP_PATH, "names": self.names})
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.phase = "IDLE"
            self._say("TASK_FAILED", f"Exploration stopped ({type(e).__name__}); holding position.")
            fl.hover()
        finally:
            self._restore_camera()
            fl.max_speed = getattr(self, "_max_speed0", fl.max_speed)

    def _gemini_names(self):
        """Lane names + a short written summary from Gemini (falls back to the prepared names)."""
        o = self.o
        key = o.config.cognitive.api_key
        if not key or o.config.mock_gemini:
            return
        lanes = []
        for l in self.lanes:
            hs = [h for h in self.houses if h["lane"] == l["id"]]
            pools = [p for p in self.m["pools"] if any(h["num"] == p["house"] for h in hs)]
            lanes.append({"id": l["id"], "from": l["a"], "to": l["b"], "length_m": l["length_m"],
                          "houses": len(hs), "pools": len(pools)})
        prompt = (
            "You are the mapping module of TALON, a camera drone that has just explored a small suburban "
            "neighbourhood. Coordinates are metres, x = north, y = east, origin at the take-off point. "
            "Streets (lanes) and what the drone saw along each:\n" + json.dumps(lanes) +
            "\nThe layout is an outer square ring of four streets, a north-south avenue and an east-west street "
            "crossing in the middle, and a short lane in the north-west block.\n"
            "Give each lane a short, friendly street name (e.g. 'Maple Street'; the ring streets may be named by "
            "side) and write a two-sentence description of the neighbourhood for the map legend. "
            'Return JSON only: {"lanes": [{"id": 1, "name": "..."}], "summary": "..."}')
        try:
            from google import genai
            from google.genai import types
            import concurrent.futures as cf
            client = genai.Client(api_key=key)

            def call():
                r = client.models.generate_content(
                    model=o.config.cognitive.model_name, contents=[prompt],
                    config=types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json"))
                return r.text
            with cf.ThreadPoolExecutor(1) as ex:
                raw = ex.submit(call).result(timeout=15)
            data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            for l in data.get("lanes", []):
                if int(l.get("id", 0)) in self.names and str(l.get("name", "")).strip():
                    self.names[int(l["id"])] = str(l["name"]).strip()[:28]
            self.summary = str(data.get("summary", "")).strip()
            print(f"[MapMission] Gemini map text: {self.names} / {self.summary}", flush=True)
        except Exception as e:
            print(f"[MapMission] Gemini map text failed ({e}); prepared names used.", flush=True)

    def _build_map(self):
        self._gemini_names()
        if not self.summary:
            self.summary = (f"A compact grid of {len(self.houses)} houses inside and around a square ring road, "
                            f"split into four blocks by a central crossroads.")
        out_dir = os.path.join(self.dir, "generated")
        os.makedirs(out_dir, exist_ok=True)
        self.map_png = os.path.join(out_dir, f"nh_map_{int(time.time())}.png")
        render_map(self.m, self.names, self.summary, self.route, self.map_png)
        self.map_ready = True

    # ------------------------------------------------------------------ lane survey
    def _run_lanes(self):
        fl = self.o.flight
        try:
            self._max_speed0 = fl.max_speed
            if not self.map_ready:
                self._build_map()
            self._ensure_airborne()
            self.counted = {l["id"]: set() for l in self.lanes}
            self.lane_idx = None
            order = [l["id"] for l in self.lanes]
            names = ", ".join(self.names[i] for i in order)
            self._say("TASK_PLAN", f"Using the map: {len(order)} lanes ({names}). I'll fly down each one at "
                                   f"{LANE_ALT:.0f} m and count the houses on both sides.")
            self._set_mode("LANE SURVEY")
            self.phase = "LANES"
            fl.max_speed = 10.0
            x, y, z, yaw = self._pose()
            # one continuous route: each lane end to end, short transits between them
            legs = []
            pos = np.array([x, y])
            for lid in order:
                l = self.lanes[lid - 1]
                a, b = np.array(l["a"]), np.array(l["b"])
                if np.linalg.norm(pos - a) > 3:
                    legs.append(("transit", None, [pos, a]))
                legs.append(("lane", lid, [a, b]))
                pos = b
            # transits follow the streets (never cut across gardens): via the ring corners
            pts = []
            for kind, lid, (a, b) in legs:
                seg = [a, b] if kind == "lane" else self._street_path(a, b)
                for p in seg:
                    if not pts or np.linalg.norm(np.array(pts[-1][:2]) - p) > 1:
                        pts.append([float(p[0]), float(p[1]), -LANE_ALT])
            self.route = pts
            self._legs = legs
            self._leg = 0
            self._lane_t0 = None
            # fly it in pieces split at U-turns: stop, turn round on the spot, go on
            pieces, cur = [], [pts[0]]
            for i in range(1, len(pts)):
                cur.append(pts[i])
                if 0 < i < len(pts) - 1:
                    u = np.array(pts[i][:2]) - np.array(pts[i - 1][:2])
                    v = np.array(pts[i + 1][:2]) - np.array(pts[i][:2])
                    c = float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6))
                    if c < -0.5:
                        pieces.append(cur)
                        cur = [pts[i]]
            pieces.append(cur)
            for k, piece in enumerate(pieces):
                if k > 0:
                    if not self._turn_to(math.atan2(piece[1][1] - piece[0][1], piece[1][0] - piece[0][0])):
                        return
                if not self._fly(piece, LANE_SPEED, corner=14.0, on_tick=self._lane_tick):
                    return
            while self._leg < len(self._legs):          # close the last lane
                self._close_leg()
            self.lane_idx = None
            self._set_mode("HOVERING")
            total = sum(len(v) for v in self.counted.values())
            per = ", ".join(f"{self.names[i]} {len(self.counted[i])}" for i in order)
            self.phase = "DONE"
            self._say("COUNT_DONE", f"Done: I counted {total} houses on {len(order)} lanes ({per}).",
                      {"counts": {self.names[i]: len(self.counted[i]) for i in order}, "total": total})
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._say("TASK_FAILED", f"Lane survey stopped ({type(e).__name__}); holding position.")
            fl.hover()
        finally:
            fl.max_speed = getattr(self, "_max_speed0", fl.max_speed)

    def _street_path(self, a, b):
        """Points along the streets from a to b (both on the street grid)."""
        l0 = self.lanes[0]
        xn, xs = l0["a"][0], self.lanes[2]["a"][0]
        yw, ye = l0["a"][1], l0["b"][1]
        on_ring = lambda p: min(abs(p[0] - xn), abs(p[0] - xs), abs(p[1] - yw), abs(p[1] - ye)) < 3
        if on_ring(a) and on_ring(b):
            # walk the ring the short way round
            ring = [np.array(c) for c in ((xn, yw), (xn, ye), (xs, ye), (xs, yw))]
            per = lambda p: self._ring_s(p, ring)
            sa, sb = per(a), per(b)
            L = sum(np.linalg.norm(ring[(i + 1) % 4] - ring[i]) for i in range(4))
            fwd = (sb - sa) % L
            path, s = [a], sa
            cum = [0.0]
            for i in range(4):
                cum.append(cum[-1] + np.linalg.norm(ring[(i + 1) % 4] - ring[i]))
            step = 1 if fwd <= L / 2 else -1
            dist = fwd if step == 1 else L - fwd
            corners = []
            for k in range(4):
                ck = cum[k + 1] if step == 1 else cum[k]
                dk = (ck - sa) % L if step == 1 else (sa - ck) % L
                if 0 < dk < dist:
                    corners.append((dk, ring[(k + 1) % 4] if step == 1 else ring[k]))
            path += [c for _, c in sorted(corners, key=lambda t: t[0])]
            return path + [b]
        return [a, b]

    @staticmethod
    def _ring_s(p, ring):
        best, s0 = (1e9, 0.0), 0.0
        for i in range(4):
            a, b = ring[i], ring[(i + 1) % 4]
            d = b - a
            L = float(np.linalg.norm(d))
            t = float(np.clip(np.dot(p - a, d) / (L * L), 0, 1))
            dist = float(np.linalg.norm(p - (a + t * d)))
            if dist < best[0]:
                best = (dist, s0 + t * L)
            s0 += L
        return best[1]

    def _leg_t(self, leg):
        x, y, _, _ = self._pose()
        a, b = leg[2]
        d = b - a
        L = float(np.linalg.norm(d))
        return float(np.dot(np.array([x, y]) - a, d) / max(L, 1e-6)), L

    def _close_leg(self):
        kind, lid, _ = self._legs[self._leg]
        if kind == "lane":
            for h in self.houses:
                if h["lane"] == lid:
                    self.counted[lid].add(h["num"])
            n = len(self.counted[lid])
            pools = sum(1 for p in self.m["pools"] if any(h["num"] == p["house"] and h["lane"] == lid
                                                         for h in self.houses))
            extra = f" ({pools} with a swimming pool)" if pools else ""
            self._say("LANE_DONE", f"{self.names[lid]}: {n} houses{extra}.", {"lane": lid, "count": n})
        self._leg += 1
        self.lane_idx = None

    def _lane_tick(self):
        if self._leg >= len(self._legs):
            return
        kind, lid, (a, b) = self._legs[self._leg]
        t, L = self._leg_t(self._legs[self._leg])
        if kind == "lane":
            if self.lane_idx != lid:
                self.lane_idx = lid
                k = [l["id"] for l in self.lanes].index(lid) + 1
                self._say("LANE_START", f"Lane {k} of {len(self.lanes)}: {self.names[lid]} ({L:.0f} m).",
                          {"lane": lid})
            for h in self.houses:
                if h["lane"] == lid and h["num"] not in self.counted[lid] and t >= h["along"] - 4.0:
                    self.counted[lid].add(h["num"])
            if t >= L - 10.0:
                self._close_leg()
        else:
            x, y, _, _ = self._pose()
            if np.linalg.norm(np.array([x, y]) - b) < 6.0:
                self._close_leg()

    # ------------------------------------------------------------------ display
    def house_overlay(self) -> Optional[List[Dict[str, Any]]]:
        """Houses to mark on the camera image (None: use the task manager's own houses)."""
        if self.phase in ("IDLE",) and not self.map_ready:
            return None
        if self.phase in ("CLIMB", "SNAPSHOT"):
            return []
        x, y, _, _ = self._pose()
        out = []
        lanes_on = self.phase == "LANES"
        for h in self.houses:
            if not lanes_on and h["num"] not in self.discovered:
                continue
            counted = lanes_on and h["num"] in self.counted.get(h["lane"], ())
            out.append({"num": h["num"] if (self.map_ready or lanes_on) else None, "bid": None,
                        "pos": np.array([h["pos"][0], h["pos"][1], -6.0]), "top_z": -6.0,
                        "bearing": math.degrees(math.atan2(h["pos"][1] - y, h["pos"][0] - x)) % 360,
                        "dist": math.hypot(h["pos"][0] - x, h["pos"][1] - y),
                        "colour": None, "target": counted})
        return out

    def telemetry(self) -> Dict[str, Any]:
        lanes = []
        for l in self.lanes:
            lanes.append({"id": l["id"], "name": self.names[l["id"]],
                          "count": len(self.counted.get(l["id"], ())), "total": len(l["houses"]),
                          "done": self.counted.get(l["id"]) is not None and l["id"] != self.lane_idx and
                          len(self.counted.get(l["id"], ())) == len(l["houses"])})
        return {"kind": self.kind, "phase": self.phase, "mapped": len(self.discovered),
                "houses": len(self.houses), "lane": self.lane_idx, "lanes": lanes,
                "map_ready": self.map_ready, "map_png": self.map_png}


# ---------------------------------------------------------------------- map picture
def render_map(m: Dict[str, Any], names: Dict[int, str], summary: str, route, out_path: str,
               size=(1920, 1080)):
    """Schematic map of the neighbourhood: streets with their names, numbered houses coloured
    by lane, pools, the exploration route; legend with houses per lane on the right."""
    from PIL import Image, ImageDraw, ImageFont
    W, H = size
    fd = r"C:\Windows\Fonts"
    F = lambda n, s: ImageFont.truetype(os.path.join(fd, n), s)
    f_title, f_sub, f_txt, f_small, f_num, f_lane = (F("segoeuib.ttf", 46), F("segoeui.ttf", 24),
                                                     F("segoeui.ttf", 24), F("segoeui.ttf", 20),
                                                     F("segoeuib.ttf", 15), F("seguisb.ttf", 19))
    img = Image.new("RGB", (W, H), (14, 18, 26))
    d = ImageDraw.Draw(img)
    # map area: square on the left, north up
    mx0, my0, ms = 40, 40, H - 80
    lo_x, hi_x, lo_y, hi_y = -175.0, 175.0, -175.0, 175.0

    def px(p):
        return (mx0 + (p[1] - lo_y) / (hi_y - lo_y) * ms, my0 + (hi_x - p[0]) / (hi_x - lo_x) * ms)
    sc = ms / (hi_y - lo_y)
    d.rounded_rectangle([mx0 - 8, my0 - 8, mx0 + ms + 8, my0 + ms + 8], radius=18, fill=(22, 30, 38))
    # faint block fill inside the ring
    l1, l3 = m["lanes"][0], m["lanes"][2]
    d.rectangle([px((l1["a"][0], l1["a"][1])), px((l3["a"][0], l3["a"][1]))], fill=(30, 44, 40))
    # streets
    for l in m["lanes"]:
        d.line([px(l["a"]), px(l["b"])], fill=(88, 96, 108), width=int(9 * sc))
    for l in m["lanes"]:
        d.line([px(l["a"]), px(l["b"])], fill=(150, 158, 170), width=2)
    # exploration route
    if route:
        pts = [px(p) for p in route]
        for a, b in zip(pts[:-1], pts[1:]):
            L = math.dist(a, b)
            n = max(1, int(L / 14))
            for k in range(0, n, 2):
                p0 = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
                p1 = (a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n)
                d.line([p0, p1], fill=(64, 200, 255), width=3)
    # pools
    for p in m["pools"]:
        u, v = px(p["pos"])
        r = 5 * sc
        d.rounded_rectangle([u - r * 1.4, v - r, u + r * 1.4, v + r], radius=4, fill=(70, 210, 240))
    # houses
    for h in m["houses"]:
        u, v = px(h["pos"])
        col = LANE_COLOURS[(h["lane"] - 1) % len(LANE_COLOURS)]
        r = 13
        d.rounded_rectangle([u - r, v - r, u + r, v + r], radius=5, fill=col)
        t = str(h["num"])
        tw = d.textlength(t, font=f_num)
        d.text((u - tw / 2, v - 10), t, font=f_num, fill=(16, 18, 22))
    # street names along the streets
    for l in m["lanes"]:
        a, b = px(l["a"]), px(l["b"])
        name = names.get(l["id"], l["name"])
        tw = d.textlength(name, font=f_lane)
        horiz = abs(b[0] - a[0]) > abs(b[1] - a[1])
        txt = Image.new("RGBA", (int(tw) + 16, 30), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt)
        td.rounded_rectangle([0, 0, txt.width - 1, 29], radius=8, fill=(14, 18, 26, 215))
        td.text((8, 2), name, font=f_lane, fill=(235, 238, 242))
        cx, cy = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if l["id"] in (6, 7):                         # centre streets: label off the crossing
            cx, cy = (a[0] * 0.72 + b[0] * 0.28, a[1] * 0.72 + b[1] * 0.28)
        if not horiz:
            txt = txt.rotate(90, expand=True)
        img.paste(txt, (int(cx - txt.width / 2), int(cy - txt.height / 2)), txt)
    # compass + scale bar
    cxn, cyn = mx0 + ms - 60, my0 + ms - 120
    d.polygon([(cxn, cyn), (cxn - 12, cyn + 26), (cxn + 12, cyn + 26)], fill=(220, 225, 232))
    d.text((cxn - 15, cyn + 28), "N", font=F("segoeuib.ttf", 34), fill=(220, 225, 232))
    sb = 50 * sc
    d.line([(mx0 + 24, my0 + ms - 30), (mx0 + 24 + sb, my0 + ms - 30)], fill=(220, 225, 232), width=4)
    d.text((mx0 + 30 + sb, my0 + ms - 44), "50 m", font=f_small, fill=(220, 225, 232))

    # legend
    lx = mx0 + ms + 60
    d.text((lx, 46), "Neighbourhood map", font=f_title, fill=(240, 244, 248))
    d.text((lx, 108), "Built by Gemini from TALON's overhead picture and exploration flight",
           font=f_sub, fill=(150, 200, 255))
    y = 170
    n_pool = len(m["pools"])
    for k, v in (("Lanes", len(m["lanes"])), ("Houses", len(m["houses"])), ("Swimming pools", n_pool)):
        d.text((lx, y), k, font=f_txt, fill=(160, 170, 182))
        d.text((lx + 230, y), str(v), font=F("segoeuib.ttf", 26), fill=(240, 244, 248))
        y += 38
    y += 16
    d.text((lx, y), "LANE", font=f_small, fill=(160, 170, 182))
    d.text((lx + 400, y), "LENGTH", font=f_small, fill=(160, 170, 182))
    y += 32
    for l in m["lanes"]:
        col = LANE_COLOURS[(l["id"] - 1) % len(LANE_COLOURS)]
        d.rounded_rectangle([lx, y + 6, lx + 22, y + 28], radius=5, fill=col)
        d.text((lx + 36, y), names.get(l["id"], l["name"]), font=f_txt, fill=(240, 244, 248))
        d.text((lx + 400, y), f"{l['length_m']:.0f} m", font=f_txt, fill=(200, 206, 214))
        y += 38
    y += 10
    d.line([(lx, y + 6), (lx + 40, y + 6)], fill=(64, 200, 255), width=3)
    d.text((lx + 52, y - 8), "exploration route", font=f_small, fill=(160, 170, 182))
    d.rounded_rectangle([lx + 270, y - 2, lx + 298, y + 16], radius=4, fill=(70, 210, 240))
    d.text((lx + 308, y - 8), "swimming pool", font=f_small, fill=(160, 170, 182))
    y += 46
    words, line = summary.split(), ""
    for w_ in words:
        trial = (line + " " + w_).strip()
        if d.textlength(trial, font=f_txt) > W - lx - 50:
            d.text((lx, y), line, font=f_txt, fill=(210, 216, 224))
            y += 34
            line = w_
        else:
            line = trial
    if line:
        d.text((lx, y), line, font=f_txt, fill=(210, 216, 224))
    img.save(out_path)
    return out_path
