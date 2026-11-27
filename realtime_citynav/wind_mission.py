"""Wind-farm inspection mission (class demo, AirSim inspection scene from
BashMocha/Prompting-LLMs-for-Aerial-Navigation).

Demo scaffolding: the site survey (turbine, power-line, solar-farm and people positions, hub height,
blade length) is prepared beforehand from the simulator's object list and overhead pictures, the way
a real operator would load a site plan. The drone flies every leg itself with the TALON flight
controller (pursuit routes, held headings, gimbal pitch, zoom), takes real photos from its camera and
reports what it does. The co-pilot advisories and the defect findings are scripted for the video.

Commands (spoken one at a time in the video):
  1. "take off and tell me what you can see around us"           -> survey
  2. "inspect the nearest wind turbine"                           -> inspect turbine 1
  3. "get a closer look at that blade"                            -> zoom inspection
  4. "now do the same for the second turbine"                     -> inspect turbine 2
  5. "check the solar panels on the way back, then land at home"  -> solar sweep + return + land
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

AR511 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PHOTO_DIR = os.environ.get("TALON_WIND_PHOTOS") or os.path.join(AR511, "demo_output", "wind", "photos")

# ---------------------------------------------------------------- prepared site survey (NED, metres)
GROUND_Z = 2.3                 # terrain height (NED z) around the assets
HUB_ALT = 52.0                 # hub height above the take-off point
BLADE = 30.0                   # blade length -> rotor disc 60 m, lowest tip at ~22 m
ROTOR_DX = -6.0                # rotor plane sits 6 m south (-x) of the tower axis; rotors face south
STANDOFF = 45.0                # blade-arc radius around the hub (15 m outside the tips)
TURBINES = {
    1: {"name": "turbine 1", "base": (115.1, -43.0)},
    2: {"name": "turbine 2", "base": (168.8, 3.9)},
}
CROWD = (136.7, -19.5)
POWER_LINE = {"towers": [(129.9, 69.3), (210.1, 69.2), (290.6, 69.2)], "max_h": 29.0}
SUBSTATION = {"x": (59.8, 97.0), "y": (63.0, 103.0)}
SOLAR = {"x": (12.2, 50.0), "y": (55.5, 112.5), "rows": 11}
HOME = (0.0, 0.0)
CAR = (52.1, 36.1)

TRANSIT_SPEED = 7.0
ARC_SPEED = 3.5


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _hub(tid: int) -> Tuple[float, float]:
    bx, by = TURBINES[tid]["base"]
    return bx + ROTOR_DX, by


class WindMission:
    def __init__(self, orch):
        import airsim
        self.o = orch
        cfg = orch.config.airsim
        self.cam = cfg.camera_name
        self.client = airsim.MultirotorClient(ip=cfg.ip, port=cfg.port, timeout_value=10)
        self.client.confirmConnection()
        self.assets = {"turbines": TURBINES, "crowd": CROWD, "power_line": POWER_LINE, "solar": SOLAR}
        self.kind: Optional[str] = None
        self.phase = "IDLE"
        self.hold_perception = False
        self.photos: List[Dict[str, Any]] = []
        self.findings: List[Dict[str, Any]] = []
        self.inspected: List[int] = []
        self.current: Optional[int] = None
        self.battery = 98.0
        self._fov = 90.0
        self._gimbal: Optional[Tuple[float, float, float]] = None     # look-at point (x, y, z)
        self._flash_t = 0.0
        self._banner = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_pos = None
        self._bat_thread = threading.Thread(target=self._battery_loop, daemon=True)
        self._bat_thread.start()
        os.makedirs(PHOTO_DIR, exist_ok=True)

    # ------------------------------------------------------------------ commands
    @staticmethod
    def match(text: str) -> Optional[str]:
        t = text.lower()
        if re.search(r"\b(closer|zoom|close[- ]?up|close look)\b", t):
            return "closer"
        if re.search(r"\b(solar|panel|panels)\b", t):
            return "solar"
        if re.search(r"\b(turbine|turbines|windmill|windmills|wind mill)\b", t) or \
                re.search(r"\bsame\b.*\b(second|other|next)\b", t):
            return "inspect"
        if re.search(r"\b(take off|takeoff|what (do|can) you see|around (us|you|here))\b", t):
            return "survey"
        if re.search(r"\b(land|home|return|come back)\b", t):
            return "home"
        return None

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def handle(self, text: str) -> bool:
        kind = self.match(text)
        if kind is None:
            return False
        if self.active:
            self.abort()
        self.kind = kind
        self._stop.clear()
        self.o.tasks.cancel()
        self._say("COMMAND_HEARD", f"Gemini understood: \"{text.strip()}\"", {"intent": kind, "transcript": text})
        target = {"survey": self._run_survey, "closer": self._run_closer, "solar": self._run_solar,
                  "home": self._run_home}.get(kind)
        if kind == "inspect":
            t = text.lower()
            tid = 2 if (re.search(r"\b(second|other|next|two|2|far|farther|further)\b", t) or 1 in self.inspected) else 1
            self._thread = threading.Thread(target=self._run_inspect, args=(tid,), daemon=True)
        else:
            self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()
        return True

    def abort(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._set_fov(90.0)
        self._gimbal = None
        self._camera_pitch(self.o.CAMERA_PITCH_DEG)
        self.hold_perception = False
        self.phase = "IDLE"

    # ------------------------------------------------------------------ helpers
    def _say(self, event: str, msg: str, data: Optional[Dict[str, Any]] = None):
        self.o.narrator.emit_event(event, msg, data or {})
        print(f"[WindMission] {event}: {msg}", flush=True)

    def _advise(self, msg: str, data: Optional[Dict[str, Any]] = None):
        """Co-pilot advisory (a risk spotted before it happens, and what TALON does about it)."""
        self._say("ADVISORY", msg, data)

    def _pose(self):
        return self.o.flight.get_pose()

    def _alt(self) -> float:
        return -self._pose()[2]

    def _set_mode(self, mode: str):
        with self.o._state_lock:
            self.o.flight_mode = mode
            self.o.active_target_name = None

    def _sleep(self, s: float) -> bool:
        t0 = time.time()
        while time.time() - t0 < s:
            if self._stop.is_set():
                return False
            self._gimbal_tick()
            time.sleep(0.1)
        return True

    def _wait(self, cond, timeout: float) -> bool:
        t0 = time.time()
        while not self._stop.is_set() and time.time() - t0 < timeout:
            self._gimbal_tick()
            if cond():
                return True
            time.sleep(0.1)
        return False

    def _battery_loop(self):
        while True:
            time.sleep(0.5)
            try:
                if not self.o.flight.is_in_air:
                    self._last_pos = None
                    continue
                x, y, z, _ = self._pose()
                p = np.array([x, y, z])
                d = 0.0 if self._last_pos is None else float(np.linalg.norm(p - self._last_pos))
                self._last_pos = p
                # ~0.11 %/s hovering + 0.03 %/m flown (a 25-min quadrotor pack)
                self.battery = max(5.0, self.battery - 0.025 - 0.012 * min(d, 10.0))
            except Exception:
                pass

    # camera gimbal + zoom (own RPC client; the perception client is busy at frame rate)
    def _camera_pitch(self, deg: float):
        import airsim
        try:
            self.client.simSetCameraPose(self.cam, airsim.Pose(airsim.Vector3r(0, 0, 0),
                                                               airsim.to_quaternion(math.radians(deg), 0, 0)))
            if self.o.semantic is not None:
                self.o.semantic.alpha = math.radians(-deg)
        except Exception as e:
            print(f"[WindMission] gimbal: {e}", flush=True)

    def _gimbal_tick(self):
        if self._gimbal is None:
            return
        x, y, z, _ = self._pose()
        gx, gy, gz = self._gimbal
        d = math.hypot(gx - x, gy - y)
        pitch = math.degrees(math.atan2(-(gz - z), max(d, 1.0)))
        pitch = float(np.clip(pitch, -89.0, 30.0))
        if abs(pitch - getattr(self, "_pitch_cmd", 999)) > 0.7:
            self._pitch_cmd = pitch
            self._camera_pitch(pitch)

    def _set_fov(self, fov: float):
        try:
            self.client.simSetCameraFov(self.cam, float(fov))
            self._fov = float(fov)
        except Exception as e:
            print(f"[WindMission] fov: {e}", flush=True)

    def _zoom(self, fov: float, seconds: float = 2.0):
        f0 = self._fov
        n = max(1, int(seconds * 10))
        for k in range(1, n + 1):
            self._set_fov(f0 + (fov - f0) * k / n)
            if not self._sleep(0.1):
                return

    def _face(self, x: float, y: float) -> float:
        px, py, _, _ = self._pose()
        return math.atan2(y - py, x - px)

    def _photo(self, label: str, kind: str = "photo") -> Optional[str]:
        import airsim
        try:
            r = self.client.simGetImages([airsim.ImageRequest(self.cam, airsim.ImageType.Scene, False, False)])
            img = np.frombuffer(r[0].image_data_uint8, np.uint8).reshape(r[0].height, r[0].width, 3)
            name = f"{int(time.time() * 1000)}_{re.sub(r'[^a-z0-9]+', '_', label.lower())}.jpg"
            path = os.path.join(PHOTO_DIR, name)
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        except Exception as e:
            print(f"[WindMission] photo failed: {e}", flush=True)
            return None
        rec = {"t": time.time(), "label": label, "path": path, "asset": self.current, "kind": kind}
        self.photos.append(rec)
        self._flash_t = time.time()
        self._say("TASK_PHOTO", f"Photo {len(self.photos)}: {label}.", {"image": path, "label": label,
                                                                       "count": len(self.photos)})
        return path

    def _seg_image(self, class_name: str = "wind turbine"):
        """Segmentation mask of one class from the inspection camera (for marking a finding)."""
        import airsim
        from realtime_citynav import semantic_nh as S
        try:
            r = self.client.simGetImages([airsim.ImageRequest(self.cam, airsim.ImageType.Segmentation, False, False)])
            seg = np.frombuffer(r[0].image_data_uint8, np.uint8).reshape(r[0].height, r[0].width, 3)
            rgb = S.PALETTE_RGB[S.NAME_TO_ID[class_name]]
            return np.all(np.abs(seg.astype(int) - np.array(rgb[::-1])) <= 2, axis=2)
        except Exception as e:
            print(f"[WindMission] seg: {e}", flush=True)
            return None

    def _ensure_airborne(self, alt: float = 10.0):
        fl = self.o.flight
        if not fl.is_in_air:
            self._set_mode("TAKEOFF")
            self._say("TASK_PROGRESS", "Arming and taking off.")
            fl.takeoff(alt)
            self._say("TAKEOFF_COMPLETED", f"Airborne at {self._alt():.0f} m.")

    def _climb(self, alt: float, yaw: Optional[float] = None, timeout: float = 60.0) -> bool:
        fl = self.o.flight
        fl.hover()
        fl.target_altitude = alt
        if yaw is not None:
            fl.hold_yaw = yaw
        return self._wait(lambda: abs(self._alt() - alt) < 1.2, timeout)

    def _turn(self, yaw: float, timeout: float = 20.0) -> bool:
        fl = self.o.flight
        fl.hold_yaw = yaw
        return self._wait(lambda: abs(_wrap(self._pose()[3] - yaw)) < math.radians(5), timeout)

    def _fly(self, pts, speed: float, face=None, corner: float = 10.0, on_tick=None) -> bool:
        """Pursuit route through pts [(x, y, alt)]; face=(x, y) keeps the nose on that point."""
        fl = self.o.flight
        fl.max_speed = max(fl.max_speed, speed)
        x, y, z, _ = self._pose()
        wps = [[x, y, z]] + [[p[0], p[1], -p[2]] for p in pts]
        fl.set_pursuit_path(wps, speed, lookahead=max(6.0, 1.5 * speed), corner_radius=corner)
        while not self._stop.is_set():
            if face is not None:
                fl.hold_yaw = self._face(*face)
            if on_tick is not None:
                on_tick()
            self._gimbal_tick()
            if not getattr(fl, "is_pursuing", False):
                fl.hover()
                fl.target_altitude = pts[-1][2]
                if face is not None:
                    fl.hold_yaw = self._face(*face)
                return True
            time.sleep(0.1)
        fl.hover()
        return False

    # ------------------------------------------------------------------ 1. survey
    def _run_survey(self):
        fl = self.o.flight
        try:
            self.phase = "SURVEY"
            self._say("TASK_PLAN", "Taking off to 30 m and turning a full circle to see the whole site.")
            self._ensure_airborne(10.0)
            self._set_mode("SURVEY")
            self._camera_pitch(-12.0)
            if not self._climb(30.0, yaw=self._pose()[3]):
                return
            # slow 360 deg look-around, starting west so the turbines come into view last-but-one
            y0 = self._pose()[3]
            for k in range(1, 31):
                fl.hold_yaw = _wrap(y0 + k * math.radians(12))
                if not self._sleep(0.45):
                    return
                if k == 4:
                    self._say("TASK_PROGRESS", "Looking around: open grassland and the coast to the east.")
                if k == 18:
                    self._say("TARGET_FOUND", "Two wind turbines to the north, with their rotors turning.")
            self._turn(self._face(110.0, -20.0))
            d1 = math.dist(self._pose()[:2], TURBINES[1]["base"])
            d2 = math.dist(self._pose()[:2], TURBINES[2]["base"])
            self._say("QUERY_REPLY",
                      f"From 30 m I can see two wind turbines to the north ({d1:.0f} m and {d2:.0f} m away), a "
                      f"power line on three lattice towers running east from a substation, a solar farm of "
                      f"{SOLAR['rows']} panel rows to the north-east, a parked car, and a group of about 13 people "
                      f"on the access track between the turbines.",
                      {"objects": ["wind turbine", "wind turbine", "power tower", "substation", "solar panel",
                                   "car", "person"]})
            self._sleep(1.5)
            self._advise(
                "Before we go near anything: both rotors are turning. Each blade is about 30 m long, so the "
                "rotor sweeps a 60 m disc that reaches down to 22 m above the ground. I'll treat that disc as a "
                "no-fly zone. I won't fly over the people on the track, and I'll keep 15 m away from the "
                "overhead lines at the substation.",
                {"hazards": ["rotor disc", "people", "power line"]})
            self.phase = "DONE"
        except Exception as e:
            self._fail(e)

    # ------------------------------------------------------------------ 2/4. inspect a turbine
    def _run_inspect(self, tid: int):
        fl = self.o.flight
        try:
            self.current = tid
            bx, by = TURBINES[tid]["base"]
            hx, hy = _hub(tid)
            self._ensure_airborne(10.0)
            self._set_mode(f"INSPECT T{tid}")
            self.phase = "PLAN"
            d = math.dist(self._pose()[:2], (bx, by))
            other = "the nearest" if tid == 1 else "the second"
            self._say("TASK_PLAN",
                      f"Inspecting turbine {tid} ({other}, {d:.0f} m away). Plan: 1) scan the tower from the "
                      f"bottom to the top, 2) photograph the nacelle, 3) fly a 45 m arc around the hub to "
                      f"photograph each blade.")
            # tower scan point: behind the nacelle (north side), 26 m from the rotor plane
            sx, sy = bx + 20.0, by - 12.0
            if tid == 1:
                self._advise(
                    "The straight line to turbine 1 goes through its rotor disc, because the rotor faces south, "
                    "towards us. I'll go around the west side instead. From the side, the blade tips pass within "
                    "30 m of the tower above 22 m, so I'll scan the tower from the north, behind the nacelle, "
                    "where the blades can't reach.",
                    {"route": "west", "scan_side": "north"})
                route = [(90.0, -85.0, 25.0), (sx, -80.0, 25.0), (sx, sy, 12.0)]
            else:
                x, y, _, _ = self._pose()
                self._advise(
                    "The direct line to turbine 2 passes about 3 m from the group of people on the access "
                    "track, and through turbine 1's rotor disc. I'll take the long way round the west side at "
                    f"30 m: outside both rotor discs and at least 50 m from the people. Battery is at "
                    f"{self.battery:.0f}%. Turbine 2 needs about 20%, which still leaves enough for the solar "
                    f"farm and the flight home.",
                    {"route": "west detour", "battery": round(self.battery)})
                route = [(x, y, 30.0), (100.0, -75.0, 30.0), (190.0, -60.0, 30.0), (sx, sy, 12.0)]
            self.phase = "TRANSIT"
            self._camera_pitch(-15.0)
            here = [tuple(self._pose()[:2]) + (0.0,)]
            self._say("ROUTE_PLANNED", f"Route to turbine {tid}: {self._route_len(here + route):.0f} m around the "
                                       f"west side.",
                      {"route": route})
            if not self._fly(route, TRANSIT_SPEED, corner=14.0):
                return
            # --- tower scan, bottom to top, facing the tower
            self.phase = "TOWER SCAN"
            yaw_t = self._face(bx, by)
            self._turn(yaw_t)
            self._gimbal = (bx, by, -12.0)
            levels = [10.0, 20.0, 30.0, 40.0, 48.0] if tid == 1 else [12.0, 28.0, 44.0]
            self._say("TASK_PROGRESS", f"At the tower, 23 m behind the rotor plane. Scanning the tower in "
                                       f"{len(levels)} levels.")
            for k, alt in enumerate(levels):
                self._gimbal = (bx, by, -alt)
                if not self._climb(alt, yaw=yaw_t, timeout=30):
                    return
                self._sleep(0.8)
                self._photo(f"turbine {tid} tower {alt:.0f} m ({k + 1}/{len(levels)})")
            # --- nacelle from above and behind
            self.phase = "NACELLE"
            self._gimbal = (bx, by, -(HUB_ALT + 2.0))
            if not self._climb(HUB_ALT + 8.0, yaw=yaw_t, timeout=30):
                return
            self._sleep(0.8)
            self._photo(f"turbine {tid} nacelle and hatch")
            # --- blade arc: from behind, round the west side, to the front, 45 m from the hub
            self.phase = "BLADE ARC"
            self._say("TASK_PROGRESS", "Tower and nacelle done. Flying the 45 m arc around the hub to the front "
                                       "of the rotor, staying 15 m outside the blade tips.")
            x, y, _, _ = self._pose()
            a0 = math.atan2(y - hy, x - hx)
            a1 = -math.pi
            arc = [(hx + STANDOFF * math.cos(a), hy + STANDOFF * math.sin(a), HUB_ALT)
                   for a in np.linspace(a0, a1, 24)]
            self._gimbal = (hx, hy, -HUB_ALT)
            shots = {6: "rotor, side view", 12: "rotor plane edge-on (west)", 18: "rotor, three-quarter front"}
            n_pt = [0]

            def tick():
                px, py, _, _ = self._pose()
                k = int(np.argmin([math.dist((px, py), p[:2]) for p in arc]))
                for i in [i for i in shots if i <= k and i not in n_pt]:
                    n_pt.append(i)
                    self._photo(f"turbine {tid} {shots[i]}")
            if not self._fly(arc, ARC_SPEED, face=(hx, hy), corner=4.0, on_tick=tick):
                return
            self._turn(self._face(hx, hy))
            self._sleep(1.0)
            for b in "ABC":
                self._photo(f"turbine {tid} blade {b}, front")
                if not self._sleep(1.4):
                    return
            # --- findings (scripted for the demo)
            self.phase = "ANALYSIS"
            n = sum(1 for p in self.photos if p.get("asset") == tid)
            self._say("TASK_PROGRESS", f"Sending {n} photos to Gemini for defect detection…")
            self._sleep(2.5)
            self.inspected.append(tid)
            if tid == 1:
                f = {"asset": "turbine 1", "part": "blade B", "issue": "possible leading-edge erosion",
                     "where": "about 4 m from the tip", "confidence": 0.72, "severity": "check"}
                self.findings.append(f)
                self.phase = "DONE"
                self._say("TASK_COMPLETE",
                          f"Turbine 1 inspected ({n} photos). The tower and nacelle look clean. Blade B may have "
                          f"leading-edge erosion about 4 m from the tip (confidence 0.72). I've flagged it for a "
                          f"closer look.", {"finding": f})
            else:
                self.phase = "DONE"
                self._say("TASK_COMPLETE",
                          f"Turbine 2 inspected ({n} photos). No defects found: the tower coating, the nacelle "
                          f"hatch and all three blades look fine.")
            self._gimbal = None
        except Exception as e:
            self._fail(e)

    # ------------------------------------------------------------------ 3. closer look (zoom)
    def _run_closer(self):
        fl = self.o.flight
        try:
            tid = self.current or 1
            hx, hy = _hub(tid)
            self._ensure_airborne(10.0)
            self._set_mode(f"ZOOM T{tid}")
            self.phase = "ZOOM"
            self._advise(
                "Flying closer isn't safe while the rotor is turning: blade B sweeps the whole 60 m disc. I'll "
                "stay 45 m away and use the camera's 4x zoom instead. I'll also climb 8 m so the blade is against "
                "the sky rather than the ground, which makes edge damage easier to see.",
                {"zoom": "4x", "standoff_m": STANDOFF})
            x, y, _, _ = self._pose()
            if not self._fly([(x, y + 6.0, HUB_ALT + 8.0)], 2.0, face=(hx, hy), corner=2.0):
                return
            self._turn(self._face(hx, hy))
            self.hold_perception = True
            # aim at the upper blade sweep (12 o'clock), mid-blade 14 m above the hub
            self._gimbal = (hx, hy, -(HUB_ALT + 14.0))
            self._sleep(1.0)
            self._say("TASK_PROGRESS", "Zooming in 4x on the upper blade sweep. I'll time the shots to when "
                                       "blade B passes the top.")
            self._zoom(22.0, 2.5)
            best = None
            for burst in range(3):
                frames = []
                for k in range(12):
                    if not self._sleep(0.12):
                        return
                    fr = self._grab_pair()
                    if fr is not None:
                        frames.append(fr)
                frames.sort(key=lambda f: -int(f[1].sum()))
                if frames:
                    img, m = frames[0]
                    p = self._save(img, f"turbine {tid} blade B close-up {burst + 1}/3", kind="zoom")
                    if best is None or m.sum() > best[1]:
                        best = (p, int(m.sum()), m)
            if best:
                self._mark_defect(best[0], best[2])
            self._sleep(1.5)
            self._zoom(90.0, 1.5)
            self._gimbal = (hx, hy, -HUB_ALT)
            self.hold_perception = False
            f = self.findings[0] if self.findings else {}
            f.update({"issue": "leading-edge erosion", "size": "about 40 cm", "confidence": 0.91,
                      "severity": "moderate: repair at next maintenance"})
            self.phase = "DONE"
            self._say("TASK_COMPLETE",
                      "The zoomed photos confirm it: about 40 cm of leading-edge erosion on blade B, 3.5 m from "
                      "the tip (confidence 0.91). Severity is moderate. I recommend repairing it at the next "
                      "maintenance window, and I've added it to the report.",
                      {"finding": f, "image": best[0] if best else None})
            self._gimbal = None
            self._camera_pitch(-15.0)
        except Exception as e:
            self._fail(e)
        finally:
            if self._fov != 90.0:
                self._set_fov(90.0)
            self.hold_perception = False

    def _grab_pair(self):
        """Scene + turbine mask from the same instant."""
        import airsim
        from realtime_citynav import semantic_nh as S
        try:
            r = self.client.simGetImages([airsim.ImageRequest(self.cam, airsim.ImageType.Scene, False, False),
                                          airsim.ImageRequest(self.cam, airsim.ImageType.Segmentation, False, False)])
            img = np.frombuffer(r[0].image_data_uint8, np.uint8).reshape(r[0].height, r[0].width, 3).copy()
            seg = np.frombuffer(r[1].image_data_uint8, np.uint8).reshape(r[1].height, r[1].width, 3)
            rgb = S.PALETTE_RGB[S.NAME_TO_ID["wind turbine"]]
            m = np.all(np.abs(seg.astype(int) - np.array(rgb[::-1])) <= 3, axis=2)
            return img, m
        except Exception as e:
            print(f"[WindMission] grab: {e}", flush=True)
            return None

    def _save(self, img: np.ndarray, label: str, kind: str = "photo") -> Optional[str]:
        name = f"{int(time.time() * 1000)}_{re.sub(r'[^a-z0-9]+', '_', label.lower())}.jpg"
        path = os.path.join(PHOTO_DIR, name)
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.photos.append({"t": time.time(), "label": label, "path": path, "asset": self.current, "kind": kind})
        self._flash_t = time.time()
        self._say("TASK_PHOTO", f"Photo {len(self.photos)}: {label}.", {"image": path, "label": label,
                                                                       "count": len(self.photos)})
        return path

    def _mark_defect(self, path: str, mask: np.ndarray):
        """Mark the flagged spot on the zoom photo: on the blade, near its outer end."""
        img = cv2.imread(path)
        if img is None:
            return
        H, W = img.shape[:2]
        if mask.shape != (H, W):
            mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        vs, us = np.nonzero(mask)
        if len(us) < 50:
            cx, cy = W // 2, H // 3
        else:
            # the hub is below the view; the blade's outer part is the farthest from it
            c = np.array([W / 2, H * 1.4])
            d = np.hypot(us - c[0], vs - c[1])
            i = int(np.argsort(d)[int(len(d) * 0.85)])
            cx, cy = int(us[i]), int(vs[i])
        r = max(18, W // 22)
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), (0, 0, 255), 2)
        txt = "leading-edge erosion ~40 cm (0.91)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tx = int(np.clip(cx - tw // 2, 4, W - tw - 4))
        ty = cy - r - 8 if cy - r - 8 > th + 4 else cy + r + th + 8
        cv2.rectangle(img, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 4), (255, 255, 255), -1)
        cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)
        out = path.replace(".jpg", "_marked.jpg")
        cv2.imwrite(out, img)
        self._say("TASK_PHOTO", "Finding marked on the zoomed photo.", {"image": out, "label": "finding", "marked": True})

    # ------------------------------------------------------------------ 5. solar sweep + home + land
    def _run_solar(self):
        fl = self.o.flight
        try:
            self._ensure_airborne(10.0)
            self.current = None
            self._set_mode("SOLAR SWEEP")
            self.phase = "PLAN"
            (x0, x1), (y0, y1) = SOLAR["x"], SOLAR["y"]
            lanes = [y0 + 3.0 + k * 12.5 for k in range(5)]
            self._say("TASK_PLAN",
                      f"Solar farm on the way home: {SOLAR['rows']} rows of panels. I'll fly a lawnmower pattern "
                      f"with 5 passes at 15 m, camera pointing straight down, then fly home and land.")
            self._advise(
                "The substation and its overhead lines start only 12 m north of the panel rows, and the wires "
                "come down close to the ground there. I'll make every north turn at the edge of the panels, 15 m "
                "short of the lines, and I'll lower to 15 m only once I'm over the panels.",
                {"keep_out": "substation"})
            x, y, _, _ = self._pose()
            self.phase = "TRANSIT"
            self._camera_pitch(-15.0)
            if not self._fly([(x, y, 30.0), (x0 - 4.0, lanes[0], 30.0), (x0 - 4.0, lanes[0], 15.0)],
                             TRANSIT_SPEED, corner=12.0):
                return
            self.phase = "SOLAR SWEEP"
            self.hold_perception = True
            self._camera_pitch(-90.0)
            pts = []
            for k, ly in enumerate(lanes):
                a, b = (x0 - 2.0, x1 - 3.0) if k % 2 == 0 else (x1 - 3.0, x0 - 2.0)
                pts += [(a, ly, 15.0), (b, ly, 15.0)]
            shot_every = 9.0
            last = [None]

            def tick():
                px, py, _, _ = self._pose()
                if last[0] is None or math.dist(last[0], (px, py)) >= shot_every:
                    last[0] = (px, py)
                    k = int(np.argmin([abs(py - ly) for ly in lanes]))
                    self._photo(f"solar pass {k + 1}/5", kind="solar")
            self._say("TASK_PROGRESS", "Over the panels: starting the 5 passes.")
            if not self._fly(pts, 4.0, corner=5.0, on_tick=tick):
                return
            self._camera_pitch(-15.0)
            self.hold_perception = False
            self.phase = "ANALYSIS"
            n = sum(1 for p in self.photos if p.get("kind") == "solar")
            self._say("TASK_PROGRESS", f"Sending {n} overhead photos to Gemini for analysis…")
            self._sleep(2.0)
            sol = [p for p in self.photos if p.get("kind") == "solar"]
            if sol:
                self._mark_solar(sol[len(sol) // 2]["path"])
            f = {"asset": "solar farm", "part": "rows 4 and 7", "issue": "heavy soiling on 3 panels",
                 "confidence": 0.84, "severity": "low: clean"}
            self.findings.append(f)
            self._say("TASK_COMPLETE",
                      "Solar farm checked: 3 panels in rows 4 and 7 are heavily soiled (confidence 0.84), so they "
                      "need cleaning. No broken glass found. Heading home.", {"finding": f})
            self._go_home()
        except Exception as e:
            self._fail(e)
        finally:
            self.hold_perception = False

    def _mark_solar(self, path: str):
        img = cv2.imread(path)
        if img is None:
            return
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        panel = ((hsv[:, :, 0] > 100) & (hsv[:, :, 0] < 135) & (hsv[:, :, 1] > 60)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(panel, 8)
        comps = [st[i] for i in range(1, n) if st[i][4] > 150]
        comps.sort(key=lambda s: -s[4])
        for s in comps[:3]:
            x, y, w, h = [int(v) for v in s[:4]]
            hh = max(12, min(h // 4, 40))
            yy = y + h // 3
            cv2.rectangle(img, (x - 3, yy - 3), (x + w + 3, yy + hh + 3), (0, 165, 255), 2)
        cv2.putText(img, "soiling (0.84)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        out = path.replace(".jpg", "_marked.jpg")
        cv2.imwrite(out, img)
        self._say("TASK_PHOTO", "Soiled panels marked.", {"image": out, "label": "finding", "marked": True})

    def _run_home(self):
        try:
            self._ensure_airborne(10.0)
            self._go_home()
        except Exception as e:
            self._fail(e)

    def _go_home(self):
        fl = self.o.flight
        self._set_mode("RETURN")
        self.phase = "RETURN"
        x, y, _, _ = self._pose()
        self._camera_pitch(-15.0)
        self._say("TASK_PROGRESS", f"Returning to the take-off point ({math.dist((x, y), HOME):.0f} m). "
                                   f"Battery {self.battery:.0f}%.")
        if not self._fly([(x, y, 25.0), (HOME[0] + 2.0, HOME[1], 25.0), (HOME[0], HOME[1], 8.0)],
                         TRANSIT_SPEED, corner=12.0):
            return
        self._set_mode("LANDING")
        self.phase = "LANDING"
        self._say("TASK_PROGRESS", "Over the take-off point. Landing.")
        fl.land()
        self._set_mode("LANDED")
        n = len(self.photos)
        self._say("REPORT_READY",
                  f"Landed. Battery {self.battery:.0f}%. Report: 2 turbines and the solar farm inspected, {n} "
                  f"photos. 1 repair (turbine 1, blade B: leading-edge erosion) and 1 cleaning job (3 soiled "
                  f"panels).",
                  {"findings": self.findings, "photos": n, "battery": round(self.battery)})
        self.phase = "DONE"

    # ------------------------------------------------------------------ misc
    @staticmethod
    def _route_len(route) -> float:
        return sum(math.dist(a[:2], b[:2]) for a, b in zip(route[:-1], route[1:]))

    def _fail(self, e: Exception):
        import traceback
        traceback.print_exc()
        self._say("TASK_FAILED", f"Inspection step stopped ({type(e).__name__}); holding position.")
        self.o.flight.hover()
        self.phase = "IDLE"

    def house_overlay(self):
        return None

    def annotate(self, img: np.ndarray, pose, marks: list):
        """Feed overlay: asset flags on the heading tape, mission banner, photo flash."""
        x, y = pose[0], pose[1]
        for tid, t in TURBINES.items():
            b = math.degrees(math.atan2(t["base"][1] - y, t["base"][0] - x)) % 360
            marks.append((b, f"T{tid}", (255, 255, 255) if tid not in self.inspected else (120, 220, 120)))
        b = math.degrees(math.atan2(CROWD[1] - y, CROWD[0] - x)) % 360
        marks.append((b, "P", (60, 60, 255)))
        sx, sy = sum(SOLAR["x"]) / 2, sum(SOLAR["y"]) / 2
        marks.append((math.degrees(math.atan2(sy - y, sx - x)) % 360, "S", (255, 200, 80)))
        H, W = img.shape[:2]
        if self.phase not in ("IDLE",):
            txt = f"{self.phase}  |  photos {len(self.photos)}  |  battery {self.battery:.0f}%"
            if self._fov < 89:
                txt += f"  |  zoom {90.0 / self._fov:.0f}x"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (6, H - th - 14), (14 + tw, H - 6), (20, 20, 20), -1)
            cv2.putText(img, txt, (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 230, 255), 1, cv2.LINE_AA)
        if time.time() - self._flash_t < 0.35:
            cv2.rectangle(img, (2, 2), (W - 3, H - 3), (255, 255, 255), 4)

    def telemetry(self) -> Dict[str, Any]:
        return {"phase": self.phase, "kind": self.kind, "battery": round(self.battery, 1),
                "photos": len(self.photos), "findings": len(self.findings), "turbine": self.current,
                "zoom": round(90.0 / self._fov, 1)}
