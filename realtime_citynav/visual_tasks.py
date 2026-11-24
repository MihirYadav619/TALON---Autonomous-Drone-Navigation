"""Camera-grounded operator tasks: "move to the red building in front", "hover over the
swimming pool", "land on the nearest building towards the left", "fly over the red car".

    parse_command(text)  -> TaskSpec | None           (deterministic, no LLM)
    ObjectTracker        -> world-frame objects built only from camera detections
    VisualTaskManager    -> search -> select -> approach -> act, re-planned on every frame;
                            a new command at any moment replaces the running task
"""

from __future__ import annotations

import difflib
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

# ------------------------------------------------------------------ vocabulary
OBJECT_SYNONYMS: Dict[str, List[str]] = {
    "car": ["car", "cars", "vehicle", "sedan", "suv", "truck", "van", "auto"],
    "house": ["house", "houses", "building", "buildings", "home", "roof", "rooftop", "bungalow", "villa"],
    "swimming pool": ["swimming pool", "pool", "swimming pole", "swiming pool", "swimming"],
    "tree": ["tree", "trees"],
    "bench": ["bench", "benches"],
    "lamp": ["lamp", "street light", "streetlight", "lamp post", "lamppost", "light pole"],
    "sign": ["stop sign", "street sign", "road sign", "sign", "signboard"],
    "bin": ["bin", "dustbin", "trash can", "garbage can"],
    "rock": ["rock", "rocks", "boulder"],
}
# Things an operator might ask for that this camera has no class for (honest refusal).
UNSUPPORTED = ["pothole", "potholes", "crack", "person", "people", "dog", "cat", "bicycle", "bike", "mailbox"]
COLOURS = {"red": "red", "blue": "blue", "white": "white", "black": "black", "grey": "grey", "gray": "grey",
           "silver": "grey", "green": "green", "yellow": "yellow", "orange": "orange", "brown": "brown",
           "purple": "purple", "cyan": "cyan"}
# A named colour also accepts close perceptual neighbours (shadows, roof tiles).
COLOUR_FAMILY = {"red": {"red", "orange", "brown"}, "brown": {"brown", "orange", "red"},
                 "orange": {"orange", "red", "brown", "yellow"}, "grey": {"grey", "white", "black"},
                 "white": {"white", "grey"}, "black": {"black", "grey"}, "blue": {"blue", "purple", "cyan"},
                 "purple": {"purple", "blue"}, "cyan": {"cyan", "blue", "green"}, "green": {"green", "cyan"},
                 "yellow": {"yellow", "orange"}}

ACTIONS = [  # (regex, action) - first match wins; order matters
    (r"\b(emergency|halt|abort|freeze)\b|^\s*(stop|hold)( now)?[.!]*\s*$|\bstop (here|now|moving)\b|\bhold position\b", "stop"),
    (r"\bland (on|at|over|onto|on top of)\b", "land_on"),
    (r"\b(hover|stay|hold) (over|above|on top of)\b", "hover_over"),
    (r"\b(fly|pass|go|move) (over|above|across)\b", "fly_over"),
    (r"\b(circle|orbit|go around|fly around|revolve around)\b", "orbit"),
    (r"\b(go|move|fly|navigate|head|proceed|approach|travel)\b.*\b(to|towards|toward|near)\b|\bapproach\b", "goto"),
    (r"^\s*land\b|\bland (now|here|the drone)\b", "land_here"),
    (r"\b(climb|ascend|rise|descend|go up|go down|altitude)\b", "altitude"),
    (r"\b(what|which|list|tell me|do you see|can you see|have you seen)\b", "query"),
]


@dataclass
class TaskSpec:
    action: str                       # goto | hover_over | land_on | fly_over | orbit | stop | land_here | altitude | query
    obj: Optional[str] = None         # canonical class, e.g. "car"
    colour: Optional[str] = None
    side: Optional[str] = None        # front | left | right | behind
    rank: str = "nearest"             # nearest | farthest
    altitude: Optional[float] = None
    unsupported: Optional[str] = None
    raw: str = ""

    def describe(self) -> str:
        parts = [self.rank if self.rank != "nearest" or self.side else "", self.colour or "", self.obj or ""]
        s = " ".join(p for p in parts if p)
        if self.side:
            s += {"front": " in front", "behind": " behind", "left": " on the left", "right": " on the right"}[self.side]
        return s.strip()


def _find_object(text: str) -> (Optional[str], Optional[str]):
    for canon, syns in OBJECT_SYNONYMS.items():          # longest phrases first per class
        for s in sorted(syns, key=len, reverse=True):
            if re.search(rf"\b{re.escape(s)}\b", text):
                return canon, None
    for word in UNSUPPORTED:
        if re.search(rf"\b{word}\b", text):
            return None, word
    # tolerate typos: compare each word / word pair with the vocabulary
    words = re.findall(r"[a-z]+", text)
    grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    vocab = {s: c for c, syns in OBJECT_SYNONYMS.items() for s in syns}
    best = None
    for g in grams:
        m = difflib.get_close_matches(g, vocab.keys(), n=1, cutoff=0.82)
        if m and (best is None or len(m[0]) > len(best)):
            best = m[0]
    if best:
        return vocab[best], None
    for g in grams:
        if difflib.get_close_matches(g, UNSUPPORTED, n=1, cutoff=0.85):
            return None, g
    return None, None


def parse_command(text: str) -> Optional[TaskSpec]:
    t = " " + text.lower().strip() + " "
    t = re.sub(r"[^\w\s.!]", " ", t)
    obj, unsupported = _find_object(t)
    action = None
    for pat, act in ACTIONS:
        if re.search(pat, t):
            # "stop sign" is an object, not a stop command
            if act == "stop" and obj == "sign" and "stop sign" in t and not re.search(r"\b(emergency|halt|abort)\b", t):
                continue
            action = act
            break
    if action is None and (obj or unsupported):
        action = "goto"                      # "the red car", "red car please"
    if action is None:
        return None
    spec = TaskSpec(action=action, obj=obj, unsupported=unsupported, raw=text)
    for w, c in COLOURS.items():
        if re.search(rf"\b{w}\b", t):
            spec.colour = c
            break
    if re.search(r"\b(in front|front|ahead|straight)\b", t):
        spec.side = "front"
    elif re.search(r"\bleft\b", t):
        spec.side = "left"
    elif re.search(r"\bright\b", t) and not re.search(r"\bright (now|away)\b", t):
        spec.side = "right"
    elif re.search(r"\b(behind|back of|rear)\b", t):
        spec.side = "behind"
    if re.search(r"\b(farthest|furthest)\b", t):
        spec.rank = "farthest"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(m|metre|metres|meter|meters)\b", t)
    if m:
        spec.altitude = float(m.group(1))
    if action in ("goto", "hover_over", "land_on", "fly_over", "orbit") and not (obj or unsupported):
        return None                           # e.g. "go to 20 m": not a visual task
    return spec


# ------------------------------------------------------------------ tracking
MERGE_RADIUS = {"car": 3.5, "house": 9.0, "swimming pool": 6.0, "tree": 3.0}


@dataclass
class Track:
    tid: int
    cls: str
    pos: np.ndarray
    top_z: float
    n: int = 1
    last_seen: float = field(default_factory=time.time)
    colours: Counter = field(default_factory=Counter)
    footprint: float = 0.0

    @property
    def colour(self) -> Optional[str]:
        """Prefer a chromatic colour once it holds a fair share of the votes: from some
        angles a painted car shows mostly glass and shadow and reads as grey."""
        if not self.colours:
            return None
        total = sum(self.colours.values())
        chroma = {c: n for c, n in self.colours.items() if c not in ("white", "grey", "black")}
        if chroma and max(chroma.values()) >= 0.3 * total:
            return max(chroma, key=chroma.get)
        return self.colours.most_common(1)[0][0]


class ObjectTracker:
    """Fuses per-frame detections into persistent world-frame objects."""

    def __init__(self):
        self.tracks: List[Track] = []
        self._next = 1
        self._lock = threading.Lock()

    def update(self, dets: List[Dict[str, Any]]) -> None:
        now = time.time()
        with self._lock:
            for d in dets:
                pos = np.asarray(d["world_pos"], float)
                r = MERGE_RADIUS.get(d["name"], 2.5)
                cands = [t for t in self.tracks if t.cls == d["name"] and np.linalg.norm(t.pos[:2] - pos[:2]) < r]
                if cands:
                    t = min(cands, key=lambda t: np.linalg.norm(t.pos[:2] - pos[:2]))
                    w = 1.0 / min(t.n + 1, 15)          # running mean, settles after ~15 sightings
                    t.pos = (1 - w) * t.pos + w * pos
                    t.top_z = (1 - w) * t.top_z + w * d["top_z"]
                    t.footprint = (1 - w) * t.footprint + w * d.get("footprint_m", 0.0)
                    t.n += 1
                    t.last_seen = now
                else:
                    t = Track(self._next, d["name"], pos.copy(), d["top_z"], footprint=d.get("footprint_m", 0.0))
                    self._next += 1
                    self.tracks.append(t)
                if d.get("color"):
                    t.colours[d["color"]] += 1
                d["track_id"] = t.tid

    def get(self, tid: int) -> Optional[Track]:
        with self._lock:
            return next((t for t in self.tracks if t.tid == tid), None)

    def snapshot(self, min_obs: int = 2) -> List[Track]:
        with self._lock:
            return [t for t in self.tracks if t.n >= min_obs]


def tree_clearance(tracks: List[Track], xy, min_top_alt: float = 0.0) -> float:
    """Horizontal distance from xy to the nearest seen tree taller than min_top_alt."""
    d = [math.hypot(t.pos[0] - xy[0], t.pos[1] - xy[1]) for t in tracks
         if t.cls == "tree" and -t.top_z > min_top_alt]
    return min(d) if d else float("inf")


def select_target(tracks: List[Track], spec: TaskSpec, ref_pose) -> Optional[Track]:
    """Pick the object the operator means, relative to the drone's pose when the
    command was given (so 'left' means the operator's left at that moment)."""
    x0, y0, _, yaw0 = ref_pose
    cands = []
    for t in tracks:
        if t.cls != spec.obj:
            continue
        if spec.colour:
            fam = COLOUR_FAMILY.get(spec.colour, {spec.colour})
            if t.colour not in fam:
                continue
        dx, dy = t.pos[0] - x0, t.pos[1] - y0
        fwd = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        right = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        bearing = math.degrees(math.atan2(right, fwd))
        if spec.side == "front" and not (fwd > 0 and abs(bearing) <= 45):
            continue
        if spec.side == "left" and not (right < 0 and abs(bearing) > 10):
            continue
        if spec.side == "right" and not (right > 0 and abs(bearing) > 10):
            continue
        if spec.side == "behind" and not (fwd < 0 and abs(bearing) >= 120):
            continue
        dist = math.hypot(dx, dy)
        # exact colour match first, then distance (or bearing for "in front")
        exact = 0 if (not spec.colour or t.colour == spec.colour) else 1
        key = abs(bearing) * 0.3 + dist if spec.side == "front" else dist
        if spec.action == "land_on" and tree_clearance(tracks, t.pos, -t.top_z - 3.0) < 7.0:
            exact += 2          # a tree overhangs this roof: only land there if nothing else fits
        if spec.rank == "farthest":
            key = -key
        cands.append((exact, key, t))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1]))
    return cands[0][2]


# ------------------------------------------------------------------ task manager
STANDOFF = {"house": 14.0, "car": 7.0, "swimming pool": 7.0, "tree": 7.0}
CLEARANCE = 6.0          # metres above an object's top when hovering over / landing on it
MIN_ALT = 9.0            # lowest hover height
SAFE_ALT = 18.0          # transit / orbit height: above the Neighborhood tree canopy (12-15 m)


class VisualTaskManager:
    """Runs one operator task at a time against the flight controller."""

    def __init__(self, orch):
        self.o = orch
        self.tracker = ObjectTracker()
        self.spec: Optional[TaskSpec] = None
        self.state = "IDLE"            # IDLE SEARCH APPROACH OVERHEAD DESCEND LANDING DONE FAILED
        self.target_id: Optional[int] = None
        self.ref_pose = None
        self.goal: Optional[np.ndarray] = None
        self.detail = ""
        self._stand_xy = None
        self._t_state = time.time()
        self._lock = threading.RLock()

    # -------------------------------------------------------------- helpers
    def _say(self, event: str, msg: str):
        self.detail = msg
        self.o.narrator.emit_event(event, msg)
        print(f"[Task] {event}: {msg}")

    def _set_state(self, s: str):
        self.state = s
        self._t_state = time.time()

    def _pose(self):
        return self.o.flight.get_pose()

    def telemetry(self) -> Dict[str, Any]:
        t = self.tracker.get(self.target_id) if self.target_id else None
        return {"state": self.state, "action": self.spec.action if self.spec else None,
                "target": self.spec.describe() if self.spec else None, "detail": self.detail,
                "target_pos": [round(float(v), 1) for v in t.pos] if t else None,
                "objects": len(self.tracker.snapshot())}

    # -------------------------------------------------------------- commands
    def start(self, spec: TaskSpec) -> None:
        with self._lock, self.o._state_lock:
            fl = self.o.flight
            self.spec, self.target_id, self.goal, self._stand_xy = spec, None, None, None
            self.o.active_target_name = spec.describe() or None
            if spec.action == "stop":
                self._set_state("DONE")
                fl.hover()
                self.o.flight_mode = "HOVERING"
                self._say("TASK_STOP", "Stopping. Holding position.")
                return
            if spec.action == "land_here":
                self._land("Landing here.")
                return
            if spec.action == "altitude":
                if spec.altitude is not None:
                    fl.hover()
                    fl.set_altitude(spec.altitude)
                    self.o.flight_mode = "HOVERING"
                    self._set_state("DONE")
                    self._say("TASK_ALTITUDE", f"Changing altitude to {spec.altitude:.0f} m.")
                return
            if spec.action == "query":
                self._set_state("DONE")
                self._say("QUERY_REPLY", self.describe_world())
                return
            if spec.unsupported:
                self._set_state("FAILED")
                fl.hover()
                self.o.flight_mode = "HOVERING"
                self._say("TASK_UNSUPPORTED",
                          f"I can't recognise a '{spec.unsupported}' with this camera, so I can't look for it. "
                          f"I can find cars, houses, swimming pools, trees, benches, lamps and signs.")
                return
            if not fl.is_in_air:
                fl.takeoff(altitude=self.o.config.flight.takeoff_altitude)
                fl.hover()
            self.ref_pose = self._pose()
            self.o.flight_mode = "TASK"
            self._say("TASK_STARTED", f"Task: {spec.action.replace('_', ' ')} → {spec.describe()}.")
            self._try_select(first=True)

    def fail(self, msg: str) -> None:
        """Abort the current task safely: hover in place and tell the operator."""
        with self._lock:
            self._set_state("FAILED")
            try:
                with self.o._state_lock:
                    self.o.flight.hover()
                    if self.o.flight_mode in ("TASK", "ORBIT", "NAVIGATING"):
                        self.o.flight_mode = "HOVERING"
            finally:
                self._say("TASK_FAILED", msg)

    def cancel(self) -> None:
        with self._lock:
            self.spec = None
            self._set_state("IDLE")

    # -------------------------------------------------------------- per-frame
    def on_detections(self, dets: List[Dict[str, Any]]) -> None:
        self.tracker.update(dets)
        # label boxes with the object's settled colour, not this frame's (shadows flip it)
        for d in dets:
            t = self.tracker.get(d.get("track_id")) if d.get("track_id") else None
            if t is not None and t.cls in ("car", "house") and t.colour:
                d["label"] = f"{t.colour} {t.cls}"
            if t is not None and t.tid == self.target_id and self.spec is not None:
                d["label"] = self._name(t)
        with self._lock:
            if self.spec is None or self.state in ("IDLE", "DONE", "FAILED", "LANDING"):
                return
            if self.o.flight_mode != "TASK":           # operator took over (stop, land, other command)
                self._set_state("IDLE")
                return
            if self.state == "SEARCH":
                if self._try_select():
                    return
                if self.o.flight.search_exhausted:
                    self._set_state("FAILED")
                    self.o.flight.hover()
                    self.o.flight_mode = "HOVERING"
                    self._say("TARGET_NOT_FOUND",
                              f"Searched all around and could not see a {self.spec.describe()}. Holding position.")
                return
            self._update_motion()

    def _try_select(self, first: bool = False) -> bool:
        t = select_target(self.tracker.snapshot(), self.spec, self.ref_pose)
        if t is None:
            if first:
                self._set_state("SEARCH")
                self.o.flight.set_target(None)      # in-place 360 deg camera sweep, then climb and sweep again
                self._say("TARGET_SEARCH", f"Looking for a {self.spec.describe()} with the camera.")
            return False
        self.target_id = t.tid
        self._target_colour = self.spec.colour or t.colour
        d = math.hypot(t.pos[0] - self.ref_pose[0], t.pos[1] - self.ref_pose[1])
        self._say("TARGET_FOUND", f"Found {self._name(t)} {d:.0f} m away "
                                  f"(object #{t.tid}, seen {t.n} times).")
        self._set_state("APPROACH")
        self._update_motion(force=True)
        return True

    # -------------------------------------------------------------- motion
    def _send_goal(self, goal: np.ndarray, force: bool = False):
        if force or self.goal is None or np.linalg.norm(goal - self.goal) > 1.5:
            self.goal = goal
            self.o.flight.set_target(goal)

    def _update_motion(self, force: bool = False) -> None:
        t = self.tracker.get(self.target_id)
        if t is None:
            return
        x, y, z, _ = self._pose()
        alt = -z
        top = -t.top_z
        over_alt = max(top + CLEARANCE, MIN_ALT)
        to = np.array([t.pos[0] - x, t.pos[1] - y])
        dist = float(np.linalg.norm(to))
        act = self.spec.action
        arrived = self.goal is not None and np.linalg.norm(np.array([x, y, z]) - self.goal) < 2.0 \
            and self.o.flight.last_cmd_velocity is not None and np.linalg.norm(self.o.flight.last_cmd_velocity[:2]) < 0.8

        transit_alt = max(SAFE_ALT, top + CLEARANCE)
        if act == "goto":
            stand = STANDOFF.get(t.cls, 6.0)
            if self.state == "APPROACH":
                if self._stand_xy is None or force:
                    self._stand_xy = self._clear_standoff(t, stand, x, y)
                hold_hi = max(transit_alt, self._canopy_alt(self._stand_xy) + 3.0)
                self._send_goal(np.array([self._stand_xy[0], self._stand_xy[1], -hold_hi]), force)
                if arrived:
                    self._set_state("FINAL")
                    low = self._safe_low_alt(self._stand_xy, over_alt, transit_alt)
                    self._send_goal(np.array([self._stand_xy[0], self._stand_xy[1], -low]), True)
            elif self.state == "FINAL" and (arrived or time.time() - self._t_state > 20):
                self._finish(f"Reached the {self._name(t)}; holding {stand:.0f} m from it at {-self._pose()[2]:.0f} m.")
        elif act in ("hover_over", "fly_over", "land_on"):
            if self.state == "APPROACH":
                self._send_goal(np.array([t.pos[0], t.pos[1], -transit_alt]), force)
                if arrived:
                    if act == "hover_over":
                        self._set_state("FINAL")
                        low = self._safe_low_alt(t.pos, over_alt, transit_alt)
                        self._send_goal(np.array([t.pos[0], t.pos[1], -low]), True)
                    elif act == "fly_over":
                        d = np.array([t.pos[0] - self.ref_pose[0], t.pos[1] - self.ref_pose[1]])
                        d = d / max(np.linalg.norm(d), 1e-3)
                        self._set_state("BEYOND")
                        self._send_goal(np.array([t.pos[0] + 15 * d[0], t.pos[1] + 15 * d[1], -transit_alt]), True)
                        self._say("TASK_PROGRESS", f"Passing over the {self._name(t)}.")
                    else:
                        self._set_state("DESCEND")
                        self._send_goal(np.array([t.pos[0], t.pos[1], -(top + 2.5)]), True)
                        self._say("TASK_PROGRESS", f"Above the {self._name(t)}; descending to land on it.")
            elif self.state == "FINAL" and (arrived or time.time() - self._t_state > 20):
                self._finish(f"Hovering over the {self._name(t)} at {-self._pose()[2]:.0f} m.")
            elif self.state == "BEYOND" and arrived:
                self._finish(f"Flew over the {self._name(t)}; holding position past it.")
            elif self.state == "DESCEND" and (arrived or time.time() - self._t_state > 25):
                self._land(f"Touching down on the {self._name(t)}.")
        elif act == "orbit":
            r = max(12.0, (t.footprint or 6.0) * 0.8 + 8.0) if self.spec.altitude is None else max(10.0, self.spec.altitude)
            with self.o._state_lock:
                self.o.flight.set_orbit_target(center_xyz=t.pos, radius=r, altitude=transit_alt,
                                               speed=3.0, facing="INWARD", revolutions=1.0, direction="CCW",
                                               target_name=t.cls)
                self.o.flight_mode = "ORBIT"
            self._set_state("DONE")
            self._say("ORBIT_STARTED", f"Circling the {self._name(t)} once at {r:.0f} m radius, {transit_alt:.0f} m altitude.")

    def _name(self, t: Track) -> str:
        col = self.spec.colour if (self.spec and self.spec.colour) else t.colour
        if t.tid == self.target_id and getattr(self, "_target_colour", None):
            col = self._target_colour          # keep one name for the target all task long
        return f"{col + ' ' if col and t.cls in ('car', 'house') else ''}{t.cls}"

    def _clear_standoff(self, t: Track, stand: float, x: float, y: float) -> np.ndarray:
        """Standoff point around the target, preferring the side facing the drone, at least
        5 m from any seen tree (the hover point is where the drone will descend)."""
        trees = self.tracker.snapshot()
        base = math.atan2(y - t.pos[1], x - t.pos[0])
        best, best_key = None, None
        for k in range(12):
            a = base + math.radians(30 * ((k + 1) // 2) * (1 if k % 2 else -1))
            p = np.array([t.pos[0] + stand * math.cos(a), t.pos[1] + stand * math.sin(a)])
            clear = tree_clearance(trees, p)
            key = (0 if clear >= 5.0 else 1, k)
            if best_key is None or key < best_key:
                best, best_key = p, key
        return best

    def _canopy_alt(self, xy, radius: float = 8.0) -> float:
        """Height of the tallest seen tree within `radius` of xy (0 if none)."""
        tops = [-t.top_z for t in self.tracker.snapshot()
                if t.cls == "tree" and math.hypot(t.pos[0] - xy[0], t.pos[1] - xy[1]) < radius]
        return max(tops) if tops else 0.0

    def _safe_low_alt(self, xy, low: float, high: float) -> float:
        """Descend to `low` only if no seen tree reaches that height within 5 m of xy;
        otherwise hold clear of the local canopy (3 m above its tallest tree)."""
        if tree_clearance(self.tracker.snapshot(), xy, low - 2.0) >= 5.0:
            return low
        return max(high, self._canopy_alt(xy) + 3.0)

    def _finish(self, msg: str):
        self._set_state("DONE")
        with self.o._state_lock:
            self.o.flight.hover()
            hold = -self.goal[2] if self.goal is not None else -self._pose()[2]
            self.o.flight.set_altitude(max(hold, MIN_ALT))
            self.o.flight_mode = "HOVERING"
        self._say("TASK_COMPLETE", msg)

    def _land(self, msg: str):
        """Straight vertical descent at 0.6 m/s over the current point, commanded directly
        (the cruise controller's obstacle field treats the roof as an obstacle and pushes
        the drone away). Touchdown = descent stalls AND the airframe reports contact; then
        the motors stop. AirSim's landAsync stops on eaves and still reports 'flying'."""
        self._set_state("LANDING")
        fl = self.o.flight
        x0, y0, _, _ = self._pose()
        with self.o._state_lock:
            fl.hover()
            self.o.flight_mode = "LANDING"            # flight loop stands down
        self._say("TASK_PROGRESS", msg)
        target_id = self.target_id

        def run():
            t0, hist, ok = time.time(), [], False
            while time.time() - t0 < 60:
                if self.state != "LANDING" or self.o.flight_mode != "LANDING":
                    return                               # operator gave a new command
                fl.descend_tick(x0, y0, 0.6)
                time.sleep(0.1)
                hist.append((time.time(), self._pose()[2]))
                hist = [h for h in hist if h[0] > time.time() - 1.2]
                if time.time() - t0 > 3 and len(hist) > 5 and hist[-1][1] - hist[0][1] < 0.05:
                    if fl.in_contact(t0):                # resting on something, not just braking
                        ok = True
                        break
                    hist = []
            alt = -self._pose()[2]
            with self.o._state_lock:
                if ok:
                    fl.disarm_after_touchdown()
                    self.o.flight_mode = "IDLE"
                else:
                    fl.hover()
                    self.o.flight_mode = "HOVERING"
            self._set_state("DONE" if ok else "FAILED")
            t = self.tracker.get(target_id) if target_id else None
            where = f"the {self._name(t)}" if t else "the ground"
            self._say("TASK_COMPLETE" if ok else "TASK_FAILED",
                      f"Landed on {where} (roof height {alt:.1f} m). Motors off." if ok
                      else "Could not confirm touchdown; holding position.")
        threading.Thread(target=run, daemon=True).start()

    def describe_world(self) -> str:
        tr = self.tracker.snapshot(3)
        if not tr:
            return "I haven't identified any objects yet."
        x, y, _, _ = self._pose()
        parts = []
        for cls in ("car", "house", "swimming pool", "bench", "lamp", "sign", "bin", "tree"):
            ts = [t for t in tr if t.cls == cls]
            if not ts:
                continue
            cols = Counter(t.colour for t in ts if t.colour and cls in ("car", "house"))
            near = min(ts, key=lambda t: math.hypot(t.pos[0] - x, t.pos[1] - y))
            cs = (" (" + ", ".join(f"{n} {c}" for c, n in cols.most_common(3)) + ")") if cols else ""
            parts.append(f"{len(ts)} {cls}{'s' if len(ts) > 1 and cls != 'swimming pool' else ''}{cs}, "
                         f"nearest {math.hypot(near.pos[0] - x, near.pos[1] - y):.0f} m")
        return "I can see: " + "; ".join(parts) + "."
