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

# Compass headings as shown on the cockpit heading tape (0 = N = sim +X, clockwise).
COMPASS = [("north east", 45), ("northeast", 45), ("north west", 315), ("northwest", 315),
           ("south east", 135), ("southeast", 135), ("south west", 225), ("southwest", 225),
           ("north", 0), ("east", 90), ("south", 180), ("west", 270),
           ("ne", 45), ("nw", 315), ("se", 135), ("sw", 225), ("n", 0), ("e", 90), ("s", 180), ("w", 270)]
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}

ACTIONS = [  # (regex, action) - first match wins; order matters
    (r"\b(emergency|halt|abort|freeze)\b|^\s*(stop|hold)( now)?[.!]*\s*$|\bstop (here|now|moving)\b|\bhold position\b", "stop"),
    (r"\bland (on|at|over|onto|on top of)\b", "land_on"),
    (r"\b(hover|stay|hold) (over|above|on top of)\b", "hover_over"),
    (r"\b(fly|pass|go|move) (over|above|across)\b", "fly_over"),
    (r"\b(circle|orbit|go around|fly around|revolve around)\b", "orbit"),
    (r"\b(go|move|fly|navigate|head|proceed|approach|travel)\b.*\b(to|towards|toward|near)\b|\bapproach\b", "goto"),
    (r"^\s*land\b|\bland (now|here|the drone)\b", "land_here"),
    (r"\b(survey|map the|number the|scan the (area|neighbou?rhood|houses))\b", "survey"),
    (r"\b(climb|ascend|rise|descend|go up|go down|move up|move down|fly up|fly down|altitude|height|higher|lower)\b", "altitude"),
    (r"\b(launch|take ?off|lift ?off|get airborne)\b", "takeoff"),
    (r"\b(what|which|list|tell me|do you see|can you see|have you seen)\b", "query"),
]


@dataclass
class TaskSpec:
    action: str                       # goto | hover_over | land_on | fly_over | orbit | stop | land_here | altitude | query
                                      # | heading_move | face | turn | survey
    obj: Optional[str] = None         # canonical class, e.g. "car"
    colour: Optional[str] = None
    side: Optional[str] = None        # front | left | right | behind
    rank: str = "nearest"             # nearest | farthest
    altitude: Optional[float] = None
    unsupported: Optional[str] = None
    number: Optional[int] = None      # "house number 5": the label painted on that roof
    bearing: Optional[float] = None   # compass heading in degrees (0 = N, clockwise); for "turn": relative
    distance: Optional[float] = None  # metres, for heading moves
    raw: str = ""

    def describe(self) -> str:
        if self.action in ("heading_move", "face") and self.bearing is not None:
            return f"heading {self.bearing:.0f}° ({compass_name(self.bearing)})"
        if self.action == "turn" and self.bearing is not None:
            return f"turn {'right' if self.bearing > 0 else 'left'} {abs(self.bearing):.0f}°"
        if self.number is not None:
            s = f"house #{self.number}"
            if self.bearing is not None:
                s += f" at {self.bearing:.0f}°"
            return s
        parts = [self.rank if self.rank != "nearest" or self.side else "", self.colour or "", self.obj or ""]
        s = " ".join(p for p in parts if p)
        if self.bearing is not None:
            s += f" towards {self.bearing:.0f}° ({compass_name(self.bearing)})"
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


def compass_name(deg: float) -> str:
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int(((deg % 360) + 11.25) // 22.5) % 16]


def _find_bearing(t: str) -> Optional[float]:
    """'240 degrees', 'heading 240', 'bearing 240', 'north west', 'towards sw'."""
    m = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:deg|degs|degree|degrees)\b", t) or \
        re.search(r"\b(?:heading|bearing|direction)\s+(?:of\s+)?(\d{1,3}(?:\.\d+)?)\b", t)
    if m:
        return float(m.group(1)) % 360
    for name, deg in COMPASS:
        if len(name) <= 2:      # abbreviations only right after a direction word
            if re.search(rf"\b(towards?|to|heading|facing|face|on|at)\s+(the\s+)?{name}\b", t):
                return float(deg)
        elif re.search(rf"\b{name}(ern|erly|wards?)?\b", t):
            return float(deg)
    return None


def _find_number(t: str) -> Optional[int]:
    """'house 5', 'house no. 5', 'house number five', 'house marked with no 5', 'number 5 house'."""
    num = r"(\d{1,3}|" + "|".join(NUMBER_WORDS) + r")"
    unit = r"(?!\s*(?:m|metre|metres|meter|meters|deg|degs|degree|degrees)\b)"
    pats = [rf"\b(?:house|building|home|roof)\s+(?:marked\s+)?(?:with\s+)?(?:(?:the\s+)?(?:no|number|num)\.?\s*)?{num}\b{unit}",
            rf"\b(?:no|number|num)\.?\s*{num}\s+(?:house|building|home|roof)\b",
            rf"\b(?:marked|labelled|labeled|numbered)\s+(?:with\s+)?(?:(?:the\s+)?(?:no|number|num)\.?\s*)?{num}\b{unit}"]
    for p in pats:
        m = re.search(p, t)
        if m:
            g = m.group(1)
            return int(g) if g.isdigit() else NUMBER_WORDS[g]
    return None


def parse_command(text: str) -> Optional[TaskSpec]:
    t = " " + text.lower().strip() + " "
    t = t.replace("°", " degrees ").replace("#", " number ")
    t = re.sub(r"(\d)(m|metres?|meters?|deg|degrees?)\b", r"\1 \2", t)   # "40m" -> "40 m"
    t = re.sub(r"[^\w\s.!]", " ", t)
    t = re.sub(r"\bno\.", "no ", t)
    obj, unsupported = _find_object(t)
    number = _find_number(t)
    bearing = _find_bearing(t)
    if number is not None and obj is None:
        obj = "house"
    if obj is None and not unsupported:
        # pure direction commands: "turn left 90", "face north west", "move 30 m towards 240 degrees"
        m = re.search(r"\bturn (left|right)(?: by)?(?: (\d{1,3}))?\b|\bturn around\b", t)
        if m:
            deg = 180.0 if "around" in m.group(0) else float(m.group(2) or 90)
            return TaskSpec(action="turn", bearing=-deg if m.group(1) == "left" else deg, raw=text)
        m = re.search(r"\b(?:face|turn to|turn towards|rotate to|point to|look)\s+(?:to\s+|at\s+|towards\s+)?(\d{1,3})\b", t) or \
            re.search(r"\b(?:towards?)\s+(\d{1,3})\b(?!\s*(?:m|metre|metres|meter|meters)\b)", t)
        if bearing is None and m:
            bearing = float(m.group(1)) % 360
        if bearing is not None:
            if re.search(r"\b(turn|face|rotate|yaw|look|point)\b", t):
                return TaskSpec(action="face", bearing=bearing, raw=text)
            if re.search(r"\b(go|move|fly|head|travel|proceed|cruise|advance)\b", t):
                m = re.search(r"(\d+(?:\.\d+)?)\s*(m|metre|metres|meter|meters)\b", t)
                return TaskSpec(action="heading_move", bearing=bearing,
                                distance=float(m.group(1)) if m else 20.0, raw=text)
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
    # "go 40 above", "launch and go 40 up", "go above 30 m": a height, not an object
    alt_word = re.search(r"\b(up|above|high|higher|lower|down|altitude|height|climb|ascend|descend|launch|take ?off|airborne)\b", t)
    bare = re.search(r"\b(\d{1,3}(?:\.\d+)?)\b(?!\s*(?:deg|degs|degree|degrees)\b)", t)
    if not alt_word and re.search(r"\b(go|fly|move|climb)\b.*\b\d+(?:\.\d+)?\s*(m|metre|metres|meter|meters)\b", t):
        alt_word = True                     # "go to 40 m"
    if not obj and not unsupported and number is None and alt_word and bare and \
            action in (None, "goto", "fly_over", "hover_over", "takeoff", "altitude"):
        action = "altitude"
    spec = TaskSpec(action=action, obj=obj, unsupported=unsupported, raw=text, number=number, bearing=bearing)
    if action in ("altitude", "takeoff"):
        m = re.search(r"(\d+(?:\.\d+)?)\s*(m|metre|metres|meter|meters)\b", t) or bare
        if m:
            spec.altitude = float(m.group(1))
            if re.search(r"\b(by|more|higher|further)\b", t) and not re.search(r"\bto\b", t):
                spec.distance = spec.altitude       # relative change ("up by 10", "10 m higher")
        if re.search(r"\b(lower|down|descend)\b", t) and spec.distance is not None:
            spec.distance = -spec.distance
        return spec
    if action == "survey":
        m = re.search(r"(\d+(?:\.\d+)?)\s*(m|metre|metres|meter|meters)\b", t)
        spec.obj, spec.number, spec.altitude = None, None, float(m.group(1)) if m else None
        return spec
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


class HouseMap:
    """Top-down roof map built only from the camera: every house-class pixel is back-projected
    with depth into a 1 m world grid; connected blobs of the grid are houses. Each house gets a
    permanent number the first time it is confirmed, so the operator can say "house 5".
    Houses are separated by yards and drives, so blobs do not merge the way image boxes do."""

    RES = 1.0
    HALF = 300                     # grid covers +-300 m around the take-off point
    MIN_HITS = 3                   # a cell counts after house points landed in it in 3 frames
    MIN_AREA = 30                  # m^2 of roof/wall footprint before a blob is numbered
    TID_BASE = 1000                # house track ids: 1000 + number

    def __init__(self):
        n = 2 * self.HALF
        self.cnt = np.zeros((n, n), np.uint16)
        self.zsum = np.zeros((n, n), np.float32)            # sum / count of point heights per cell:
        self.zn = np.zeros((n, n), np.float32)              # a mean resists stray tree-depth points
        self.labels = np.zeros((n, n), np.int32)            # cell -> house number (0 = none)
        self.houses: Dict[int, Track] = {}
        self.alias: Dict[int, int] = {}                      # merged numbers -> surviving number
        self._next = 1
        self._t_rebuild = 0.0
        self._lock = threading.Lock()

    def _cells(self, xy: np.ndarray):
        ij = np.floor(xy / self.RES).astype(int) + self.HALF
        ok = (ij >= 0).all(axis=1) & (ij < 2 * self.HALF).all(axis=1)
        return ij[ok], ok

    def add(self, pts: np.ndarray) -> None:
        pts = pts[pts[:, 2] < -1.5]                          # drop ground leakage at the wall foot
        if len(pts) == 0:
            return
        ij, ok = self._cells(pts[:, :2])
        z = pts[ok, 2]
        with self._lock:
            flat = np.unique(ij[:, 0] * (2 * self.HALF) + ij[:, 1])
            self.cnt.flat[flat] = np.minimum(self.cnt.flat[flat] + 1, 60000)
            np.add.at(self.zsum, (ij[:, 0], ij[:, 1]), z.astype(np.float32))
            np.add.at(self.zn, (ij[:, 0], ij[:, 1]), 1.0)

    def blob_at(self, xy, radius: float = 0.0) -> Optional[int]:
        """Blob (house) id at a world point, looking up to `radius` metres around it."""
        ij, ok = self._cells(np.asarray(xy, float)[None, :2])
        if not ok[0]:
            return None
        i, j = ij[0]
        k = int(math.ceil(radius / self.RES))
        win = self.labels[max(i - k, 0):i + k + 1, max(j - k, 0):j + k + 1]
        if not win.any():
            return None
        vals, cnt = np.unique(win[win > 0], return_counts=True)
        b = int(vals[np.argmax(cnt)])
        return self.alias.get(b, b)

    def vote_number(self, bid: int, num: int) -> None:
        """A house-number tag read on this roof. The number is accepted after 2 agreeing reads."""
        t = self.get(bid)
        if t is None:
            return
        t.num_votes[num] += 1
        top, n = t.num_votes.most_common(1)[0]
        if n >= 2 and n >= 0.6 * sum(t.num_votes.values()):
            t.num = top

    def by_number(self, num: int) -> Optional[Track]:
        """The house whose roof was read as `num` (most votes if a split roof reads twice)."""
        c = [t for t in self.tracks() if t.num == num]
        return max(c, key=lambda t: t.num_votes[num]) if c else None

    def number_at(self, xy) -> Optional[int]:
        ij, ok = self._cells(np.asarray(xy, float)[None, :2])
        if not ok[0]:
            return None
        n = int(self.labels[ij[0, 0], ij[0, 1]])
        return self.alias.get(n, n) or None

    def rebuild(self, force: bool = False) -> None:
        import cv2
        now = time.time()
        if not force and now - self._t_rebuild < 0.7:
            return
        self._t_rebuild = now
        with self._lock:
            occ = (self.cnt >= self.MIN_HITS).astype(np.uint8)
            top = np.where(self.zn > 0, self.zsum / np.maximum(self.zn, 1), np.inf).astype(np.float32)
        if not occ.any():
            return
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(occ, connectivity=8)
        new_labels = np.zeros_like(self.labels)
        claimed = set()
        blobs = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.MIN_AREA:
                continue
            blobs.append(i)
        # larger blobs first, so a big house keeps its number if a sliver touches it
        blobs.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])
        for i in blobs:
            c0, r0, w, h, area = stats[i]                     # stats: x = column (world y), y = row (world x)
            win = (slice(r0, r0 + h), slice(c0, c0 + w))
            sel = lab[win] == i
            ci, cj = cents[i][1], cents[i][0]                 # (row = x index, col = y index)
            pos = np.array([(ci - self.HALF + 0.5) * self.RES, (cj - self.HALF + 0.5) * self.RES])
            # which existing numbers fall inside this blob (their cells, or their centre)?
            olds = set(np.unique(self.labels[win][sel]).tolist()) - {0}
            olds = {self.alias.get(o, o) for o in olds} - claimed
            if not olds:
                near = [k for k, t in self.houses.items() if k not in claimed and
                        np.linalg.norm(t.pos[:2] - pos) < 6.0]
                olds = set(near)
            if olds:
                num = min(olds)
                for o in olds - {num}:
                    self.alias[o] = num
                    if o in self.houses and num in self.houses:      # merged blobs keep their reads
                        self.houses[num].num_votes.update(self.houses[o].num_votes)
            else:
                num = self._next
                self._next += 1
            claimed.add(num)
            tz = top[win][sel]
            tz = tz[np.isfinite(tz)]
            roof_z = float(np.percentile(tz, 20)) if len(tz) else -6.0     # upper part of the roof
            t = self.houses.get(num)
            if t is None:
                t = Track(self.TID_BASE + num, "house", np.array([pos[0], pos[1], roof_z]), roof_z)
                t.bid = num                 # internal blob id
                t.num = None                # house number, once read from the roof by the camera
                t.num_votes = Counter()
                self.houses[num] = t
            t.pos = np.array([pos[0], pos[1], roof_z])
            t.top_z = roof_z
            t.footprint = float(w + h) / 2.0 * self.RES
            t.n = max(t.n, int(area))
            t.last_seen = now
            new_labels[win][sel] = num
        self.labels = new_labels

    def vote_colour(self, det: Dict[str, Any]) -> Optional[Track]:
        num = self.number_at(det["world_pos"])
        t = self.houses.get(num) if num else None
        if t is not None and det.get("color"):
            t.colours[det["color"]] += 1
        return t

    def get(self, num: int) -> Optional[Track]:
        return self.houses.get(self.alias.get(num, num))

    def tracks(self) -> List[Track]:
        return [t for k, t in self.houses.items() if k not in self.alias]


class CanopyMap:
    """Top-down canopy height map from tree-class pixels (1 m cells). A tree is not a point:
    its crown can be 15 m wide, so the drone asks 'how tall is the canopy within r metres
    of here / along this path' instead of 'how far is the nearest tree centre'."""

    RES, HALF, MIN_HITS = 1.0, 300, 2

    def __init__(self):
        n = 2 * self.HALF
        self.cnt = np.zeros((n, n), np.uint16)
        self.top = np.zeros((n, n), np.float32)             # canopy height above take-off (m, up)
        self._lock = threading.Lock()

    def add(self, pts: np.ndarray) -> None:
        if pts is None or len(pts) == 0:
            return
        ij = np.floor(pts[:, :2] / self.RES).astype(int) + self.HALF
        ok = (ij >= 0).all(axis=1) & (ij < 2 * self.HALF).all(axis=1)
        ij, h = ij[ok], -pts[ok, 2]
        with self._lock:
            flat = np.unique(ij[:, 0] * (2 * self.HALF) + ij[:, 1])
            self.cnt.flat[flat] = np.minimum(self.cnt.flat[flat] + 1, 60000)
            np.maximum.at(self.top, (ij[:, 0], ij[:, 1]), h.astype(np.float32))

    def height_near(self, xy, r: float = 4.0) -> float:
        i, j = (np.floor(np.asarray(xy[:2], float) / self.RES).astype(int) + self.HALF)
        k = int(math.ceil(r / self.RES))
        i0, i1, j0, j1 = max(i - k, 0), min(i + k + 1, 2 * self.HALF), max(j - k, 0), min(j + k + 1, 2 * self.HALF)
        if i0 >= i1 or j0 >= j1:
            return 0.0
        with self._lock:
            c = self.cnt[i0:i1, j0:j1] >= self.MIN_HITS
            t = self.top[i0:i1, j0:j1]
            return float(t[c].max()) if c.any() else 0.0

    def height_along(self, a, b, r: float = 4.0) -> float:
        a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
        n = max(2, int(np.linalg.norm(b - a) / 3.0) + 1)
        return max(self.height_near(a + (b - a) * k / (n - 1), r) for k in range(n))


def tree_clearance(tracks: List[Track], xy, min_top_alt: float = 0.0) -> float:
    """Horizontal distance from xy to the nearest seen tree taller than min_top_alt."""
    d = [math.hypot(t.pos[0] - xy[0], t.pos[1] - xy[1]) for t in tracks
         if t.cls == "tree" and -t.top_z > min_top_alt]
    return min(d) if d else float("inf")


def select_target(tracks: List[Track], spec: TaskSpec, ref_pose, canopy: Optional["CanopyMap"] = None) -> Optional[Track]:
    """Pick the object the operator means, relative to the drone's pose when the
    command was given (so 'left' means the operator's left at that moment)."""
    x0, y0, _, yaw0 = ref_pose
    if spec.number is not None:
        return next((t for t in tracks if getattr(t, "num", None) == spec.number), None)
    cands = []
    for t in tracks:
        if t.cls != spec.obj:
            continue
        if spec.bearing is not None:
            b = math.degrees(math.atan2(t.pos[1] - y0, t.pos[0] - x0)) % 360
            if abs((b - spec.bearing + 180) % 360 - 180) > 30:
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
        if spec.bearing is not None:
            b = math.degrees(math.atan2(dy, dx)) % 360
            key = abs((b - spec.bearing + 180) % 360 - 180) * 0.3 + dist
        if spec.action == "land_on" and canopy is not None and canopy.height_near(t.pos, 5.0) > -t.top_z - 1.0:
            exact += 2          # a tree overhangs this roof: only land there if nothing else fits
        elif spec.action == "land_on" and canopy is None and tree_clearance(tracks, t.pos, -t.top_z - 3.0) < 7.0:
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
        self.houses = HouseMap()
        self.canopy = CanopyMap()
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

    def read_first(self, t: Track) -> bool:
        """Zoom-reader priority: while looking for a house number, read unread roofs first."""
        return bool(self.spec is not None and self.spec.number is not None and self.state == "SEARCH"
                    and t.num is None)

    def _tracks(self, min_obs: int = 2) -> List[Track]:
        return self.tracker.snapshot(min_obs) + self.houses.tracks()

    def _get(self, tid: Optional[int]) -> Optional[Track]:
        if tid is None:
            return None
        if tid >= HouseMap.TID_BASE:
            return self.houses.get(tid - HouseMap.TID_BASE)
        return self.tracker.get(tid)

    def house_overlay(self) -> List[Dict[str, Any]]:
        """Numbered houses for the feed overlay / heading tape."""
        x, y, _, _ = self._pose()
        out = []
        for t in self.houses.tracks():
            out.append({"num": t.num, "bid": t.bid, "pos": t.pos.copy(), "top_z": t.top_z,
                        "bearing": math.degrees(math.atan2(t.pos[1] - y, t.pos[0] - x)) % 360,
                        "dist": math.hypot(t.pos[0] - x, t.pos[1] - y),
                        "colour": t.colour, "target": t.tid == self.target_id})
        return out

    def telemetry(self) -> Dict[str, Any]:
        t = self._get(self.target_id)
        x, y, _, _ = self._pose()
        tb = None
        if t is not None:
            tb = math.degrees(math.atan2(t.pos[1] - y, t.pos[0] - x)) % 360
        elif self.goal is not None and self.state == "MOVE":
            tb = math.degrees(math.atan2(self.goal[1] - y, self.goal[0] - x)) % 360
        houses = sorted((h for h in self.house_overlay() if h["num"] is not None), key=lambda h: h["num"])
        return {"state": self.state, "action": self.spec.action if self.spec else None,
                "target": self.spec.describe() if self.spec else None, "detail": self.detail,
                "target_pos": [round(float(v), 1) for v in t.pos] if t else None,
                "target_bearing": None if tb is None else round(tb, 1),
                "houses": [{"n": h["num"], "bearing": round(h["bearing"], 1), "dist": round(h["dist"], 1),
                            "colour": h["colour"], "target": h["target"]} for h in houses],
                "objects": len(self._tracks())}

    # -------------------------------------------------------------- commands
    def start(self, spec: TaskSpec) -> None:
        with self._lock, self.o._state_lock:
            fl = self.o.flight
            self.spec, self.target_id, self.goal, self._stand_xy = spec, None, None, None
            self._transit_alt = 0.0
            self._climb_bonus = 0.0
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
            if spec.action in ("altitude", "takeoff"):
                was_flying = fl.is_in_air
                base_alt = -self._pose()[2]            # "up by 40" counts from before take-off
                if not was_flying:
                    fl.takeoff(altitude=self.o.config.flight.takeoff_altitude)
                if spec.altitude is not None:
                    alt = spec.altitude if spec.distance is None else base_alt + spec.distance
                    alt = float(np.clip(alt, 3.0, 120.0))
                    fl.hover()
                    fl.set_altitude(alt)
                    verb = "climbing" if alt > -self._pose()[2] else "descending"
                    self._say("TASK_ALTITUDE", ("Taking off; " if not was_flying else "") + f"{verb} to {alt:.0f} m.")
                elif was_flying:
                    self._say("TASK_ALTITUDE", f"Already flying at {-self._pose()[2]:.0f} m.")
                else:
                    fl.hover()
                    self._say("TASK_ALTITUDE", f"Took off; holding {-self._pose()[2]:.0f} m.")
                self.o.flight_mode = "HOVERING"
                self._set_state("DONE")
                return
            if spec.action == "query":
                self._set_state("DONE")
                self._say("QUERY_REPLY", self.describe_world())
                return
            if spec.action in ("face", "turn"):
                yaw = self._pose()[3]
                head = spec.bearing if spec.action == "face" else (math.degrees(yaw) + spec.bearing) % 360
                fl.hover()
                fl.hold_yaw = math.radians(head)
                self.o.flight_mode = "HOVERING"
                self._set_state("DONE")
                self._say("TASK_HEADING", f"Turning to heading {head:.0f}° ({compass_name(head)}).")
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
            if spec.action == "heading_move":
                x, y, z, _ = self.ref_pose
                h = math.radians(spec.bearing)
                self.goal = np.array([x + spec.distance * math.cos(h), y + spec.distance * math.sin(h), z])
                fl.set_target(self.goal)
                self._set_state("MOVE")
                self._say("TASK_STARTED", f"Moving {spec.distance:.0f} m on heading {spec.bearing:.0f}° "
                                          f"({compass_name(spec.bearing)}) at {-z:.0f} m.")
                return
            if spec.action == "survey":
                alt = spec.altitude or 30.0
                fl.set_target(None)                 # 360 deg sweep ...
                fl._search_base_alt = alt           # ... after climbing to the survey height
                fl.search_altitude = alt
                self._set_state("SURVEY")
                self._say("TASK_STARTED", f"Surveying: climbing to {alt:.0f} m and turning 360° to find "
                                          f"and number the houses.")
                return
            self._say("TASK_STARTED", f"Task: {spec.action.replace('_', ' ')} → {spec.describe()}.")
            if spec.number is not None and self.houses.by_number(spec.number) is None:
                known = sorted({t.num for t in self.houses.tracks() if t.num is not None})
                self._set_state("SEARCH")
                fl.set_target(None)
                self._say("TARGET_SEARCH", f"I haven't read a house #{spec.number} yet "
                          f"({'read so far: ' + ', '.join(map(str, known)) if known else 'none read yet'}); "
                          f"turning around and reading roof numbers with the zoom camera.")
                return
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
        houses = [d for d in dets if d["name"] == "house"]
        self.tracker.update([d for d in dets if d["name"] != "house"])
        for d in houses:
            if d.get("points") is not None:
                self.houses.add(d["points"])
        for d in dets:
            if d["name"] == "tree" and d.get("points") is not None:
                self.canopy.add(d["points"])
        self.houses.rebuild()
        for d in houses:
            t = self.houses.vote_colour(d)
            if t is not None:
                d["track_id"], d["house_no"] = t.tid, t.num
        # label boxes with the object's settled colour, not this frame's (shadows flip it)
        for d in dets:
            t = self._get(d.get("track_id")) if d.get("track_id") else None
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
            if self.state == "MOVE":
                x, y, z, _ = self._pose()
                v = self.o.flight.last_cmd_velocity
                if np.linalg.norm(np.array([x, y, z]) - self.goal) < 2.5 and v is not None and np.linalg.norm(v[:2]) < 0.8:
                    self._finish(f"Moved {self.spec.distance:.0f} m on heading {self.spec.bearing:.0f}° "
                                 f"({compass_name(self.spec.bearing)}).")
                return
            if self.state == "SURVEY":
                if self.o.flight.search_exhausted:
                    read = sorted({t.num for t in self.houses.tracks() if t.num is not None})
                    self._finish(f"Survey done: {len(self.houses.tracks())} houses mapped, house numbers read on "
                                 f"{len(read)} roofs ({', '.join(map(str, read)) or 'none yet'}).")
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
        t = select_target(self._tracks(), self.spec, self.ref_pose, self.canopy)
        if t is None:
            if first:
                self._set_state("SEARCH")
                self.o.flight.set_target(None)      # in-place 360 deg camera sweep, then climb and sweep again
                self._say("TARGET_SEARCH", f"Looking for a {self.spec.describe()} with the camera.")
            return False
        self.target_id = t.tid
        self._target_colour = self.spec.colour or t.colour
        d = math.hypot(t.pos[0] - self.ref_pose[0], t.pos[1] - self.ref_pose[1])
        b = math.degrees(math.atan2(t.pos[1] - self.ref_pose[1], t.pos[0] - self.ref_pose[0])) % 360
        extra = ""
        if self.spec.number is not None and self.spec.bearing is not None and \
                abs((b - self.spec.bearing + 180) % 360 - 180) > 30:
            extra = f" Note: it is at {b:.0f}°, not {self.spec.bearing:.0f}°."
        self._say("TARGET_FOUND", f"Found {self._name(t)} {d:.0f} m away at heading {b:.0f}° "
                                  f"({compass_name(b)}).{extra}")
        self._set_state("APPROACH")
        self._update_motion(force=True)
        return True

    # -------------------------------------------------------------- motion
    def _send_goal(self, goal: np.ndarray, force: bool = False):
        if force or self.goal is None or np.linalg.norm(goal - self.goal) > 1.5:
            self.goal = goal
            self.o.flight.set_target(goal)

    def _update_motion(self, force: bool = False) -> None:
        t = self._get(self.target_id)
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
            and self.o.flight.last_cmd_velocity is not None and np.linalg.norm(self.o.flight.last_cmd_velocity) < 0.8

        transit_alt = max(SAFE_ALT, top + CLEARANCE)
        if self.state == "APPROACH":
            # Blocked by something the maps missed (a tree line ahead keeps triggering the
            # obstacle field)? Climb over it rather than bounce: +1.5 m/s while blocked, max +20 m.
            fl = self.o.flight
            now = time.time()
            dt = min(now - getattr(self, "_t_motion", now), 0.5)
            self._t_motion = now
            if fl.last_avoidance_direction is not None and getattr(fl, "last_obstacle_severity", 0) > 0.2:
                self._climb_bonus = min(getattr(self, "_climb_bonus", 0.0) + 1.5 * dt, 20.0)
            transit_alt = max(transit_alt, self.canopy.height_along((x, y), t.pos, 4.0) + 3.0)
            transit_alt += getattr(self, "_climb_bonus", 0.0)
            self._transit_alt = transit_alt
        else:
            transit_alt = max(transit_alt, getattr(self, "_transit_alt", 0.0))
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
            elif self.state == "FINAL":
                # the object's position keeps improving as it comes closer: follow it
                low = self._safe_low_alt(t.pos, over_alt, transit_alt)
                self._send_goal(np.array([t.pos[0], t.pos[1], -low]))
                settled = time.time() - self._t_state > 3.0
                if (arrived and settled) or time.time() - self._t_state > 25:
                    self._finish(f"Hovering over the {self._name(t)} at {-self._pose()[2]:.0f} m.")
            elif self.state == "BEYOND" and arrived:
                self._finish(f"Flew over the {self._name(t)}; holding position past it.")
            elif self.state == "DESCEND":
                self._send_goal(np.array([t.pos[0], t.pos[1], -(top + 2.5)]))
                if (arrived and time.time() - self._t_state > 3.0) or time.time() - self._t_state > 25:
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
        num = f" #{t.num}" if getattr(t, "num", None) else ""
        return f"{col + ' ' if col and t.cls in ('car', 'house') else ''}{t.cls}{num}"

    def _clear_standoff(self, t: Track, stand: float, x: float, y: float) -> np.ndarray:
        """Standoff point around the target, preferring the side facing the drone, at least
        5 m from any seen tree (the hover point is where the drone will descend)."""
        trees = self._tracks()
        base = math.atan2(y - t.pos[1], x - t.pos[0])
        best, best_key = None, None
        for k in range(12):
            a = base + math.radians(30 * ((k + 1) // 2) * (1 if k % 2 else -1))
            p = np.array([t.pos[0] + stand * math.cos(a), t.pos[1] + stand * math.sin(a)])
            clear = self.canopy.height_near(p, 4.0) < 1.0 and tree_clearance(trees, p) >= 5.0
            key = (0 if clear else 1, k)
            if best_key is None or key < best_key:
                best, best_key = p, key
        return best

    def _canopy_alt(self, xy, radius: float = 5.0) -> float:
        """Canopy height (m) within `radius` of xy, from the camera-built canopy map."""
        return self.canopy.height_near(xy, radius)

    def _safe_low_alt(self, xy, low: float, high: float) -> float:
        """Lowest safe hover height over xy: `low`, raised to 3 m above any canopy within 4 m."""
        return max(low, self.canopy.height_near(xy, 4.0) + 3.0)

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
            t = self._get(target_id)
            where = f"the {self._name(t)}" if t else "the ground"
            self._say("TASK_COMPLETE" if ok else "TASK_FAILED",
                      f"Landed on {where} (roof height {alt:.1f} m). Motors off." if ok
                      else "Could not confirm touchdown; holding position.")
        threading.Thread(target=run, daemon=True).start()

    def map_image(self, half: int = 130) -> np.ndarray:
        """Top-down picture of what the camera has mapped: roofs (numbered), canopy, drone."""
        import cv2
        H = HouseMap.HALF
        sl = slice(H - half, H + half)
        occ = (self.houses.cnt[sl, sl] >= HouseMap.MIN_HITS)
        can = (self.canopy.cnt[sl, sl] >= CanopyMap.MIN_HITS)
        img = np.full((2 * half, 2 * half, 3), 25, np.uint8)
        g = np.clip(self.canopy.top[sl, sl] / 25.0, 0, 1)
        img[can] = np.stack([40 + 60 * g, 90 + 120 * g, 40 + 40 * g], -1)[can].astype(np.uint8)
        img[occ] = (190, 170, 150)
        lab = self.houses.labels[sl, sl]
        img[(lab > 0) & occ] = (230, 160, 90)
        # image rows = +x (north) upwards, columns = +y (east) to the right
        img = cv2.flip(img, 0)
        img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        def px(x, y):
            return int((y + half) * 3), int((half - x) * 3)
        for t in self.houses.tracks():
            u, v = px(t.pos[0], t.pos[1])
            cv2.circle(img, (u, v), 11, (20, 20, 20), -1)
            cv2.circle(img, (u, v), 11, (0, 200, 255), 2)
            txt = str(t.num) if t.num is not None else "?"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.putText(img, txt, (u - tw // 2, v + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        x, y, _, yaw = self._pose()
        u, v = px(x, y)
        cv2.circle(img, (u, v), 6, (0, 255, 255), -1)
        cv2.line(img, (u, v), (int(u + 18 * math.sin(yaw)), int(v - 18 * math.cos(yaw))), (0, 255, 255), 2)
        cv2.putText(img, "N", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
        cv2.arrowedLine(img, (16, 50), (16, 30), (0, 215, 255), 2)
        return img

    def describe_world(self) -> str:
        tr = self._tracks(3)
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
