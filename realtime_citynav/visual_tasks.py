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
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

# ------------------------------------------------------------------ vocabulary
OBJECT_SYNONYMS: Dict[str, List[str]] = {
    "car": ["car", "cars", "vehicle", "sedan", "suv", "truck", "van", "auto", "gaadi", "gadi", "gaari", "gaadiyan", "gaadiyon",
            "gadiyan"],
    "house": ["glass building", "glass tower", "skyscraper", "skyscrapers", "high rise", "high-rise",
              "office building", "tower", "towers", "house", "houses", "building", "buildings", "roof",
              "rooftop", "bungalow", "villa", "ghar", "makaan", "makan", "imarat", "building ki"],
    "fountain": ["fountain", "fountains", "water fountain", "fawwara", "fuwara"],
    "bus stop": ["bus stop", "bus stops", "bus shelter"],
    "swimming pool": ["swimming pool", "pool", "swimming pole", "swiming pool", "swimming"],
    "tree": ["tree", "trees"],
    "bench": ["bench", "benches"],
    "lamp": ["lamp", "street light", "streetlight", "lamp post", "lamppost", "light pole"],
    "sign": ["stop sign", "street sign", "road sign", "sign", "signboard"],
    "bin": ["bin", "dustbin", "trash can", "garbage can"],
    "rock": ["rock", "rocks", "boulder"],
}
# Things an operator might ask for that this camera has no class for (honest refusal).
UNSUPPORTED = ["pothole", "potholes", "crack", "person", "people", "man", "woman", "dog", "cat", "bicycle", "bike",
               "mailbox", "moon"]
COLOURS = {"glass": "glass", "laal": "red", "lal": "red", "neela": "blue", "safed": "white", "kaala": "black",
           "red": "red", "blue": "blue", "white": "white", "black": "black", "grey": "grey", "gray": "grey",
           "silver": "grey", "green": "green", "yellow": "yellow", "orange": "orange", "brown": "brown",
           "purple": "purple", "cyan": "cyan"}
# A named colour also accepts close perceptual neighbours (shadows, roof tiles).
COLOUR_FAMILY = {"red": {"red", "orange", "brown"}, "brown": {"brown", "orange", "red"},
                 "orange": {"orange", "red", "brown", "yellow"}, "grey": {"grey", "white", "black"},
                 "white": {"white", "grey"}, "black": {"black", "grey"}, "blue": {"blue", "purple", "cyan"},
                 "purple": {"purple", "blue"}, "cyan": {"cyan", "blue", "green"}, "green": {"green", "cyan"},
                 "yellow": {"yellow", "orange"},
                 # glass facades read as dark, bluish or grey in the RGB pixels
                 "glass": {"black", "blue", "grey", "cyan", "purple", "green"}}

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
    (r"\bland (next to|near|beside|by|close to)\b|\bke paas land\b", "land_near"),
    (r"\b(park|touch down|settle) on\b|\bland (on|at|over|onto|on top of)\b|\bke upar land\b|\bpar land\b", "land_on"),
    (r"\b(hover|stay|hold) (over|above|on top of)\b|\bke upar hover\b|\bpar hover\b", "hover_over"),
    (r"\b(fly|pass|go|move) (over|above|across)\b|\bupar se\b", "fly_over"),
    (r"\b(circle|orbit|go around|fly around|revolve around|chakkar)\b", "orbit"),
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
    ordinal: Optional[int] = None     # 2 = "the second (nearest) one"
    attribute: Optional[str] = None   # biggest | smallest | tallest
    near_obj: Optional[str] = None    # "the car next to the pool": near_obj = swimming pool
    near_colour: Optional[str] = None
    near_number: Optional[int] = None   # anchor is house #N
    direction: Optional[str] = None   # relative_move: forward | back | left | right
    radius: Optional[float] = None    # orbit radius (m)
    revolutions: Optional[float] = None
    speed: Optional[float] = None     # m/s
    speed_change: Optional[str] = None  # up | down
    query: Optional[str] = None       # describe | count | exists | where | altitude | heading | distance | front | houses | house_number | status
    exclude: List[int] = field(default_factory=list)   # track ids ruled out ("no, the other one")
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
        if self.action == "relative_move":
            return f"{self.distance:.0f} m {self.direction}"
        if self.action in ("return_home", "look_around", "speed", "cancel", "retarget", "query"):
            return self.action.replace("_", " ")
        ordw = {2: "second", 3: "third", 4: "fourth", 5: "fifth"}.get(self.ordinal or 0, "")
        from realtime_citynav.semantic_nh import display
        parts = [ordw or (self.rank if self.rank != "nearest" or self.side else ""), self.attribute or "",
                 self.colour or "", display(self.obj) if self.obj else ""]
        s = " ".join(p for p in parts if p)
        if self.near_obj:
            s += f" near the {(self.near_colour + ' ') if self.near_colour else ''}{self.near_obj}"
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
    unit = r"(?!\s*(?:m|metre|metres|meter|meters|deg|degs|degree|degrees|times|laps|rounds|chakkar)\b)"
    pats = [rf"\b(?:house|building|home|roof|ghar|makaan)\s+(?:marked\s+)?(?:with\s+)?(?:(?:the\s+)?(?:no|number|num)\.?\s*)?{num}\b{unit}",
            rf"\b(?:no|number|num)\.?\s*{num}\s+(?:house|building|home|roof)\b",
            rf"\b(?:marked|labelled|labeled|numbered)\s+(?:with\s+)?(?:(?:the\s+)?(?:no|number|num)\.?\s*)?{num}\b{unit}"]
    for p in pats:
        m = re.search(p, t)
        if m:
            g = m.group(1)
            return int(g) if g.isdigit() else NUMBER_WORDS[g]
    return None


QUESTION = re.compile(r"^\s*(what|where|how|which|is|are|do you|did you|have you|tell me|kya|kitne|kitni|kahan|kaun)\b")
ORDINALS = {"second": 2, "2nd": 2, "doosra": 2, "dusra": 2, "doosri": 2, "third": 3, "3rd": 3, "teesra": 3,
            "fourth": 4, "4th": 4}
DIRS = [(r"forward|forwards|ahead|aage|aagey|straight", "forward"), (r"back|backward|backwards|peeche|piche", "back"),
        (r"left|baayen|baayein|bayen|baaye|left side", "left"), (r"right|daayen|daayein|dayen|daaye", "right")]


def _objects_in(t: str) -> List[tuple]:
    """(position, class) of every object word in the text, in order."""
    found = []
    for canon, syns in OBJECT_SYNONYMS.items():
        for sy in sorted(syns, key=len, reverse=True):
            for m in re.finditer(rf"\b{re.escape(sy)}\b", t):
                if not any(a <= m.start() < b for a, b, _ in found):
                    found.append((m.start(), m.end(), canon))
    return [(a, c) for a, b, c in sorted(found)]


def _special(t: str) -> Optional[TaskSpec]:
    """Intents the object-task grammar below does not cover."""
    objs = _objects_in(t)
    has_obj = bool(objs) or bool(re.search(r"\bhouse\s*\d", t))
    # questions first ("how far is the pool?" is not a command to go there)
    polite = re.match(r"^\s*(can|could|would|will) you\b", t) or re.match(r"^\s*please\b", t)
    if QUESTION.match(t) or (t.strip().endswith("?") and not polite):
        q = TaskSpec(action="query", raw=t.strip())
        if re.search(r"\bhow many|kitne|kitni|count\b", t):
            q.query = "count"
            if re.search(r"\b(house|houses|home|homes|ghar|building|buildings)\b", t) and re.search(r"pool", t) \
                    and re.search(r"\b(have|has|with|wale|wala|mein|got)\b", t):
                q.obj, q.near_obj = "house", "swimming pool"       # "how many houses have a pool"
                return q
        elif re.search(r"\bwhere are you|where am i|kahan ho|your (position|location)\b", t):
            q.query = "where"
        elif re.search(r"\b(altitude|how high|height|kitni oonch)", t):
            q.query = "altitude"
        elif re.search(r"\b(facing|heading|which way|direction)\b", t):
            q.query = "heading"
        elif re.search(r"\b(what|which) number is the house|\bnumber of (the|that|this) house|house number|which house is (this|that)|ghar ka number", t) \
                and not re.search(r"\bnumbers\b.*\bread|\bread\b", t):
            q.query = "house_number"
            q.side = next((sd for w, sd in (("left", "left"), ("right", "right"), ("behind", "behind"))
                           if re.search(rf"\b{w}\b", t)), "front")
        elif re.search(r"\b(house numbers|which houses|houses have you|read so far|numbers have you)\b", t):
            q.query = "houses"
        elif re.search(r"\bhow far|distance|kitna door|kitni door|\bwhere is\b", t):
            q.query = "distance"
        elif re.search(r"\b(in front of you|ahead of you|saamne)\b", t):
            q.query = "front"
        elif re.search(r"\b(is there|are there|any|do you see a|can you see a)\b", t) and has_obj:
            q.query = "exists"
        elif re.search(r"\b(status|what are you doing)\b", t):
            q.query = "status"
        if objs:
            q.obj = objs[0][1]
        for w, c in COLOURS.items():
            if re.search(rf"\b{w}\b", t):
                q.colour = c
                break
        if q.query != "house_number":
            q.number = _find_number(t)
            if q.number is not None:
                q.obj = "house"
        return q
    if re.search(r"\b(photo|picture|snapshot|pic|tasveer|photo lo)\b", t):
        return TaskSpec(action="photo", raw=t.strip())
    m = re.search(r"\b(?:yaw|rotate|point|heading)\s+(?:to\s+)?(\d{1,3})\b", t)
    if m and not re.search(r"\b(move|go|fly)\b", t):
        return TaskSpec(action="face", bearing=float(m.group(1)) % 360, raw=t.strip())
    if re.search(r"\b(spin around|spin|rotate 360|turn 360)\b", t) and not has_obj:
        return TaskSpec(action="look_around", raw=t.strip())
    if re.search(r"\b(cancel|never ?mind|forget it|abort the task)\b", t):
        return TaskSpec(action="cancel", raw=t.strip())
    if re.search(r"\b(the other one|other one|not that one|doosra wala|dusra wala|doosri wali)\b", t):
        return TaskSpec(action="retarget", raw=t.strip())
    if re.search(r"\b(into|crash|collide|ram into|smash)\b", t):
        return TaskSpec(action="goto", unsupported="flying into or crashing into something", raw=t.strip())
    if re.search(r"\b(hover here|ruk jao|ruko|ruk ja|thamo|freeze|hold on|wait here|stay here)\b", t):
        return TaskSpec(action="stop", raw=t.strip())
    if not has_obj and re.search(r"\b(come back|go back home|back home|return|wapas|vapas|rtl|home)\b", t):
        return TaskSpec(action="return_home", raw=t.strip())
    m = re.search(r"\bspeed (?:to |of )?(\d+(?:\.\d+)?)", t)
    if m or re.search(r"\b(faster|speed up|slow down|slower|tez|dheere|dhire)\b", t):
        sp = TaskSpec(action="speed", raw=t.strip())
        if m:
            sp.speed = float(m.group(1))
        else:
            sp.speed_change = "down" if re.search(r"\b(slow|slower|dheere|dhire)\b", t) else "up"
        return sp
    if not has_obj and re.search(r"\b(look around|360|scan around|all around|chaaro taraf|charo taraf)\b", t):
        return TaskSpec(action="look_around", raw=t.strip())
    if re.search(r"\b(launch|take ?off|lift ?off|get airborne|udaan bharo|uddo)\b", t) and not re.search(r"\d", t) \
            and not re.search(r"\b(where you|from where)\b", t):
        return TaskSpec(action="takeoff", raw=t.strip())
    # Hinglish turns: "baayein mudo", "peeche mudo"
    if re.search(r"\b(mudo|mudna|ghumo|ghoomo|turn)\b", t) and not has_obj:
        m = re.search(r"(\d{1,3})", t)
        deg = float(m.group(1)) if m else 90.0
        if re.search(r"\b(peeche|piche|around|u turn)\b", t):
            return TaskSpec(action="turn", bearing=180.0, raw=t.strip())
        if re.search(r"\b(baayen|baayein|bayen|baaye|left)\b", t):
            return TaskSpec(action="turn", bearing=-deg, raw=t.strip())
        if re.search(r"\b(daayen|daayein|dayen|daaye|right)\b", t):
            return TaskSpec(action="turn", bearing=deg, raw=t.strip())
    # relative moves: "move forward 20 m", "go left 10", "aage 20 meter jao", "strafe right 8 m"
    if not has_obj and not re.search(r"\b(turn|face|degrees?|deg)\b", t) and \
            re.search(r"\b(move|go|fly|strafe|shift|jao|chalo|udo|head|proceed|travel|drift|slide)\b", t):
        for pat, d in DIRS:
            if re.search(rf"\b({pat})\b", t):
                m = re.search(r"(\d+(?:\.\d+)?)\s*(m|metre|metres|meter|meters)?\b", t)
                return TaskSpec(action="relative_move", direction=d, distance=float(m.group(1)) if m else 10.0,
                                raw=t.strip())
    return None


def parse_plan(text: str) -> List[TaskSpec]:
    """A command may hold several steps: 'take off, go to the red car, then land'."""
    t = " " + text.lower().strip() + " "
    # "visit houses 1, 2 and 3"
    m = re.search(r"\b(?:visit|go to|fly to|check)\s+(?:the\s+)?houses?\s+((?:\d+\s*(?:,|and|aur|&|then)?\s*){2,})", t)
    if m:
        nums = [int(n) for n in re.findall(r"\d+", m.group(1))]
        return [TaskSpec(action="goto", obj="house", number=n, raw=text) for n in nums]
    parts = [p for p in re.split(r",\s*(?:and\s+)?then\b|\band then\b|\bthen\b|\baur phir\b|\bphir\b|,", t) if p.strip()]
    steps: List[TaskSpec] = []
    for p in parts:
        sub = [q for q in re.split(r"\band\b|\baur\b", p) if q.strip()]
        specs = [parse_command(q) for q in sub]
        if len(sub) > 1 and all(specs):
            steps += specs
        else:
            sp = parse_command(p)
            if sp is not None:
                steps.append(sp)
    kept = []
    for sp in steps:
        if sp.action == "altitude" and sp.altitude is None and len(steps) > 1:
            continue                     # "descend and land ...": the landing does the descending
        if kept and kept[-1].action in ("survey", "look_around") and (
                (sp.action == "query" and sp.query not in ("count", "exists", "distance"))
                or (sp.action == "goto" and sp.obj == "house" and sp.number is None
                                         and not sp.colour and not sp.side)):
            continue                     # the sweep already reports what it saw / read
        kept.append(sp)
    steps = kept
    # "take off and go 40 above": after a take-off, "up N" means N metres above the ground
    for a, b in zip(steps, steps[1:]):
        if a.action == "takeoff" and b.action == "altitude" and b.distance is not None and b.distance > 0:
            b.distance = None
    return steps


def parse_command(text: str) -> Optional[TaskSpec]:
    t = " " + text.lower().strip() + " "
    sp = _special(re.sub(r"[^\w\s.!?]", " ", t))
    if sp is not None:
        sp.raw = text
        return sp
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
    if action is None and not (re.search(r"\b(up|upar|neeche|niche|down|higher|lower|above)\b", t)
                               and re.search(r"\d", t)):
        return None
    # "go 40 above", "launch and go 40 up", "go above 30 m": a height, not an object
    alt_word = re.search(r"\b(up|above|high|higher|lower|down|altitude|height|climb|ascend|descend|launch|take ?off|airborne|upar|neeche|niche)\b", t)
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
            if re.search(r"\b(by|more|higher|lower|further|upar|neeche|niche|up|down)\b", t) and \
                    not re.search(r"\b(to|at|of)\b", t):
                spec.distance = spec.altitude       # relative change ("up by 10", "10 m higher", "20 meter upar")
        if re.search(r"\b(lower|down|descend|neeche|niche)\b", t) and spec.distance is not None:
            spec.distance = -abs(spec.distance)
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
    for w, n in ORDINALS.items():
        if re.search(rf"\b{w}\b", t):
            spec.ordinal = n
    if re.search(r"\b(biggest|largest|bada|sabse bada)\b", t):
        spec.attribute = "biggest"
    elif re.search(r"\b(smallest|chhota|sabse chhota)\b", t):
        spec.attribute = "smallest"
    elif re.search(r"\b(tallest|highest|ooncha|sabse ooncha)\b", t):
        spec.attribute = "tallest"
    objs = _objects_in(t)
    rel = re.search(r"\b(next to|near|nearest to|beside|by the|close to|closest to|ke paas)\b", t)
    if rel and spec.number is not None and spec.obj not in (None, "house"):
        spec.near_obj, spec.near_number, spec.number = "house", spec.number, None
    elif rel and len(objs) >= 2 and spec.action != "land_near":
        before = [c for a, c in objs if a < rel.start()]
        after = [c for a, c in objs if a > rel.start()]
        if rel.group(1) == "ke paas":            # "pool ke paas wali car": anchor before, target after
            spec.obj, spec.near_obj = (after or [spec.obj])[0], (before or [None])[-1]
        elif before and after:
            spec.obj, spec.near_obj = before[0], after[0]
    m = re.search(r"\b(twice|two times|thrice|three times|(\d)\s*(?:times|laps|rounds|chakkar))\b", t)
    if m and spec.action == "orbit":
        spec.revolutions = {"twice": 2, "two times": 2, "thrice": 3, "three times": 3}.get(m.group(1)) or float(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|metre|metres|meter|meters)?\s*radius|radius (?:of )?(\d+(?:\.\d+)?)", t)
    if m:
        spec.radius = float(m.group(1) or m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(m|metre|metres|meter|meters)\b", t)
    if m and spec.radius is None:
        spec.altitude = float(m.group(1))
    if action in ("goto", "hover_over", "land_on", "fly_over", "orbit") and not (obj or unsupported):
        return None                           # e.g. "go to 20 m": not a visual task
    return spec


# ------------------------------------------------------------------ tracking
MERGE_RADIUS = {"car": 3.5, "house": 9.0, "swimming pool": 6.0, "tree": 3.0, "fountain": 6.0, "bus stop": 4.0}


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
        self.zmin = np.full((n, n), np.inf, np.float32)     # highest point seen per cell (NED min z)
        self.labels = np.zeros((n, n), np.int32)            # cell -> house number (0 = none)
        self.houses: Dict[int, Track] = {}
        self.alias: Dict[int, int] = {}                      # merged numbers -> surviving number
        # house numbers read by the zoom camera, kept where the tags physically are (on the roof),
        # independent of how the roof blobs are cut: two touching houses stay two numbers
        self.tag_pts: Dict[int, List[np.ndarray]] = {}
        self.num_tracks: Dict[int, Track] = {}
        # "camera" (default): the drone numbers each house itself, in the order it maps them.
        # "roof": numbers painted on the roofs, read by the zoom camera (demo/sim.py --paint).
        self.camera_numbers = os.environ.get("TALON_HOUSE_NUMBERS", "camera").lower() != "roof"
        self._disp = 1                                       # next number the drone hands out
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
            np.minimum.at(self.zmin, (ij[:, 0], ij[:, 1]), z.astype(np.float32))

    def max_height_near(self, xy, radius: float) -> float:
        """Highest roof point mapped within `radius` m of xy (m above ground), 0 if none."""
        ij, ok = self._cells(np.asarray(xy, float)[None, :2])
        if not ok[0]:
            return 0.0
        i, j = ij[0]
        k = int(math.ceil(radius / self.RES))
        with self._lock:
            win = self.zmin[max(i - k, 0):i + k + 1, max(j - k, 0):j + k + 1]
            cnt = self.cnt[max(i - k, 0):i + k + 1, max(j - k, 0):j + k + 1]
        win = win[(cnt >= self.MIN_HITS) & np.isfinite(win)]
        return float(-win.min()) if win.size else 0.0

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

    def roof_point(self, t: Track, canopy=None) -> Optional[np.ndarray]:
        """A touch-down point on the roof itself: the high roof cell nearest the house's centre
        (the centre of an L-shaped house can be its yard)."""
        bid = getattr(t, "bid", None)
        if bid is None:
            return t.pos[:2].copy()
        ii, jj = np.nonzero(self.labels == bid)
        if len(ii) == 0:
            return t.pos[:2].copy()
        with self._lock:
            n = self.zn[ii, jj]
            h = -np.where(n > 0, self.zsum[ii, jj] / np.maximum(n, 1), 0.0)
            if _city():
                h = -np.where(np.isfinite(self.zmin[ii, jj]), self.zmin[ii, jj], 0.0)
        if _city():
            # merged city blocks: touch down on the highest roof of the blob, cells within 3 m of it
            hi = h >= h.max() - 3.0
        else:
            hi = h >= np.percentile(h, 60)                 # upper roof, away from eaves and walls
        xy = np.column_stack([(ii + 0.5 - self.HALF) * self.RES, (jj + 0.5 - self.HALF) * self.RES])
        if canopy is not None:                             # no branches over the touch-down point
            clear = np.array([canopy.height_near(p, 2.5 if _city() else 4.0) < hh - 0.5 for p, hh in zip(xy, h)])
            hi &= clear
            if not hi.any():
                return None
        cand = xy[hi] if hi.any() else xy
        # a point with roof all around it (not an edge cell): most roof cells within 2 m
        dens = np.array([np.sum(np.hypot(*(xy - c).T) < 2.0) for c in cand])
        good = cand[dens >= np.percentile(dens, 70)]
        d = np.hypot(good[:, 0] - t.pos[0], good[:, 1] - t.pos[1])
        return good[int(np.argmin(d))]

    NUM_TID = 5000

    def add_tag(self, num: int, p: np.ndarray) -> None:
        """A tag reading `num` seen at world point p (on a roof)."""
        pts = self.tag_pts.setdefault(num, [])
        pts.append(np.asarray(p, float))
        del pts[:-60]
        P = np.array(pts)
        med = np.median(P, axis=0)
        P = P[np.hypot(P[:, 0] - med[0], P[:, 1] - med[1]) < 10.0]   # drop a stray far reading
        if len(P) < 2:
            return
        med = np.median(P, axis=0)
        t = self.num_tracks.get(num)
        if t is None:
            t = Track(self.NUM_TID + num, "house", med.copy(), float(med[2]))
            t.num, t.num_votes = num, Counter()
            self.num_tracks[num] = t
        t.pos, t.top_z, t.n = med.copy(), float(np.percentile(P[:, 2], 30)), len(P)
        t.bid = self.blob_at(med[:2], radius=2.0)
        b = self.get(t.bid) if t.bid is not None else None
        t.footprint = b.footprint if b is not None else 12.0
        if b is not None:
            t.colours = b.colours

    def by_number(self, num: int) -> Optional[Track]:
        """camera mode: the house the drone gave number `num`; roof mode: where the tags reading
        `num` are (needs 2 agreeing reads)."""
        if self.camera_numbers:
            return next((t for t in self.tracks() if t.num == num), None)
        return self.num_tracks.get(num)

    def number_tracks(self) -> List[Track]:
        return [] if self.camera_numbers else list(self.num_tracks.values())

    def numbered(self) -> List[int]:
        if self.camera_numbers:
            return sorted(t.num for t in self.tracks() if t.num is not None)
        return sorted(self.num_tracks)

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
            if _city():
                # city towers: the facade's mean height is half the building; take the top seen
                top = np.where(self.zn > 0, self.zmin, np.inf).astype(np.float32)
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
                        if self.camera_numbers:                      # ... and the earliest number given
                            ns = [n for n in (self.houses[num].num, self.houses[o].num) if n is not None]
                            self.houses[num].num = min(ns) if ns else None
                            self.houses[o].num = None
            else:
                num = self._next
                self._next += 1
            claimed.add(num)
            tz = top[win][sel]
            tz = tz[np.isfinite(tz)]
            roof_z = float(np.percentile(tz, 10 if _city() else 20)) if len(tz) else -6.0     # upper part of the roof
            t = self.houses.get(num)
            if t is None:
                t = Track(self.TID_BASE + num, "house", np.array([pos[0], pos[1], roof_z]), roof_z)
                t.bid = num                 # internal blob id
                t.num = None                # house number (given by the drone, or read from the roof)
                t.num_votes = Counter()
                t.first_seen = now
                self.houses[num] = t
            t.pos = np.array([pos[0], pos[1], roof_z])
            t.top_z = roof_z
            t.footprint = float(w + h) / 2.0 * self.RES
            t.n = max(t.n, int(area))
            t.last_seen = now
            if self.camera_numbers and t.num is None and now - getattr(t, "first_seen", now) >= 2.0:
                t.num = self._disp          # mapped for 2 s: the drone numbers it (1, 2, 3, ...)
                self._disp += 1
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


def _ranges(nums) -> str:
    """[1, 2, 3, 5, 7, 8] -> '1-3, 5, 7-8'"""
    nums, out = sorted(set(nums)), []
    for n in nums:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out)


def _city() -> bool:
    from realtime_citynav import semantic_nh
    return semantic_nh.ENV == "city"


ORBIT_MAX_AUTO_RADIUS = 28.0
MAX_FLIGHT_ALT = 115.0     # m: highest the drone is sent (commands are clamped to 120 m)   # m, when the operator gives no radius
CAMERA_HALF_FOV = 42.0     # deg: inside the 90 deg camera picture, a little in from its edges
VIEW_RANGE = 90.0          # m: farther than this, labels in the feed are too small to count as "seen"


def select_target(tracks: List[Track], spec: TaskSpec, ref_pose, canopy: Optional["CanopyMap"] = None) -> Optional[Track]:
    """Pick the object the operator means, relative to the drone's pose when the
    command was given (so 'left' means the operator's left at that moment)."""
    x0, y0, _, yaw0 = ref_pose
    if spec.number is not None:
        c = [t for t in tracks if getattr(t, "num", None) == spec.number and t.tid not in spec.exclude]
        c.sort(key=lambda t: t.tid < HouseMap.NUM_TID)          # where the tags are, before blob votes
        return c[0] if c else None
    anchors = []
    if spec.near_obj:
        anchors = [a for a in tracks if a.cls == spec.near_obj and
                   (not spec.near_colour or a.colour in COLOUR_FAMILY.get(spec.near_colour, {spec.near_colour})) and
                   (spec.near_number is None or getattr(a, "num", None) == spec.near_number)]
        if spec.near_number is not None:
            anchors = [a for a in anchors if a.tid >= HouseMap.NUM_TID] or anchors
        if not anchors:
            return None
    cands = []
    for t in tracks:
        if t.cls != spec.obj or t.tid in spec.exclude:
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
        if anchors:                      # "the car next to the pool": closeness to the anchor decides
            da = min(math.hypot(t.pos[0] - a.pos[0], t.pos[1] - a.pos[1]) for a in anchors if a is not t)
            if da > 25.0:
                continue
            key = da
        if spec.attribute == "biggest":
            key = -(t.footprint or 0.0)
        elif spec.attribute == "smallest":
            key = (t.footprint or 0.0)
        elif spec.attribute == "tallest":
            key = t.top_z                    # NED: more negative = taller
        if spec.action == "land_on" and t.cls == "house" and _city():
            if -t.top_z + CLEARANCE > MAX_FLIGHT_ALT:
                continue                                    # roof out of reach
            if -t.top_z > -ref_pose[2] + 10.0:
                exact += 1                                  # prefer a roof seen from above
        if spec.action == "land_on" and canopy is not None and canopy.height_near(t.pos, 5.0) > -t.top_z - 1.0:
            exact += 2          # a tree overhangs this roof: only land there if nothing else fits
        elif spec.action == "land_on" and canopy is None and tree_clearance(tracks, t.pos, -t.top_z - 3.0) < 7.0:
            exact += 2          # a tree overhangs this roof: only land there if nothing else fits
        if spec.rank == "farthest":
            key = -key
        # what the operator can see in the camera right now comes first ("the blue car on the
        # left" = the one on the left of the picture), remembered objects out of view after it;
        # not for "the nearest roof to land on" (often below the camera), anchors, headings or
        # ordinals/attributes, which rank over everything known
        in_view = fwd > 0 and abs(bearing) <= CAMERA_HALF_FOV and dist <= (220.0 if t.cls == "house" else VIEW_RANGE)
        ranked_all = ((spec.action == "land_on" and not spec.colour) or anchors or spec.bearing is not None
                      or (spec.ordinal or 0) > 1)
        cands.append((exact, 0 if (in_view or ranked_all) else 1, key, t))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    k = max(1, spec.ordinal or 1) - 1
    if spec.ordinal and spec.ordinal > 1:            # "the second car": ordinal among equal-quality matches
        same = [c for c in cands if c[0] == cands[0][0]]
        return same[k][3] if k < len(same) else None
    return cands[0][3]


# ------------------------------------------------------------------ task manager
STANDOFF = {"house": 14.0, "car": 7.0, "swimming pool": 7.0, "tree": 7.0, "fountain": 10.0, "bus stop": 7.0}
CLEARANCE = 6.0          # metres above an object's top when hovering over / landing on it
MIN_ALT = 9.0            # lowest hover height
SAFE_ALT = 18.0          # City transit / orbit height
# Neighborhood: trees reach ~24 m (nh_four2 telemetry: tree contacts at 18 m on the orbit and the
# roof approach). Every transit, hover, goto and orbit stays above them; only a roof landing
# goes lower, straight down onto a spot with no canopy over it.
NH_SAFE_ALT = float(os.environ.get("TALON_NH_SAFE_ALT", "28"))


def _safe_alt() -> float:
    return SAFE_ALT if _city() else NH_SAFE_ALT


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
        self.queue: List[TaskSpec] = []           # remaining steps of a multi-step command
        self.last_spec: Optional[TaskSpec] = None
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
        prev = getattr(self, "state", None)
        self.state = s
        self._t_state = time.time()
        if s == "DONE" and getattr(self, "_looked_seq", None) != getattr(self, "_task_seq", 0)                 and self.spec is not None and not self.queue and self.spec.action in ("goto", "hover_over", "fly_over", "orbit", "turn", "face"):
            self._looked_seq = self._task_seq
            self._copilot_look_ahead(5.0 if self.spec.action in ("turn", "face") else 1.0)

    def _pose(self):
        return self.o.flight.get_pose()

    def read_first(self, t: Track) -> bool:
        """Zoom-reader priority: while looking for a house number, read unread roofs first."""
        return bool(self.spec is not None and self.spec.number is not None and self.state in ("SEARCH", "SEEK")
                    and t.bid not in {n.bid for n in self.houses.number_tracks()})

    def _tracks(self, min_obs: int = 2, numbers: bool = False) -> List[Track]:
        # blobs for "the nearest house on the left"; number tracks (where tags were read) for "house 5"
        return self.tracker.snapshot(min_obs) + self.houses.tracks() + (self.houses.number_tracks() if numbers else [])

    def _get(self, tid: Optional[int]) -> Optional[Track]:
        if tid is None:
            return None
        if tid >= HouseMap.NUM_TID:
            return self.houses.by_number(tid - HouseMap.NUM_TID)
        if tid >= HouseMap.TID_BASE:
            return self.houses.get(tid - HouseMap.TID_BASE)
        return self.tracker.get(tid)

    def house_overlay(self) -> List[Dict[str, Any]]:
        """Numbered houses (where their tags were read) and mapped roofs not read yet ('?')."""
        x, y, _, _ = self._pose()
        out = []
        nums = self.houses.number_tracks()
        read_blobs = {t.bid for t in nums if t.bid is not None}
        for t in nums + [b for b in self.houses.tracks() if b.bid not in read_blobs]:
            if t.tid < HouseMap.NUM_TID and not self.houses.camera_numbers:
                t.num = None if t.bid not in read_blobs else t.num   # a blob's own number: only via tags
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
                "objects": len(self._tracks()), "queue": len(self.queue)}

    # -------------------------------------------------------------- commands
    def run_plan(self, steps: List[TaskSpec], reply: str = "", source: str = "") -> None:
        """A whole command: one or more steps run in order. A new command replaces the old plan."""
        kept = []
        for sp in steps:                 # a 360 sweep / survey already reports what it saw
            if kept and kept[-1].action in ("survey", "look_around") and sp.action == "query" and \
                    (sp.query in (None, "describe", "houses")):
                continue
            kept.append(sp)
        steps = kept
        with self._lock:
            self.queue = list(steps[1:])
            if reply or len(steps) > 1:
                plan = " → ".join(s.action.replace("_", " ") + (f" {s.describe()}" if s.describe() and
                                  s.describe() != s.action.replace("_", " ") else "") for s in steps)
                self._say("TASK_PLAN", (f"{reply} " if reply else "") + (f"[{source}] " if source else "") +
                          (f"Plan: {plan}." if len(steps) > 1 else ""))
            if steps:
                self.start(steps[0], keep_queue=True)

    def _advance(self) -> None:
        """Start the next step of the plan, if any."""
        with self._lock:
            if self.queue:
                nxt = self.queue.pop(0)
                self.start(nxt, keep_queue=True)

    def _abort_plan(self, why: str = "") -> None:
        if self.queue:
            n = len(self.queue)
            self.queue = []
            self._say("TASK_PLAN", f"Remaining {n} step{'s' if n > 1 else ''} cancelled{(': ' + why) if why else ''}.")

    def start(self, spec: TaskSpec, keep_queue: bool = False) -> None:
        with self._lock, self.o._state_lock:
            fl = self.o.flight
            if not keep_queue:
                self.queue = []                       # a new command replaces the rest of an old plan
            if spec.action == "retarget" and self.last_spec is not None:
                prev = self.last_spec
                excl = list(prev.exclude) + ([self.target_id] if self.target_id else [])
                old = [self._get(i) for i in excl]
                for t in self._tracks():
                    if t.tid not in excl and any(o is not None and o.cls == t.cls and
                                                 math.hypot(o.pos[0] - t.pos[0], o.pos[1] - t.pos[1]) < 5.0
                                                 for o in old):
                        excl.append(t.tid)
                spec = TaskSpec(**{**prev.__dict__, "exclude": excl, "raw": spec.raw})
            self.last_spec = spec if spec.action not in ("query", "speed", "stop", "cancel", "retarget") else self.last_spec
            self.spec, self.target_id, self.goal, self._stand_xy = spec, None, None, None
            self._transit_alt = 0.0
            self._climb_bonus = 0.0
            self._seek_hops, self._seek_done = 0, set()
            self._climb_say = False
            self._reach_tries = 0
            self._orbit_bumps, self._orbit_hist = 0, []
            self._briefed = False
            self._task_seq = getattr(self, "_task_seq", 0) + 1
            self.o.active_target_name = spec.describe() or None
            if spec.action in ("stop", "cancel"):
                self.queue = []
                self._set_state("DONE")
                fl.hover()
                if fl.is_in_air:
                    self.o.flight_mode = "HOVERING"
                self._say("TASK_STOP", "Stopping. Holding position." if spec.action == "stop"
                          else "Cancelled. Holding position.")
                return
            if spec.action == "photo":
                import os
                import cv2
                with self.o._frame_lock:
                    frame = self.o._latest_annotated
                out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                   "demo_output", "snapshots")
                os.makedirs(out, exist_ok=True)
                path = os.path.join(out, time.strftime("snap_%H%M%S.jpg"))
                if frame is not None:
                    cv2.imwrite(path, frame)
                self._set_state("DONE")
                self._say("TASK_PHOTO", f"Photo saved: {os.path.basename(path)}." if frame is not None
                          else "No camera frame to save yet.")
                self._advance()
                return
            if spec.action == "speed":
                cur = float(getattr(fl, "cruise_speed", 4.0))
                new = spec.speed if spec.speed else (cur * 1.5 if spec.speed_change != "down" else cur / 1.5)
                fl.cruise_speed = float(np.clip(new, 1.0, 8.0))
                self._set_state("DONE")
                self._say("TASK_SPEED", f"Cruise speed {fl.cruise_speed:.1f} m/s"
                          + (" (limited to 1-8 m/s)." if new != fl.cruise_speed else "."))
                self._advance()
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
                self._settle = ("alt", fl.target_altitude)
                self._set_state("SETTLE" if self.queue else "DONE")
                return
            if spec.action == "query":
                self._set_state("DONE")
                self._say("QUERY_REPLY", self.answer(spec))
                self._advance()
                return
            if spec.action in ("face", "turn"):
                yaw = self._pose()[3]
                head = spec.bearing if spec.action == "face" else (math.degrees(yaw) + spec.bearing) % 360
                fl.hover()
                fl.hold_yaw = math.radians(head)
                self.o.flight_mode = "HOVERING"
                self._settle = ("yaw", math.radians(head))
                self._set_state("SETTLE" if self.queue else "DONE")
                self._say("TASK_HEADING", f"Turning to heading {head:.0f}° ({compass_name(head)}).")
                return
            if spec.unsupported:
                self._set_state("FAILED")
                fl.hover()
                self.o.flight_mode = "HOVERING"
                self._say("TASK_UNSUPPORTED",
                          f"I can't do that: '{spec.unsupported}' is not something my camera can recognise or a "
                          f"safe manoeuvre. I can find cars, houses (and read their numbers), swimming pools, trees, "
                          f"benches, lamps and signs.")
                self._abort_plan()
                return
            if not fl.is_in_air:
                fl.takeoff(altitude=self.o.config.flight.takeoff_altitude)
                fl.hover()
            self.ref_pose = self._pose()
            self.o.flight_mode = "TASK"
            if spec.action == "relative_move":
                x, y, z, yaw = self.ref_pose
                off = {"forward": 0.0, "right": 90.0, "back": 180.0, "left": -90.0}.get(spec.direction or "forward", 0.0)
                h = yaw + math.radians(off)
                d = float(np.clip(spec.distance or 10.0, 1.0, 300.0))
                self.goal = np.array([x + d * math.cos(h), y + d * math.sin(h), z])
                fl.set_target(self.goal)
                self._set_state("MOVE")
                self._say("TASK_STARTED", f"Moving {d:.0f} m {spec.direction or 'forward'} "
                                          f"(heading {math.degrees(h) % 360:.0f}°).")
                return
            if spec.action == "return_home":
                x, y, z, _ = self.ref_pose
                alt = max(-z, _safe_alt(), self.canopy.height_along((x, y), (0.0, 0.0), 4.0) + 3.0)
                self.goal = np.array([0.0, 0.0, -alt])
                fl.set_target(self.goal)
                self._set_state("MOVE")
                self._say("TASK_STARTED", f"Returning to the take-off point ({math.hypot(x, y):.0f} m away) at {alt:.0f} m.")
                return
            if spec.action == "look_around":
                fl.set_target(None)
                fl._search_base_alt = -self.ref_pose[2]
                fl.search_altitude = -self.ref_pose[2]
                self._set_state("LOOK")
                self._say("TASK_STARTED", "Turning 360° to look around.")
                return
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
                known = self.houses.numbered()
                self._set_state("SEARCH")
                fl.set_target(None)
                if self.houses.camera_numbers:
                    self._say("TARGET_SEARCH", f"House #{spec.number} is not on my map yet "
                              f"({'numbered so far: ' + _ranges(known) if known else 'no houses numbered yet'}); "
                              f"turning around to map more houses.")
                else:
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
            if self.state == "SETTLE":                   # altitude / heading change inside a plan
                kind, val = getattr(self, "_settle", (None, None))
                x, y, z, yaw = self._pose()
                ok = (kind == "alt" and abs(-z - val) < 1.2) or (
                     kind == "yaw" and abs((yaw - val + math.pi) % (2 * math.pi) - math.pi) < math.radians(6))
                if ok or time.time() - self._t_state > 25:
                    self._set_state("DONE")
                    self._advance()
                return
            if self.state == "FACE":                     # turning to show the target before going
                x, y, z, yaw = self._pose()
                err = abs((yaw - self._face_yaw + math.pi) % (2 * math.pi) - math.pi)
                if err < math.radians(8) or time.time() - self._t_state > 10:
                    self.o.flight.hold_yaw = None
                    self._set_state("APPROACH")
                    self._update_motion(force=True)
                return
            if self.state == "ORBITING":
                # the camera looks at the centre while the drone moves sideways, so the obstacle
                # field does not see a wall on the circle; if the drone stops moving, climb
                fl = self.o.flight
                x, y, z, _ = self._pose()
                now = time.time()
                hist = getattr(self, "_orbit_hist", [])
                hist = [h for h in hist if now - h[0] < 4.0] + [(now, x, y)]
                self._orbit_hist = hist
                bumps = getattr(self, "_orbit_bumps", 0)
                if (self.o.flight_mode == "ORBIT" and now - self._t_state > 8 and now - hist[0][0] > 3.5
                        and math.hypot(x - hist[0][1], y - hist[0][2]) < 1.0 and bumps < 4
                        and getattr(fl, "orbit_altitude", 0) + 12.0 <= MAX_FLIGHT_ALT):
                    self._orbit_bumps = bumps + 1
                    fl.orbit_altitude = fl.orbit_altitude + 12.0
                    self._orbit_hist = []
                    self._say("TASK_PROGRESS", f"Blocked by a building on the circle; climbing to "
                                               f"{fl.orbit_altitude:.0f} m and continuing.")
                if self.o.flight_mode != "ORBIT" and time.time() - self._t_state > 3:
                    self._set_state("DONE")
                    self._advance()
                return
            if self.o.flight_mode != "TASK":           # operator took over (stop, land, other command)
                self._set_state("IDLE")
                return
            if self.state == "MOVE":
                x, y, z, _ = self._pose()
                v = self.o.flight.last_cmd_velocity
                if np.linalg.norm(np.array([x, y, z]) - self.goal) < 2.5 and v is not None and np.linalg.norm(v[:2]) < 0.8:
                    if self.spec.action == "return_home":
                        self._finish("Back over the take-off point.")
                    elif self.spec.action == "relative_move":
                        self._finish(f"Moved {self.spec.distance:.0f} m {self.spec.direction}.")
                    else:
                        self._finish(f"Moved {self.spec.distance:.0f} m on heading {self.spec.bearing:.0f}° "
                                     f"({compass_name(self.spec.bearing)}).")
                return
            if self.state == "LOOK":
                if self.o.flight.search_exhausted:
                    self._finish("Looked all around. " + self.describe_world())
                return
            if self.state == "SURVEY":
                if self.o.flight.search_exhausted:
                    read = self.houses.numbered()
                    if self.houses.camera_numbers:
                        self._finish(f"Survey done: {len(self.houses.tracks())} houses mapped and numbered "
                                     f"({_ranges(read) or 'none yet'}). The numbers are shown on the roofs in the feed.")
                    else:
                        self._finish(f"Survey done: {len(self.houses.tracks())} houses mapped, house numbers read on "
                                     f"{len(read)} roofs ({', '.join(map(str, read)) or 'none yet'}).")
                return
            if self.state == "SEEK":
                if self._try_select():
                    return
                x, y, z, _ = self._pose()
                v = self.o.flight.last_cmd_velocity
                if (self.goal is not None and np.linalg.norm(np.array([x, y]) - self.goal[:2]) < 3.0
                        and v is not None and np.linalg.norm(v) < 0.8) or time.time() - self._t_state > 45:
                    self._set_state("SEARCH")
                    self.o.flight.set_target(None)       # look around from here
                return
            if self.state == "SEARCH":
                if self._try_select():
                    return
                if self.o.flight.search_exhausted and self.spec.number is not None and self._seek_unread():
                    return
                if self.o.flight.search_exhausted:
                    self._set_state("FAILED")
                    self.o.flight.hover()
                    self.o.flight_mode = "HOVERING"
                    if self.spec.number is not None and self.houses.camera_numbers:
                        known = self.houses.numbered()
                        msg = (f"Looked all around: house #{self.spec.number} is not on my map yet "
                               f"(numbered so far: {_ranges(known) or 'none'}). Pick one of those, or move me "
                               f"somewhere new and say 'survey the area'. Holding position.")
                    else:
                        msg = f"Searched all around and could not see a {self.spec.describe()}. Holding position."
                    self._say("TARGET_NOT_FOUND", msg)
                    self._abort_plan("target not found")
                return
            self._update_motion()

    def _seek_unread(self) -> bool:
        """Looking for house #N: fly to a vantage point near the nearest roof whose number has not
        been read yet (up to 5 hops), so the zoom camera can read it."""
        hops = getattr(self, "_seek_hops", 0)
        if hops >= 5 or self.houses.camera_numbers:          # camera mode: no roof tags to read
            return False
        x, y, z, _ = self._pose()
        read = {n.bid for n in self.houses.number_tracks()}
        visited = getattr(self, "_seek_done", set())
        cands = [b for b in self.houses.tracks() if b.bid not in read and b.bid not in visited
                 and math.hypot(b.pos[0] - x, b.pos[1] - y) > 12.0]
        if not cands:
            return False
        b = min(cands, key=lambda b: math.hypot(b.pos[0] - x, b.pos[1] - y))
        visited.add(b.bid)
        self._seek_done, self._seek_hops = visited, hops + 1
        d = np.array([x - b.pos[0], y - b.pos[1]])
        d = d / max(np.linalg.norm(d), 1e-3)
        alt = max(25.0, self.canopy.height_near(b.pos, 15.0) + 6.0)
        self.goal = np.array([b.pos[0] + 20.0 * d[0], b.pos[1] + 20.0 * d[1], -alt])
        self.o.flight.set_target(self.goal)
        self.ref_pose = self._pose()
        self._set_state("SEEK")
        self._say("TARGET_SEARCH", f"House #{self.spec.number} not read yet; flying closer to an unread roof "
                                   f"{math.hypot(b.pos[0] - x, b.pos[1] - y):.0f} m away to read it.")
        return True

    def _try_select(self, first: bool = False) -> bool:
        t = select_target(self._tracks(numbers=True), self.spec, self.ref_pose, self.canopy)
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
        x, y, _, yaw = self._pose()
        b_now = math.degrees(math.atan2(t.pos[1] - y, t.pos[0] - x)) % 360
        rel = (b_now - math.degrees(yaw) + 180) % 360 - 180
        self._copilot_brief(t)
        if abs(rel) > CAMERA_HALF_FOV and math.hypot(t.pos[0] - x, t.pos[1] - y) > 8.0:
            self._say("TARGET_FOUND", f"Found {self._name(t)} {d:.0f} m away at heading {b:.0f}° "
                                      f"({compass_name(b)}), outside the camera view; turning to face it.{extra}")
            fl = self.o.flight
            fl.hover()
            fl.target_altitude = -self._pose()[2]        # turn in place at the current height
            fl.hold_yaw = math.radians(b_now)
            self._face_yaw = math.radians(b_now)
            self._set_state("FACE")
            return True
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

        transit_alt = min(max(_safe_alt(), top + CLEARANCE), MAX_FLIGHT_ALT)
        if self.state == "APPROACH" and t.cls == "house" and _city() and top + CLEARANCE > MAX_FLIGHT_ALT \
                and act in ("land_on", "hover_over", "fly_over", "orbit") and alt >= MAX_FLIGHT_ALT - 6.0:
            tries = getattr(self, "_reach_tries", 0)
            if act == "land_on" and tries < 3:
                # out of reach: try the next building that matches, like "no, the other one"
                self._reach_tries = tries + 1
                self.spec.exclude = list(self.spec.exclude or []) + [t.tid]
                self._say("TASK_PROGRESS", f"The roof of the {self._name(t)} is above my {MAX_FLIGHT_ALT:.0f} m "
                                           f"ceiling; choosing another one.")
                self._stand_xy, self.goal, self._climb_say = None, None, False
                if not self._try_select(first=True):
                    self._finish("No other matching roof I can reach; holding position.")
                return
            self._finish(f"The top of the {self._name(t)} is above my {MAX_FLIGHT_ALT:.0f} m ceiling; "
                         f"holding position.")
            return
        if self.state == "APPROACH" and t.cls == "house" and _city() and top >= alt - 4.0 and alt < MAX_FLIGHT_ALT - 3.0:
            # the camera looks 30 deg down: a building whose highest seen point is about level with
            # the drone may be taller than that. Climb in place until its roof is in view.
            if not getattr(self, "_climb_say", False):
                self._climb_say = True
                self._say("TASK_PROGRESS", f"Climbing to see the top of the {self._name(t)}.")
            self._send_goal(np.array([x, y, -min(alt + 15.0, MAX_FLIGHT_ALT)]), force)
            return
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
            if not _city() and alt < transit_alt - 2.5 and dist > 6.0:
                if getattr(self, "_climb_xy", None) is None:
                    self._climb_xy = (x, y)
                    self._say("TASK_PROGRESS", f"Climbing to {transit_alt:.0f} m first to clear the trees.")
                self._send_goal(np.array([self._climb_xy[0], self._climb_xy[1], -transit_alt]), force)
                return
            self._climb_xy = None
        else:
            transit_alt = max(transit_alt, getattr(self, "_transit_alt", 0.0))
        if act == "goto":
            stand = STANDOFF.get(t.cls, 6.0)
            if t.cls == "house" and _city():
                stand = 30.0
            if self.state == "APPROACH":
                if self._stand_xy is None or force:
                    self._stand_xy = self._clear_standoff(t, stand, x, y)
                hold_hi = max(transit_alt, self._canopy_alt(self._stand_xy) + 3.0)
                self._send_goal(np.array([self._stand_xy[0], self._stand_xy[1], -hold_hi]), force)
                if arrived:
                    self._set_state("FINAL")
                    low = self._safe_low_alt(self._stand_xy, over_alt, transit_alt)
                    # stop where the (downward-tilted) camera still shows the target: from `low`
                    # metres up, that is about (height above it) / tan(36 deg) away
                    need = min(max(stand, (low - top) / math.tan(math.radians(36.0 if _city() else 50.0))), 40.0)
                    away = np.array(self._stand_xy) - t.pos[:2]
                    if need > stand + 1.0 and np.linalg.norm(away) > 1e-3:
                        self._stand_xy = t.pos[:2] + away / np.linalg.norm(away) * need
                    self._send_goal(np.array([self._stand_xy[0], self._stand_xy[1], -low]), True)
            elif self.state == "FINAL" and (arrived or time.time() - self._t_state > 20):
                d_now = math.hypot(t.pos[0] - x, t.pos[1] - y)
                self._finish(f"Reached the {self._name(t)}; holding {d_now:.0f} m from it at {-self._pose()[2]:.0f} m.")
                # keep looking at it
                self.o.flight.hold_yaw = math.atan2(t.pos[1] - y, t.pos[0] - x)
        elif act == "land_near":
            if self.state == "APPROACH":
                if self._stand_xy is None or force:
                    self._stand_xy = self._free_ground_near(t, x, y)
                hold_hi = max(transit_alt, self._canopy_alt(self._stand_xy) + 3.0)
                self._send_goal(np.array([self._stand_xy[0], self._stand_xy[1], -hold_hi]), force)
                if arrived:
                    self._set_state("DESCEND")
                    self._send_goal(np.array([self._stand_xy[0], self._stand_xy[1], -4.0]), True)
                    self._say("TASK_PROGRESS", f"Over open ground next to the {self._name(t)}; descending.")
            elif self.state == "DESCEND" and ((arrived and time.time() - self._t_state > 2) or time.time() - self._t_state > 25):
                self._land(f"Touching down next to the {self._name(t)}.", self._stand_xy)
        elif act in ("hover_over", "fly_over", "land_on"):
            tx, ty = t.pos[0], t.pos[1]
            if act == "land_on" and t.cls == "house":
                rp = self.houses.roof_point(t, self.canopy)
                if rp is None and self.state == "DESCEND" and time.time() - self._t_state > 2:
                    self._finish(f"The roof of the {self._name(t)} is under trees; I can't land on it safely. "
                                 f"Holding above it.")
                    return
                if rp is not None:
                    tx, ty = rp
            if self.state == "APPROACH":
                self._send_goal(np.array([tx, ty, -transit_alt]), force)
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
                    elif act == "land_on" and not _city():
                        self._land(f"Above a clear part of the {self._name(t)} roof; descending straight down.",
                                   (tx, ty), roof_alt=top)
                    else:
                        self._set_state("DESCEND")
                        self._send_goal(np.array([tx, ty, -(top + 2.5)]), True)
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
                self._send_goal(np.array([tx, ty, -(top + 2.5)]))
                if (arrived and time.time() - self._t_state > 3.0) or time.time() - self._t_state > 25:
                    self._land(f"Touching down on the {self._name(t)}.", (tx, ty) if act == "land_on" else None)
        elif act == "orbit":
            r_min = min((t.footprint or 6.0) * 0.6 + 6.0, ORBIT_MAX_AUTO_RADIUS)
            if self.spec.radius is not None:
                r = max(float(self.spec.radius), r_min)
            elif self.spec.altitude is not None and self.spec.revolutions is None:
                r = max(10.0, self.spec.altitude)      # rule parser: "circle the car at 15 m"
            else:
                # a roof blob can grow into its neighbours' (touching roofs merge), so its
                # footprint is not trusted beyond a typical house: keep the circle tight
                r = float(np.clip((t.footprint or 6.0) * 0.8 + 8.0, 12.0, ORBIT_MAX_AUTO_RADIUS))
            rev = float(np.clip(self.spec.revolutions or 1.0, 0.25, 5.0))
            if _city():
                # fly the circle above every roof it crosses (the camera faces the centre and
                # cannot see a wall ahead on the circle)
                ring = self.houses.max_height_near(t.pos[:2], r + 10.0)
                transit_alt = float(min(max(transit_alt, ring + CLEARANCE), MAX_FLIGHT_ALT))
            with self.o._state_lock:
                self.o.flight.set_orbit_target(center_xyz=t.pos, radius=r, altitude=transit_alt,
                                               speed=3.0, facing="INWARD", revolutions=rev, direction="CCW",
                                               target_name=t.cls)
                self.o.flight.target_altitude = transit_alt   # hold this height when the orbit ends
                self.o.flight_mode = "ORBIT"
            self._set_state("ORBITING")
            laps = "once" if rev == 1 else (f"{rev:g} times")
            self._say("ORBIT_STARTED", f"Circling the {self._name(t)} {laps} at {r:.0f} m radius, {transit_alt:.0f} m altitude.")

    # -------------------------------------------------------------- Gemini copilot
    def _copilot(self):
        cp = getattr(self, "_copilot_obj", None)
        if cp is None:
            llm = getattr(self.o, "llm_cmd", None)
            if llm is None or _city():
                return None
            from realtime_citynav.copilot import Copilot
            cp = self._copilot_obj = Copilot(llm.client, self.o.narrator)
        return cp

    def _tallest_mapped(self) -> float:
        c = self.canopy
        seen = c.cnt >= CanopyMap.MIN_HITS            # robust: ignore the odd noisy cell
        return float(np.percentile(c.top[seen], 99)) if seen.sum() >= 20 else 0.0

    @staticmethod
    def _rel_side(rel_deg: float) -> str:
        a = abs(rel_deg)
        return "front" if a <= 45 else ("behind" if a >= 135 else ("right" if rel_deg > 0 else "left"))

    def _copilot_brief(self, t: Track):
        """Facts the planner uses for this target -> Gemini -> one heads-up line."""
        cp = self._copilot()
        if cp is None or self._briefed or self.spec is None:
            return
        self._briefed = True
        try:
            x, y, z, yaw = self._pose()
            alt, top = -z, -t.top_z
            d = math.hypot(t.pos[0] - x, t.pos[1] - y)
            b = math.degrees(math.atan2(t.pos[1] - y, t.pos[0] - x)) % 360
            rel = (b - math.degrees(yaw) + 180) % 360 - 180
            route = self.canopy.height_along((x, y), t.pos, 4.0)   # same strip the planner uses
            around = self.canopy.height_near(t.pos, 10.0)
            cruise = min(max(_safe_alt(), top + CLEARANCE, route + 3.0), MAX_FLIGHT_ALT)
            act = self.spec.action
            facts = {
                "operator_command": self.spec.raw or self.spec.describe(),
                "task": act, "target": self._name(t),
                "target_distance_m": round(d), "target_direction": self._rel_side(rel),
                "target_in_camera_view": abs(rel) <= CAMERA_HALF_FOV,
                "drone_altitude_m": round(alt),
                "tallest_tree_canopy_mapped_so_far_m": round(self._tallest_mapped()),
                "tallest_canopy_along_route_m": round(route),
                "tallest_canopy_within_10m_of_target_m": round(around),
                "plan": {"cruise_altitude_m": round(cruise),
                         "climb_vertically_first": alt < cruise - 2.5,
                         "turn_to_face_target_first": abs(rel) > CAMERA_HALF_FOV and d > 8.0},
            }
            if act in ("hover_over", "goto"):
                facts["plan"]["hold_altitude_m"] = round(cruise)
            elif act == "orbit":
                r = float(np.clip((t.footprint or 6.0) * 0.8 + 8.0, 12.0, ORBIT_MAX_AUTO_RADIUS))
                ring = max(self.canopy.height_near((t.pos[0] + r * math.cos(a), t.pos[1] + r * math.sin(a)), 4.0)
                           for a in np.linspace(0, 2 * math.pi, 24, endpoint=False))
                facts["plan"].update({"orbit_radius_m": round(r), "orbit_altitude_m": round(cruise),
                                      "tallest_canopy_on_orbit_circle_m": round(ring)})
            elif act == "land_on":
                facts["roof_height_m"] = round(top)
                facts["plan"].update({"landing": "fly level above the trees to a roof spot with no canopy "
                                                 "within 4 m, then descend straight down (2 m/s, 0.6 m/s "
                                                 "for the last 6 m)"})
            seq = self._task_seq
            cp.brief(facts, lambda: self._task_seq == seq)
        except Exception as e:
            print(f"[Copilot] brief facts failed: {e}")

    def _copilot_look_ahead(self, delay: float):
        cp = self._copilot()
        if cp is None:
            return
        seq, done = self._task_seq, self.spec

        def later():
            time.sleep(delay)
            if self._task_seq != seq:                  # the operator already moved on
                return
            try:
                x, y, z, yaw = self._pose()
                objs = []
                for t in self._tracks():
                    if t.cls not in ("house", "car", "swimming pool", "fountain"):
                        continue
                    d = math.hypot(t.pos[0] - x, t.pos[1] - y)
                    if d > 90:
                        continue
                    b = math.degrees(math.atan2(t.pos[1] - y, t.pos[0] - x)) % 360
                    rel = (b - math.degrees(yaw) + 180) % 360 - 180
                    from realtime_citynav.semantic_nh import display
                    col = t.colour if t.cls in ("car", "house") and t.colour else ""
                    o = {"object": f"{col + ' ' if col else ''}{display(t.cls)}", "distance_m": round(d),
                         "direction": self._rel_side(rel)}
                    if t.cls == "house":
                        o["roof_height_m"] = round(-t.top_z)
                        o["canopy_over_roof"] = bool(self.canopy.height_near(t.pos, 5.0) > -t.top_z - 1.0)
                    objs.append(((o["direction"] != "front", d), o))
                # what the camera faces first (that is where the operator looks next), then by distance
                objs = [o for _, o in sorted(objs, key=lambda p: p[0])[:8]]
                ahead = (x + 15 * math.cos(yaw), y + 15 * math.sin(yaw))
                facts = {"task_just_finished": done.raw or done.describe(),
                         "drone_altitude_m": round(-z),
                         "safety_rule": "the drone always cruises at least 3 m above the mapped canopy "
                                        "on its route and climbs vertically before moving",
                         "tallest_canopy_15m_ahead_m": round(self.canopy.height_near(ahead, 8.0)),
                         "tallest_tree_canopy_mapped_so_far_m": round(self._tallest_mapped()),
                         "objects_mapped_nearby": objs}
                cp.look_ahead(facts, lambda: self._task_seq == seq)
            except Exception as e:
                print(f"[Copilot] look-ahead facts failed: {e}")
        threading.Thread(target=later, daemon=True).start()

    def _name(self, t: Track) -> str:
        col = self.spec.colour if (self.spec and self.spec.colour) else t.colour
        if t.tid == self.target_id and getattr(self, "_target_colour", None):
            col = self._target_colour          # keep one name for the target all task long
        num = f" #{t.num}" if getattr(t, "num", None) else ""
        from realtime_citynav.semantic_nh import display
        return f"{col + ' ' if col and t.cls in ('car', 'house') else ''}{display(t.cls)}{num}"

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

    def _free_ground_near(self, t: Track, x: float, y: float) -> np.ndarray:
        """A landing spot 6-10 m from the object, off roofs and away from canopy, preferring the
        side facing the drone."""
        base = math.atan2(y - t.pos[1], x - t.pos[0])
        r0 = max(6.0, (t.footprint or 4.0) * 0.5 + 4.0)
        for rr in (r0, r0 + 4.0):
            for k in range(12):
                a = base + math.radians(30 * ((k + 1) // 2) * (1 if k % 2 else -1))
                p = np.array([t.pos[0] + rr * math.cos(a), t.pos[1] + rr * math.sin(a)])
                if self.houses.blob_at(p, radius=3.0) is None and self.canopy.height_near(p, 3.0) < 1.0:
                    return p
        return np.array([t.pos[0] + r0 * math.cos(base), t.pos[1] + r0 * math.sin(base)])

    def _canopy_alt(self, xy, radius: float = 5.0) -> float:
        """Canopy height (m) within `radius` of xy, from the camera-built canopy map."""
        return self.canopy.height_near(xy, radius)

    def _safe_low_alt(self, xy, low: float, high: float) -> float:
        """Lowest safe hover height over xy: `low`, raised to 3 m above any canopy within 4 m.
        Neighborhood: never below the tree-safe height (hover over the trees, not between them)."""
        if not _city():
            return max(low, high, NH_SAFE_ALT)
        return max(low, self.canopy.height_near(xy, 4.0) + 3.0)

    def _finish(self, msg: str):
        self._set_state("DONE")
        with self.o._state_lock:
            self.o.flight.hover()
            hold = -self.goal[2] if self.goal is not None else -self._pose()[2]
            self.o.flight.set_altitude(max(hold, MIN_ALT))
            self.o.flight_mode = "HOVERING"
        self._say("TASK_COMPLETE", msg)
        self._advance()

    def _land(self, msg: str, xy=None, roof_alt: Optional[float] = None):
        """Straight vertical descent at 0.6 m/s over the current point, commanded directly
        (the cruise controller's obstacle field treats the roof as an obstacle and pushes
        the drone away). Touchdown = descent stalls AND the airframe reports contact; then
        the motors stop. AirSim's landAsync stops on eaves and still reports 'flying'."""
        self._set_state("LANDING")
        fl = self.o.flight
        x0, y0, _, _ = self._pose()
        if xy is not None:                           # descend onto the chosen spot, not where we happen to be
            x0, y0 = float(xy[0]), float(xy[1])
        with self.o._state_lock:
            fl.hover()
            self.o.flight_mode = "LANDING"            # flight loop stands down
        self._say("TASK_PROGRESS", msg)
        target_id = self.target_id

        def run():
            t0, hist, ok, stall0 = time.time(), [], False, None
            while time.time() - t0 < 60:
                if self.state != "LANDING" or self.o.flight_mode != "LANDING":
                    return                               # operator gave a new command
                # 2 m/s while well above the roof, 0.6 m/s for the last 6 m
                high = roof_alt is not None and -self._pose()[2] > roof_alt + 6.0
                fl.descend_tick(x0, y0, 2.0 if high else 0.6)
                time.sleep(0.1)
                hist.append((time.time(), self._pose()[2]))
                hist = [h for h in hist if h[0] > time.time() - 1.2]
                if time.time() - t0 > 3 and len(hist) > 5 and hist[-1][1] - hist[0][1] < 0.05:
                    stall0 = stall0 or time.time()
                    # descent is commanded directly (no obstacle field): if it stops, something holds it up
                    if fl.in_contact(t0) or time.time() - stall0 > 4.0:
                        ok = True
                        break
                else:
                    stall0 = None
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
                      (f"Landed on {where} (roof height {alt:.1f} m). Motors off." if alt > 1.5
                       else f"Landed {'next to ' + where if t else 'on the ground'}. Motors off.") if ok
                      else "Could not confirm touchdown; holding position.")
            if ok:
                self._advance()
            else:
                self._abort_plan("landing not confirmed")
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

    def answer(self, spec: TaskSpec) -> str:
        """Questions about what the drone has seen and where it is."""
        x, y, z, yaw = self._pose()
        alt, hdg = -z, math.degrees(yaw) % 360
        q = spec.query or "describe"

        def where_is(t: Track) -> str:
            d = math.hypot(t.pos[0] - x, t.pos[1] - y)
            b = math.degrees(math.atan2(t.pos[1] - y, t.pos[0] - x)) % 360
            return f"{d:.0f} m away at heading {b:.0f}° ({compass_name(b)})"

        def matching() -> List[Track]:
            out = []
            for t in self._tracks(3):
                if spec.obj and t.cls != spec.obj:
                    continue
                if spec.colour and t.colour not in COLOUR_FAMILY.get(spec.colour, {spec.colour}):
                    continue
                if spec.number is not None and t.num != spec.number:
                    continue
                out.append(t)
            return sorted(out, key=lambda t: math.hypot(t.pos[0] - x, t.pos[1] - y))

        what = " ".join(p for p in (spec.colour, spec.obj) if p) or "objects"
        if q == "where":
            d0 = math.hypot(x, y)
            b0 = math.degrees(math.atan2(y, x)) % 360
            return (f"I'm {d0:.0f} m {compass_name(b0)} of the take-off point, at {alt:.0f} m altitude, "
                    f"heading {hdg:.0f}° ({compass_name(hdg)}).")
        if q == "altitude":
            return f"I'm at {alt:.1f} m altitude."
        if q == "heading":
            return f"My heading is {hdg:.0f}° ({compass_name(hdg)})."
        if q == "status":
            task = f"{self.spec.action.replace('_', ' ')} {self.spec.describe()}" if self.spec else "no task"
            return (f"Task: {task} ({self.state.lower()}); {self.detail or ''} Altitude {alt:.0f} m, "
                    f"heading {hdg:.0f}°, {len(self.houses.tracks())} houses mapped.").replace("  ", " ")
        if q == "houses":
            read = self.houses.numbered()
            n = len(self.houses.tracks())
            if self.houses.camera_numbers:
                return (f"I've mapped and numbered {n} houses: {_ranges(read) or 'none yet'}. "
                        f"The numbers are on the roofs in the camera feed.")
            return (f"I've mapped {n} houses and read the numbers on {len(read)} roofs: "
                    f"{', '.join(map(str, read)) if read else 'none yet'}.")
        if q == "house_number":
            ref = (x, y, z, yaw)
            sp = TaskSpec(action="goto", obj="house", side=spec.side or "front", colour=spec.colour)
            t = select_target(self.houses.tracks(), sp, ref)
            if t is None:
                return "I don't see a house there yet."
            if self.houses.camera_numbers:
                if t.num is None:
                    return f"There is a house {where_is(t)}; I'm still mapping it, so it has no number yet."
                return f"That is house #{t.num}, {where_is(t)}."
            nt = [n for n in self.houses.number_tracks() if n.bid is not None and n.bid == t.bid]
            if not nt:
                return f"There is a house {where_is(t)}, but I haven't read its roof number yet (zoom camera is on it)."
            return " / ".join(f"house #{n.num}" for n in nt).capitalize() + f", {where_is(t)}."
        if q == "count" and spec.obj == "house" and spec.near_obj:
            # each pool (or other anchor) belongs to the house it is closest to (within 35 m: backyards)
            houses = [t for t in self._tracks(3) if t.cls == "house"]
            owners = {}
            for a in [t for t in self._tracks(2) if t.cls == spec.near_obj]:
                near = [(math.hypot(h.pos[0] - a.pos[0], h.pos[1] - a.pos[1]), h) for h in houses]
                near = [n for n in near if n[0] < 35.0]
                if near:
                    h = min(near, key=lambda n: n[0])[1]
                    owners[h.tid] = h
            from realtime_citynav.semantic_nh import display
            hn, an = display("house"), spec.near_obj
            if not houses:
                return f"I haven't mapped any {hn}s yet; say 'survey the area' first."
            nums = sorted(h.num for h in owners.values() if h.num is not None)
            listed = (" (" + ", ".join(f"#{n}" for n in nums) + ")") if nums else ""
            return (f"{len(owners)} of the {len(houses)} {hn}s I have mapped have a {an}{listed}. "
                    f"I have seen {len([t for t in self._tracks(2) if t.cls == an])} {an}s in total.")
        if q == "count":
            ts = matching()
            if not ts:
                return f"I haven't seen any {what} so far."
            return f"I've seen {len(ts)} {what}{'s' if len(ts) > 1 and not what.endswith('s') else ''}; the nearest is {where_is(ts[0])}."
        if q in ("exists", "distance"):
            if spec.number is not None:
                t = self.houses.by_number(spec.number)
                if t is None:
                    return f"I haven't read a house #{spec.number} yet."
                return f"House #{spec.number} is {where_is(t)}."
            ts = matching()
            if not ts:
                return f"No, I haven't seen any {what} so far."
            return (f"Yes, the nearest {what} is {where_is(ts[0])}." if q == "exists"
                    else f"The nearest {what} is {where_is(ts[0])}.")
        if q == "front":
            seen = []
            for t in self._tracks(3):
                if t.cls == "tree":
                    continue
                b = math.degrees(math.atan2(t.pos[1] - y, t.pos[0] - x)) % 360
                if abs((b - hdg + 180) % 360 - 180) <= 35:
                    seen.append((math.hypot(t.pos[0] - x, t.pos[1] - y), t))
            if not seen:
                return "Nothing I recognise straight ahead."
            seen.sort(key=lambda p: p[0])
            return "Ahead of me: " + "; ".join(f"{self._name(t) if t.cls in ('car', 'house') else t.cls} at {d:.0f} m"
                                               for d, t in seen[:5]) + "."
        return self.describe_world()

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
