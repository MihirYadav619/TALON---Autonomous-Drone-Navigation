"""Free-form operator commands -> a plan of TaskSpecs, with Gemini.

The LLM only translates language (English, Hindi/Hinglish, typos, multi-step requests) into a
small JSON plan; it never sees images or coordinates and never flies the drone. Everything it
names (a red car, house 5) is still found by the camera. If the LLM is unavailable or slow,
the caller falls back to the deterministic rule parser.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from realtime_citynav.visual_tasks import OBJECT_SYNONYMS, TaskSpec

ACTIONS = ["takeoff", "land_here", "stop", "cancel", "altitude", "relative_move", "heading_move", "face", "turn",
           "goto", "hover_over", "fly_over", "orbit", "land_on", "land_near", "return_home", "look_around",
           "survey", "speed", "query", "retarget", "photo", "unsupported"]
OBJECTS = list(OBJECT_SYNONYMS)            # car, house, swimming pool, tree, bench, lamp, sign, bin, rock
QUERIES = ["describe", "count", "exists", "where", "altitude", "heading", "distance", "front", "houses",
           "house_number", "status"]

SYSTEM = f"""You translate a drone operator's command into a JSON flight plan for a camera-guided drone
flying over a suburban neighbourhood or a city downtown. The operator may write English, Hindi, Hinglish,
with typos.

The drone can only recognise these objects with its camera: {", ".join(OBJECTS)}.
Houses are numbered by the drone itself as its camera maps them; the numbers are shown on the roofs in the feed.
Directions on the drone's heading tape: 0=N, 90=E, 180=S, 270=W (clockwise).

Return ONLY JSON: {{"steps": [step, ...], "reply": "<one short sentence to the operator, in the operator's language>"}}
Each step is an object with "action" (one of: {", ".join(ACTIONS)}) and only the fields it needs:
  object: one of the objects above (map synonyms: building/tower/skyscraper/home/roof->house, vehicle/sedan/taxi/
          gaadi->car, pool->swimming pool, fawwara->fountain)
  colour: red|blue|white|black|grey|green|yellow|orange|brown|purple|glass   ("glass building/tower" -> object
          house, colour glass; laal=red, neela=blue, safed=white, kaala=black)
  side: front|left|right|behind          (relative to where the drone is facing now)
  rank: nearest|farthest                 ordinal: 2 for "second", 3 for "third" (counted from nearest)
  attribute: biggest|smallest|tallest
  near_object, near_colour: for "the car next to the pool" -> object car, near_object swimming pool
  house_number: integer, for "house 5", "ghar number 5", "the house marked 5"
  bearing_deg: compass heading (number, or N/NE/... converted to degrees) for "towards 240", "on the north side"
  direction: forward|back|left|right|up|down   distance_m: number   (relative_move)
  altitude_m: number, relative: true if it is a change ("10 m higher") rather than a target height;
              for a relative change downwards ("go down 5 m", "5 meter neeche") give a NEGATIVE altitude_m
  radius_m, revolutions: for orbit                 speed_mps: for speed (or "faster"/"slower" as speed_change: up|down)
  query: one of {", ".join(QUERIES)}  (with object/colour/house_number when the question is about something)
  unsupported_object: the thing asked for when it is not in the list (pothole, person, dog, bicycle, ...)
Rules:
- Split multi-step commands ("..., then ...", "aur phir") into several steps in order.
- "land" alone -> land_here. "land on X" -> land_on. "land next to / near X" -> land_near.
- "come back", "return home", "wapas aao", "return to start" -> return_home (add land_here after it if asked to land).
- "look around", "scan around you", "do a 360" -> look_around. "survey", "map the area", "read the house numbers" -> survey.
- "stop", "hold", "ruk jao", "hover here", "freeze" -> stop. "cancel", "never mind", "abort the task" -> cancel.
- "no, the other one", "not that one", "doosra wala" -> retarget. "take a photo/picture" -> photo.
- "the car next to house 3" -> object car, near_object house, near_house_number 3.
- "how many houses have a swimming pool" -> query count, object house, near_object swimming pool.
- A correction that names a new target ("no wait, go to the fountain instead") is a new goto step, not retarget.
- "turn left/right N degrees", "turn around" (180) -> turn with bearing_deg = +N for right, -N for left.
- "face north", "face 240" -> face with bearing_deg. "go 30 m north/towards 240" -> heading_move with bearing_deg, distance_m.
- "move forward/back/left/right N m", "aage jao 20 meter" -> relative_move. "go up/down N" -> altitude with relative true.
- Questions are query steps. Never invent objects the drone cannot see. If something is impossible or unsafe
  (flying into a house, above 120 m, crashing), do not plan it: use "unsupported" with unsupported_object describing it,
  or clamp altitude to at most 120 m and say so in reply.
- If the command is not about the drone at all, return {{"steps": [], "reply": "<short helpful answer>"}}.

Examples:
"take off and go to the red car" -> {{"steps":[{{"action":"takeoff"}},{{"action":"goto","object":"car","colour":"red"}}],"reply":"Taking off, then heading to the red car."}}
"hover above ghar number 7" -> {{"steps":[{{"action":"hover_over","object":"house","house_number":7}}],"reply":"Going to hover over house 7."}}
"land on the second house on the left" -> {{"steps":[{{"action":"land_on","object":"house","side":"left","ordinal":2}}],"reply":"Landing on the second house on the left."}}
"circle the pool twice at 15 m radius" -> {{"steps":[{{"action":"orbit","object":"swimming pool","revolutions":2,"radius_m":15}}],"reply":"Circling the pool twice."}}
"how many red cars can you see?" -> {{"steps":[{{"action":"query","query":"count","object":"car","colour":"red"}}],"reply":"Counting red cars."}}
"10 meter upar jao phir aage 20 meter" -> {{"steps":[{{"action":"altitude","altitude_m":10,"relative":true}},{{"action":"relative_move","direction":"forward","distance_m":20}}],"reply":"10 m upar, phir 20 m aage."}}
"what is the number of the house in front of you" -> {{"steps":[{{"action":"query","query":"house_number","side":"front"}}],"reply":"Reading the house in front."}}
"fly over the pothole" -> {{"steps":[{{"action":"unsupported","unsupported_object":"pothole"}}],"reply":"I can't recognise potholes with my camera."}}
"""


def _to_spec(st: Dict[str, Any], raw: str) -> Optional[TaskSpec]:
    a = st.get("action")
    if a not in ACTIONS:
        return None
    obj = st.get("object")
    if obj not in OBJECTS:
        obj = None
    s = TaskSpec(action=a, obj=obj, raw=raw)
    s.colour = st.get("colour") or None
    s.side = st.get("side") if st.get("side") in ("front", "left", "right", "behind") else None
    s.rank = "farthest" if st.get("rank") == "farthest" else "nearest"
    s.number = int(st["house_number"]) if st.get("house_number") is not None else None
    if s.number is not None and s.obj is None and a not in ("query",):
        s.obj = "house"
    if st.get("bearing_deg") is not None:
        s.bearing = float(st["bearing_deg"]) % 360 if a != "turn" else float(st["bearing_deg"])
    if st.get("distance_m") is not None:
        s.distance = float(st["distance_m"])
    if st.get("altitude_m") is not None:
        s.altitude = float(st["altitude_m"])
        if st.get("relative"):
            s.distance = s.altitude          # relative change, as the rule parser encodes it
            if s.distance > 0 and re.search(r"\b(down|lower|descend|drop|neeche|niche)\b", raw.lower()):
                s.distance = -s.distance
            s.altitude = abs(s.altitude)
    s.ordinal = int(st["ordinal"]) if st.get("ordinal") else None
    s.attribute = st.get("attribute") if st.get("attribute") in ("biggest", "smallest", "tallest") else None
    s.near_obj = st.get("near_object") if st.get("near_object") in OBJECTS else None
    s.near_colour = st.get("near_colour") or None
    s.near_number = int(st["near_house_number"]) if st.get("near_house_number") is not None else None
    s.direction = st.get("direction") if st.get("direction") in ("forward", "back", "left", "right", "up", "down") else None
    s.radius = float(st["radius_m"]) if st.get("radius_m") is not None else None
    s.revolutions = float(st["revolutions"]) if st.get("revolutions") is not None else None
    s.speed = float(st["speed_mps"]) if st.get("speed_mps") is not None else None
    s.speed_change = st.get("speed_change") if st.get("speed_change") in ("up", "down") else None
    s.query = st.get("query") if st.get("query") in QUERIES else None
    if a == "unsupported":
        s.action, s.unsupported = "goto", (st.get("unsupported_object") or "that")
    if a == "relative_move" and s.direction in ("up", "down"):
        s.action, s.altitude = "altitude", (s.distance or 5.0)
        s.distance = s.altitude if s.direction == "up" else -s.altitude
    if a == "heading_move" and s.distance is None:
        s.distance = 20.0
    if a == "relative_move" and s.distance is None:
        s.distance = 10.0
    if a == "turn" and s.bearing is None:
        s.bearing = 90.0
    return s


class LLMCommandParser:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite", timeout: float = 7.0):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.timeout = timeout
        self.pool = cf.ThreadPoolExecutor(max_workers=2)
        self.last_latency = None
        self.last_error = None
        # after a failure, skip Gemini for a while so each command doesn't wait for the timeout
        self.retry_after_s = 60.0
        self.unavailable_until = 0.0

    @property
    def available(self) -> bool:
        return time.time() >= self.unavailable_until

    def _call(self, text: str, context: str) -> str:
        from google.genai import types
        r = self.client.models.generate_content(
            model=self.model,
            contents=[f"Drone state: {context}\nOperator: {text}"],
            config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0,
                                               response_mime_type="application/json"))
        return r.text

    def parse(self, text: str, context: str = "") -> Optional[Tuple[List[TaskSpec], str]]:
        """(plan, reply), or None if the LLM failed / timed out (use the rule parser then)."""
        t0 = time.time()
        try:
            raw = self.pool.submit(self._call, text, context).result(timeout=self.timeout)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0) if m else raw)
            steps = [_to_spec(st, text) for st in data.get("steps", [])]
            steps = [s for s in steps if s is not None]
            self.last_latency, self.last_error = time.time() - t0, None
            return steps, str(data.get("reply", "")).strip()
        except Exception as e:
            from realtime_citynav import llm_status
            llm_status.record("command parser", e)
            self.last_latency, self.last_error = time.time() - t0, llm_status.UNREACHABLE
            self.unavailable_until = time.time() + self.retry_after_s
            return None
