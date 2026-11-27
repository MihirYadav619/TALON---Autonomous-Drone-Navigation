"""Scripted demo missions, one list of steps per environment.

Each step:
    do        takeoff | chat | stop | land | wait
    text      operator command sent through /api/chat (what the viewer sees typed)
    caption   on-screen caption for this beat of the video
    section   chapter card shown when a new section starts (optional)
    until     completion condition, see director.check()
    min       minimum seconds to hold before checking the condition
    timeout   give up waiting after this many seconds (logged as TIMEOUT)
    hold_after extra seconds to keep rolling after the condition is met
    speedup   playback speed for this step in the final edit (transit = faster)
"""

CITY = [
    {"do": "takeoff", "section": "Takeoff",
     "caption": "Arm and climb to cruise altitude",
     "until": ("altitude_ge", 10.5), "timeout": 30, "hold_after": 1, "speedup": 2.0},

    {"do": "chat", "section": "Language-guided navigation",
     "text": "fly to the blue building",
     "caption": "Operator: \"fly to the blue building\"",
     "until": ("arrived", 6.0), "min": 4, "timeout": 75, "hold_after": 2, "speedup": 3.0},

    {"do": "chat", "section": "Altitude command",
     "text": "climb to 45 metres",
     "caption": "Operator: \"climb to 45 metres\"",
     "until": ("altitude_near", 45.0, 2.0), "min": 2, "timeout": 30, "hold_after": 1, "speedup": 2.0},

    {"do": "chat", "section": "Orbit inspection",
     "text": "circle the blue building once at 30m radius and 40m altitude",
     "caption": "Operator: \"circle the blue building once at 30m radius and 40m altitude\"",
     "until": ("revolutions_ge", 1.0), "min": 5, "timeout": 150, "hold_after": 1, "speedup": 4.0},

    {"do": "chat", "section": "Mid-flight correction",
     "text": "go to the tower",
     "caption": "Operator: \"go to the tower\"",
     "until": None, "min": 10, "timeout": 10, "speedup": 2.0},

    {"do": "chat",
     "text": "no, go back to the blue building",
     "caption": "Operator changes their mind mid-flight: \"no, go back to the blue building\"",
     "until": ("arrived", 8.0), "min": 4, "timeout": 90, "hold_after": 1, "speedup": 3.0},

    {"do": "chat", "section": "Spatial memory",
     "text": "what landmarks have you seen so far?",
     "caption": "Operator queries the 3D landmark memory",
     "until": None, "min": 12, "timeout": 12, "speedup": 1.0},

    {"do": "chat", "section": "Emergency stop",
     "text": "go to the tower",
     "caption": "Operator: \"go to the tower\"",
     "until": ("mode", ["NAVIGATING"]), "min": 8, "timeout": 20, "speedup": 1.5},

    {"do": "voice",
     "text": "stop",
     "caption": "Operator: \"stop\"  (emergency fast-path, bypasses the language model)",
     "until": ("speed_le", 0.6), "min": 1, "timeout": 10, "hold_after": 3, "speedup": 1.0},
]

NEIGHBORHOOD = [
    {"do": "takeoff", "section": "Takeoff",
     "caption": "Arm and climb to cruise altitude",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},

    {"do": "chat", "section": "Language-guided navigation",
     "text": "fly to the traffic light",
     "caption": "Operator: \"fly to the traffic light\"",
     "until": ("arrived", 5.0), "min": 4, "timeout": 60, "hold_after": 2, "speedup": 2.0},

    {"do": "chat", "section": "Orbit inspection",
     "text": "circle the car once at 15m radius and 15m altitude",
     "caption": "Operator: \"circle the car once at 15m radius and 15m altitude\"",
     "until": ("revolutions_ge", 1.0), "min": 5, "timeout": 120, "hold_after": 1, "speedup": 4.0},

    {"do": "chat", "section": "Spatial memory",
     "text": "what have you seen so far?",
     "caption": "Operator queries the 3D landmark memory",
     "until": None, "min": 8, "timeout": 8, "speedup": 1.0},

    {"do": "chat", "section": "Descend and land",
     "text": "descend to 3 metres",
     "caption": "Operator: \"descend to 3 metres\"",
     "until": ("altitude_near", 5.0, 1.0), "min": 2, "timeout": 30, "hold_after": 1, "speedup": 2.0},

    {"do": "land",
     "caption": "Operator: land",
     "until": ("landed", 0.8), "min": 3, "timeout": 40, "hold_after": 2, "speedup": 2.0},
]

# Short probe used during rehearsal: take off, look around, report what memory holds.
PROBE = [
    {"do": "takeoff", "caption": "probe takeoff", "until": ("altitude_ge", 7.0), "timeout": 30},
    {"do": "wait", "caption": "observe", "min": 8, "timeout": 8},
]

SCENARIOS = {"city": CITY, "neighborhood": NEIGHBORHOOD, "probe": PROBE}

# Rehearsal beats (tuned one at a time before the full take).
R_NAV = [
    {"do": "takeoff", "caption": "takeoff", "until": ("altitude_ge", 10.5), "timeout": 30, "hold_after": 3},
    {"do": "chat", "text": "fly to the blue building", "caption": "nav",
     "until": ("arrived", 6.0), "min": 4, "timeout": 75, "hold_after": 3},
]
SCENARIOS["r_nav"] = R_NAV

# Search behaviour: targets that are not in memory must be looked for, not invented.
R_SEARCH = [
    {"do": "takeoff", "caption": "takeoff", "until": ("altitude_ge", 10.5), "timeout": 30, "hold_after": 2},
    {"do": "chat", "text": "go to the red building", "caption": "unseen target",
     "until": ("mode", ["HOVERING"]), "min": 3, "timeout": 40, "hold_after": 2},
    {"do": "chat", "text": "go to the hospital", "caption": "probably absent",
     "until": ("mode", ["HOVERING"]), "min": 3, "timeout": 40, "hold_after": 2},
    {"do": "chat", "text": "circle the tower once at 30m radius and 45m altitude", "caption": "orbit (tower ~100 m: beyond 80 m depth range)",
     "until": ("mode", ["HOVERING", "ORBIT"]), "min": 3, "timeout": 120, "hold_after": 1},
]
SCENARIOS["r_search"] = R_SEARCH

R_SEARCH_NEAR = [
    {"do": "takeoff", "caption": "takeoff", "until": ("altitude_ge", 10.5), "timeout": 30, "hold_after": 2},
    {"do": "chat", "text": "circle the fountain once at 20m radius and 30m altitude", "caption": "orbit unseen, in range",
     "until": ("revolutions_ge", 1.0), "min": 3, "timeout": 200, "hold_after": 1},
]
SCENARIOS["r_search_near"] = R_SEARCH_NEAR

# Neighborhood: camera-grounded tasks. No object coordinates are known in advance.
NH_TASKS = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "Find by colour", "text": "move to the red car",
     "caption": "Operator: \"move to the red car\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Hover over", "text": "hover over the swimming pool",
     "caption": "Operator: \"hover over the swimming pool\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Change of plan mid-flight", "text": "go to the farthest car",
     "caption": "Operator: \"go to the farthest car\"", "until": None, "min": 8, "timeout": 8, "speedup": 2.0},
    {"do": "chat", "text": "actually fly over the white car",
     "caption": "Operator changes the objective: \"actually fly over the white car\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "What can it see?", "text": "what do you see?",
     "caption": "Operator: \"what do you see?\"", "until": None, "min": 6, "timeout": 6, "speedup": 1.0},
    {"do": "chat", "section": "Unknown object", "text": "fly over the pothole",
     "caption": "Operator: \"fly over the pothole\"", "until": None, "min": 6, "timeout": 6, "speedup": 1.0},
    {"do": "chat", "section": "Land on a building", "text": "land on the nearest building towards the left",
     "caption": "Operator: \"land on the nearest building towards the left\"", "until": ("task_done",), "min": 3, "timeout": 150, "hold_after": 3, "speedup": 3.0},
]
SCENARIOS["nh_tasks"] = NH_TASKS

NH_TASKS2 = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "Find by colour and direction", "text": "move to the white house in front",
     "caption": "Operator: \"move to the white house in front\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Find by colour", "text": "move to the red car",
     "caption": "Operator: \"move to the red car\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Hover over", "text": "hover over the swimming pole",
     "caption": "Operator: \"hover over the swimming pole\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Circle", "text": "circle the white car",
     "caption": "Operator: \"circle the white car\"", "until": ("revolutions_ge", 1.0), "min": 3, "timeout": 150, "hold_after": 2, "speedup": 4.0},
    {"do": "chat", "section": "Land on a building", "text": "land on the nearest building towards the left",
     "caption": "Operator: \"land on the nearest building towards the left\"", "until": ("task_done",), "min": 3, "timeout": 150, "hold_after": 3, "speedup": 3.0},
]
SCENARIOS["nh_tasks2"] = NH_TASKS2

NH_FULL = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "Find by colour and direction", "text": "move to the white house in front",
     "caption": "Operator: \"move to the white house in front\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Find by colour", "text": "move to the red car",
     "caption": "Operator: \"move to the red car\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Hover over", "text": "hover over the swimming pole",
     "caption": "Operator: \"hover over the swimming pole\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Change the objective mid-flight", "text": "go to the farthest car",
     "caption": "Operator: \"go to the farthest car\"", "until": None, "min": 8, "timeout": 8, "speedup": 2.0},
    {"do": "chat", "text": "actually fly over the white car",
     "caption": "Operator changes the objective: \"actually fly over the white car\"", "until": ("task_done",), "min": 3, "timeout": 150, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Circle", "text": "circle the red car",
     "caption": "Operator: \"circle the red car\"", "until": ("revolutions_ge", 1.0), "min": 3, "timeout": 180, "hold_after": 2, "speedup": 4.0},
    {"do": "chat", "section": "What can it see?", "text": "what do you see?",
     "caption": "Operator: \"what do you see?\"", "until": None, "min": 6, "timeout": 6, "speedup": 1.0},
    {"do": "chat", "section": "Unknown object", "text": "fly over the pothole",
     "caption": "Operator: \"fly over the pothole\"", "until": None, "min": 6, "timeout": 6, "speedup": 1.0},
    {"do": "chat", "section": "Land on a building", "text": "land on the nearest building towards the left",
     "caption": "Operator: \"land on the nearest building towards the left\"", "until": ("task_done",), "min": 3, "timeout": 150, "hold_after": 3, "speedup": 3.0},
]
SCENARIOS["nh_full"] = NH_FULL

NH_LAND = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "Land on a building", "text": "land on the nearest building towards the left",
     "caption": "Operator: \"land on the nearest building towards the left\"", "until": ("task_done",), "min": 3, "timeout": 150, "hold_after": 3, "speedup": 3.0},
    {"do": "chat", "section": "Take off again", "text": "go to the red car",
     "caption": "Operator: \"go to the red car\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
]
SCENARIOS["nh_land"] = NH_LAND

NH_HOUSES = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "Survey", "text": "survey the area",
     "caption": "Operator: \"survey the area\" - the drone numbers every house it sees", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 4.0},
    {"do": "chat", "section": "Face a heading", "text": "face 240 degrees",
     "caption": "Operator: \"face 240 degrees\"", "until": None, "min": 10, "timeout": 10, "speedup": 2.0},
    {"do": "chat", "section": "House by number", "text": "go and hover over the house marked with no. 3",
     "caption": "Operator: \"hover over the house marked with no. 3\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 2, "speedup": 3.0},
    {"do": "chat", "section": "Move by heading", "text": "move 25 m towards north west",
     "caption": "Operator: \"move 25 m towards north west\"", "until": ("task_done",), "min": 3, "timeout": 60, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "House by number", "text": "land on house 1",
     "caption": "Operator: \"land on house 1\"", "until": ("task_done",), "min": 3, "timeout": 150, "hold_after": 3, "speedup": 3.0},
]
SCENARIOS["nh_houses"] = NH_HOUSES

NH_HOVER = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "Find by colour", "text": "move to the red car",
     "caption": "Operator: \"move to the red car\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 6, "speedup": 3.0},
    {"do": "chat", "section": "Hover over", "text": "hover over the swimming pool",
     "caption": "Operator: \"hover over the swimming pool\"", "until": ("task_done",), "min": 3, "timeout": 120, "hold_after": 6, "speedup": 3.0},
]
SCENARIOS["nh_hover"] = NH_HOVER

C = lambda text, until=("task_done",), timeout=120, mn=3, **kw: dict(do="chat", text=text, caption=f"Operator: \"{text}\"",  # noqa: E731
                                                                     until=until, timeout=timeout, min=mn, hold_after=2, **kw)
NH_EXAM = [
    C("take off and climb to 30 meters", timeout=60),
    C("survey the area", timeout=90),
    C("which house numbers have you read?", until=None, timeout=4),
    C("how many cars can you see?", until=None, timeout=4),
    C("go to house 3", timeout=120),
    C("what is the number of the house in front of you?", until=None, timeout=4),
    C("move forward 20 meters", timeout=60),
    C("turn around", timeout=30),
    C("go to the car next to the pool", timeout=120),
    C("no, the other one", timeout=120),
    C("circle the swimming pool twice", until=("task_done",), timeout=240),
    C("where are you?", until=None, timeout=4),
    C("fly into the white house", until=None, timeout=4),
    C("take a photo", until=None, timeout=4),
    C("land next to the swimming pool", timeout=150),
    C("take off, go to the red car, then come back home and land", timeout=240),
]
SCENARIOS["nh_exam"] = NH_EXAM

NH_LLM = [
    C("bhai upar uddo 25 meter tak", timeout=60),
    C("survey karo aur ghar ke number padho", timeout=90),
    C("ghar number 2 ke upar hover karo", timeout=120),
    C("fly in a square of 20 m", timeout=200),
    C("kitni laal gaadiyan dikh rahi hain?", until=None, timeout=6),
    C("could you check out the swimming pool from above and then land on the roof of house 1", timeout=240),
]
SCENARIOS["nh_llm"] = NH_LLM

NH_ROOFS = [
    C("take off and climb to 30 meters", timeout=60),
    C("survey the area", timeout=90),
    C("land on the roof of house 1", timeout=200),
    C("take off and land on house 2", timeout=200),
    C("take off and land on house 3", timeout=200),
]
SCENARIOS["nh_roofs"] = NH_ROOFS

NH_ROOFS2 = [
    C("take off and climb to 30 meters", timeout=60),
    C("land on house 2", timeout=300),
    C("take off and land on house 3", timeout=300),
    C("take off and hover over house 5", timeout=300),
    C("land on house 4", timeout=300),
]
SCENARIOS["nh_roofs2"] = NH_ROOFS2

# short 2-example clip: hover over the red car, then land on a house roof
NH_SHORT = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    {"do": "chat", "section": "Example 1: hover over an object", "text": "move and hover over the red car",
     "caption": "Operator: \"move and hover over the red car\"", "until": ("task_done",), "min": 3,
     "timeout": 150, "hold_after": 4, "speedup": 3.0},
    {"do": "chat", "section": "Example 2: land on a house", "text": "land on the nearest house",
     "caption": "Operator: \"land on the nearest house\"", "until": ("task_done",), "min": 3,
     "timeout": 200, "hold_after": 4, "speedup": 3.0},
]
SCENARIOS["nh_short"] = NH_SHORT

# house numbers given by the drone itself (no paint on the roofs): survey, then move by those numbers
NH_CAMNUM = [
    C("take off and climb to 30 meters", timeout=60),
    C("survey the area", timeout=120),
    C("which house numbers do you have?", until=None, timeout=5),
    C("hover over house 3", timeout=150),
    C("land on house 2", timeout=200),
]
SCENARIOS["nh_camnum"] = NH_CAMNUM

# class demo: four Neighborhood commands, landing last as the finale
def _S(section, text, timeout=150, hold=4, speed=3.0, until=("task_done",)):
    return {"do": "chat", "section": section, "text": text, "caption": f"Operator: \"{text}\"",
            "until": until, "min": 3, "timeout": timeout, "hold_after": hold, "speedup": speed}


NH_FOUR = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 2, "speedup": 2.0},
    _S("1. Hover over an object", "Hover over the swimming pool"),
    _S("2. Object by colour and side", "Fly to the blue car on the left"),
    _S("3. Orbit a building", "Circle the house in front of you", timeout=240, speed=4.0,
       until=("revolutions_ge", 1.0)),
    _S("4. Rooftop landing", "Land on the roof of the nearest house", timeout=200, hold=5),
]
SCENARIOS["nh_four"] = NH_FOUR


# class demo v2: every command names something the camera shows at that moment (rehearsed
# from the spawn point); "Turn around" brings the house into view before it is circled
NH_FOUR2 = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 3, "speedup": 2.0},
    _S("1. Object by colour and side", "Fly to the blue car on the left", hold=3),
    _S("2. Hover over an object", "Hover over the swimming pool", hold=3),
    _S("Look around", "Turn around", timeout=40, hold=3, speed=1.5),
    _S("3. Orbit a building", "Circle the house in front of you", timeout=240, speed=4.0,
       until=("revolutions_ge", 1.0)),
    _S("4. Rooftop landing", "Land on the roof of the nearest house", timeout=200, hold=5),
]
SCENARIOS["nh_four2"] = NH_FOUR2


# ---- class demos (Nov 27): rehearsed so each command names something on screen (or the drone
# turns to show it first); never sped up more than 1.5x
def _T(section="Takeoff"):
    return {"do": "takeoff", "section": section, "caption": "Arm and climb",
            "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 3, "speedup": 1.5}


CITY_A = [
    _T(),
    _S("Look around", "Turn left", timeout=40, hold=3, speed=1.0),
    _S("1. Fly to a landmark", "Fly to the fountain", hold=3, speed=1.5),
    _S("2. Orbit a landmark", "Circle the fountain", timeout=200, hold=3, speed=1.5,
       until=("revolutions_ge", 1.0)),
    _S("3. Pick by height", "Go to the tallest building", timeout=300, hold=4, speed=1.5),
    _S("4. Land on a skyscraper", "Land on top of the glass building", timeout=300, hold=5, speed=1.5),
]
SCENARIOS["city_a"] = CITY_A

CITY_B = [
    _T(),
    {"do": "chat", "section": "1. Change of mind mid-flight", "text": "Fly to the white building",
     "caption": "Operator: \"Fly to the white building\"", "until": None, "min": 16, "timeout": 16, "speedup": 1.0},
    _S(None, "No wait, go to the fountain instead", hold=3, speed=1.5),
    _S("2. Hinglish command", "red car ki taraf jao", hold=3, speed=1.5),
    _S("3. Inspection orbit", "Circle the glass tower at 30 m radius", timeout=300, hold=4, speed=1.5,
       until=("revolutions_ge", 1.0)),
]
SCENARIOS["city_b"] = CITY_B

NH_COUNT = [
    _T(),
    _S("Survey and count", "Survey the area and tell me how many houses have a swimming pool",
       timeout=150, hold=14, speed=1.0),
]
SCENARIOS["nh_count"] = NH_COUNT


# class demo v3 (Nov 27): commands go through the voice-command route (transcripts), trees are
# cleared by flying at 28 m, the Gemini copilot comments live; nothing is listed ahead on screen
def _V(section, text, timeout=150, hold=6, speed=2.0, until=("task_done",)):
    return {**_S(section, text, timeout, hold, speed, until), "do": "voice"}


NH_FOUR3 = [
    {"do": "takeoff", "section": "Takeoff", "caption": "Arm and climb",
     "until": ("altitude_ge", 7.0), "timeout": 30, "hold_after": 3, "speedup": 1.5},
    _V("1. Object by colour and side", "Fly to the blue car on the left"),
    _V("2. Hover over an object", "Hover over the swimming pool"),
    _V("Look around", "Turn around", timeout=40, hold=7, speed=1.0),
    _V("3. Orbit a building", "Circle the house in front of you", timeout=240, speed=3.0,
       until=("revolutions_ge", 1.0)),
    _V("4. Rooftop landing", "Land on the roof of the nearest house", timeout=200, hold=6),
]
SCENARIOS["nh_four3"] = NH_FOUR3
