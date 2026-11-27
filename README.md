<div align="center">

# 🦅 TALON — Autonomous Drone Navigation

### Fly a drone with plain English (or Hinglish). It finds everything with its own cameras.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![AirSim](https://img.shields.io/badge/Simulator-Microsoft%20AirSim-0078D4)
![Unreal Engine](https://img.shields.io/badge/Unreal%20Engine-scenes-313131?logo=unrealengine&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Gemini-8E75B2?logo=googlegemini&logoColor=white)
![Tests](https://img.shields.io/badge/tests-135%20passing-brightgreen)
![Platform](https://img.shields.io/badge/platform-Windows-lightgrey)

**AR511 Autonomous Mobile Robots · IIT Mandi · Group 29**
Mihir Yadav · Dharmesh Sahu

</div>

---

> *"Take off, survey the area, and land on the roof of house 3."*
>
> TALON turns a sentence like that into a flight plan, finds the houses with its own segmentation and depth cameras, numbers them itself, and lands on the right roof — while staying smooth, interruptible, and safe the whole time.

<p align="center">
  <img src="report/images/fig_cockpit.jpg" width="900" alt="TALON web cockpit">
  <br><em>The TALON web cockpit in the Neighborhood map: live camera with detections, distances and the house numbers the drone assigned itself; a clickable heading tape; quick-command chips; telemetry and a live narration of every decision.</em>
</p>

## 📌 Table of contents

- [The problem](#-the-problem)
- [How TALON solves it](#-how-talon-solves-it)
- [Architecture](#%EF%B8%8F-architecture)
- [How it works](#-how-it-works)
- [Results](#-results)
- [What you can say to it](#%EF%B8%8F-what-you-can-say-to-it)
- [Getting started](#-getting-started)
- [Repository layout](#-repository-layout)
- [Limitations & future work](#-limitations--future-work)
- [Report, slides & acknowledgements](#-report-slides--acknowledgements)

---

## ❓ The problem

Directing a drone with natural language needs two things that pull in opposite directions:

| A language model… | A flight controller… |
|---|---|
| understands open-ended instructions | must react many times per second |
| takes **seconds** to answer | can't stop and "think" — a drone carries momentum |
| can be slow or unavailable | must always be able to obey **"stop!"** |

Existing aerial Vision-and-Language Navigation (VLN) agents such as AerialVLN and CityNavAgent run both in one blocking loop over discrete waypoints. The result:

1. **Stop-and-go flight** – every decision waits on the model.
2. **Targets must be known in advance** – a pre-built graph or known coordinates; an unseen object means nothing to fly to.
3. **No interruption** – *"no, the other one"* or *"stop!"* can't pre-empt the running plan.

## 💡 How TALON solves it

| | |
|---|---|
| 🔀 **Decoupled language and flight loops** | Gemini only writes a JSON plan; a ~15 Hz controller keeps flying the whole time. A rule-based parser answers in 0.11 s (median) and takes over if the model is slow or down. **"Stop" never waits for the LLM.** |
| 🗣️ **Open-ended commands** | English, Hinglish, multi-step, relative (*"climb 10 more metres"*), corrections (*"no, the other one"*), questions and unsafe requests — all mapped to one plan format. **77/79** test commands with Gemini, **79/79** with the rule parser. |
| 👁️ **Camera-only scene understanding** | Cars, houses, pools, trees… with colour, side, distance and 3D position come from the drone's own segmentation + depth cameras. Nothing about the world is given in advance. |
| 🏠 **The drone numbers the houses itself** | A top-down roof map built from the camera lets the drone assign house numbers 1, 2, 3… as it maps them, so you can say *"hover over house 3"*. A canopy map keeps hovers and landings clear of trees. |
| 🔍 **Search instead of guessing** | An unseen target triggers a 360° sweep and climb — never flight to an invented coordinate. |
| 🪶 **Smooth flight & safe landings** | Acceleration-limited command shaping cut pitch wobble from **4.73° → 0.10° RMS**. Landings use a directly commanded descent with a touchdown check — including on rooftops. |
| 🌍 **One stack, three scenes** | The same code flies the **Neighborhood**, the **City** (down to a landing on a 114 m glass tower) and a **wind-farm inspection** with camera gimbal and zoom. |

---

## 🏗️ Architecture

<p align="center">
  <img src="report/images/fig_framework.png" width="900" alt="TALON architecture">
  <br><em>TALON as built. The <b>language loop</b> (top) runs once per operator command; the <b>perception-and-flight loop</b> (bottom) runs continuously in its own threads. A new command replaces the running task at any time.</em>
</p>

**Language loop (asynchronous, per command)**
`Web cockpit` → `Command parser` (Gemini → JSON plan, rule parser fallback, "stop" bypass) → `Task manager` (plan queue, search / approach / act) → `Target selection` (class, colour, side, nearest, ordinal, "next to", house number)

**Perception & flight loop (continuous, ~15 Hz control)**
`AirSim sensors` (RGB + depth + segmentation, 90° FOV) → `Perception` (objects + colour + 3D position, tracked across frames) → `World maps` (roof map with drone-given house numbers, canopy height map) → `Flight controller` (potential-field velocity to SimpleFlight, shaped commands, touchdown check)

---

## 🔬 How it works

<details open>
<summary><b>1. Command understanding</b></summary>

Each command goes to Gemini (temperature 0) with a system prompt that defines one JSON plan format: a list of steps, each with an action (`take off`, `altitude`, `go to`, `hover over`, `orbit`, `land on`, `move by direction`, `face heading`, `survey`, `photo`, `query`, `stop`, …) and slots (object class, colour, side, ordinal, attribute, house number, "next to" anchor, distance, heading, radius, revolutions, speed).

- The model **only translates language** — it never sees images or invents coordinates.
- Current altitude, heading and mapped houses are passed as context so relative commands resolve correctly.
- If Gemini hasn't answered within **7 s** or the answer doesn't parse, the **rule-based parser** produces the same plan format (numbers in words or digits, units like "40m", compass names, Hinglish verbs, "then"/"phir" step separators).
- Unsafe commands (*"fly into the house"*) get a reply instead of motion; altitudes are clamped to 3–120 m and speeds to 1–8 m/s.
</details>

<details open>
<summary><b>2. Perception and 3D grounding</b></summary>

AirSim's segmentation camera labels each pixel with an object class; colour names come from the RGB pixels of each object. Every pixel $(u,v)$ with depth $Z$ is back-projected through the pinhole model:

$$X_c = \frac{(u - c_x) Z}{f_x}, \quad Y_c = \frac{(v - c_y) Z}{f_y}, \quad Z_c = Z$$

and moved to the world frame with the camera pose returned with the image:

$$P_w = R_b^w(\phi, \theta, \psi) \left( R_c^b P_c + t_c^b \right) + p_{\text{drone}}$$

Edge pixels that pick up background depth are rejected, the object's position is the median of its world points, and detections are associated over frames into tracks (only tracks seen at least twice become targets).
</details>

<details open>
<summary><b>3. Roof map & drone-given house numbers</b></summary>

House pixels are back-projected into a **1 m top-down grid**. A cell becomes "roof" after house points land in it in three frames. Every 0.7 s the grid is closed morphologically and split into connected components (≥ 30 m²), which keep their identity between rebuilds. A house that stays on the map for 2 s gets the next number; when two houses merge, the smaller number survives. A second grid stores **tree canopy height** — used for transit height, rejecting hover points inside branches, and rejecting rooftop touch-down points under trees.

<p align="center">
  <img src="report/images/fig_house_map.png" width="560" alt="Top-down house map">
  <br><em>Top-down map built by the drone's camera during one session (north up): roofs (blue) with the numbers the drone gave them, tree canopy (green) and the drone (yellow).</em>
</p>
</details>

<details open>
<summary><b>4. Flight control & command shaping</b></summary>

- **Attraction:** $v_{\text{att}} = \text{clip}(k_p (p_{\text{tgt}} - p), v_{\max})$, 6 m/s limit.
- **Repulsion (potential field):** when > 15 % of the central depth image is closer than 3–4 m, the drone backs off, slides towards the clearer side and climbs; forward speed drops in proportion to severity. A blocked target raises the transit altitude step by step, so the drone climbs over a tree line instead of oscillating.
- **Command shaping:** AirSim services RPCs ~9 Hz, so short velocity commands expired and the autopilot braked between updates, causing a continuous pitch rock. Each command is now held for $3\bar{T}$ and rate-limited:

$$v_k = v_{k-1} + \text{clip}_{\,a_{\max}\Delta t}\left(v_k^{*} - v_{k-1}\right), \quad a_{\max} = 2.5\ \text{m/s}^2$$

- **Landing:** directly commanded descent held over the touch-down point; touchdown is accepted on contact or when the descent stalls for 4 s — only then are the motors disarmed.
</details>

<details open>
<summary><b>5. Active visual search</b></summary>

If the named target isn't in memory, the drone turns 360° in place, climbs to a search altitude and sweeps again. On a detection it locks on and continues; otherwise it holds position and reports what it *does* know. *"Survey the area"* runs the same climb-and-turn explicitly to map and number the houses.
</details>

---

## 📊 Results

All experiments ran live in Microsoft AirSim (Unreal Engine) on one laptop (i7-13650HX, RTX 4060 Laptop GPU, Windows 11). Every number below comes from logged simulator runs and can be reproduced with the scripts in [`demo/`](demo/).

### Summary

| Measure | Result |
|---|---|
| Commands understood (79-command bank) | **Gemini 77 · rules 79** |
| Command → plan, Gemini (41 commands) | 1.35 s median · 2.8 s p90 |
| Command → plan, rule parser | **0.11 s median** · 0.43 s max |
| Houses mapped / numbered in one ~20 s survey | 21–23 / 20–22 |
| Hover / land by drone-given house number | **4 of 4** on the right house |
| Rooftop landings (graded takes) | 5, motors off — incl. a **114 m tower** |
| Orbit radius (commanded 20 / 30 m) | 20.4 ± 0.1 / 29.7 ± 2.4 m |
| Pitch wobble before → after shaping | **4.73° → 0.10° RMS** |
| Stop from 4 m/s | < 1 m/s in 0.43 s |
| Control loop in AirSim | 15.5 Hz median |
| Wind-farm inspection | 1.17 km, 48 photos, landed |

### Command understanding (79-command bank, `demo/eval_prompts.py`)

| Category | Commands | Gemini | Rule parser |
|---|:-:|:-:|:-:|
| Basic flight (take off, land, altitude) | 16 | 15 | 16 |
| Motion by direction and heading | 13 | 12 | 13 |
| Objects (colour, side, ordinal, anchor) | 15 | 15 | 15 |
| Houses by number | 10 | 10 | 10 |
| Multi-step plans | 3 | 3 | 3 |
| Questions | 9 | 9 | 9 |
| Corrections ("the other one") | 3 | 3 | 3 |
| Unsafe or impossible | 3 | 3 | 3 |
| Hinglish | 7 | 7 | 7 |
| **Total** | **79** | **77** | **79** |

### 🏘️ Neighborhood — camera-grounded tasks

<p align="center">
  <img src="report/images/fig_nh_tasks.jpg" width="850" alt="Neighborhood tasks">
  <br><em>(a) "move and hover over the red car" — found by segmentation, colour from RGB. (b) After "survey the area": yellow numbers are the house numbers the drone assigned. (c) "hover over house 3". (d) "land on house 2" — touched down on the roof at 9.1 m, motors off.</em>
</p>

In the final demonstration takes, a five-command flight (*"fly to the blue car on the left"*, *"hover over the swimming pool"*, *"turn around"*, *"circle the house in front of you"*, *"land on the roof of the nearest house"*) covered 305 m in 174 s and ended on the roof of house #4. *"Survey the area and tell me how many houses have a swimming pool"* mapped 25 houses and answered correctly that 3 of them have a pool.

### 🏙️ City — corrections, orbits and stopping

<p align="center">
  <img src="report/images/fig_city_trajectory.png" width="700" alt="City trajectory">
  <br><em>Flown path of a nine-command CityEnviron mission. (0) takeoff, (1) "fly to the blue building", (2) "climb to 45 metres", (3) "circle the blue building once at 30m radius and 40m altitude", (4) "go to the tower", (5) "no, go back to the blue building", (6) memory query, (7) "go to the tower", (8) "stop".</em>
</p>

<p align="center">
  <img src="report/images/fig_city_timeline.png" width="850" alt="City altitude and speed timeline">
  <br><em>Altitude and speed over the same mission. The drone climbs over rooftops before transiting, holds 40 m during the 86 s orbit, diverts mid-flight on the correction, and brakes from 4.0 m/s to below 1 m/s within 0.43 s of "stop".</em>
</p>

In the final City takes the drone flew to a fountain, circled it, went to *"the tallest building"* and **landed on top of a glass tower at 113.6 m**; another take handled a mid-flight correction (*"no wait, go to the fountain instead"*) and a Hinglish command (*"red car ki taraf jao"*).

### 🔍 Active search & 🪶 smooth flight

<p align="center">
  <img src="report/images/fig_search_smoothing.png" width="850" alt="Search and smoothing">
  <br><em>(a) "circle the fountain once at 20m radius" with the fountain never seen: hover sweep, lock at 32 m, approach, orbit at 20.4 ± 0.1 m. (b) Heading during the search — target found 9 s into the sweep. (c) Pitch during the same transit before and after command shaping: 4.73° → 0.10° RMS, and the transit got faster (25.0 s → 16.8 s).</em>
</p>

### 🌬️ Wind-farm inspection — a third scene

<p align="center">
  <img src="report/images/fig_wind.png" width="800" alt="Wind-farm inspection photos">
  <br><em>Photos taken by the drone during the inspection: nacelle from above and behind, a view from the 45 m arc around the hub, a blade at ~4× zoom, and a solar row with the camera pointing straight down.</em>
</p>

Five spoken commands — *"take off and tell me what you can see"*, *"inspect the nearest wind turbine"*, *"get a closer look at that blade"*, *"now do the same for the second turbine"*, *"check the solar panels on the way back, then come home and land"*. For each turbine the drone stays outside the rotor disc, scans the tower bottom-to-top, photographs the nacelle, flies a 45 m arc around the hub, and zooms 90° → 22° for blade close-ups (keeping the frame with the most blade pixels). The solar farm is swept in five lawnmower passes. **1.17 km, 8.3 min, 48 photos, landed at home.**

### Earlier runs (YOLOv8n perception) & latency

<p align="center">
  <img src="report/images/fig_nh_orbit_landing.png" width="800" alt="Neighborhood orbit and landing">
  <br><em>Earlier Neighborhood mission with a YOLOv8n COCO detector: orbit of a detected car (15 m radius, 15 m altitude) and landing — the same command set transferred unchanged.</em>
</p>

<p align="center">
  <img src="report/images/fig_latency.png" width="850" alt="Latency measurements">
  <br><em>Left: cost of one AirSim <code>simGetImages</code> call per image type (float depth is the expensive one, so it's requested at low resolution). Right: command-to-intent time for Gemini vs. the rule parser — the reason the rule parser is kept as a 7 s fallback.</em>
</p>

---

## 🗣️ What you can say to it

```text
take off and climb to 30 meters        survey the area
hover over house 3                     land on the roof of the nearest house
go to the red car                      no, the other one
circle the pool at 20 m radius         go to the car next to the pool
turn right 45 degrees                  go 30 m towards north west
fly in a square of 20 m                how many houses have a swimming pool?
bhai upar uddo 25 meter tak            red car ki taraf jao
climb 10 more meters, then face north  stop!
```

Full list: [`demo/PROMPTS.md`](demo/PROMPTS.md).

---

## 🚀 Getting started

### Requirements

- Windows 10/11 with an NVIDIA GPU (developed on an RTX 4060 Laptop)
- Python 3.10+
- Microsoft AirSim scene binaries (not included — they're several GB):
  - **AirSimNH** (Neighborhood) and **CityEnviron** from the [AirSim v1.8.1 releases](https://github.com/microsoft/AirSim/releases)
  - Wind-farm scene (optional): the UE5 Blocks inspection build from [Prompting-LLMs-for-Aerial-Navigation](https://github.com/BashMocha/Prompting-LLMs-for-Aerial-Navigation)
- A Gemini API key (optional — without one, TALON uses the rule-based parser)

### Setup

```bash
git clone https://github.com/MihirYadav619/TALON---Autonomous-Drone-Navigation.git TALON
cd TALON
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env          # then put your GEMINI_API_KEY in .env
copy airsim_settings\settings.json %USERPROFILE%\Documents\AirSim\settings.json
```

The launcher in `demo/sim.py` expects the simulators **next to** the repo folder:

```text
<parent>/
├── TALON/                                         ← this repo
├── AirSimNH/WindowsNoEditor/AirSimNH.exe
├── CityEnviron.zip/CityEnviron/WindowsNoEditor/CityEnviron.exe
└── AirSimInspection_dl/Blocks/Binaries/Win64/Blocks.exe   (optional)
```

### Run

**One command** — starts the simulator and the TALON stack together:

```bash
python demo/sim.py up --env neighborhood      # or: city | inspection   (--parser rules to skip Gemini)
# open http://localhost:5000, type commands in the cockpit, then:
python demo/sim.py down
```

**Or manually**, with an AirSim scene already running:

```bash
python -m realtime_citynav.main --env neighborhood --engine segmentation --port 5000
# open http://localhost:5000
```

Useful flags: `--no-llm` (rule parser only), `--voice-mic` (hands-free microphone), `--mock` (kinematic mock, no simulator), `--takeoff`, `--instruction "..."`.

### Tests

```bash
pytest -q        # 135 tests
```

---

## 📁 Repository layout

```text
realtime_citynav/            Core system
├── main.py                  Orchestrator: language loop + perception/flight threads
├── llm_command.py           Gemini → JSON plan
├── dialogue_manager.py      Rule-based parser, pre-emption, "stop" bypass
├── visual_tasks.py          Task manager & target selection
├── perception.py            Detection engines (segmentation / YOLO / colour)
├── semantic_nh.py           Segmentation-based objects, roof map, canopy map
├── roof_numbers.py          Drone-given house numbering
├── spatial_memory.py        3D landmark tracks
├── flight_controller.py     Potential-field control, command shaping, landing
├── map_mission.py           Neighborhood explore + map mission
├── wind_mission.py          Wind-farm inspection mission
├── copilot.py               Gemini copilot remarks
├── voice/                   Microphone listener & transcription
├── dashboard/               Flask web cockpit (live feed, SSE telemetry, chat)
└── tests/                   135 unit & integration tests
demo/                        Launcher, scripted scenarios, recorder, evaluation & figure scripts
report/                      Final IEEE-style project report (LaTeX + figures)
docs/                        Presentation slides and earlier design notes
airsim_settings/             AirSim settings.json used for the experiments
```

---

## ⚠️ Limitations & future work

- **Simulation only**; Neighborhood perception uses AirSim's ground-truth segmentation — a real drone would need a learned segmenter.
- House numbers depend on the order in which houses are mapped, so they can change between runs.
- Colours are read from shaded pixels, so many dark cars read as "blue".
- Obstacle avoidance only sees the forward camera; perception runs at a few FPS due to simulator image transfer.
- The cloud LLM adds seconds and can fail under provider overload (the rule parser covers known phrasings).
- In the wind-farm scene, asset positions come from the site layout rather than the camera.

**Next steps:** a learned segmenter instead of simulator ground truth, OCR of real house numbers, a wider obstacle view, and transfer to a PX4 quadrotor with onboard compute.

---

## 📄 Report, slides & acknowledgements

- 📑 Full report (IEEE format, LaTeX): [`report/main.tex`](report/main.tex) — compile on Overleaf or with `pdflatex` + `bibtex`
- 🎞️ Presentation slides: [`docs/TALON_presentation.pdf`](docs/TALON_presentation.pdf)

**Authors:** Mihir Yadav & Dharmesh Sahu — AR511 Autonomous Mobile Robots, Indian Institute of Technology Mandi.

We thank **Dr. Radhe Shyam Sharma** and **Dr. Praful Hambarde** for their guidance throughout the course.

Built on [Microsoft AirSim](https://github.com/microsoft/AirSim), [Google Gemini](https://ai.google.dev/), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and Flask. Generative AI assistants were used during development, as declared in the report.
