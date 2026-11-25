# TALON demo branch — handoff (25 Nov 2026, evening)

Worktree: `C:\Users\rakes\Downloads\AR511\TALON-demo`, branch `demo/video` (local only, not pushed).
Antigravity's folder `..\TALON` (branch `feat/voice-commands`) was not touched, except that its
`.venv` is shared: CUDA torch (`2.14.1+cu126`), `torchvision 0.29.1+cu126` and CLIP (auto-installed
by Ultralytics) were added to it.

Python for everything: `C:\Users\rakes\Downloads\AR511\TALON\.venv\Scripts\python.exe` (call it `PY`).

## 1. Quick start (Neighborhood, the demo map)

```
cd C:\Users\rakes\Downloads\AR511\TALON-demo
PY demo/sim.py up --env neighborhood --parser gemini --settle 12  # AirSimNH + roof numbers + stack (LLM commands)
PY demo/sim.py up --env neighborhood --parser rules --settle 12   # same, rule parser only (offline)
start http://localhost:5000                                       # cockpit
PY demo/sim.py down                                               # stop both
```
Type commands in the **chat box on the right** of the cockpit (not the big "route instruction"
box; leaving that empty and pressing Start Mission launches a hard-coded default mission).

Commands that work (rule-based parser, `realtime_citynav/visual_tasks.py`):
- `move to the red car`, `go to the white house in front`, `go to the farthest car`
- `hover over the swimming pool` (typos like "swimming pole" are fine)
- `fly over the white car`, `circle the red car`
- `land on the nearest building towards the left`, `land`
- `what do you see?`, `stop`, `climb to 20 metres`
- `survey the area` (climb to 30 m, turn 360°, number every house it sees; numbers are painted
  on the roofs in the camera feed and shown on the heading tape)
- `hover over house 5`, `go and hover over the house marked with no. 5 on your 240 degree`,
  `land on house #3`, `circle house 4` (numbers are permanent for the session)
- Directions (heading tape: 0 = N = sim +X, clockwise): `face 240`, `face north west`,
  `turn left 90`, `turn around`, `move 30 m towards 240 degrees`, `fly north west`,
  `go to the white house on the east`, `move to the red car at heading 120`
- Clicking the heading tape (above the chat box) adds that heading to the command being typed.
- A new command at any time replaces the running task (mid-mission objective change).
- Not in this map: **pothole** (it says so honestly), **red building** (no red houses exist here;
  use white/grey house).

Scripted runs / recording:
```
PY demo/director.py --scenario nh_full --out ..\demo_output\runs\X          # run only
PY demo/record.py   --scenario nh_full --window AirSimNH --out ..\demo_output\runs\X   # run + record
PY demo/compose.py  --take "...\runs\X:Neighborhood" --out ..\demo_output\demo.mp4    # edit video
```
`director` grades each take GOOD/BAD; `demo/pitch_probe.py` + `pitch_stats.py` measure wobble.
Scenarios: `nh_full` (all demo phrases), `nh_houses` (survey + house numbers + headings + roof
landing), `nh_land`, `nh_hover`. `GET /api/map.png` = top-down roof/canopy map the camera built.

**Full list of supported prompts: `demo/PROMPTS.md`.** Commands go through Gemini
(`realtime_citynav/llm_command.py`, language -> JSON plan) with the rule parser
(`visual_tasks.parse_plan`) as fallback. House numbers (default) are given by the drone itself:
each house gets the next number (1, 2, 3, ...) once its camera has mapped it for 2 s, and the number
is drawn on that roof in the feed (`HouseMap`, `TALON_HOUSE_NUMBERS=camera`). Optional alternative:
`demo/sim.py up --env neighborhood --paint` paints numbers + ArUco tags on the roofs
(`demo/paint_house_numbers.py`) and a zoom camera reads them (`realtime_citynav/roof_numbers.py`).

## 2. What is done (all live-tested in AirSim)

| Area | Status |
|---|---|
| Pitch jitter | Fixed. Cause: control loop ~9 Hz vs 0.1 s command duration -> brake/accelerate rock. Fix: command hold 3x loop period, accel limit 2.5 m/s², graded obstacle brake, yaw-rate limit 30°/s, heading hold within 5 m of goal. >2 Hz pitch jitter 4.56° -> 0.09° RMS (NH). |
| Camera-only object finding (NH) | `realtime_citynav/semantic_nh.py`: AirSim segmentation camera gives class per pixel (classes assigned by mesh *type*, never positions); pools found by cyan colour in RGB; colour names from RGB pixels; 3D from depth + camera tilt (-30°). Car positions within ~1.3–2.3 m of ground truth. |
| Tasks (NH) | `realtime_citynav/visual_tasks.py`: parser -> tracker -> target selection (colour, front/left/right/behind, nearest/farthest) -> search (360° sweep, climb, sweep) -> approach at 18 m (above trees) -> act (goto / hover over / fly over / orbit / land on). Honest "not found" / "can't recognise". Thread errors fail the task instead of killing the stack. |
| House numbers (NH) | `HouseMap` in `visual_tasks.py`: house pixels -> 1 m world grid -> blobs = houses, permanent numbers; badges drawn on roofs (world->pixel + depth occlusion check). Survey at 30 m numbers ~22-25 houses. |
| Heading tape | Cockpit (right column, above chat; clickable) and on the camera feed (`draw_heading_tape`), with house-number and target flags. |
| Trees | `CanopyMap`: canopy heights from camera; hover / transit heights clear the canopy under the point and along the path; climb while the obstacle field keeps engaging. |
| Roof landing | Straight 0.6 m/s descent commanded directly, touchdown = stalled + AirSim contact, then disarm. Never reports "Landed" falsely; re-takeoff from a roof works. |
| City map | Visual search instead of hard-coded coordinates; orbit capture fix; landing fix; `--no-llm` rule parser. |
| Perf | AirSim capture: scene 640x360, depth 160x90 (`Documents\AirSim\settings.json`, backup `settings.backup_before_talon_demo.json`). NH control loop ~16 Hz, perception ~4–6 FPS. YOLO on GPU 40 -> 9 ms (not used in NH tasks). |
| Video / report | `demo_output\TALON_demo.mp4` (older City+NH demo, rule parser). Report: new measured section + 4 figures in `Project_template` (not compiled). |

## 3. Open issues (in priority order)

1. Colour names: many dark cars read as "blue" (Unreal shadows are blue-tinted); house colour is
   mostly roof colour. Tune `colour_name()` in `semantic_nh.py` if a demo phrase fails.
2. House numbering is in discovery order, so numbers differ between runs; run `survey the area`
   first in a demo. A few small structures (garden walls) get numbers too; a house partly hidden
   by trees can be split into two numbers.
3. Roof landings sometimes touch down on a lower roof / eave of the chosen house (still on it).
4. Report: headline numbers (92.4 % SR, 0 % collisions, 18.4 ms, baselines, ablation) have no
   source in the repo; someone else is editing `main.tex` and `report_figures.py` in this worktree
   (left uncommitted on purpose).
5. Gemini path: was returning 503 during testing; NH tasks use the rule parser only.
6. Background processes may still be running: `PY demo/sim.py down`.

## 4. Where things are

- Tasks/perception: `realtime_citynav/visual_tasks.py`, `realtime_citynav/semantic_nh.py`
- Wiring: `realtime_citynav/main.py` (`_setup_visual_tasks`, perception loop "semantic path",
  cognitive loop step 0), telemetry field `task`
- Flight smoothing: `realtime_citynav/flight_controller.py` (`MAX_ACCEL_XY`, `MAX_YAW_RATE_DPS`,
  command `duration`, search sweep, orbit capture)
- Demo tooling: `demo/` (sim, director, scenarios, record, compose, report_figures, pitch_*)
- Runs and logs: `..\demo_output\runs\*`, `..\demo_output\logs\stack_*.log`
