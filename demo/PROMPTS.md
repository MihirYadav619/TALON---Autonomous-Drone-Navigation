# What you can say to the drone (Neighborhood)

Type into either box in the cockpit (http://localhost:5000). Commands are understood by
Gemini (`gemini-3.5-flash-lite`, language → JSON plan only); if Gemini is slow or down, a
rule parser takes over (it handles every prompt in this list too). `stop` never waits for
the LLM. A new command always replaces the running one.

Nothing about the world is known in advance: objects come from the segmentation camera, and
the drone numbers the houses itself (1, 2, 3, ... in the order its camera maps them). The numbers
are drawn on the roofs in the camera feed and on the heading tape; use those numbers in commands.

Checked: `python demo/eval_prompts.py` (79 prompts): Gemini 77/79, rules 79/79.
Live runs: `nh_llm`, `nh_camnum`, `nh_short` (graded GOOD); `nh_exam` answered all 16 steps (graded BAD only because the photo reply was not yet an acknowledgement event; fixed).

## Flying
- `take off` · `launch the drone` · `take off and climb to 30 meters` · `launch and go 40 above`
- `go up to 25 m` · `climb 10 more meters` · `descend to 12 metres` · `go down by 5 m`
- `land` · `land right now` · `stop` · `hover here` · `emergency stop!` · `cancel that`
- `come back home` · `return to where you took off and land`
- `fly faster` · `slow down please` · `take a photo`

## Moving by direction (heading tape: 0 = N, 90 = E, clockwise)
- `move forward 20 meters` · `go left 10 m` · `fly backwards 15 metres` · `strafe right 8 m`
- `turn left` · `turn right 45 degrees` · `turn around` · `face north` · `face 240` · `yaw to 90`
- `go 30 m towards north west` · `head east for 50 meters` · `move 30 m towards 240 degrees`
- `look around` · `do a full 360 and tell me what you see` · `spin around`
- (Gemini) `fly in a square of 20 m`

## Objects the camera finds
cars, houses, swimming pools, trees, benches, lamps, signs, bins, rocks — with colour,
side (front / left / right / behind, as the drone faces when you speak), nearest / farthest,
second / third, biggest / smallest / tallest, and "next to" another object.
- `go to the red car` · `fly to the nearest car` · `move to the white house in front`
- `hover over the swimming pole` (typos are fine) · `fly over the blue car`
- `go to the farthest house` · `go to the second car on the left` · `go to the biggest house`
- `go to the car next to the pool` · `go to the car closest to house 3`
- `circle the red car twice` · `orbit the pool at 20 m radius` · `fly around the white house three times`
- `land on the nearest building towards the left` · `park on the roof of the biggest house`
- `land next to the swimming pool` · `descend and land near the red car`
- `no, the other one` (after any of the above)

## House numbers (given by the drone, shown on the roofs in the feed)
- `survey the area` (climb to 30 m, turn 360°, map and number every house it sees)
- `go to house 7` · `hover above house number twelve` · `land on the roof of house 3` · `circle house 4`
- `go and hover over the house marked with no. 5 on your 240 degree`
- `visit houses 1, 2 and 3`
- If a number has not been given yet, the drone turns around to map more houses; if it still
  isn't there it says which numbers exist so far.

## Several steps at once
- `take off, go to the red car, then hover over the pool and land`
- `go to the pool and then come back`
- `climb to 30 m, face north and move forward 40 m`
- (Gemini) `could you check out the swimming pool from above and then land on the roof of house 1`

## Questions
- `what do you see?` · `what is in front of you?` · `where are you?` · `what is your altitude?`
- `which way are you facing?` · `how many cars can you see?` · `are there any red cars around?`
- `is there a swimming pool nearby?` · `how far is the swimming pool?` · `how far is house 5?`
- `which house numbers do you have?` · `what is the number of the house in front of you?`
- `what number is the house on your left?`

## Hinglish
- `red car ke paas jao` · `20 meter upar jao` · `5 meter neeche aao` · `ghar number 5 ke upar hover karo`
- `wapas aao aur land karo` · `ruk jao` · `swimming pool ke upar se udo` · `baayein mudo`
- `ghar 4 ke upar se udo` · `kitni gaadiyan dikh rahi hain?` · `bhai upar uddo 25 meter tak`
- `survey karo aur ghar ke number padho` · `pehle upar jao 30 meter phir red car ke paas jao`

## Refused on purpose
- `fly over the pothole` / `follow that person` — the camera has no such class; it says so.
- `fly into the white house` — unsafe; refused. Altitudes are clamped to 3-120 m, speed to 1-8 m/s.
- A roof under trees is not landed on ("the roof is under trees; holding above it").

## Limits worth knowing
- Colours are read from shaded pixels: many dark cars read "blue"; say "the second car" or
  "the car next to the pool" if a colour fails.
- House numbers depend on the order the drone maps the houses, so they can differ between runs
  (and a house split into two blobs that later merge keeps the smaller number). Always read the
  number off the feed before using it. Painted roof numbers: `demo/sim.py up --paint`.
