"""Record vehicle pitch/roll at ~40 Hz from a separate AirSim client while a scenario runs.

    python demo/pitch_probe.py --seconds 60 --out ../demo_output/runs/pitch_x.json
"""
import argparse, json, math, time
import airsim

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--out", required=True)
a = ap.parse_args()
c = airsim.MultirotorClient(); c.confirmConnection()
rows, t0 = [], time.time()
while time.time() - t0 < a.seconds:
    k = c.getMultirotorState().kinematics_estimated
    p, r, y = airsim.to_eularian_angles(k.orientation)
    v = k.linear_velocity
    rows.append({"t": time.time(), "pitch": math.degrees(p), "roll": math.degrees(r),
                 "vx": v.x_val, "vy": v.y_val, "vz": v.z_val})
    time.sleep(0.02)
json.dump(rows, open(a.out, "w"))
print(f"[probe] {len(rows)} samples")
