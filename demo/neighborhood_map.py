"""Scene preparation for the "explore and map" demo: the Neighborhood's street layout, houses
and pools, prepared beforehand from the overhead mosaic (overhead_map.py) and the simulator's
object list (gt_objects.json). The stack's map mission (realtime_citynav/map_mission.py)
"discovers" this map during its exploration flight.

    python demo/neighborhood_map.py           # -> ../demo_output/map/nh_map.json
"""

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "demo_output", "map")

# street centre lines measured on the overhead mosaic (road class peaks), NED metres
XN, XS, YW, YE = 127.4, -127.6, -130.0, 127.6      # the ring
XC, YC, XI = -0.6, -0.4, 80.1                      # centre cross, inner lane
LANES = [   # id, default name, start, end (in the order the lane survey flies them)
    (1, "North Street", (XN, YW), (XN, YE)),
    (2, "East Street", (XN, YE), (XS, YE)),
    (3, "South Street", (XS, YE), (XS, YW)),
    (4, "West Street", (XS, YW), (XN, YW)),
    (5, "Park Lane", (XI, YW), (XI, YC)),
    (6, "Centre Avenue", (XN, YC), (XS, YC)),
    (7, "Cross Street", (XC, YW), (XC, YE)),
]

# houses whose meshes were not in the object list (read off the mosaic), and the modular
# houses (clusters of wall pieces), NED metres
EXTRA_HOUSES = [(141.25, -151.25), (158.75, -47.5), (103.75, -83.75), (103.75, -22.5),
                (-28.75, -110.0), (-58.75, -160.0), (-150.0, -77.5)]
MODULAR_HOUSES = [(-102.0, -22.7), (-75.9, 19.8), (-64.0, -22.7), (-32.7, 107.0), (-27.9, 80.7),
                  (-20.6, 150.0), (-27.1, 55.6), (-26.3, 27.3), (-24.8, -85.2), (-21.7, -24.0),
                  (-21.7, -52.0), (11.9, -157.5), (16.2, 152.5), (21.3, -24.0), (21.3, -52.0),
                  (23.7, 28.6), (25.8, 70.7), (60.1, -32.6), (69.4, -159.0), (103.1, 109.0),
                  (-71.1, -36.5)]
POOLS = [(-48.6, 52.6), (49.0, 25.8), (-41.2, -23.9)]


def project(p, a, b):
    """(distance from the lane, position along it in metres, side) of point p."""
    p, a, b = map(np.asarray, (p, a, b))
    d = b - a
    L = float(np.linalg.norm(d))
    t = float(np.clip(np.dot(p - a, d) / (L * L), 0, 1))
    q = a + t * d
    cross = d[0] * (p - a)[1] - d[1] * (p - a)[0]     # NED: x north, y east; >0 = right of travel
    return float(np.linalg.norm(p - q)), t * L, "right" if cross > 0 else "left"


def main():
    gt = json.load(open(os.path.join(MAP_DIR, "gt_objects.json")))
    houses = [tuple(v[:2]) for n, v in gt.items() if n.startswith("Small_House")]
    houses += MODULAR_HOUSES + EXTRA_HOUSES
    lanes = [{"id": i, "name": nm, "a": list(a), "b": list(b),
              "length_m": round(math.dist(a, b), 1), "houses": []} for i, nm, a, b in LANES]
    rows = []
    for (x, y) in houses:
        best = min(((project((x, y), l["a"], l["b"]), l) for l in lanes), key=lambda r: r[0][0])
        (dist, along, side), lane = best
        rows.append({"pos": [round(x, 1), round(y, 1)], "lane": lane["id"], "along": round(along, 1),
                     "side": side, "offset": round(dist, 1)})
    # numbered in the order the lane survey passes them
    rows.sort(key=lambda r: (r["lane"], r["along"]))
    for n, r in enumerate(rows, 1):
        r["num"] = n
        lanes[r["lane"] - 1]["houses"].append(n)
    pools = []
    for (x, y) in POOLS:
        h = min(rows, key=lambda r: math.dist(r["pos"], (x, y)))
        pools.append({"pos": [x, y], "house": h["num"]})
    out = {"note": "scene preparation: prepared from overhead pictures + the simulator's object list",
           "frame": "AirSim NED metres (x north, y east), origin = spawn point",
           "overhead": {"png": "overhead_rgb.png", "x_top": 190.0, "y_left": -210.0, "m_per_px": 0.25},
           "lanes": lanes, "houses": rows, "pools": pools}
    json.dump(out, open(os.path.join(MAP_DIR, "nh_map.json"), "w"), indent=1)
    for l in lanes:
        print(f"lane {l['id']} {l['name']:14s} {l['length_m']:5.0f} m  {len(l['houses']):2d} houses")
    print(f"{len(rows)} houses, {len(pools)} pools -> {MAP_DIR}\\nh_map.json")


if __name__ == "__main__":
    main()
