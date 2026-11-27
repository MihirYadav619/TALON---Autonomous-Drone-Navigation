"""Report figures built only from logged AirSim runs (demo_output/runs/*).

    python demo/report_figures.py            -> Project_template/images/fig_*.png
                                                and prints the measured numbers quoted in the text
"""

import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RUNS = os.path.join(os.path.dirname(REPO), "demo_output", "runs")
OUT = os.path.join(REPO, "Project_template", "images")

# Reference categorical palette (validated on white; slots 3-5 < 3:1, so every
# landmark class also has its own marker shape and a direct label).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e3df"
CLASS_STYLE = {  # fixed entity -> colour/marker, never by rank
    "blue building": (ORANGE, "s"), "tower": (AQUA, "^"), "fountain": (YELLOW, "D"),
    "car": (ORANGE, "s"), "traffic light": (AQUA, "^"), "tree": (MAGENTA, "o"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def jl(run, name):
    p = os.path.join(RUNS, run, name)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def load(run):
    cues = jl(run, "cues.jsonl")
    return {"tel": jl(run, "telemetry.jsonl"), "steps": [c for c in cues if c["kind"] == "step"],
            "nar": jl(run, "narrations.jsonl"), "lm": jl(run, "landmarks.jsonl")}


def stable_landmarks(r, min_count=8, merge_m=6.0):
    """Landmarks over the whole run: memory entries are merged/pruned as the drone
    flies, so keep each one's peak observation count across all 1 Hz snapshots."""
    agg = []
    for snap in r["lm"]:
        for l in snap["landmarks"]:
            for a in agg:
                if a["name"] == l["name"] and math.dist(a["pos"][:2], l["pos"][:2]) < merge_m:
                    if (l.get("count") or 0) > a["count"]:
                        a["pos"], a["count"] = l["pos"], l["count"]
                    break
            else:
                agg.append({"name": l["name"], "pos": l["pos"], "count": l.get("count") or 0})
    return [a for a in agg if a["count"] >= min_count]


def plot_landmarks(ax, lms, skip=("tree",)):
    seen = set()
    for l in sorted(lms, key=lambda l: -l["count"]):
        if l["name"] in skip:
            continue
        col, mk = CLASS_STYLE.get(l["name"], (MUTED, "o"))
        x, y = l["pos"][1], l["pos"][0]  # east right, north up
        ax.scatter(x, y, s=46, marker=mk, color=col, edgecolor="white", linewidth=1.5, zorder=7,
                   label=l["name"] if l["name"] not in seen else None)
        ax.annotate(l["name"], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=6.5, color=INK2)
        seen.add(l["name"])
    trees = [l for l in lms if l["name"] == "tree"]
    if trees and "tree" in skip:
        ax.scatter([l["pos"][1] for l in trees], [l["pos"][0] for l in trees], s=12, marker="o",
                   color=MAGENTA, alpha=0.55, linewidth=0, zorder=3, label="tree")


def beat_label(s):
    return {"takeoff": "takeoff", "land": "land", "voice": "stop"}.get(s["do"], (s.get("text") or "")[:26])


# ------------------------------------------------------------------ figure 1+2: City
def fig_city(run="city_take4"):
    r = load(run)
    tel, steps = r["tel"], r["steps"]
    t0 = steps[0]["t"]
    pos = np.array([x["position"] for x in tel if x["t"] >= t0 - 1])

    fig, ax = plt.subplots(figsize=(3.45, 3.3))
    ax.plot(pos[:, 1], pos[:, 0], color=BLUE, lw=1.6, zorder=2, label="flown path")
    plot_landmarks(ax, stable_landmarks(r))
    groups = []  # beats that start at (nearly) the same spot share one marker, e.g. "2,3"
    for i, s in enumerate(steps):
        p = min(tel, key=lambda x: abs(x["t"] - s["t"]))["position"]
        for g in groups:
            if math.dist(g[0][:2], p[:2]) < 4:
                g[1].append(i)
                break
        else:
            groups.append((p, [i]))
    for p, ids in groups:
        lab = ",".join(map(str, ids))
        ax.scatter(p[1], p[0], s=70 + 40 * (len(ids) - 1), color="white", edgecolor=INK, lw=0.8, zorder=5)
        ax.text(p[1], p[0], lab, ha="center", va="center", fontsize=5.5, color=INK, zorder=6)
    ax.set_xlabel("East y [m]")
    ax.set_ylabel("North x [m]")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.3, borderaxespad=0.2)
    fig.savefig(os.path.join(OUT, "fig_city_trajectory.png"))
    plt.close(fig)

    # timeline: altitude and speed as two panels (no dual axis)
    tt = np.array([x["t"] - t0 for x in tel])
    keep = tt >= -1
    alt = np.array([x["altitude"] for x in tel])
    spd = np.array([x["speed"] for x in tel])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.1, 2.6), sharex=True, gridspec_kw={"hspace": 0.12})
    a1.plot(tt[keep], alt[keep], color=BLUE, lw=1.4)
    a2.plot(tt[keep], spd[keep], color=BLUE, lw=1.4)
    a1.set_ylabel("Altitude [m]")
    a2.set_ylabel("Speed [m/s]")
    a2.set_xlabel("Mission time [s]")
    for i, s in enumerate(steps):
        for a in (a1, a2):
            a.axvline(s["t"] - t0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    a1.set_ylim(-2, 50)
    for i, s in enumerate(steps):
        a1.text(s["t"] - t0 + 0.8, 48.5, str(i), fontsize=6.5, color=INK2, va="top")
    fig.savefig(os.path.join(OUT, "fig_city_timeline.png"))
    plt.close(fig)

    # numbers quoted in the text
    path = sum(math.dist(pos[i][:2], pos[i + 1][:2]) for i in range(len(pos) - 1))
    orbit = next(s for s in steps if "circle" in (s.get("text") or ""))
    oseg = [x for x in tel if orbit["t"] <= x["t"] <= orbit["t_end"]]
    oc = next((x["orbit_center"] for x in oseg if x.get("orbit_center")), None)
    radii = [math.dist(x["position"][:2], oc[:2]) for x in oseg if x.get("is_orbiting")] if oc else []
    stop = next(s for s in steps if s["do"] == "voice")
    v0 = min(tel, key=lambda x: abs(x["t"] - stop["t"]))["speed"]
    t_brake = next((x["t"] - stop["t"] for x in tel if x["t"] > stop["t"] and x["speed"] < 1.0), None)
    acks = [s["ack_latency"] for s in steps if s.get("ack_latency") is not None]
    fps = [x["fps"] for x in tel if x["mode"] != "IDLE"]
    return {"run": run, "beats": [beat_label(s) for s in steps], "path_m": path,
            "duration_s": steps[-1]["t_end"] - t0, "orbit_s": orbit["t_end"] - orbit["t"],
            "orbit_radius_mean": st.mean(radii) if radii else None,
            "orbit_radius_sd": st.pstdev(radii) if radii else None,
            "stop_from_speed": v0, "stop_to_below_1ms_s": t_brake,
            "ack_median_s": st.median(acks), "ack_max_s": max(acks),
            "perception_fps_median": st.median(fps)}


# ------------------------------------------------------------------ figure 3: Neighborhood
def fig_nh(run="nh_take3"):
    r = load(run)
    tel, steps = r["tel"], r["steps"]
    t0 = steps[0]["t"]
    pos = np.array([x["position"] for x in tel if x["t"] >= t0 - 1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.28})
    a1.plot(pos[:, 1], pos[:, 0], color=BLUE, lw=1.6, label="flown path")
    plot_landmarks(a1, stable_landmarks(r, 5))
    a1.scatter(pos[-1, 1], pos[-1, 0], s=40, marker="v", color=INK, zorder=6, label="touchdown")
    a1.set_aspect("equal")
    a1.set_xlabel("East y [m]")
    a1.set_ylabel("North x [m]")
    a1.legend(loc="lower left", fontsize=6.5, handletextpad=0.3)

    tt = np.array([x["t"] - t0 for x in tel])
    keep = tt >= -1
    a2.plot(tt[keep], [x["altitude"] for x, k in zip(tel, keep) if k], color=BLUE, lw=1.4)
    for i, s in enumerate(steps):
        a2.axvline(s["t"] - t0, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        a2.text(s["t"] - t0 + 0.6, 16.6, str(i), fontsize=6.5, color=INK2, va="top")
    a2.set_ylim(-1, 17)
    a2.set_xlabel("Mission time [s]")
    a2.set_ylabel("Altitude [m]")
    fig.savefig(os.path.join(OUT, "fig_nh_orbit_landing.png"))
    plt.close(fig)
    orbit = next(s for s in steps if "circle" in (s.get("text") or ""))
    land = next(s for s in steps if s["do"] == "land")
    return {"run": run, "beats": [beat_label(s) for s in steps], "orbit_s": orbit["t_end"] - orbit["t"],
            "land_s": land["t_end"] - land["t"], "final_alt": tel[-1]["altitude"],
            "ack_median_s": st.median([s["ack_latency"] for s in steps if s.get("ack_latency") is not None])}


# ------------------------------------------------------------------ figure 4: latency
def command_latencies(runs):
    out, missing = [], 0
    for run in runs:
        pend = []
        for n in load(run)["nar"]:
            if n["event_type"] == "OPERATOR_INPUT":
                pend.append(n["t"])
            elif n["event_type"] == "INTERRUPTION_HANDLED" and pend:
                out.append(n["t"] - pend.pop(0))
        missing += len(pend)
    return out, missing


def fig_latency():
    # AirSim simGetImages cost, 256x144, CityEnviron, median of 5 calls (demo bench, this laptop)
    req = [("Scene", 69.1), ("Segmentation", 68.7), ("Scene + Seg.", 63.1), ("DepthPlanar (float)", 174.7),
           ("All three", 289.5)]
    gem_runs = ["rehearsal2", "rehearsal3", "rehearsal4", "rehearsal5", "city_take1", "city_take2", "city_take3"]
    rule_runs = ["city_take4", "nh_take1", "nh_take2", "nh_take3"]
    gem, gem_miss = command_latencies(gem_runs)
    rule, rule_miss = command_latencies(rule_runs)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.2), gridspec_kw={"wspace": 0.55})
    names = [n for n, _ in req][::-1]
    vals = [v for _, v in req][::-1]
    a1.barh(names, vals, color=BLUE, height=0.6)
    for y, v in enumerate(vals):
        a1.text(v + 4, y, f"{v:.0f} ms", va="center", fontsize=7, color=INK2)
    a1.set_xlabel("AirSim simGetImages latency [ms]")
    a1.set_xlim(0, 340)
    a1.grid(axis="y", visible=False)

    rng = np.random.default_rng(0)
    for i, (vals_, col) in enumerate([(rule, AQUA), (gem, BLUE)]):
        y = i + rng.uniform(-0.17, 0.17, len(vals_))
        a2.scatter(vals_, y, s=14, color=col, alpha=0.8, linewidth=0)
        med = st.median(vals_)
        a2.plot([med, med], [i - 0.3, i + 0.3], color=INK, lw=1.5)
        a2.text(med * 1.15, i + 0.33, f"median {med:.1f} s", fontsize=7, color=INK2)
    a2.set_xscale("log")
    a2.set_yticks([0, 1], [f"Rule-based\n(n={len(rule)})", f"Gemini\n(n={len(gem)}, {gem_miss} lost)"])
    a2.set_xlabel("Command → intent handled [s] (log)")
    a2.set_ylim(-0.6, 1.7)
    a2.grid(axis="y", visible=False)
    fig.savefig(os.path.join(OUT, "fig_latency.png"))
    plt.close(fig)
    return {"gemini_n": len(gem), "gemini_median": st.median(gem), "gemini_p90": float(np.percentile(gem, 90)),
            "gemini_max": max(gem), "gemini_lost": gem_miss,
            "rule_n": len(rule), "rule_median": st.median(rule), "rule_max": max(rule), "rule_lost": rule_miss}


# ------------------------------------------------------------------ figure 5: active search + smoothing
def fig_search_smooth(run="search6"):
    r = load(run)
    tel, steps = r["tel"], r["steps"]
    cmd = next(s for s in steps if "circle" in (s.get("text") or ""))
    t0 = cmd["t"]
    ev = {x["event_type"]: x["t"] - t0 for x in cmd["replies"]}
    seg = [x for x in tel if t0 - 0.5 <= x["t"] <= cmd["t_end"]]
    pos = np.array([x["position"] for x in seg])
    tt = np.array([x["t"] - t0 for x in seg])
    yaw = np.degrees(np.unwrap([x["yaw"] for x in seg]))
    yaw -= yaw[0]
    orb = [x for x in seg if x.get("is_orbiting") and x.get("orbit_center")]
    oc = orb[0]["orbit_center"]
    radii = [math.dist(x["position"][:2], oc[:2]) for x in orb]
    settle = next(k for k, v in enumerate(radii) if v >= 0.975 * orb[0]["orbit_radius"])
    settle_s = orb[settle]["t"] - orb[0]["t"]
    radii = radii[settle:]  # steady state, after the spiral-out from the arrival point

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.1, 2.25),
                                     gridspec_kw={"width_ratios": [1, 1.15, 1.25], "wspace": 0.42})
    # (a) top-down path, coloured by phase
    found = tt < ev["TARGET_FOUND"]
    a1.plot(pos[~found, 1], pos[~found, 0], color=BLUE, lw=1.4, label="approach + orbit")
    a1.scatter(pos[found, 1], pos[found, 0], s=22, color=ORANGE, zorder=5, label="360° sweep (hover)")
    a1.scatter(oc[1], oc[0], s=46, marker="D", color=YELLOW, edgecolor="white", lw=1.2, zorder=6, label="fountain")
    a1.set_aspect("equal")
    a1.set_xlabel("East y [m]")
    a1.set_ylabel("North x [m]")
    a1.set_title("(a) sweep → lock → orbit", loc="left")
    a1.set_ylim(-6, 62)
    a1.legend(loc="upper center", fontsize=5.6, handletextpad=0.3, borderaxespad=0.0, ncol=1)

    # (b) yaw swept while searching
    w = tt <= ev["ORBIT_STARTED"] + 3
    a2.plot(tt[w], yaw[w], color=BLUE, lw=1.4)
    for k, lab, dy in (("TARGET_FOUND", "target found", 0.04), ("ORBIT_STARTED", "orbit", 0.04)):
        a2.axvline(ev[k], color=MUTED, lw=0.6, ls=(0, (2, 2)))
        a2.text(ev[k] + 0.4, max(yaw[w]) * dy, lab, fontsize=6.5, color=INK2, va="bottom")
    a2.set_xlabel("Time since command [s]")
    a2.set_ylabel("Heading change [deg]")
    a2.set_title("(b) heading while searching", loc="left")

    # (c) pitch wobble before / after command shaping
    import importlib.util
    spec = importlib.util.spec_from_file_location("pitch_stats", os.path.join(HERE, "pitch_stats.py"))
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    pstats = {}
    for name, col, lab in (("pitch_before", ORANGE, "before"), ("pitch_after", BLUE, "after")):
        R = json.load(open(os.path.join(RUNS, name + ".json")))
        t = np.array([x["t"] for x in R])
        p = np.array([x["pitch"] for x in R])
        v = np.hypot([x["vx"] for x in R], [x["vy"] for x in R])
        cr = np.where(v > 2.5)[0]
        t1 = t[cr[0]]
        m = (t >= t1) & (t <= t1 + 12)
        s = ps.stats(os.path.join(RUNS, name + ".json"))
        pstats[name] = s
        a3.plot(t[m] - t1, p[m], color=col, lw=1.0, marker="." if lab == "before" else None, ms=2.5, label=f"{lab}: {s['wobble_rms_deg']:.2f}° RMS")
    a3.set_xlabel("Cruise time [s]")
    a3.set_ylabel("Pitch [deg]")
    a3.set_title("(c) pitch in transit", loc="left")
    a3.set_ylim(-12, 19)
    a3.legend(loc="upper center", fontsize=6.0, handletextpad=0.3, ncol=2, columnspacing=0.8, borderaxespad=0.0)
    fig.savefig(os.path.join(OUT, "fig_search_smoothing.png"))
    plt.close(fig)
    return {"run": run, "found_s": ev["TARGET_FOUND"], "orbit_start_s": ev["ORBIT_STARTED"],
            "orbit_done_s": ev.get("ORBIT_COMPLETED"), "settle_s": settle_s, "radius_mean": st.mean(radii), "radius_sd": st.pstdev(radii),
            "sweep_deg": float(yaw[tt <= ev["TARGET_FOUND"]].max()), "pitch": pstats}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res = {"city": fig_city(), "neighborhood": fig_nh(), "latency": fig_latency(),
           "search_smoothing": fig_search_smooth()}
    with open(os.path.join(RUNS, "..", "report_numbers.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
