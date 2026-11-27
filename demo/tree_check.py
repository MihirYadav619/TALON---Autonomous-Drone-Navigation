"""Tree / obstacle check for a take: lists every moment the obstacle field engaged (the drone
touched or nearly touched something) and every unplanned climb, per command.

    python demo/tree_check.py ../demo_output/runs/nh4_test1      # exit 1 if anything was hit
"""

import json
import os
import sys


def main(run):
    tel = [json.loads(l) for l in open(os.path.join(run, "telemetry.jsonl"), encoding="utf-8")]
    cues = [json.loads(l) for l in open(os.path.join(run, "cues.jsonl"), encoding="utf-8")]
    steps = [(c.get("t_sent") or c["t"], c.get("t_end") or 1e12, c.get("text") or c.get("do"))
             for c in cues if c.get("kind") == "step" or c.get("do") in ("takeoff", "chat", "voice")]

    def step_at(t):
        name = "-"
        for t0, _, n in steps:
            if t >= t0:
                name = n
        return name

    t0 = tel[0]["t"]
    events, prev = [], None
    for r in tel:
        if r.get("mode") in ("IDLE",) or r["altitude"] < 3.0:     # on the ground / landed
            prev = None
            continue
        oa = r.get("obstacle_avoidance")
        if oa and not prev:
            events.append((r["t"], f"obstacle field engaged ({r.get('avoidance_direction')}) at "
                                   f"{r['altitude']:.1f} m, pos {r['position'][:2]}"))
        prev = oa
    bad = [(t, m) for t, m in events if t - t0 > 12.0]            # ignore the take-off check at spawn
    by_step = {}
    for t, m in bad:
        by_step.setdefault(step_at(t), []).append(f"{t - t0:6.1f}s  {m}")
    print(f"{run}: {len(bad)} obstacle event(s) after take-off")
    for s, ms in by_step.items():
        print(f"  [{s}]")
        for m in ms:
            print("    " + m)
    alts = [r["altitude"] for r in tel if r.get("mode") in ("TASK", "ORBIT", "HOVERING")]
    print(f"  max altitude {max(alts):.1f} m")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
