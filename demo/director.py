"""Scripted demo mission director for TALON.

Drives a running TALON stack through its dashboard HTTP API, one scripted step
at a time, and logs everything needed to edit the demo video afterwards:

    <out>/cues.jsonl         one line per scripted step (wall-clock start/end, caption)
    <out>/telemetry.jsonl    10 Hz telemetry from the SSE stream
    <out>/narrations.jsonl   system narration / replies as they appear

Usage:
    python demo/director.py --scenario city --out ../demo_output/runs/city_take1
"""

import argparse
import json
import os
import sys
import threading
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenarios import SCENARIOS  # noqa: E402


class StackLink:
    """Thin client for the dashboard API plus a background SSE reader."""

    def __init__(self, base: str, out_dir: str):
        self.base = base.rstrip("/")
        self.out_dir = out_dir
        self.telemetry = {}
        self.narrations = []
        self._seen = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tel_f = open(os.path.join(out_dir, "telemetry.jsonl"), "a", encoding="utf-8")
        self._nar_f = open(os.path.join(out_dir, "narrations.jsonl"), "a", encoding="utf-8")
        self._lm_f = open(os.path.join(out_dir, "landmarks.jsonl"), "a", encoding="utf-8")
        self._last_lm_t = 0.0
        self._thread = threading.Thread(target=self._sse_loop, daemon=True)
        self._thread.start()

    def _sse_loop(self):
        while not self._stop.is_set():
            try:
                with requests.get(f"{self.base}/events", stream=True, timeout=(5, 30)) as r:
                    for raw in r.iter_lines(decode_unicode=True):
                        if self._stop.is_set():
                            return
                        if not raw or not raw.startswith("data: "):
                            continue
                        payload = json.loads(raw[6:])
                        now = time.time()
                        if now - self._last_lm_t >= 1.0 and payload.get("landmarks") is not None:
                            self._last_lm_t = now
                            lms = [{"name": l.get("name"), "pos": l.get("pos"), "count": l.get("count")}
                                   for l in payload["landmarks"]]
                            self._lm_f.write(json.dumps({"t": now, "landmarks": lms}) + "\n")
                            self._lm_f.flush()
                        tel = payload.get("telemetry")
                        if tel:
                            with self._lock:
                                self.telemetry = tel
                            self._tel_f.write(json.dumps({"t": now, **tel}) + "\n")
                        for n in payload.get("narrations", []) or []:
                            key = (n.get("timestamp"), n.get("event_type"), n.get("message"))
                            if key in self._seen:
                                continue
                            self._seen.add(key)
                            rec = {"t": now, **n}
                            with self._lock:
                                self.narrations.append(rec)
                            self._nar_f.write(json.dumps(rec) + "\n")
                        self._tel_f.flush()
                        self._nar_f.flush()
            except Exception as e:  # stack restarting or slow; keep trying
                print(f"[director] SSE reconnect: {e}")
                time.sleep(1.0)

    def tel(self) -> dict:
        with self._lock:
            return dict(self.telemetry)

    def narrations_since(self, t0: float):
        with self._lock:
            return [n for n in self.narrations if n["t"] >= t0]

    def post(self, path: str, body=None):
        # /api/land blocks until touchdown (~20 s); everything else answers at once.
        r = requests.post(f"{self.base}{path}", json=body or {}, timeout=90 if path == "/api/land" else 15)
        try:
            return r.json()
        except ValueError:
            return {"status_code": r.status_code}

    def close(self):
        self._stop.set()
        self._tel_f.close()
        self._nar_f.close()
        self._lm_f.close()


ACK_EVENTS = ("INTERRUPTION_HANDLED", "MISSION_STARTED", "EMERGENCY_HOVER", "QUERY_REPLY",
              "TASK_STARTED", "TASK_STOP", "TASK_UNSUPPORTED", "TASK_ALTITUDE", "TASK_PROGRESS",
              "TASK_HEADING", "TASK_FAILED", "TASK_UNKNOWN",
              "TASK_PLAN", "TASK_SPEED", "TARGET_SEARCH", "TASK_PHOTO")
ACK_TIMEOUT = 25.0
SLOW_ACK = 20.0


# ---------------------------------------------------------------- conditions
def check(cond, tel: dict, step_t0: float, ctx: dict) -> bool:
    """Evaluate a scenario 'until' condition against live telemetry."""
    if cond is None:
        return True
    kind = cond[0]
    if kind == "altitude_ge":
        return tel.get("altitude", 0) >= cond[1]
    if kind == "altitude_near":
        return abs(tel.get("altitude", 0) - cond[1]) <= cond[2]
    if kind == "arrived":
        d = tel.get("distance_to_target")
        return (d is not None and d <= cond[1]) or (
            tel.get("mode") in ("HOVERING", "IDLE") and time.time() - step_t0 > 5
        )
    if kind == "revolutions_ge":
        return (tel.get("revolution_count") or 0) >= cond[1]
    if kind == "mode":
        return tel.get("mode") in cond[1]
    if kind == "speed_le":
        return (tel.get("speed") or 0) <= cond[1] and time.time() - step_t0 > 2
    if kind == "task_done":
        task = tel.get("task") or {}
        return task.get("state") in ("DONE", "FAILED", "IDLE") and not task.get("queue") and time.time() - step_t0 > 2
    if kind == "landed":
        return tel.get("altitude", 99) <= cond[1]
    raise ValueError(f"unknown condition {cond}")


def run(scenario_name: str, base: str, out_dir: str, dry: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    steps = SCENARIOS[scenario_name]
    link = StackLink(base, out_dir)
    cues = open(os.path.join(out_dir, "cues.jsonl"), "a", encoding="utf-8")

    # Wait for the first telemetry packet so we know the stack is live.
    t_wait = time.time()
    while not link.tel() and time.time() - t_wait < 20:
        time.sleep(0.2)
    if not link.tel():
        print("[director] no telemetry from stack; is it running?")
        return 2

    start = time.time()
    cues.write(json.dumps({"t": start, "kind": "run_start", "scenario": scenario_name}) + "\n")
    print(f"[director] running scenario '{scenario_name}' ({len(steps)} steps)")

    for i, step in enumerate(steps):
        t0 = time.time()
        action = step["do"]
        resp = None
        if not dry:
            if action == "takeoff":
                resp = link.post("/api/takeoff")
            elif action == "chat":
                resp = link.post("/api/chat", {"message": step["text"]})
            elif action == "voice":
                # Same route the cockpit's push-to-talk uses after speech-to-text;
                # we send the transcript directly (no audio in this demo).
                resp = link.post("/api/voice_command", {"transcript": step["text"], "confidence": 1.0})
            elif action == "stop":
                resp = link.post("/api/stop")
            elif action == "land":
                resp = link.post("/api/land")
            elif action == "wait":
                pass
            else:
                raise ValueError(action)
        print(f"[director] {i:02d} {action:7s} {step.get('text', '')!r} -> {resp}")

        # Chat commands are classified asynchronously (Gemini, ~3 s). Wait for the
        # stack to acknowledge before timing the beat, so slow replies cannot make a
        # condition look satisfied by the previous state.
        ack_latency = None
        t_sent = t0
        if action in ("chat", "voice") and not dry:
            while time.time() - t0 < ACK_TIMEOUT:
                acks = [n for n in link.narrations_since(t0) if n.get("event_type") in ACK_EVENTS]
                if acks:
                    ack_latency = acks[0]["t"] - t0
                    break
                time.sleep(0.1)
            print(f"[director]    ack {'%.1fs' % ack_latency if ack_latency is not None else 'MISSING'}")
            t0 = time.time()

        # Hold for at least `min`, then until the condition holds, at most `timeout`.
        timeout = step.get("timeout", 30)
        min_hold = step.get("min", 0)
        met = False
        while True:
            el = time.time() - t0
            tel = link.tel()
            cond = step.get("until")
            # The stack resets revolution_count the instant an orbit completes, which a
            # 10 Hz sample can miss; the ORBIT_COMPLETED event is the reliable signal.
            orbit_done = cond is not None and cond[0] == "revolutions_ge" and any(
                n.get("event_type") == "ORBIT_COMPLETED" for n in link.narrations_since(t0))
            if el >= min_hold and (orbit_done or check(cond, tel, t0, {})):
                met = True
                break
            if el >= timeout:
                break
            time.sleep(0.1)
        hold_after = step.get("hold_after", 0)
        if hold_after:
            time.sleep(hold_after)

        t1 = time.time()
        replies = [
            n for n in link.narrations_since(t0)
            if n.get("event_type") not in ("CADENCE_UPDATE", "OBSTACLE_AVOIDANCE")
        ]
        rec = {
            "t": t0, "t_sent": t_sent, "t_end": t1, "kind": "step", "index": i, "do": action,
            "text": step.get("text"), "caption": step.get("caption"),
            "section": step.get("section"), "speedup": step.get("speedup", 1.0),
            "until": step.get("until"),
            "condition_met": met, "api_response": resp, "ack_latency": ack_latency,
            "replies": [{"t": n["t"], "event_type": n.get("event_type"), "message": n.get("message")} for n in replies[:6]],
            "tel_end": link.tel(),
        }
        cues.write(json.dumps(rec) + "\n")
        cues.flush()
        status = "ok" if met else "TIMEOUT"
        print(f"[director]    {status} after {t1 - t0:5.1f}s  mode={rec['tel_end'].get('mode')} "
              f"alt={rec['tel_end'].get('altitude')} dist={rec['tel_end'].get('distance_to_target')}")

    # Grade the take so a bad one (Gemini outage, timeout) is never edited by accident.
    cues.flush()
    problems = []
    for line in open(os.path.join(out_dir, "cues.jsonl"), encoding="utf-8"):
        c = json.loads(line)
        if c.get("kind") != "step" or c["t"] < start:
            continue
        if not c["condition_met"] and c.get("until") is not None:
            problems.append(f"step {c['index']} timed out")
        if c["do"] == "chat" and (c.get("ack_latency") is None or c["ack_latency"] > SLOW_ACK):
            problems.append(f"step {c['index']} ack {c.get('ack_latency')}")
    verdict = "GOOD" if not problems else "BAD: " + "; ".join(problems)
    cues.write(json.dumps({"t": time.time(), "kind": "run_end", "verdict": verdict}) + "\n")
    print(f"[director] take verdict: {verdict}")
    cues.close()
    link.close()
    print(f"[director] done in {time.time() - start:.1f}s -> {out_dir}")
    return 0


def listen(base: str, out_dir: str):
    """Live session: log telemetry / replies while commands are spoken one at a time with
    say.py (which appends its own cues); ends when <out>/STOP exists."""
    os.makedirs(out_dir, exist_ok=True)
    link = StackLink(base, out_dir)
    start = time.time()
    with open(os.path.join(out_dir, "cues.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": start, "kind": "run_start", "scenario": "live"}) + "\n")
    stop = os.path.join(out_dir, "STOP")
    print(f"[director] live session: speak commands with say.py; create {stop} to end")
    while not os.path.exists(stop):
        time.sleep(0.2)
    problems = []
    for line in open(os.path.join(out_dir, "cues.jsonl"), encoding="utf-8"):
        c = json.loads(line)
        if c.get("kind") == "step" and c["t"] >= start and not c["condition_met"] and c.get("until") is not None:
            problems.append(f"step {c['index']} timed out")
        if c.get("kind") == "step" and c["t"] >= start and c.get("heard_ok") is False:
            problems.append(f"step {c['index']} misheard")
    verdict = "GOOD" if not problems else "BAD: " + "; ".join(problems)
    with open(os.path.join(out_dir, "cues.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "kind": "run_end", "verdict": verdict}) + "\n")
    print(f"[director] take verdict: {verdict}")
    link.close()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
    ap.add_argument("--base", default="http://127.0.0.1:" + os.environ.get("TALON_DASH_PORT", "5000"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="log only, send no commands")
    a = ap.parse_args()
    sys.exit(run(a.scenario, a.base, a.out, a.dry))
