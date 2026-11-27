"""Gemini copilot: short, live remarks to the operator, written by Gemini from the numbers the
drone actually measured and the plan it is actually flying.

  * brief(facts)     when a task's target is chosen: the hazard Gemini anticipates (trees on the
                     route, canopy near a roof, target outside the camera view, ...) and how the
                     current plan deals with it.
  * look_ahead(facts) when a task finishes: something useful for what comes next (a notable
                     object and where it is, or a hazard), as a suggestion, never a command.

Calls run on a worker thread and never block flight; a failed or slow call says nothing.
Every remark is emitted as a COPILOT narration event ("Gemini copilot: ...").
"""

import concurrent.futures as cf
import json
import os
import time

BRIEF = (
    "You are Gemini, the co-pilot of a camera drone in a live class demo. You get JSON facts the "
    "drone measured with its camera and the flight plan it is about to fly. Write ONE or TWO short "
    "sentences (max 35 words) to the operator: name the main risk you anticipate for this task "
    "(for example trees along the route or around the target, branches over a roof, the target "
    "being outside the camera view) and say how the plan handles it. Use only numbers present in "
    "the facts, rounded to whole metres. Plain text, no markdown, no emojis, no greeting.")

LOOK_AHEAD = (
    "You are Gemini, the co-pilot of a camera drone in a live class demo. The last task just "
    "finished. You get JSON facts: the drone's state and the objects its camera has mapped, with "
    "where each one is relative to the drone's nose (front / left / right / behind). In ONE or TWO "
    "short sentences (max 30 words), tell the operator something useful you anticipate for what "
    "comes next: point out a notable object and where it is (for example a house in front of us "
    "with a clear roof, or something behind us). Mention a tree hazard only if the canopy is higher "
    "than the drone's altitude; otherwise the safety rule already covers it. Suggest, do not give "
    "orders. Use only the facts. Plain text, no markdown, no emojis, no greeting.")


class Copilot:
    def __init__(self, client, narrator, model: str = "gemini-3.5-flash-lite", timeout: float = 8.0):
        self.client = client
        self.narrator = narrator
        self.model = model
        self.timeout = timeout
        self.pool = cf.ThreadPoolExecutor(max_workers=1)
        self.enabled = client is not None and os.environ.get("TALON_COPILOT", "1") != "0"
        self.log = []          # (t, kind, facts, text, latency)

    def _ask(self, system: str, facts: dict) -> str:
        from google.genai import types
        r = self.client.models.generate_content(
            model=self.model, contents=[json.dumps(facts)],
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.4))
        return " ".join((r.text or "").split())

    def _run(self, kind: str, system: str, facts: dict, still_relevant):
        t0 = time.time()
        try:
            text = self.pool.submit(self._ask, system, facts).result(timeout=self.timeout)
        except Exception as e:
            print(f"[Copilot] {kind} failed: {type(e).__name__}: {str(e)[:100]}")
            return
        self.log.append((t0, kind, facts, text, time.time() - t0))
        if text and (still_relevant is None or still_relevant()):
            self.narrator.emit_event("COPILOT", f"Gemini copilot: {text}", {"kind": kind, "facts": facts})
            print(f"[Copilot] {kind} ({time.time() - t0:.1f}s): {text}")

    def _go(self, kind, system, facts, still_relevant=None):
        if not self.enabled:
            return
        import threading
        threading.Thread(target=self._run, args=(kind, system, facts, still_relevant), daemon=True).start()

    def brief(self, facts: dict, still_relevant=None):
        self._go("brief", BRIEF, facts, still_relevant)

    def look_ahead(self, facts: dict, still_relevant=None):
        self._go("look_ahead", LOOK_AHEAD, facts, still_relevant)
