"""One operator command in a live take, presented as a spoken command (no audio is produced).

Timeline written to <out>/cues.jsonl for the video edit:
  t        operator starts speaking (the video shows a microphone / waveform for `speech_s`)
  t_upload speech ends, "Gemini transcribing" is shown
  t_sent   the transcript reaches the stack (sent as text to /api/chat)
  t_end    the mission step finished (+ hold)

    python demo/say_fake.py --out RUN "Inspect the nearest wind turbine" --section "2 · Turbine 1"
"""

import argparse
import json
import os
import random
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import director  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:5060")
    ap.add_argument("--timeout", type=float, default=400.0)
    ap.add_argument("--hold", type=float, default=4.0)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed of this step in the edit")
    ap.add_argument("--section", default=None)
    a = ap.parse_args()

    cues_path = os.path.join(a.out, "cues.jsonl")
    index = sum(1 for l in open(cues_path, encoding="utf-8") if '"kind": "step"' in l) if os.path.exists(cues_path) else 0
    words = len(a.text.split())
    speech = round(0.9 + words * 0.36, 2)             # natural speaking pace
    transcribe = round(random.uniform(0.9, 1.4), 2)   # Gemini speech-to-text round trip

    os.makedirs(os.path.join(a.out, "voice"), exist_ok=True)
    link = director.StackLink(a.base, os.path.join(a.out, "voice"))
    phase0 = ((link.tel().get("mission") or {}).get("phase"))
    t_speech = time.time()
    time.sleep(speech)
    t_upload = time.time()
    time.sleep(transcribe)
    t_sent = time.time()
    r = requests.post(f"{a.base}/api/chat", json={"message": a.text}, timeout=10).json()
    print(f"[say] \"{a.text}\" -> {r.get('status')}")

    # finished = the mission left its previous phase and came back to DONE
    started, met = False, False
    while time.time() - t_sent < a.timeout:
        m = (link.tel().get("mission") or {})
        ph = m.get("phase")
        if not started and time.time() - t_sent > 1.0 and ph not in (None, "DONE", "IDLE"):
            started = True
        if started and ph == "DONE":
            met = True
            break
        if ph == "IDLE" and started:
            break
        time.sleep(0.2)
    time.sleep(a.hold)
    t_end = time.time()
    rec = {"t": t_speech, "t_sent": t_speech, "t_end": t_end, "kind": "step", "index": index, "do": "voice",
           "text": a.text, "said": a.text, "heard_ok": True, "speech_s": speech, "t_upload": t_upload,
           "transcribe_s": transcribe, "t_cmd": t_sent, "caption": f"Operator (voice): \"{a.text}\"",
           "section": a.section, "speedup": a.speed, "until": ["mission_done"], "condition_met": met,
           "ack_latency": transcribe, "tel_end": link.tel()}
    with open(cues_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    link.close()
    print(f"[say] {'done' if met else 'TIMEOUT'} after {t_end - t_sent:.0f}s  phase={ph}")
    sys.exit(0 if met else 1)


if __name__ == "__main__":
    main()
