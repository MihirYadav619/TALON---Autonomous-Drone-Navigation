"""Check how the command parsers understand the prompt bank (no simulator needed).

    python demo/eval_prompts.py            # Gemini (falls back to rules per prompt when it fails)
    python demo/eval_prompts.py --rules    # rule parser only
Writes ../demo_output/prompt_eval.json.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from prompt_bank import P  # noqa: E402
from realtime_citynav.visual_tasks import parse_plan  # noqa: E402


def matches(step, exp):
    if exp.get("unsupported"):
        return bool(step.unsupported)
    for k, v in exp.items():
        got = getattr(step, k if k != "unsupported" else "unsupported", None)
        if k == "unsupported":
            if not got:
                return False
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if got is None or abs(float(got) - float(v)) > 0.51:
                return False
        elif got != v:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--gap", type=float, default=4.5, help="seconds between LLM calls (rate limit)")
    a = ap.parse_args()
    llm = None
    if not a.rules:
        from realtime_citynav.config import _get_default_gemini_key
        from realtime_citynav.llm_command import LLMCommandParser
        llm = LLMCommandParser(_get_default_gemini_key())
    ctx = "flying, altitude 20 m, heading 0 deg; current task: none; house numbers read so far: [1, 2, 3, 4, 5, 7, 12]"
    rows, ok = [], 0
    for cat, prompt, exp in P:
        src, steps, reply = "rules", None, ""
        if llm is not None:
            r = llm.parse(prompt, ctx)
            if r is not None:
                steps, reply = r
                src = "llm"
            time.sleep(a.gap)
        if steps is None:
            steps = parse_plan(prompt)
        good = len(steps) == len(exp) and all(matches(s, e) for s, e in zip(steps, exp))
        ok += good
        got = [{k: v for k, v in s.__dict__.items() if v not in (None, [], "", "nearest") and k != "raw"} for s in steps]
        rows.append({"cat": cat, "prompt": prompt, "ok": good, "src": src, "got": got, "expected": exp, "reply": reply})
        print(f"{'OK ' if good else 'BAD'} [{src}] {prompt!r}\n     got {got}" + ("" if good else f"\n     exp {exp}"))
    print(f"\n{ok}/{len(P)} understood as expected")
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), "demo_output",
                       "prompt_eval_rules.json" if a.rules else "prompt_eval.json")
    json.dump({"score": [ok, len(P)], "rows": rows}, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
