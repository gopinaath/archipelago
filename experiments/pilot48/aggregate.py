#!/usr/bin/env python3
"""
Aggregate pilot results into results.csv + a summary table vs paper numbers.

Usage: python3 aggregate.py   (stdlib only)
"""

import csv
import json
import math
from pathlib import Path

PILOT_DIR = Path(__file__).parent
OUTPUT_DIR = PILOT_DIR / "output"

PAPER_PASS_AT_1 = {
    "opus-4-5": 0.184,  # Claude Opus 4.5 (thinking=high), Gemini 3 Flash judge
    "gpt-oss-120b": 0.047,
    "grok-4-6": None,  # paper had Grok 4 at 0.152
    "haiku-4-5": None,  # not in paper
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main():
    rows = []
    for meta_file in sorted(OUTPUT_DIR.glob("*/*/run_meta.json")):
        try:
            m = json.load(open(meta_file))
        except (json.JSONDecodeError, OSError):
            continue
        rows.append(
            {
                "model": m.get("model_name") or meta_file.parent.parent.name,
                "task_id": m["task_id"],
                "domain": m.get("domain", ""),
                "agent_status": m.get("agent_status"),
                "grading_status": m.get("grading_status"),
                "final_score": m.get("final_score", 0.0),
                "pass_at_1": int(bool(m.get("pass_at_1"))),
                "n_messages": m.get("n_messages", 0),
                "duration_seconds": m.get("duration_seconds", 0),
            }
        )
    if not rows:
        print("No run_meta.json files found yet.")
        return

    csv_path = PILOT_DIR / "results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} runs)\n")

    models = sorted({r["model"] for r in rows})
    domains = sorted({r["domain"] for r in rows if r["domain"]})

    print(f"{'model':<14} {'n':>4} {'Pass@1':>8} {'95% CI':>16} {'mean score':>11} "
          f"{'timeout/fail%':>14} {'paper':>7}")
    for model in models:
        rs = [r for r in rows if r["model"] == model]
        n = len(rs)
        k = sum(r["pass_at_1"] for r in rs)
        lo, hi = wilson_ci(k, n)
        mean_score = sum(r["final_score"] for r in rs) / n
        not_completed = sum(1 for r in rs if r["agent_status"] != "completed") / n
        paper = PAPER_PASS_AT_1.get(model)
        paper_s = f"{paper:.1%}" if paper is not None else "-"
        print(f"{model:<14} {n:>4} {k / n:>7.1%} {f'[{lo:.1%},{hi:.1%}]':>16} "
              f"{mean_score:>10.1%} {not_completed:>13.1%} {paper_s:>7}")

    print("\nPer-domain Pass@1:")
    header = f"{'model':<14}" + "".join(f" {d[:22]:>24}" for d in domains)
    print(header)
    for model in models:
        cells = ""
        for d in domains:
            rs = [r for r in rows if r["model"] == model and r["domain"] == d]
            if rs:
                cells += f" {sum(r['pass_at_1'] for r in rs) / len(rs):>23.1%}"
            else:
                cells += f" {'-':>23}"
        print(f"{model:<14}{cells}")

    print(
        "\nDeviations vs paper: judge=Claude Haiku 4.5 on Bedrock (paper: Gemini 3 Flash); "
        "48 tasks x 1 run (paper: 480 x 8); local doc extraction (no Reducto); "
        "Bedrock serving; Grok unavailable in this account."
    )


if __name__ == "__main__":
    main()
