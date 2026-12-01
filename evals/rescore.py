"""
Re-score saved eval results with the CURRENT checks in evals/cases.py, without
calling the model again. Useful after changing an argument check.

Date checks use today's date, so re-score on the same day the eval ran.

    python -m evals.rescore                      # all saved results
    python -m evals.rescore evals/results/eval_20261201_211850.json
"""

import glob
import json
import sys

from evals.cases import ARG_CHECKS, CASES
from evals.tool_choice_eval import names_of
from evals.variants import VARIANTS

ACCEPT = dict(CASES)


def rescore(path):
    rows = []
    for v in json.load(open(path, encoding="utf-8")):
        variant = VARIANTS[v["variant"]]
        score, problems, by_case = 0.0, 0, []
        for c in v["cases_detail"]:
            q = c["question"]
            passes = 0
            for r in c["runs"]:
                calls = [tuple(x) for x in r["calls"]]
                ok = names_of(variant, calls) in ACCEPT[q]
                passes += ok
                if ok and q in ARG_CHECKS and ARG_CHECKS[q](calls):
                    problems += 1
                    by_case.append(q[:28])
            score += passes / len(c["runs"])
        rows.append((v["variant"], v["model"], "on" if v["think"] else "off", score, len(c["runs"]),
                     problems, sorted(set(by_case))))
    return rows


def main():
    paths = sys.argv[1:] or sorted(glob.glob("evals/results/eval_*.json"))
    print(f"{'variant':24} {'model':14} {'think':5} {'choice':>7} {'arg problems':>13}  where")
    for p in paths:
        for name, model, think, score, reps, probs, where in rescore(p):
            total = reps * len(CASES)
            print(f"{name:24} {model:14} {think:5} {score:5.2f}/17 {probs:>5}/{total:<6}  {'; '.join(where)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
