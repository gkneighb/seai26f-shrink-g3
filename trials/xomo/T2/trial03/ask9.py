import sys
import json

from ask1 import load, goal_columns
from ask2 import feature_columns, parse_features, distance, goal_values


def strangeness(header, rows, k=5):
    goals = goal_columns(header)
    feats = feature_columns(header, goals)
    parsed = parse_features(rows, feats)
    gvals = [goal_values(r, goals) for r in rows]
    lo, hi = [], []
    for j, (_, numeric) in enumerate(feats):
        if numeric:
            v = [p[j] for p in parsed if p[j] is not None]
            lo.append(min(v) if v else 0.0)
            hi.append(max(v) if v else 0.0)
        else:
            lo.append(0.0)
            hi.append(0.0)
    sd = []
    for j in range(len(goals)):
        v = [g[j] for g in gvals if g[j] is not None]
        if len(v) > 1:
            m = sum(v) / len(v)
            s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
        else:
            s = 0.0
        sd.append(s or 1.0)
    N = len(rows)
    scores = {}
    detail = {}
    for n in range(N):
        errs = {}
        for j, (_, name, _) in enumerate(goals):
            if gvals[n][j] is None:
                continue
            nb = sorted((distance(parsed[n], parsed[m], feats, lo, hi), m)
                        for m in range(N)
                        if m != n and gvals[m][j] is not None)[:k]
            if not nb:
                continue
            ws = [1.0 / (d + 0.01) for d, _ in nb]
            pred = sum(w * gvals[m][j] for w, (_, m) in zip(ws, nb)) / sum(ws)
            errs[name] = (gvals[n][j], pred, abs(gvals[n][j] - pred) / sd[j])
        if errs:
            scores[n] = sum(e[2] ** 2 for e in errs.values()) / len(errs)
            detail[n] = errs
    order = sorted(scores, key=lambda n: (-scores[n], n))
    return order, scores, detail


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    order, scores, detail = strangeness(header, rows)
    top = order[:5]
    print("Strange plans: goal numbers that differ most from what the 5 most "
          "similar other plans (by settings) would suggest. Errors are in "
          "standard deviations of each goal.")
    for n in top:
        d = ", ".join(f"{name}={a:g} (expected {p:.3g}, off {e:.2f} sd)"
                      for name, (a, p, e) in detail[n].items())
        print(f"row {n}: strangeness {scores[n]:.3f}  {d}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
