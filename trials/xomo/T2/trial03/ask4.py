import sys
import json

from ask1 import load, goal_columns, score_rows
from ask2 import feature_columns, parse_features, distance


def bounds(parsed, feats, upto):
    lo, hi = [], []
    for j, (_, numeric) in enumerate(feats):
        if numeric:
            v = [p[j] for p in parsed[:upto] if p[j] is not None]
            lo.append(min(v) if v else 0.0)
            hi.append(max(v) if v else 0.0)
        else:
            lo.append(0.0)
            hi.append(0.0)
    return lo, hi


def run(header, rows, warm=8, k=5, quantile=0.25):
    goals = goal_columns(header)
    feats = feature_columns(header, goals)
    parsed = parse_features(rows, feats)
    flagged = []
    for n in range(len(rows)):
        if n < warm:
            continue
        # only rows before n, goals included
        scored = score_rows(header, rows[:n])
        if len(scored) < warm:
            continue
        scores = sorted(s for s, _ in scored)
        thr = scores[max(0, int(len(scores) * quantile) - 1)]
        lo, hi = bounds(parsed, feats, n + 1)
        dists = sorted((distance(parsed[n], parsed[m], feats, lo, hi), s)
                       for s, m in scored)[:k]
        ws = [1.0 / (d + 0.01) for d, _ in dists]
        pred = sum(w * s for w, (_, s) in zip(ws, dists)) / sum(ws)
        if pred <= thr:
            flagged.append(n)
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print("Each plan is judged on arrival, using only earlier plans: its "
          "predicted closeness to the ideal (from the 5 most similar earlier "
          "plans) is compared with the best quarter of earlier plans.")
    print(f"Flagged {len(flagged)} of {len(rows)} plans as likely top-quarter: "
          + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
